# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The saved inbox behind a byte session: what it holds, and where mail goes.

Load before connecting. `save` puts a message on disk on a thread of its own,
and the session lets the acknowledgement out only when that has succeeded;
`write_inbox` saves the rest when the link has ended. Completed messages and
interrupted compressed streams are deliberately separate.

`<mid>.partial.resumes` beside a partial counts the resumes in a row that
brought nothing new, whatever stopped them. After two, one session asks for the
whole message and the count starts again; the partial stays until a longer one
or the whole message replaces it, or it is proven not to be this message.
"""
from concurrent.futures import Future
import hashlib
import os
from pathlib import Path
import re
import threading

from ..contact.mail_storage import durable_mkdir, sync_directory
from .lzhuf import MAX_MESSAGE
from .message import Message, MessageError

FRUITLESS_RESUMES = 2


def file_stem(mid):
    """The MID, and a mark when it is one whose case a disk may fold away."""
    if mid == mid.upper() and '~' not in mid:
        return mid
    return f'{mid}~{hashlib.sha1(mid.encode()).hexdigest()[:8]}'


def _mid(stem):
    mid = stem.rpartition('~')[0]
    return mid if mid and file_stem(mid) == stem else stem


def _exited(pid):
    from ..core.claim import ClaimError, _exited
    try:
        return _exited(pid)
    except (ClaimError, OSError, OverflowError):
        return False


def remove_abandoned(directory):
    """Drop what `write_durably` was still writing when its process died."""
    for path in Path(directory).glob('.*.tmp'):
        found = re.fullmatch(r'\..+\.(?:b2f|lzh|resumes)\.(\d+)(?:-\d+)?\.tmp', path.name)
        if found and _exited(int(found[1])):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


def write_durably(path, data):
    """All of `data` at `path`, through a power loss, or `path` as it was."""
    path = Path(path)
    durable_mkdir(path.parent)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}-{threading.get_ident()}.tmp')
    try:
        with temporary.open('wb') as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    sync_directory(path.parent)


class MailRefused(Exception):
    """A whole message this station will not keep. The words go to its sender."""


class InboxStore:
    def __init__(self, directories=(), save_to=None, *, room=None):
        self.room = room
        self.door = None
        self.save_to = save_to and Path(save_to)
        self.saved: dict[str, Path] = {}
        self.mids: set[str] = set()
        self.partials: dict[str, bytes] = {}
        self.partial_paths: dict[str, list[Path]] = {}
        self.resumes: dict[str, int] = {}
        self.discarded: set[str] = set()
        if room is not None:
            self.mids.update(r[0] for r in room._rows("""SELECT native FROM message m JOIN copy c ON c.message=m.id
                WHERE m.form='wl' AND (c.box='in' OR (c.route='hold' AND state NOT IN ('expired','withdrawn'))
                    OR EXISTS (SELECT 1 FROM rendering WHERE copy=c.id))"""))
            for mid, data, count in room._rows('SELECT native,data,fruitless FROM partial'):
                self.partials[mid], self.resumes[mid] = data, count
            return
        for directory in sorted({Path(p) for p in directories}):
            remove_abandoned(directory)
            for path in sorted(directory.glob('*.b2f')):
                try:
                    message = Message.parse(path.read_bytes())
                except (OSError, MessageError):
                    continue
                if message.mid:
                    self.mids.add(message.mid)
            for path in sorted(directory.glob('*.partial.lzh')):
                mid = _mid(path.name.removesuffix('.partial.lzh'))
                self.partial_paths.setdefault(mid, []).append(path)
                # Bound reads of stale files before trusting any proposal.
                try:
                    with path.open('rb') as stream:
                        data = stream.read(MAX_MESSAGE + 1)
                except OSError:
                    continue
                held = len(self.partials.get(mid, b''))
                if not held <= len(data) <= MAX_MESSAGE or not data:
                    continue
                try:
                    count = int(path.with_suffix('.resumes').read_text())
                except (OSError, ValueError):
                    count = 0
                # A copy made as the count was written has none of its own.
                self.resumes[mid] = max(count, self.resumes.get(mid, 0) if len(data) == held else 0)
                self.partials[mid] = data

    def begin(self, session, messages):
        if self.room is None:
            return messages
        from ..mailroom.address import Box
        from ..mailroom.doors import Door
        me = Box('wl', self.room.mycall or session.mycall)
        if self.door is None:
            self.door = Door(self.room, 'wl', me, session.target)
        carry = session.mycall == self.room.mycall and not (session.receive and session.receive.check)
        return self.door.winlink(messages, direct=session.role == 'answering' or session.peer_to_peer, carry=carry,
                                 called=session.role == 'calling')

    def finish(self, session):
        if self.door is None:
            return
        with self.room._change():
            self.door.finish(session)
            for mid in self.discarded:
                self.room.drop_partial(mid)
            counts = session.resume_counts
            partials = list(session.unsaved)
            if session.partial_block:
                partials.append((session.in_flight[0], session.partial_block))
            for mid, data in partials:
                self.room.keep_partial(session.target, mid, data, fruitless=counts.pop(mid, 0))
            for mid, count in counts.items():
                self.room._db.execute('UPDATE partial SET fruitless=? WHERE native=? AND data=?',
                                      (count, mid, self.partials.get(mid)))

    def resumable(self, mid):
        """The partial to ask the rest of, or nothing to ask for the whole."""
        if self.resumes.get(mid, 0) >= FRUITLESS_RESUMES:
            return b''
        return self.partials.get(mid, b'')

    def defer(self, mid, csize):
        """Why an offered message is to stay with its sender, or '' to take it."""
        if self.door:
            known = self.door.known(mid)
            if known and known.startswith('refused:'):
                return known[8:]
        return ''

    def save(self, message, blob):
        """A Future that is done once the message is safely on disk, or has
        failed to get there. The write outlives the link that brought it."""
        future = Future()
        if self.save_to is None and self.room is None:
            future.set_result(None)
            return future

        def write():
            try:
                path = self._write(message, blob)
            except Exception as error:
                future.set_exception(error)
            else:
                self.saved[message.mid] = path
                future.set_result(path)

        threading.Thread(target=write, name=f'save {message.mid}').start()
        return future

    def _write(self, message, blob):
        if self.door is not None:
            verdict = self.door.arrived((message, blob))
            if not verdict.ok:
                raise MailRefused(verdict.why)
            return self.room.path
        path = self.save_to / f'{file_stem(message.mid)}.b2f'
        if self._holds_another(path, message.mid):
            path = path.with_name(f'{message.mid}~0.b2f')
        write_durably(path, message.render())
        return path

    @staticmethod
    def _holds_another(path, mid):
        try:
            return Message.parse(path.read_bytes()).mid != mid
        except (OSError, MessageError):
            return False

    def save_resumes(self, mid, count):
        # Every copy carries the count: the next session reads them all.
        for path in self.partial_paths.get(mid, []):
            tally = path.with_suffix('.resumes')
            if count:
                write_durably(tally, f'{count}\n'.encode())
            else:
                tally.unlink(missing_ok=True)

    def discard_partial(self, mid):
        self.partials.pop(mid, None)
        self.discarded.add(mid)

    def remove_discarded(self, outdir):
        """Called by write_inbox, including after a failed integrity check."""
        for mid in self.discarded:
            paths = list(self.partial_paths.get(mid, []))
            name = f'{file_stem(mid)}.partial.lzh'
            if '/' not in name and '\\' not in name and '\0' not in name:
                paths.append(Path(outdir) / name)
            for path in set(paths):
                path.unlink(missing_ok=True)
                path.with_suffix('.resumes').unlink(missing_ok=True)
