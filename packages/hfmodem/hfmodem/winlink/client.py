# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The station as its own mail application: one client, whichever link is up.

`B2FSession` answers bytes with bytes and holds no opinion about time, turns,
or transports. A live exchange needs two more things, and they are the same
two for every modem in this package, so they are written here once:

  * :class:`MailClient` — the pump binding one session to one link's byte
    pipe. A transport calls `link_up()` when its link connects and
    `on_link_data()` with each payload delivery, in arrival order, and queues
    whatever `send` is handed back. That is the whole seam; the modems'
    host layers already end in exactly this shape.
  * :class:`MailExchange` — drives a session from connect to teardown against
    a transport and keeps the stage-by-stage record. When a session dies,
    WHICH stage it died in is the finding: no link, link but no greeting,
    greeting but no proposal answer, transfer begun but broken — each points
    at a different layer.

A transport is duck-typed, because the modems' drivers differ more than any
base class would admit:

    send            callable(bytes) — queue payload on the link
    attach(client)  route delivered payload to `client.on_link_data` and the
                    link-up edge to `client.link_up`
    client.poll()   service operator selection on idle ticks (done also polls)
    connect()       bring the link up; True once it is, False when it will
                    never be
    step()          advance the modem by one increment (an ARQ cycle, a
                    pumped air, a slice of wall clock)
    connected       property: the link is still up
    disconnect()    tear the link down; called whatever happened
    stall_note      optional property: one line of link-layer state, recorded
                    when the exchange stalls or the link dies mid-session

Turn-taking stays in the transport, where the link's own law lives — PACTOR
hands a channel over by changeover packet, ARDOP by BREAK, and the session
neither knows nor cares. The exchange's turn order past the greeting is taken
from the published FBB protocol, and a live session has now run the whole of
it: WW2MI's CMS over ARDOP BW200 on 2026-08-19 proposed a message, was
answered FS, sent the SOH/STX/EOT blocks and closed clean, and the message
parsed.
"""
from __future__ import annotations

import contextlib
from collections import deque
from datetime import datetime, timezone
import json
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from .message import Message
from ..core.session_transcript import one_line
from .progress import Traffic
from .session import B2FSession, _SAVING
from .store import file_stem, write_durably

log = logging.getLogger(__name__)

#: How long the result of a contact waits for a message still going to disk.
SAVE_WAIT_S = 5.
#: How long an error the far end began may go without another byte before it is
#: read as it stands. K4MSU 80 m 2026-12-24 02:29Z sent its three pieces 3.1 s apart.
ERROR_QUIET_S = 10.
#: The same for one word alone, which may be the callsign of a "connected to CMS"
#: notice: longer than the silence that loses a PACTOR link.
ERROR_WORD_QUIET_S = 90.


@contextlib.contextmanager
def progress_to_stdout():
    """Put :class:`MailClient`'s progress on stdout for the length of a run,
    stamped UTC, and give the logger back exactly as it was found.

    Every caller that keys a transmitter wants this and each was writing its
    own: the arm log is the only record a session leaves, and until it carries
    these lines an operator watching a live run cannot tell a stage from a
    stall. The stamp is what makes the log an instrument rather than a story —
    `rehear` aligns a session against the tape by wall clock, and on 2026-09-08
    it could not align a mail arm at all because not one mail line had a time
    on it.
    """
    logger = logging.getLogger(__name__)
    previous = logger.level
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter("%(asctime)sZ %(message)s")
    formatter.converter = time.gmtime
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(previous)


class MailClient:
    """One B2F session pumped over one link's byte pipe, and the exchange's
    only live instrument.

    `summarize` runs at teardown and nowhere else. On 2026-08-28 a running
    W6IDS arm showed no `mail:` lines and was stopped after two minutes of
    clean decodes on the reading that payload was not reaching the
    application — while the gateway's greeting was already in hand, the link
    had 120 minutes left on it and the login was the next thing due. Absence
    in a running log meant nothing, and a rule to remember that is weaker than
    a reading that shows the stage.

    So the two things the session knows about its own progress are emitted as
    they change: `B2FSession.stage`, and the events the session was already
    recording into `log_lines` where nothing ever read them. Every byte the
    link delivers passes through here and nowhere else, which is why the watch
    is here; it costs one comparison per delivery and a log record only when
    something moved, because this runs on the modem's receive thread. The
    first line goes out at construction, so an attempt that never connects
    still names the stage it was waiting in.

    `clear` empties the link's own transmit queue. It is called when a receive
    fails: the far end reads the next `F` it hears as proof that every message
    of the block arrived, and a leftover `FS` starts with one. It is called
    too at the first words of a far end's error, which leave no use for the
    rest of a message; kept, those bytes ask for the turn and cut the error off.
    `withdraw` is for a link whose `clear` answers as its host interface does,
    `FAILED ` while it holds or has asked for the turn: it takes back what has
    not been keyed in those states too.
    """

    def __init__(self, session: B2FSession, send: Callable[[bytes], None],
                 clear: Callable[[], object] = lambda: None,
                 withdraw: Callable[[], object] | None = None, *,
                 reminder_s=0., say=print):
        self.session = session
        self._reminder_s, self._say = reminder_s, say
        self._reminder_at = None
        self._clear = clear
        self._withdraw = withdraw
        self._cleared = self._leaving = False
        self._error_heard = None
        self._error_told = False
        self._lock = threading.RLock()
        self._pending = deque()
        self._sending = False
        self._send = send
        self._stage = ""
        self._logged = 0
        self.progress = None
        #: A `MailScreen`, and whether the link has come up.
        self.screen, self.linked = None, False
        #: Bytes the link has delivered, and what the exchange has moved  [progress].
        self.delivered = 0
        self.traffic = Traffic()
        self._watch()

    def start_screen(self, confirmed, *args, **kwargs):
        if isinstance(self.session, B2FSession):
            from .screen import MailScreen
            MailScreen(self, confirmed, *args, **kwargs).start()

    def finish(self, outdir):
        session = self.session
        if isinstance(session, B2FSession):
            self.screen.finish()
            print(summarize(session), flush=True)
            if outdir is not None:
                say_written(write_inbox(session, outdir))
        else:
            session.link_lost()
            session.store.close()
            print(f'  result: RadioPost, {len(session.sent)} sent, {len(session.received)} received'
                  + (f' — {session.failure}' if session.failure else ''), flush=True)

    def connected(self):
        self.linked = True
        if self._reminder_s > 0:
            self._reminder_at = time.monotonic() + self._reminder_s

    def link_up(self) -> None:
        """The link connected: transmit whatever the session opens with."""
        self.connected()
        with self._lock:
            self._queue(self.session.start())
            self._watch()
        self._drain()

    def on_link_data(self, blob: bytes) -> None:
        """The link delivered payload: feed it, transmit the answer."""
        with self._lock:
            self.delivered += len(blob)
            before = self.traffic.incoming
            self._on_link_data(blob)
            if self.screen is not None and blob:
                self.screen.delivered(blob, self.traffic.incoming if before != self.traffic.incoming else ())
        self._drain()

    def _on_link_data(self, blob):
        if blob:
            self._error_heard = time.monotonic()
        before = self.session.peer_progress
        tx = self.session.feed(blob)
        if self.progress is not None:
            self.progress.update(source=bool(blob),
                                 b2_progress=self.session.peer_progress != before)
        self._queue(tx)
        self._watch()

    @property
    def answered(self) -> int:
        """How many of our proposals and bodies the far end has answered.

        PACTOR credits its retained field on a reply. A close alone cannot
        vouch for that field.
        """
        return sum(bool(m.answer) + (m.confirmed or m.turn not in ("", "FQ"))
                   for m in getattr(self.session, "proposals", ()))

    def on_empty_turn(self) -> None:
        """The link accepted a new empty invitation to take the channel."""
        with self._lock:
            if self.error_pending:
                self.session.error_ended()
            if isinstance(self.session, B2FSession):
                self._queue(self.session.empty_turn())
            self._watch()
        self._drain()

    @property
    def error_pending(self) -> bool:
        return bool(getattr(self.session, "error_tail", ""))

    @property
    def empty_turn_recovery_ready(self) -> bool:
        return (isinstance(self.session, B2FSession) and not self.done
                and self.session.empty_turn_recovery_ready)

    @property
    def empty_turn_recovery_stage(self) -> str | None:
        return self.session.stage if self.empty_turn_recovery_ready else None

    def _watch(self) -> None:
        if hasattr(self.session, "traffic"):
            self.session.confirm()
            self.traffic = self.session.traffic()
        for line in self.session.log_lines[self._logged:]:
            log.info("mail: %s", line)
        self._logged = len(self.session.log_lines)
        if self.session.stage != self._stage:
            self._stage = self.session.stage
            log.info("mail: stage %s", self._stage)
        refusal = getattr(self.session, "remote_refusal", "")
        if refusal and not self._error_told:
            self._error_told = True
            log.info("mail: the far end reported an error and ended the exchange: %s",
                     one_line(refusal))
            for m in self.session.undelivered if self.session.role == "calling" else ():
                log.info("mail: %s %s; it stays in the outbox", m.mid,
                         "was not confirmed" if m.status in ("sent", "held") else "was not sent")
        if ((getattr(self.session, "receive_failed", False) or refusal or self.error_pending)
                and not self._cleared):
            self._cleared = True
            self._pending.clear()
            self._pending.append(None)      # in turn behind a send under way

    def wait_saved(self) -> None:
        """The last save can finish after the last delivery. A disk that hangs
        leaves the message in the state it is in."""
        self.session.wait_saved(SAVE_WAIT_S)
        with self._lock:
            self._watch()

    def leave(self) -> None:
        """Send nothing more: the operator is closing the link.

        What arrives is still read, so a message that comes whole is kept.
        """
        with self._lock:
            self._leaving = True
            self._pending.clear()

    def _queue(self, tx: bytes) -> None:
        if tx and not self._leaving:
            self._pending.append(tx)

    def _push(self, tx: bytes) -> None:
        self._queue(tx)
        self._drain()

    def _drain(self):
        # A receive callback may hold the modem lock. It must be able to queue
        # its reply while another thread is waiting to send through that modem.
        with self._lock:
            if self._sending:
                return
            self._sending = True
        try:
            while True:
                with self._lock:
                    if not self._pending:
                        self._sending = False
                        return
                    tx = self._pending.popleft()
                if tx is None:
                    if self._clear() == "FAILED " and self._withdraw is not None:
                        self._withdraw()
                    continue
                if self.screen is not None:
                    self.screen.queued(tx)
                self._send(tx)
                if self.progress is not None:
                    self.progress.update(sent=True)
        except BaseException:
            with self._lock:
                self._sending = False
            raise

    def poll(self):
        with self._lock:
            if isinstance(self.session, B2FSession) and self.session.identification:
                self.session.identification.confirm()
            if self._reminder_at is not None and time.monotonic() >= self._reminder_at:
                self._reminder_at = None
                self._say('Identification is due and will follow at the end of the link.')
            if self.session.turn_due:
                self._on_link_data(b'')
            quiet = (ERROR_QUIET_S if self.error_pending else
                     ERROR_WORD_QUIET_S if getattr(self.session, "error_word", "") else None)
            if (quiet is not None and self._error_heard is not None
                    and time.monotonic() - self._error_heard >= quiet):
                self.session.error_ended()
                self._watch()
        self._drain()

    @property
    def done(self) -> bool:
        self.poll()
        return self.session.done


class _SimulatedClient(MailClient):
    """A simulated link has no clock for a save to overlap, so it waits."""

    def _on_link_data(self, blob):
        super()._on_link_data(blob)
        if self.session._state == _SAVING:
            self.session.wait_saved()
            super()._on_link_data(b'')


class MailExchange:
    """One mail exchange, connect to teardown, with the record kept.

    `run()` never leaves the link up: the teardown is in a finally, because a
    session that failed is exactly the one whose link must not be left holding
    a channel.
    """

    def __init__(self, session: B2FSession, transport, *, max_steps: int = 600):
        self.session = session
        self.transport = transport
        self.max_steps = max_steps
        self.stages: list[str] = []

    def _mark(self, line: str) -> None:
        self.stages.append(line)

    def _note(self) -> None:
        """A transport may name its own link-layer state for the post-mortem:
        which layer a dead exchange died in is the finding."""
        note = getattr(self.transport, "stall_note", "")
        if note:
            self._mark(note)

    def run(self) -> str:
        client = _SimulatedClient(self.session, self.transport.send)
        self.transport.attach(client)
        try:
            self._mark("connect: calling")
            if not self.transport.connect():
                self._mark("connect: NO LINK")
                return self.report()
            self._mark("connect: link up")
            stage = self.session.stage
            for step in range(self.max_steps):
                client.poll()
                if self.session.done:
                    break
                self.transport.step()
                if self.session.stage != stage:
                    self._mark(f"step {step}: {stage} -> {self.session.stage}")
                    stage = self.session.stage
                if not self.transport.connected and not self.session.done:
                    self._mark(f"link lost during: {stage}")
                    self._note()
                    return self.report()
            if not self.session.done:
                self._mark(f"stalled in: {self.session.stage} "
                           f"after {self.max_steps} steps")
                self._note()
        finally:
            self.transport.disconnect()
        return self.report()

    def report(self) -> str:
        return "\n".join(self.stages) + "\n" + summarize(self.session)


def _delivery(session: B2FSession, m) -> str:
    """What the record holds about one outbound message, and nothing beyond it.

    `prepared <MID> — delivery unconfirmed` read the same on a message a gateway
    accepted and carried and on one it declined at the proposal, which is the
    one distinction an operator reading the line needs. Keep the proposal answer
    and subsequent peer commands, but label our bodies as prepared and our FQ
    as queued. A handoff to the peer cannot establish final mailbox delivery.
    """
    said = f" FS {m.answer}" if m.answer else ""
    dispositions = {'duplicate': 'duplicate (already held by peer)',
                    'rejected': 'rejected', 'proposal-error': 'format error',
                    'deferred': 'deferred'}
    if m.status in dispositions:
        return f"not transmitted {m.mid} — proposal {dispositions[m.status]}{said}"
    prepared = m.status in ('sent', 'held')
    if not prepared and f"FC EM {m.mid} ".encode() in session.unkeyed:
        why = "the turn granted ended first" if session.turn_granted else "no turn was granted"
        return f"not transmitted {m.mid} — the proposal was never keyed: {why}"
    if not prepared:
        return f"not transmitted {m.mid} — the proposal drew no answer"
    # What the far end has not acknowledged is the tail of our stream.
    first, last = m.span
    missing = last - max(first, session._queued_total - len(session.unconfirmed))
    if missing > 0 and not m.confirmed:
        refused = session.peer_closed or session.remote_refusal
        return (f"not {'taken' if refused else 'confirmed'} {m.mid} — "
                f"accepted ({said.strip()}), {missing} B of the body not acknowledged"
                + (f"; remote reported: {session.remote_refusal}"
                   if session.remote_refusal else ""))
    body = (f"body prepared ({m.blocks} block(s), {m.csize} B)" if not m.offset
            else f"body prepared from byte {m.offset} of {m.csize} "
                 f"({m.blocks} block(s))")
    disposition = 'accepted and held by peer' if m.status == 'held' else 'accepted'
    facts = [f"{disposition}{said}", body]
    if not m.confirmed:
        if not m.turn:
            facts.append("the far end took no turn after it")
        else:
            action = "closed" if m.turn == "FQ" else "went on"
            facts.append(f"the far end {action} before every byte of it was confirmed")
    elif m.turn == "FQ":
        facts.append("the far end closed with every byte of it confirmed")
    facts += ["far end FF received" if session.remote_ff and m.confirmed else "no FF from the far end",
              "our FQ queued" if session.our_fq else "no close of ours"]
    peer = session.target or "the peer"
    end = (f"remote reported: {session.remote_refusal}" if session.remote_refusal and not m.confirmed
           else "delivery unconfirmed by the CMS" if not session.peer_to_peer
           else f"{peer} has the message" if m.confirmed
           else f"{peer} has not confirmed the whole message")
    return f"prepared {m.mid} — " + ", ".join(facts) + "; " + end


def summarize(session: B2FSession) -> str:
    """Summarize progress, prepared outbound messages, and verified inbound mail."""
    session.settle()
    lines = [f"mail: stage {session.stage}"
             + (f" — {one_line(session.failure)}" if session.failure else "")]
    if session.remote_sid:
        lines.append(f"mail: remote SID {one_line(session.remote_sid)}")
    for ours, said, protocol in session.exchange:
        who = "we" if ours else "peer"
        action = "queued" if ours and protocol else "sent" if protocol else "said"
        lines.append(f"mail: {who} {action}: {one_line(said)}")
    for m in session.proposals:
        if m.packed and m.packed.original_mid:
            lines.append(f"mail: {m.mid} for remaining recipients of {one_line(m.packed.original_mid)}")
        lines.append("mail: " + _delivery(session, m))
    for msg in session.inbox:
        lines.append(f"mail: received {one_line(msg.mid)} {msg.subject!r}")
    for mid in session.unfetched:
        held = session.in_flight
        if held and held[0] == mid:
            lines.append(f"mail: accepted {one_line(mid)} and got {held[1]} of {held[2]} "
                         "bytes before the link stopped — the rest is at the "
                         "far end")
        else:
            lines.append(f"mail: accepted {one_line(mid)} and never got it — "
                         "it is still at the far end")
    if not session.proposals and not session.inbox:
        lines.append("mail: nothing moved")
    return "\n".join(lines)


def load_outbound(path: str | Path, mycall: str, *, to: str = "",
                  subject: str = "") -> Message:
    """A file as an outbound message: a rendered B2F message as it stands, or
    anything else as the body of a fresh one addressed by the flags."""
    from .message import MessageError, compose
    data = Path(path).read_bytes()
    try:
        return Message.parse(data)
    except MessageError:
        if not to:
            raise MessageError(
                f"{path} is not a rendered message, so --to must say where "
                "its contents are going") from None
        return compose(mycall, to, subject or Path(path).name, data)


def say_written(paths) -> None:
    """Name the files `write_inbox` wrote. Their names hold the other station's MIDs."""
    for path in paths:
        print(f"mail: wrote {one_line(str(path))}", flush=True)


def write_inbox(session: B2FSession, outdir: str | Path) -> list[Path]:
    """Received mail to disk: a rendered `.b2f` per message the session did not
    save as it arrived, and beside it the compressed block, `.lzh`, for anything
    the gateway delivered that did not become one.

    A block that fails its checksum, its decompression, or its parse is the
    only copy of what the far end sent, and the run it came from is not
    repeatable — WW2MI's CMS offered this station a real message on
    2026-08-16, the parser refused it, and the specimen went down with the
    link. So an unreadable block is written too, and the operator has
    something to take apart.

    A message the link stopped in the middle of gets `<mid>.partial.lzh`: the
    compressed prefix including any bytes retained from an earlier session.
    A message whose framing broke keeps its prefix up to the last good block.
    InboxStore loads it for the next proposal; completed or invalid partials
    are removed from all directories in that snapshot. Failed complete blocks
    remain diagnostic `.lzh` files and are never used for restart.
    """
    session.settle()
    if session.receive:
        session.receive.close()
    out = Path(outdir)
    if session.receive and session.receive.check:
        out.mkdir(parents=True, exist_ok=True)
        record = dict(checked_utc=datetime.now(timezone.utc).isoformat(),
                      gateway=session.target, complete=session.done and not session.failure,
                      messages=list(session.pending.values()))
        (out / 'pending.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
        print('Pending on CMS (last check): MID\tFrom\tSize\tSubject')
        for row in record['messages']:
            print(f'{one_line(row["mid"])}\t{one_line(row["sender"])}\t'
                  f'{row["size"]}\t{one_line(row["subject"])}')
    read = {m.mid for m in session.inbox} | {mid for mid, _ in session.unsaved} | set(session.refused)
    unread = [(mid, blob) for mid, blob in session.received_blocks
              if mid not in read]
    partials = list(session.unsaved)
    if session.partial_block:
        partials.append((session.in_flight[0], session.partial_block))
    store = session.inbox_store
    store.finish(session)
    written = []
    for msg in session.inbox if store.room is None else ():
        p = store.saved.get(msg.mid)
        if p is None:
            p = out / f"{file_stem(msg.mid or 'NOMID')}.b2f"
            write_durably(p, msg.render())
        written.append(p)
    # None of what follows was acknowledged: the far end still holds it.
    try:
        for mid, blob in unread:
            p = out / f"{file_stem(mid or 'NOMID')}.lzh"
            write_durably(p, blob)
            written.append(p)
        if store.room is not None:
            return written
        store.remove_discarded(out)
        for mid, partial in partials:
            p = out / f"{file_stem(mid)}.partial.lzh"
            write_durably(p, partial)
            written.append(p)
        for mid, count in session.resume_counts.items():
            store.save_resumes(mid, count)
    except OSError as e:
        print(f"mail: what is left of the receive could not be saved: {e}", flush=True)
    return written
