# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""What each past call came to, in one vocabulary for every mode.

Each fact is True, False or None, and None means the record does not say. A
False needs an arm that ran to its own end with its transcript: an arm stopped
by hand, ended by the radio or still flying keeps whatever it proved and denies
nothing. A question never put is None too -- a channel found busy did not fail
to answer, and a link with no mail waiting did not fail to deliver it.

`logbook.records` remains the only reader of the arms. The transcripts are read
once each and the readings kept in the data root's cache, keyed by the arm's
record as it stood; deleting that file costs only the time to read them again.

`import_from` adds the outcomes of calls logged somewhere else. Those are kept in
`past-calls.json` with no transcript and no link back to where they were read.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import re

from hfmodem.core import goodbye

from . import logbook, operator

#: Raised whenever `judge` or the patterns it reads with change what they say.
VERSION = 3

#: Milestones no station reaches without a link, in any mode's spelling.
LINKED = {'connect', 'connected', 'grant', 'entry read', 'packet acknowledged',
          'greeting', 'login', 'mail', 'qso'}
STOPPED = re.compile(r'operator interrupted it|operator QRT|run was stopped|^\(SIG[A-Z]+\)$|'
                     r'^interrupted\.$|^Stopped|^(?:' + '|'.join(map(re.escape, (
                         goodbye.CLOSING, goodbye.STOPPING, goodbye.STILL))) + ')', re.M)
SIGNALLED = (130, 143, -2, -15)
#: Mail offered in each direction, whatever became of it.
WE_OFFERED = re.compile(r'\bmail: we (?:sent|queued|said): FC ')
PEER_OFFERED = re.compile(r'\bmail: peer (?:sent|queued|said): FC ')
#: A message in doubt that the record gives no ID for.
UNNAMED = 'the message'
#: Our client past its greeting: a proposal of ours may have been answered.
PROPOSED = re.compile(r'\bmail: stage (?:awaiting proposal answer|their turn|receiving|closed)')


@dataclass(frozen=True)
class Outcome:
    arm: str
    mode: str
    call: str
    band_m: int
    centre_hz: int
    started: datetime
    ended: datetime | None
    tried: bool | None          # we keyed at it
    answered: bool | None       # it replied to us, link or not
    connected: bool | None
    sent: bool | None           # a message of ours was taken
    received: bool | None       # a message of theirs arrived whole
    interrupted: bool           # stopped by hand, by the radio, or never finished
    application: str = ''       # the chat program a contact ran in; blank for a call
    grid: str = ''
    distance_km: float | None = None    # from us, where an imported call recorded it

    @property
    def key(self):
        """What makes two records the same call, whichever folder each was read from."""
        return f'{self.mode} {self.call} {self.centre_hz} {self.started:%Y-%m-%dT%H:%M:%SZ}'


def by_hand(record, text):
    """Whether somebody ended this arm: its record, its exit code or its transcript says so."""
    line = (record.get('verdict') or {}).get('line') or ''
    return bool(record.get('returncode') in SIGNALLED or record.get('hand_stopped')
                or STOPPED.search(line) or text and STOPPED.search(text))


@dataclass(frozen=True)
class Mail:
    """What became of each message, by its ID."""
    taken: tuple = ()       # ours, and the far end went on past it or has it already
    held: tuple = ()        # of those, the ones it declined because it has them already
    offered: tuple = ()     # ours, and proposed here or perhaps so
    refused: tuple = ()     # ours, explicitly rejected or malformed
    doubtful: tuple = ()    # ours, and it may have arrived
    owed: tuple = ()        # theirs, offered to us and not here
    arrived: tuple = ()     # theirs, whole
    clear: bool = False     # the far end closed its last turn with nothing owed


def mail_rows(record):
    if record.get('mail_system', {}).get('system') == 'rp':
        return []
    return [row for row in (record.get('delivery'), *(record.get('outbox') or ()),
                            *(record.get('named_mail') or ())) if row]


def original_mids(text):
    return dict(re.findall(r'\bmail: ([A-F0-9]{12}) for remaining recipients of ([\w.-]+)', text))


def mail_moved(record, text, facts, sending):
    """The `Mail` one arm supports; `sending` is the IDs it was given to send, or True where only it knows them.

    A message is only called unsent when the record shows it was.
    """
    from logbook_view import link
    carried = [row['mid'] for row in mail_rows(record)]
    carried += sending if isinstance(sending, list) else []
    text = link.ANSI.sub('', text or '')
    moved, held, proposed, owed, doubtful, clear = link.mail(text), link.already_held(text), [], [], [], False
    refused = []
    for session in text.split('mail: remote SID '):
        ours, theirs, answered, stopped = [], [], False, False
        for who, offer, answer, _, error in link.B2F.findall(session):
            if offer:
                (ours if who == 'we' else theirs).append(offer)
                proposed += [offer] if who == 'we' else []
                clear = answered = False
            elif answer:
                # An answer that does not fit its offers may have accepted any of them.
                tokens = list(link.FS_ANSWER.finditer(answer.replace(' ', '')))
                offers = ours if who == 'peer' else theirs
                fits = len(tokens) == len(offers) and ''.join(t[0] for t in tokens) == answer.replace(' ', '')
                if fits and who == 'peer':
                    refused.extend(mid for mid, token in zip(offers, tokens) if token[0] in 'RrEe')
                kept = [mid for mid, token in zip(offers, tokens if fits else offers)
                        if not fits or token[1] or token[2] or who == 'we' and token[0] in '=Ll']
                (doubtful if who == 'peer' else owed).extend(kept)
                offers.clear()
                answered |= who == 'peer'
            elif error:
                stopped |= answered
            elif who == 'peer':
                clear = not theirs and not stopped
        owed += theirs
    owed = [mid for mid in dict.fromkeys(owed) if mid not in moved['received']]
    # With no account of the exchange, a call that may have linked may have delivered.
    unsaid = (not record.get('ended_utc') or text == '' and facts['tried'] is not False
              or not link.B2F.search(text) and PROPOSED.search(text))
    if sending and unsaid and facts['connected'] is not False:
        doubtful += carried + proposed or [UNNAMED]
    for mid, reply in re.findall(r'\bmail: not transmitted (\w+) — proposal (duplicate|rejected|format error)', text):
        (held if reply == 'duplicate' else refused).append(mid)
    originals = original_mids(text)

    def queued(mids):
        return tuple(dict.fromkeys(originals.get(mid, mid) for mid in mids))

    taken = queued([*moved['sent'], *held])
    refused = queued(refused)
    return Mail(taken=taken, held=queued(held), offered=queued(proposed + doubtful),
                arrived=tuple(moved['received']), owed=tuple(owed), refused=refused,
                doubtful=tuple(mid for mid in queued(doubtful) if mid not in taken and mid not in refused),
                clear=clear and not owed)


def judge(record, reached, text, delivered=False):
    """The facts one arm supports, from its milestones and its own transcript.

    `text` is None when the transcript is gone or holds more than this arm.
    """
    from logbook_view import link
    verdict = record.get('verdict') or {}
    line = verdict.get('line') or ''
    reached = set(reached)
    interrupted = bool(not record.get('ended_utc') or record.get('interrupted') or by_hand(record, text))
    evidence = text is not None or bool(line) and line != 'no transcript'
    settled = evidence and not interrupted
    called_us = record.get('local_role') == 'called'

    def fact(proved, asked):
        return True if proved else False if asked and settled else None

    connected = bool(reached & LINKED or verdict.get('connected') is True)
    answered = connected or bool(reached - set(logbook.OURS))
    tried = (False if called_us else fact(answered or 'keyed' in reached, True))
    heard = fact(answered, tried)
    linked = fact(connected, tried)
    offered = linked and PEER_OFFERED.search(text or '')
    moved = verdict.get('mail') if isinstance(verdict.get('mail'), dict) else {}
    moved = link.mail(text) if text is not None else moved
    return dict(tried=tried, answered=heard, connected=linked,
                sent=fact(moved.get('sent') or delivered, linked and WE_OFFERED.search(text or '')),
                received=fact(moved.get('received'), offered),
                interrupted=interrupted)


def read_text(record, reached, text, mode_name, delivered):
    """One arm's facts from its record and its raw transcript, or None for no transcript."""
    from logbook_view import link
    if text is not None:
        text = link.ANSI.sub('', text)
        if mode_name in link.MILESTONES:
            reached = link.merged(reached, link.milestones(text, mode_name), mode_name)
    return judge(record, reached, text, record.get('arm') in delivered)


def written(record):
    """The milestones on record, and whether the arm's transcript is its own to read.

    A converted transcript can hold several attempts, so its converter's reading stands.
    """
    return ((record.get('verdict') or {}).get('reached') or [],
            not (record.get('source') or {}).get('converted_from'))


def transcript(record, root):
    from hfmodem.core.capture_identity import associated_transcripts
    if not record.get('directory') or not written(record)[1]:
        return None
    paths = associated_transcripts(root, Path(record['directory']) / 'provenance.json', record)
    return '\n'.join(path.read_text(encoding='utf-8', errors='replace') for path in paths) if paths else None


def read_one(record, mode_name, root, delivered):
    """One arm's facts, its transcript opened once."""
    return read_text(record, written(record)[0], transcript(record, root), mode_name, delivered)


def _delivered(root):
    try:
        rows = json.loads((root / 'working' / 'winlink-delivered.json').read_text(encoding='utf-8'))
        return {row.get('arm') for row in rows}
    except (OSError, ValueError, AttributeError):
        return set()


def _saved(path):
    try:
        kept = json.loads(path.read_text(encoding='utf-8'))
        return kept['arms'] if kept['version'] == VERSION else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def read(names=None, *, cache=None, skipped=None):
    """Every readable past call in these modes, oldest first. `cache` moves the kept readings."""
    from hfmodem.core.contactlog import atomic_json
    root = operator.data_root()
    path = cache or root / 'cache' / 'outcomes.json'
    kept, delivered = _saved(path), _delivered(root)
    facts, found = {}, []
    for mode in logbook.adapted(names)[0]:
        for record in logbook.records(mode, skipped=skipped):
            if not record.get('call') or not record.get('band_m') or not record.get('centre_hz'):
                continue
            name = record['arm']
            stamp = [record.get('ended_utc'), record.get('returncode'), name in delivered]
            held = kept.get(name)
            try:
                known = (held['facts'] if held and held['stamp'] == stamp else
                         read_one(record, mode.name, root, delivered))
                found.append(Outcome(
                    arm=name, mode=mode.name, call=record['call'].upper(), band_m=record['band_m'],
                    centre_hz=record['centre_hz'], started=logbook.moment(record['started_utc']),
                    ended=logbook.moment(record['ended_utc']) if record.get('ended_utc') else None,
                    application=record.get('application') or '',
                    grid=(record.get('peer') or {}).get('grid') or '', **known))
            except (OSError, ValueError, KeyError, TypeError, OverflowError):
                if skipped is not None:
                    skipped.append(Path(record.get('directory') or name))
                continue
            # An arm with no end on record may still be flying.
            if record.get('ended_utc'):
                facts[name] = dict(stamp=stamp, facts=known)
    if facts.keys() - kept.keys():
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, dict(version=VERSION, arms={**kept, **facts}))
    ours = {outcome.key for outcome in found}
    found += [call for key, call in imported().items()
              if key not in ours and (names is None or call.mode in names)]
    return sorted(found, key=lambda outcome: outcome.started)


def imported():
    """The calls `import_from` has kept, by key."""
    path = operator.data_root() / 'past-calls.json'
    if not path.is_file():
        return {}
    try:
        rows = json.loads(path.read_text(encoding='utf-8'))['calls']
        found = [Outcome(**{'arm': '', **row, 'started': logbook.moment(row['started']),
                            'ended': logbook.moment(row['ended']) if row['ended'] else None}) for row in rows]
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f'{path} does not read as imported calls ({error}). Move it away and '
                         'import again.') from None
    return {call.key: call for call in found}


def import_from(folder):
    """Add the outcomes of the calls logged under `folder`; (added, already known, left out).

    Each arm is read from its own directory alone. Its record names absolute paths
    from where it was flown, and following those would read some other folder.
    Nothing is written under `folder`. Chat contacts are left out: they are on
    record only when they connected, so they say nothing of how often one does.
    """
    from hfcapture import distance_km, grid_to_latlon
    from hfmodem.core.contactlog import atomic_json
    from . import modes, planner, roster
    folder, root = Path(folder).expanduser().resolve(), operator.data_root()
    if folder == root or root / 'working' in (folder, *folder.parents):
        raise ValueError('That folder is already part of this console\'s own log.')
    paths = sorted({path for shape in ('*/*/arms/*', '*/arms/*', 'arms/*')
                    for path in folder.glob(f'{shape}/provenance.json')})
    if not paths:
        raise ValueError(f'No session log is under {folder}: name the folder that holds working/, '
                         'or one mode\'s own folder.')
    kept = imported()
    known = {call.key for call in read()}
    ours = known - kept.keys()
    home = planner.home_grid()
    home = grid_to_latlon(home) if home else None
    delivered, added, seen, left = _delivered(folder), 0, 0, 0
    for path in paths:
        try:
            record = json.loads(path.read_text(encoding='utf-8'))
            mode = record.get('protocol') or record['arm'].split('-', 1)[0]
            if mode not in modes.KNOWN or record.get('application') or not record['call'] or not record['band_m']:
                left += 1
                continue
            reached, own = written(record)
            log = path.parent / 'arm.log'
            text = log.read_text(encoding='utf-8', errors='replace') if own and log.is_file() else None
            grid = (record.get('peer') or {}).get('grid') or ''
            call = Outcome(
                arm='', mode=mode, call=record['call'].upper(), band_m=int(record['band_m']),
                centre_hz=int(record['centre_hz']), started=logbook.moment(record['started_utc']),
                ended=logbook.moment(record['ended_utc']) if record.get('ended_utc') else None,
                distance_km=(round(distance_km(home, grid_to_latlon(grid)), 1)
                             if home and roster.GRID.fullmatch(grid) else None),
                **read_text(record, reached, text, mode, delivered))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
            left += 1
            continue
        if call.key in known:
            seen += 1
        else:
            added += 1
            known.add(call.key)
        if call.key not in ours:
            kept[call.key] = call
    rows = [{name: value for name, value in asdict(call).items() if name not in ('arm', 'application', 'grid')}
            | dict(started=call.started.isoformat(), ended=call.ended and call.ended.isoformat())
            for call in sorted(kept.values(), key=lambda call: call.started)]
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / 'past-calls.json', dict(calls=rows))
    return added, seen, left


def spell(outcome):
    said = [name for name in ('tried', 'answered', 'connected', 'sent', 'received')
            if getattr(outcome, name)]
    return ('stopped; ' if outcome.interrupted else '') + (', '.join(said) or 'nothing proved')
