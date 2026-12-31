# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The station's recent contacts, read from the records each mode already leaves.

Two records describe a contact: the recorder's `recording.json`, which outlives
a crash, and the launcher's `provenance.json`, which knows the frequency and how
far the contact got. Either may be missing; neither is changed.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
import heapq
import json
import os
from pathlib import Path
import re

from hfmodem.core.contact_end import PLAIN, ended_badly, in_plain_words
from . import forms

#: How many of the newest records of each kind are read for one listing.
RECENT = 80
MODES = {'pactor': 'PACTOR', 'vara': 'VARA', 'ardop': 'ARDOP', 'mercury': 'Mercury', 'data2g': 'Data2G',
         'aether': 'Aether HF', 'ion': 'Ion HF', 'ohf2800': 'OHF 2800', 'modem73': 'MODEM73', 'js8': 'JS8', 'rtty': 'RTTY', 'sitor': 'SITOR-A',
         'sabir': 'Sabir', 'rpr': 'Robust Packet', 'packet': 'HF packet', 'ale': 'ALE', 'voice': 'Voice', 'cw': 'CW'}
#: Lanes that hold a distant receiver's audio rather than this station's.
DISTANT = 'witness'
#: Every way this module describes an ending, besides a reason some mode recorded.
ENDINGS = {plain for _, plain in PLAIN} | {
    'the mail exchange finished', 'nothing was transmitted', 'no answer', 'answered, but the contact did not finish',
    'finished', 'still going on', 'no connection was made', 'the program ended with an error'}


def data_root(environ=None):
    environ = os.environ if environ is None else environ
    if environ.get('HFMODEM_DATA_DIR'):
        return Path(environ['HFMODEM_DATA_DIR']).expanduser().resolve()
    from ..bootstrap import tools_root
    from hfmodem.core.paths import installed_data
    try:
        root, installed = tools_root()
    except RuntimeError:
        return installed_data()
    return installed_data() if installed else root / 'operator-data'


def station_config(environ=None):
    """The station file, or None when there is none or it no longer loads."""
    from hfmodem.core import config
    environ = os.environ if environ is None else environ
    try:
        return config.load(environ[config.STATION_ENV], environ=environ)
    except (KeyError, OSError, ValueError):
        return None


@dataclass
class Contact:
    started: datetime
    ended: datetime | None = None
    mode: str = ''
    station: str = ''
    freq_hz: int | None = None
    ending: str = ''
    failed: bool = True
    running: bool = False
    arm: Path | None = None              # the launcher's directory for this contact
    record: dict = field(default_factory=dict)     # its provenance.json
    recording: Path | None = None        # directory holding recording.json
    row: dict = field(default_factory=dict)        # this contact's entry there

    @property
    def mode_name(self):
        return MODES.get(self.mode, self.mode.upper() or 'unknown mode')

    @property
    def public_mode(self):
        return self.mode if self.mode in MODES else ''

    @property
    def public_station(self):
        return self.station if forms.call(self.station) else ''

    @property
    def public_ending(self):
        """The ending, where it is one of this program's own phrases."""
        known = self.ending.removeprefix('mail not finished: ')
        return self.ending if known in ENDINGS else self.ending.removesuffix(known) + 'another reason'

    @property
    def public_line(self):
        """This contact as a report names it."""
        return replace(self, mode=self.public_mode, station=self.public_station, ending=self.public_ending).line

    @property
    def line(self):
        freq = f'{self.freq_hz / 1000:.1f} kHz' if self.freq_hz else 'frequency not recorded'
        return (f'{self.started:%d %b %H:%M} UTC  {self.mode_name:<8} {self.station or "no callsign":<10} '
                f'{freq:<13} {self.ending}')


def moment(text):
    try:
        when = datetime.fromisoformat(str(text).replace('Z', '+00:00'))
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def read(path):
    try:
        found = json.loads(Path(path).read_text(encoding='utf-8'))
        return found if isinstance(found, dict) else {}
    except (OSError, ValueError):
        return {}


def _modified(path):
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.


def _newest(roots, patterns):
    found = {path for root in roots for pattern in patterns for path in root.glob(pattern)}
    return heapq.nlargest(RECENT, found, key=_modified)


def lane_epoch(root, source):
    """UTC of a lane's sample zero, to the second at best, and what that rests on."""
    source = Path(source)
    when = moment(read(root / source.with_suffix('.json')).get('started_utc'))
    if when:
        return when, 'recorder start time, to the second'
    stamps = re.findall(r'(\d{8}T\d{6})', root.as_posix())
    if stamps:
        return (datetime.strptime(stamps[-1], '%Y%m%dT%H%M%S').replace(tzinfo=timezone.utc),
                'recording folder name; may be some seconds early')
    segments = sorted((root / source.parent).glob(f'*{source.stem}-*-s*'), key=lambda p: p.name[-28:])
    for path in segments:
        if match := re.search(r'-(\d{8}T\d{4})Z-s0+\.', path.name):
            return (datetime.strptime(match[1], '%Y%m%dT%H%M').replace(tzinfo=timezone.utc),
                    'recording file name, to the minute')
    first = min([_modified(p) for p in (segments or [root / 'recording.json'])])
    return datetime.fromtimestamp(first, timezone.utc), 'file times; approximate'


def own_lanes(index):
    return {name: lane for name, lane in index.get('lanes', {}).items() if DISTANT not in name}


def _seconds(positions, lanes):
    """A lane name and the time into it that `positions` marks."""
    for name, lane in lanes.items():
        if lane.get('clock') in (positions or {}) and lane.get('rate'):
            return name, positions[lane['clock']] / lane['rate']
    return None, 0.


def _recorded(path):
    """The contacts one recorder directory holds."""
    from hfhost.recordings import _session_holds
    root, index = path.parent, read(path)
    lanes = own_lanes(index)
    live = _session_holds(root)
    for row in index.get('contacts', {}).values():
        name, start = _seconds(row.get('positions'), lanes)
        if name is None or row.get('state') == 'discarded':
            continue
        epoch, _ = lane_epoch(root, lanes[name].get('source') or row['lanes'][name].get('source', ''))
        _, stop = _seconds(row.get('end_positions'), lanes)
        finished = bool(row.get('end_positions'))
        running = live and not finished
        reason = row.get('reason')
        yield Contact(
            started=epoch + timedelta(seconds=start),
            ended=epoch + timedelta(seconds=stop) if finished else None,
            mode=str(row.get('protocol') or '').lower(),
            station=row.get('peer') or (row.get('calls') or {}).get('peer') or '',
            ending='still going on' if running else in_plain_words(reason),
            failed=not running and (not finished or ended_badly(reason)), running=running,
            recording=root, row=row)


def _of_arm(contact, path, record):
    """What the launcher's record adds to a contact."""
    contact.arm, contact.record = path.parent, record
    contact.station = contact.station or record.get('call') or ''
    contact.mode = (contact.mode or str(record.get('protocol') or record.get('arm', '').split('-')[0])).lower()
    contact.freq_hz = contact.freq_hz or record.get('centre_hz') or record.get('dial_hz')
    verdict = record.get('verdict') or {}
    reached = verdict.get('reached') or []
    if contact.running:
        return contact
    if not verdict:
        if record.get('returncode') and not contact.failed:
            contact.failed, contact.ending = True, 'the program ended with an error'
        return contact
    if 'exchange finished' in str(verdict.get('line')):
        contact.failed, contact.ending = False, 'the mail exchange finished'
    elif not contact.row:
        contact.failed = True
        contact.ending = ('nothing was transmitted' if not set(reached) - {'cleared'} else
                          'no answer' if reached == ['cleared', 'keyed'] or reached == ['keyed'] else
                          'answered, but the contact did not finish')
    elif contact.failed or record.get('returncode') or 'unconfirmed' in str(verdict.get('line')):
        contact.failed = True
        if record.get('delivery') or (record.get('adjustments') or {}).get('mail'):
            contact.ending = f'mail not finished: {contact.ending}'
    return contact


def recording_directory(record, arm):
    """Where the launcher's record, or failing that its transcript, says the audio is."""
    named = (record.get('recording') or {}).get('run_directory') or record.get('capture_root')
    if named and (Path(named) / 'recording.json').is_file():
        return Path(named)
    try:
        text = (arm / 'arm.log').read_text(encoding='utf-8', errors='replace')
    except OSError:
        text = ''
    for value in re.findall(r'(?:captures: |recording everything: )(.+)', text):
        if (Path(value.strip()) / 'recording.json').is_file():
            return Path(value.strip())
    return next((path.parent for pattern in ('recording.json', '*/recording.json') for path in sorted(arm.glob(pattern))
                 if own_lanes(read(path))), None)


def _unanswered(path):
    """A recording no contact is marked in: a call nobody answered, or a mode without connections."""
    from hfhost.recordings import _session_holds
    root, index = path.parent, read(path)
    lane = next((lane for lane in own_lanes(index).values() if lane.get('source') and lane.get('rate')), None)
    if lane is None:
        return
    started, _ = lane_epoch(root, lane['source'])
    folders = root.as_posix().lower()
    running = _session_holds(root)
    yield Contact(started=started, ended=started + timedelta(seconds=(lane.get('position') or 0) / lane['rate']),
                  mode=next((mode for mode in MODES if mode in folders), ''),
                  ending='still going on' if running else 'no connection was made', failed=False, running=running,
                  recording=root)


def recent(root=None, config=None):
    """Contacts, newest first."""
    root = data_root() if root is None else Path(root)
    stores = [root / 'captures', root / 'logs/onair', *root.glob('station/*/captures'),
              *root.glob('*/*/sessions'), *root.glob('*/sessions'), root / 'chat', *root.glob('chat/*')]
    if config is not None and config.audio.capture_dir:
        stores.append(Path(config.audio.capture_dir).expanduser())
    found, alone = {}, {}
    for path in _newest(stores, ('*/recording.json', '*/*/recording.json')):
        if read(path).get('contacts'):
            for contact in _recorded(path):
                found[path.parent.resolve(), contact.row['id']] = contact
        else:
            alone[path.parent.resolve()] = path
    at = {}
    for (directory, _), contact in found.items():
        at.setdefault(directory, []).append(contact)
    listed = list(found.values())
    for path in _newest([root], ('arms/*/provenance.json', '*/arms/*/provenance.json',
                                 '*/*/arms/*/provenance.json')):
        record = read(path)
        recording = record.get('recording') or {}
        where = recording_directory(record, path.parent)
        shared = at.get(where.resolve(), []) if where else []
        if where:
            alone.pop(where.resolve(), None)
        if recording.get('id'):
            for contact in shared:
                if contact.row['id'] == recording['id'] and not contact.record.get('verdict'):
                    _of_arm(contact, path, record)
            if any(contact.row['id'] == recording['id'] for contact in shared):
                continue
        elif shared:
            for contact in shared:
                _of_arm(contact, path, record)
            continue
        started = moment(record.get('started_utc')) or moment(record.get('ended_utc'))
        if started is None:
            continue
        ended = moment(record.get('ended_utc'))
        reason = recording.get('reason')
        listed.append(_of_arm(Contact(
            started=started, ended=ended, recording=where, row=recording if recording.get('id') else {},
            ending=in_plain_words(reason) if reason or not ended else 'finished',
            failed=ended_badly(reason) if reason else not ended), path, record))
    listed += [contact for path in alone.values() for contact in _unanswered(path)]
    return sorted(listed, key=lambda contact: contact.started, reverse=True)
