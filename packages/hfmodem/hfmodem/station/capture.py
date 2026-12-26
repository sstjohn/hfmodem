# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import json
import os
from pathlib import Path
import re
import sys
import uuid

from hfhost.recordings import _session_holds
from hfmodem.core import posix
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.contact_end import REPORT_HINT, ended_badly
from hfmodem.core.contactlog import ContactLog
from hfmodem.core.recording import ContactBoundaries, RecordingSession, publish_policy, resolve_recording


_listed = set()


def unsealed(root):
    """Reports for captures under `root` that ended unsealed and were never recovered, once per process.

    Only each index is read: no journal, no CRC and no repair, so a starting
    writer is never raced and the card is never starved.
    """
    root = Path(root).expanduser().absolute()
    if root in _listed:
        return []
    _listed.add(root)
    try:
        entries = sorted(entry.path for entry in os.scandir(root)
                         if entry.name.startswith('capture-') and entry.is_dir())
    except OSError:
        return []
    reports = []
    for directory in map(Path, entries):
        if _session_holds(directory):
            continue
        try:
            index = json.loads((directory / 'recording.json').read_text())
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            index = None
        facts = index if isinstance(index, dict) else {}
        lanes, ended = facts.get('lanes', {}), facts.get('exit') or {}
        if not (facts is index and isinstance(lanes, dict) and isinstance(ended, dict)
                and all(isinstance(lane, dict) for lane in lanes.values())):
            reports.append(f'capture {directory}: recording.json unreadable; not checked')
        elif any(not lane.get('closed') for lane in lanes.values()) and 'recovered' not in ended:
            reports.append(f'capture {directory} ended unsealed; recover it with: '
                           f'python -m hfmodem.core.recording recover {directory}')
    return reports


def tx_records(arm_log):
    """The completed transmissions an arm log recorded, as `{"t0", "t1"}` seconds on the rx lane.

    A record's PTT-on sample and its PTT duration are on the capture's receive clock.
    """
    found = []
    for line in arm_log.splitlines():
        if not line.startswith('tx_event {'):
            continue
        try:
            row = json.loads(line[len('tx_event '):])
        except ValueError:
            continue
        if row.get('event') == 'completed' and row.get('ptt_start_sample') is not None:
            rate = row['sample_rate']
            found.append(dict(t0=row['ptt_start_sample'] / rate, t1=row['ptt_start_sample'] / rate + row['ptt_s'],
                              mono=row['available_mono_s'], rate=rate))
    return found


_NAMED = re.compile(r'^station capture: (capture-[0-9a-f]{32})$', re.M)


def _rx_lane(index):
    try:
        return json.loads(index.read_text(encoding='utf-8'))['lanes']['rx']
    except (OSError, ValueError, KeyError):
        return None


def receive_lane(session):
    """`(capture directory, rx lane source)` of the newest station capture in `session`, else None."""
    found = [(index.stat().st_mtime, index.parent, rx) for index in Path(session).glob('capture-*/recording.json')
             if (rx := _rx_lane(index))]
    if not found:
        return None
    _, directory, rx = max(found, key=lambda each: each[0])
    return directory, directory / rx['source']


def receive_witness(arm_log, roots, *, slack_s=0.5):
    """`(rx lane source, TX records)` from the station capture an arm's transmissions fall inside.

    The station names its capture in the transcript when it opens it, and that
    names it. An older session does not; its capture is the one whose rx lane's
    monotonic origin plus a transmission's PTT-off sample time is the
    transmission's own monotonic stamp in the arm log.
    """
    records = tx_records(arm_log)
    roots = [Path(root) for root in roots]
    for name in _NAMED.findall(arm_log):
        for root in roots:
            if (rx := _rx_lane(root / name / 'recording.json')) and records:
                return root / name / rx['source'], records
    for root in roots:
        for index in sorted(root.glob('capture-*/recording.json')):
            rx = _rx_lane(index)
            if rx and records and all(abs(rx.get('monotonic_origin', float('inf')) + r['t1'] - r['mono']) <= slack_s
                                      for r in records):
                return index.parent / rx['source'], records
    return None


class StationCapture:
    def __init__(self, directory, source, *, audio=None, resolved=None):
        root = Path(directory).expanduser()
        self.directory = root / f'capture-{uuid.uuid4().hex}'
        self.audio = audio
        selected = resolved or resolve_recording()
        self.session = RecordingSession(selected.policy, self.directory, source=selected.source)
        self.contact_log = ContactLog(self.directory, protocol=None, application='Station',
                                      recording=self.session)
        self.session.publish = self._publish
        self.rx = self.session.stream('rx', rate=CARD_RATE_HZ, clock='card')
        self.tx = self.session.stream('submitted-tx', rate=CARD_RATE_HZ, clock='dac')
        self.tx.row['source_anchor'] = dict(clock=self.rx.clock, sample=0, position=0)
        self.boundaries = ContactBoundaries(self.session, run=self.directory.name)
        self.rx.row.update(input=source, missing_samples=0, audio_lost_samples=0,
                           audio_overflows=0, audio_underruns=0)
        publish_policy(self.session)
        self._next = None
        self.missing = 0

    def _publish(self, selected):
        first = selected['id'] not in self.contact_log.records
        self.contact_log.publish(selected)
        if first and ended_badly(selected.get('reason')):
            print(REPORT_HINT, flush=True)

    def positions(self):
        return {lane.clock: lane.position for lane in self.session.lanes.values()}

    def push(self, block):
        if self._next is not None:
            self.missing += max(0, block.n0 - self._next)
        self._next = block.n0 + len(block.samples)
        self.rx.push(block.n0, block.samples,
                     timing=dict(monotonic_origin=block.adc_time - block.n0 / self.rx.rate,
                                 clock_uncertainty_s=(None if getattr(
                                     self.audio, 'timestamp_limitation', None) else 0.)))

    def push_tx(self, first_sample, pcm):
        self.tx.push(first_sample, pcm)

    def flush_to(self, index):
        pass

    def resync(self, index):
        pass

    def drain(self):
        pass

    def close(self):
        self.boundaries.close_owner(self.positions(), 'capture closed')
        self.rx.row['missing_samples'] = self.missing
        if self.audio is not None:
            self.rx.row.update(audio_lost_samples=getattr(self.audio, 'lost', 0),
                               audio_overflows=getattr(self.audio, 'overflows', 0),
                               audio_underruns=getattr(self.audio, 'underruns', 0))
            telemetry = getattr(self.audio, 'telemetry', None)
            if telemetry and (report := telemetry()) is not None:
                self.rx.row['audio_telemetry'] = report
                if not report['timing_valid']:
                    self.rx.row['continuous'] = False
                    self.tx.row['not_sent'] = report['fault']
            if limitation := getattr(self.audio, 'timestamp_limitation', None):
                lost = (self.missing or self.rx.row['audio_lost_samples']
                        or self.rx.row['audio_overflows'])
                self.rx.row.update(
                    timestamp_limitation=limitation,
                    estimated_lost_samples=getattr(self.audio, 'estimated_lost', 0),
                    continuous=(False if lost or self.rx.row.get("continuous") is False else None))
        try:
            # Under the station's 5 s no-rig deadman the recorder takes 3 s of it, and never the rest.
            self.session.close(3.0) if posix.itimer_left() > 0 else self.session.close()
        except Exception as exc:
            print(f'Recording close: {exc}', file=sys.stderr, flush=True)
