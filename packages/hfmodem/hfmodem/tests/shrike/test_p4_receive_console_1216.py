# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Recorded flight: the receive queue is fed on confirmation, not next key."""

from collections import Counter
import importlib.util
import io
from pathlib import Path
import re
import sys

from hfmodem.shrike import onair
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike import test_p4_owed_slots_1210 as owed


def test_recorded_flight_echoes_at_decode_time(monkeypatch):
    path = Path(__file__).resolve().parents[5] / 'tools/consolelib/view.py'
    spec = importlib.util.spec_from_file_location('receive_view', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    view = module.P4Link()
    stream = None
    emissions, queued = [], []

    class Transcript(io.StringIO):
        pending = ''

        def write(self, text):
            super().write(text)
            self.pending += text
            while '\n' in self.pending:
                line, self.pending = self.pending.split('\n', 1)
                for shown in view.feed(line + '\n')[0]:
                    emissions.extend((stream.sample_now(), part)
                                     for part in shown.splitlines())
            return len(text)

    tx_type = flights.Tx

    def tx_for(peer):
        nonlocal stream
        stream = onair._AirTimeline(peer)
        tx = tx_type(peer)
        transmit = tx._tx

        def key(audio, what):
            transmit(audio, what)
            print(f'  TX[1] {what} ({len(audio)/48000:.1f}s) -- keying')
        tx._tx = key
        return tx

    defer = onair._console_defer

    def receive(formatter, rows, events, pending):
        now = stream.sample_now()
        assert now == rows[-1]['received_at_sample']
        before = len(emissions)
        defer(formatter, rows, events, pending)
        queued.append((now, rows, emissions[before:]))

    transcript = Transcript()
    monkeypatch.setattr(sys, 'stdout', transcript)
    monkeypatch.setattr(flights, 'Tx', tx_for)
    monkeypatch.setitem(owed.FLIGHTS, 'k4msu-80-1211-0637', 39)
    monkeypatch.setattr(onair, '_console_defer', receive)
    probe = owed.replay('k4msu-80-1211-0637', owed.BASE)
    assert queued
    first = {}
    for now, rows, shown in queued:
        for row in rows:
            if row['provisional'] or row['outcome'] in ('expired', 'contradicted'):
                continue
            if not (row['word'] or row['value'] is not None or row.get('crc_ok')):
                continue
            stamp = f"{row['onset_sample']/48000:8.2f} ← "
            if stamp in first:
                continue
            first[stamp] = now
            assert any(at == now and line.startswith(stamp) for at, line in shown), row
    assert len(first) >= 5
    # Duplicate/extended registrations may refine a line, never repeat its text.
    arrows = [line for _, line in emissions if '←' in line]
    assert len(arrows) == len(set(arrows))
    # The old cycle renderer over the same diagnostic facts is the text reference.
    legacy = module.P4Link()
    before = ''.join(out for line in transcript.getvalue().splitlines(keepends=True)
                     if '[p4 received]' not in line for out in legacy.feed(line)[0])
    before += ''.join(legacy.close())
    assert Counter(line for _, line in emissions) == Counter(before.splitlines())
    # At least one confirmed control is queued before the next decision.
    decisions = [e['now_sample'] for e in probe.link_events if e['event'] == 'Decision']
    assert any(any(at > now for at in decisions) for now in first.values())
    assert any(re.search(r'← [XVTUZY]27', line) for line in arrows)
