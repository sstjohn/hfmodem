# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Missed PACTOR-4 keys on two independent sample clocks."""
from contextlib import ExitStack

import pytest

from hfmodem.shrike import onair, p4longdecode, p4waveforms
from hfmodem.shrike.p4robusttx import robust_word
from hfmodem.tests.shrike import test_p4_first_answer_lost_1224 as ordinary
from hfmodem.tests.shrike import test_p4_robust_callee_1222 as robust
from hfmodem.tests.shrike.test_p4_first_answer_lost_1224 import CYCLE, FS, no_capture  # noqa: F401

LONG = b'73 de W9SSJ, the operator is away. ' * 6 + b'\r'
REPLY = b'Hello from the calling side, over PACTOR-4 from the first packet. ' * 3 + b'\r'
STEP = round(.6 * FS)


@pytest.mark.parametrize('side,burst,lead', [(0, 20, .12), (0, 4, .06), (1, 8, .08)],
                         ids=['ladder-exit', 'first-normal', 'grant-read'])
def test_missed_send(tmp_path, monkeypatch, side, burst, lead):
    hits = []

    class Late(robust.Duplex):
        def read(self, count):
            if (self is ends[side] and not hits and len(self.bursts) == burst
                    and self.now >= self.bursts[-1] + CYCLE - round(lead * FS)):
                hits.append(self.now)
                self.spend(STEP)
            return super().read(count)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            ends.append(self)

    ends = []
    monkeypatch.setattr(robust, 'Duplex', Late)
    monkeypatch.setattr(robust, 'GREETING', LONG)
    monkeypatch.setattr(robust, 'REPLY', REPLY)
    with ExitStack() as stack:
        ended, ours, theirs, _, _, (near, far) = robust.paired(tmp_path, stack, reply=REPLY)
    assert hits
    if side:
        assert abs(far[burst] - near[burst + 2] - round(.925 * FS)) < .002 * FS
    else:
        assert near[burst] == near[burst - 1] + 2 * CYCLE
    assert ours == b'kj5xf\r' + REPLY
    assert theirs == LONG
    assert ended == {'callee': 0, 'caller': 'peer closed'}


def test_counter_body_with_grant_on_packet_clock(tmp_path):
    bench = robust._Bench(seconds=15)
    tx, host = robust.station(tmp_path, bench, 'NC3Z')
    host.arq.role = robust.IRS
    host.arq._enter_connected()
    tx.p4_link_host, tx.p4_link_mail = host, None
    tx.p4_probe = probe = robust.EntryProbe(values=(), trigger_word='P2 entry 7')
    tx.p4_link_options = onair._p4_callee_options(onair.build_parser().parse_args([]))
    tx.p4_link_options.p4_link_timeout = 8.4
    tx.sessrx.p4.expect_peer_packets(FS)
    host.deliver = lambda data: host.arq.on_host_data(LONG)
    grant = robust.changeover_packet(b'', 0x40)
    answer = robust_word('V27', word_render='stock')
    for at, packet in [(1., robust.changeover_packet(b'FS Y\r', 0)),
                       (2.25, robust.short_packet(b'', 0x41)), (4.1, grant),
                       (5.992, answer), (7.242, answer)]:
        start = round(at * FS)
        bench.audio[start:start + len(packet)] = packet

    read = bench.read

    def late(count):
        if bench.now >= round(5.975 * FS):
            bench.read = read
            bench.spend(STEP)
        return read(count)

    bench.read = late
    grid = onair._MasterGrid(0, CYCLE, 0, packet_n=36000, cs_n=5760, d_max_n=4800)
    with ExitStack() as stack:
        robust.declared(stack, bench)
        onair._run_p4_link(tx, bench, grid, role='irs')
    body = probe.emissions[2]
    assert bytes.fromhex(body['payload']) == LONG[:31]
    due = body['audio_start'] + CYCLE
    assert [e['at'] for e in probe.link_events if e['event'] == 'Refused'] == [due]
    retry = next(e for e in probe.link_events if e['event'] == 'Decision'
                 and e['proposed_at'] == due + CYCLE)
    assert retry['nominal_due'] == retry['proposed_at']
    assert probe.emissions[3]['audio_start'] == due + CYCLE
    assert probe.emissions[3]['value'] == 13


def check_slots(bench):
    peer = bench.far
    events = bench.probe.link_events
    refused = [e['at'] for e in events if e['event'] == 'Refused']
    assert len(refused) == len(set(refused)), refused
    assert not [e for e in events if e['event'] == 'slot-fault']
    for e in events:
        if e['event'] == 'Decision' and e['proposed_at'] is not None:
            assert abs(e['proposed_at'] - e['nominal_due']) <= round(.035 * FS)
    keys = {at: label for label, refused, at in bench.tx.labels
            if label.startswith('P4') and not refused}
    emitted = [(start, stop) for start, stop in bench.emissions if start in keys]
    assert len(emitted) == len(keys) > 0
    for start, stop in emitted:
        assert all(stop <= a or b <= start for a, b in peer.emissions)
    # U27 announces the long that owns the next two short intervals.
    slack = round(.035 * FS)
    # A missed changeover also moves the next key to the answer raster.
    timeline = sorted(emitted + [(at, at) for at, _ in bench.misses])
    missed_longs = {at for at, label in bench.misses if label.rstrip() == 'P4 LINK long'}
    for (at, end), (following, _) in zip(timeline, timeline[1:]):
        cycles = 3 if end - at > FS or keys.get(at, '').endswith(' U27') else 1
        if at in missed_longs:
            assert following == at + 3 * CYCLE
            assert any(label.endswith(' U27') and not refused
                       and abs(start + round(.325 * FS) - following) <= slack
                       for label, refused, start in peer.tx.labels)
            cycles = 3
        for due in range(at + cycles * CYCLE, following - slack, CYCLE):
            if any(a < due + slack and b > due - slack for a, b in peer.emissions):
                continue
            # No terminal V27 is owed until the peer actually sends v37.
            assert any(label.endswith('short 37') and abs(miss + .925*FS - due) <= slack
                       for miss, label in peer.misses), (at, due, following)


# Undisturbed P4 keys on the sample clock, in transmission order.
BASELINE = {
    'robust': (204000, 248363, 264000, 308363, 352717, 368363, 412744, 457107,
               501462, 545825, 561462, 605825, 621462, 665825, 681462, 845827,
               890182, 905827, 950182, 965827, 1010182, 1025827, 1070182, 1085827,
               1130182, 1145827, 1190182, 1205827, 1250182, 1265827, 1310182),
    'ordinary': (301536, 345900, 361536, 405900, 421536, 465900, 510253, 525900,
                 570273, 614637, 658992, 703355, 718992, 763357, 807710, 823357,
                 867712, 883357, 927710, 943357, 987712),
}
COUNTS = {'robust': (15, 16), 'ordinary': (11, 10)}
POINTS = [(mode, side, n, 1) for mode, counts in COUNTS.items()
          for side, count in enumerate(counts) for n in range(1, count + 1)]
POINTS += [('robust', 0, 4, 2), ('robust', 0, 5, 2), ('robust', 0, 8, 2),
           ('robust', 1, 8, 2), ('robust', 1, 9, 2), ('ordinary', 0, 1, 2),
           ('ordinary', 0, 4, 2), ('ordinary', 0, 8, 2), ('ordinary', 1, 4, 2),
           ('ordinary', 1, 6, 2)]


@pytest.fixture(autouse=True)
def clean_channel(monkeypatch):
    # Clean LONGs need only the systematic CRC. Render requested forms on demand.
    init = p4longdecode.LongSearch.__init__

    def systematic(search, *args, **kwargs):
        init(search, *args, **dict(kwargs, iterations=0))

    monkeypatch.setattr(p4longdecode.LongSearch, '__init__', systematic)
    monkeypatch.setattr(p4waveforms, 'unprepared', lambda *a, **kw: ())


@pytest.fixture
def sample_pair(monkeypatch):
    drive = onair._drive_session

    def session(args, **kwargs):
        args.p4_link_timeout = 40
        return drive(args, **kwargs)

    monkeypatch.setattr(onair, '_drive_session', session)
    station = robust.station
    ends = []

    class End(robust.Duplex):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **dict(kwargs, seconds=60))
            ends.append(self)
            self.attempts = 0
            self.misses = []

        def _advance(self, to):
            assert to <= self.limit
            super()._advance(to)

    def run(path, mode, side=None, first=0, count=0):

        def setup(directory, bench, name):
            tx, host = station(directory, bench, name)
            key = tx._tx
            bench.tx = tx

            def send(audio, label, *args, **kwargs):
                if label.startswith('P4'):
                    bench.probe = tx.p4_probe
                    bench.attempts += 1
                    if (side is not None and bench is ends[side]
                            and first <= bench.attempts < first + count):
                        bench.misses.append((tx.boundary, label))
                        bench.spend(STEP)
                return key(audio, label, *args, **kwargs)

            tx._tx = send
            return tx, host

        module = robust if mode == 'robust' else ordinary
        monkeypatch.setattr(module, 'Duplex', End)
        monkeypatch.setattr(module, 'station', setup)
        path.mkdir()
        if module is ordinary:
            ordinary.live_pair(path)
        else:
            with ExitStack() as stack:
                ended, ours, theirs, *_ = robust.paired(path, stack)
            assert ended == {'callee': 0, 'caller': 'peer closed'}
            assert ours == b'kj5xf\r' + robust.REPLY
            assert theirs == robust.GREETING
        assert {b.tx.p4_machine.reason for b in ends} == {'close acknowledged', 'peer closed'}
        if side is not None:
            assert len(ends[side].misses) == count
        for bench in ends:
            check_slots(bench)
        return ends

    return run


@pytest.mark.parametrize('mode', BASELINE)
def test_on_time(tmp_path, sample_pair, mode):
    ends = sample_pair(tmp_path / mode, mode)
    assert tuple(b.attempts for b in ends) == COUNTS[mode]
    assert tuple(sorted(at for b in ends for label, refused, at in b.tx.labels
                        if label.startswith('P4') and not refused)) == BASELINE[mode]


@pytest.mark.parametrize('mode,side,first,count', POINTS)
def test_missed_bursts(tmp_path, sample_pair, mode, side, first, count):
    ends = sample_pair(tmp_path / mode, mode, side, first, count)
    # A V27 that misses its slot can cost one more change of turn: 8.5 slots.
    assert max(b.bursts[-1] for b in ends) <= BASELINE[mode][-1] + 9 * CYCLE + round(.035 * FS)
