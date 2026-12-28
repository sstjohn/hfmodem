# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K4MSU-80 08:11Z. The gateway repeats U27 on its own clock."""
from contextlib import ExitStack

import pytest

from hfmodem.shrike import onair, p4waveforms
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4robusttx import robust_word
from hfmodem.shrike.p4receiver import Emission, Role
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.shrike import test_p4_robust_callee_1222 as robust
from hfmodem.tests.shrike.test_p4_request_slots_1213 import long_phase
from hfmodem.tests.shrike.test_p4turn import ack_frame, machine, propose_ack, word

FS = onair.FS
TEXT = b'K4MSU de W9SSJ, first long packet and more.\r'


def n(seconds):
    return round(seconds*FS)


def contact(tmp_path, monkeypatch, *, refuse=False, offset=None, level=None,
            charge=False, quiet=False, close=False, cold=False):
    bench = robust._Bench(seconds=110)
    tx, host = robust.station(tmp_path, bench, 'W9SSJ')
    host.arq._enter_connected()
    host.arq.on_host_data(TEXT)
    tx.p4_link_host, tx.p4_link_mail = host, None
    probe = tx.p4_probe = robust.EntryProbe(values=(), trigger_word='V27')
    args = tx.p4_link_options = onair._p4_callee_options(onair.build_parser().parse_args([]))
    args.p4_link_timeout = 22 if offset is not None else 8.4 if refuse or cold else 4.8
    first = n(68.784)
    bench.pos = bench.now = first
    rung = 53 if level is None else 49
    probe.emissions.append(dict(audio_start=first, audio_end=first+n(.756), value=rung))

    receiver = tx.sessrx.p4
    if offset is not None:
        wrong = n(70.034 + offset)
        bench.pos = bench.now = wrong

    def seed(turn, *args, **kwargs):
        turn._opening = False
        turn._hear('V27')
        turn._take_form(Kind.CHIRP if level is None else level)
        turn.ladder = (rung,)
        turn.counter = 1
        turn._first_data = False
        turn._short(first, 0)
        turn.keyed()
        if offset is not None:
            turn._hear('U27')
            turn._leave_ladder(wrong)
            packet = turn.keyed()
            receiver.note_emission(Emission(packet.kind, Role.ISS, wrong, 3.28))
            if close:
                turn.finish_application(wrong+n(1), operator=True)

    monkeypatch.setattr(P4Turn, 'seed_opening', seed)
    answer = robust_word('U27', word_render='stock')
    for k in range(0 if offset is None else 2 if close else 4, 0 if quiet else 8):
        at = n(69.708+3.75*k)
        bench.audio[at:at+len(answer)] = answer
    if close == 'taken':
        for at, name in [(74.709, 'X27'), (75.959, 'V27')]:
            audio = robust_word(name, word_render='stock')
            bench.audio[n(at):n(at)+len(audio)] = audio
    if close == 'refused':
        audio = robust_word('Z27', word_render='stock')
        bench.audio[n(74.709):n(74.709)+len(audio)] = audio
    if cold:
        preview = p4waveforms.announced_key
        monkeypatch.setattr(p4waveforms, 'unprepared', lambda *a, **kw: ())
        monkeypatch.setattr(p4waveforms, 'announced_key',
                            lambda m: preview(m) if m._refused_due else None)
    if charge:
        render = p4waveforms.render
        order = []

        def timed(cache, key, *args):
            order.append((bench.now, key))
            bench.spend(n(.058))
            return render(cache, key, *args)

        monkeypatch.setattr(p4waveforms, 'render', timed)
    send = tx._tx

    def late(audio, what, *a, **kw):
        nonlocal refuse
        if refuse:
            refuse = False
            bench.spend(n(.10))
        return send(audio, what, *a, **kw)

    tx._tx = late
    grid = onair._MasterGrid(0, n(1.25), 0, packet_n=36000, cs_n=5760, d_max_n=4800)
    with ExitStack() as stack:
        robust.declared(stack, bench)
        onair._run_p4_link(tx, bench, grid)
    if charge:
        at, key = order[0]
        assert at < n(69.708)
        assert key[0] == (Kind.CHIRP if level is None else Kind.LONG)
        assert key[4:6] == (TEXT[:22 if level is None else 40], 0x61)
    assert host.arq.tx_acked_bytes == 0
    return probe.link_events


@pytest.mark.parametrize('level', [None, 2])
def test_late_first_long_listens_for_repeated_word(tmp_path, monkeypatch, level):
    events = contact(tmp_path, monkeypatch, refuse=True, level=level)
    assert [e['at'] for e in events if e['event'] == 'Refused'] == [n(70.034)]
    assert any(e['event'] == 'Decision' and e['registrations']
               and abs(e['at'] - n(73.458)) < n(.035) for e in events)
    first = next(e for e in events if e['event'] == 'Keyed')
    assert first["at"] == n(73.784) + (onair.P4_CHIRP_DELAY_N if level is None else 0)
    assert first['kind'] == (Kind.CHIRP if level is None else Kind.LONG)
    assert first['status'] == 0x61
    assert bytes.fromhex(first['payload']) == TEXT[:22 if level is None else 40]


@pytest.mark.parametrize('level', [None, 2])
def test_first_long_ready_before_word(tmp_path, monkeypatch, level):
    events = contact(tmp_path, monkeypatch, level=level, charge=True)
    assert not any(e['event'] == 'Refused' for e in events)
    assert next(e['at'] for e in events if e['event'] == 'KeyAdmission') == n(70.034)


def test_cold_first_long_does_not_render_at_decision(tmp_path, monkeypatch):
    events = contact(tmp_path, monkeypatch, cold=True)
    refused, = [e for e in events if e['event'] == 'Refused']
    assert (refused['at'], refused['reason']) == (n(70.034), 'waveform not prepared')
    assert next(e['at'] for e in events if e['event'] == 'Keyed') == n(73.784) + onair.P4_CHIRP_DELAY_N


@pytest.mark.parametrize('offset,level', [(1.25, None), (2.5, 2)])
def test_silent_sender_listens_and_rejoins_gateway(tmp_path, monkeypatch, offset, level):
    events = contact(tmp_path, monkeypatch, offset=offset, level=level)
    keys = [e for e in events if e['event'] == 'Keyed']
    assert [e['at'] for e in keys[:2]] == [n(70.034 + offset + k*3.75) for k in (1, 2)]
    aligned, = [e for e in events if e['event'] == 'long-realigned']
    assert abs(aligned['at'] - n(84.708)) < n(.002)
    assert keys[2]['at'] == aligned['at'] + n(3.75 + .325)
    assert len({(e['status'], e['payload']) for e in keys}) == 1


def test_no_word_resumes_original_long_raster(tmp_path, monkeypatch):
    events = contact(tmp_path, monkeypatch, offset=1.25, quiet=True)
    keys = [e['at'] for e in events if e['event'] == 'Keyed']
    assert keys[:3] == [n(71.284 + k*3.75) for k in (1, 2, 4)]


def test_taken_close_returns_to_short_slots(tmp_path, monkeypatch):
    events = contact(tmp_path, monkeypatch, offset=0, close='taken', quiet=True)
    closes = [e for e in events if e['event'] == 'Keyed']
    assert (closes[0]['status'], closes[1]['value']) == (0x22, 37)
    assert closes[1]['at'] == closes[0]['at'] + n(1.25)


def test_untaken_close_keeps_long_cycle(tmp_path, monkeypatch):
    events = contact(tmp_path, monkeypatch, offset=0, close=True)
    closes = [e for e in events if e['event'] == 'Keyed']
    assert [e['at'] for e in closes[:3]] == [n(73.784 + k*3.75) for k in range(3)]
    assert any(e['event'] == 'Decision' and e['registrations']
               and abs(e['at'] - n(77.208)) < n(.035) for e in events)
    assert all(e['kind'] == Kind.BODY and e['status'] == 0x22 for e in closes)


@pytest.mark.parametrize('close,first_gap', [(True, 3.75), ('refused', 1.25)])
def test_close_returns_to_short_slots_without_long_u27(tmp_path, monkeypatch, close, first_gap):
    # VE3KPG-40 12-18 15:46Z answered the close at +.925 even after a chirp.
    events = contact(tmp_path, monkeypatch, offset=0, close=close, quiet=True)
    keys = [e for e in events if e['event'] == 'Keyed']
    assert [(e['at'], e['kind'], e['status']) for e in keys[:3]] == [
        (n(73.784 + gap), Kind.BODY, 0x22) for gap in (0, first_gap, first_gap + 1.25)]


@pytest.mark.parametrize('level', [None, 2])
def test_offering_fill_keeps_every_slot_even_after_u27(level):
    turn, _ = machine(data='chirp' if level is None else 'long', breakin='stock')
    turn._first_data = False
    turn._hear('U27')
    turn._data(0)
    for _ in range(3):
        assert turn.keyed().purpose == 'fill'
        turn._repeat()
    assert not turn.listen_for_repeat(turn._next)
    assert turn.keyed().stream_sample == n(11.25)


@pytest.mark.parametrize('state', [State.ISS_CLOSE, State.ISS_LADDER, State.ISS_GRANT,
                                   State.ISS_HANDBACK])
def test_unkeyed_short_cannot_end_long_cycle(state):
    turn, queue = machine(data='long', breakin='stock')
    queue.on_host_data(TEXT)
    turn._data(n(70.034))
    sent = turn.keyed()
    assert sent.kind == Kind.LONG
    due = turn._own_slot()
    kind = Kind.SHORT if state == State.ISS_LADDER else Kind.BODY
    turn._next = Proposal(kind, due, state=state, value=13 if kind == Kind.SHORT else None)
    turn.refused('deadline', now=due)
    assert turn._next.stream_sample == due+n(3.75)
    assert turn.last is sent and queue.tx_acked_bytes == 0


def test_missed_request_waits_for_long_but_grant_opens_short_slots():
    turn, queue = machine(role='irs', data='long', breakin='stock', answer_offset=.925,
                          long_answer_offset=3.425)
    queue.on_host_data(TEXT)
    long_phase(turn)
    due = n(41.934833)
    turn._break_in(due)
    turn.refused('deadline', now=due)
    assert turn._next.stream_sample == due+n(3.75)
    request = turn.keyed()
    grant = word('V27', request.stream_sample+n(.925), extent=.244, responds_to=request.stream_sample)
    turn.observe(grant, now=grant.observation.stream_sample+n(.244))
    short = turn.decide(request.stream_sample+n(1.25)-turn.lead)
    assert short.kind == Kind.SHORT
    turn.refused('deadline', now=short.stream_sample)
    assert turn._next.stream_sample == short.stream_sample+n(1.25)


def test_refused_receive_word_waits_for_the_long_copy():
    turn, _ = machine(role='irs', breakin='stock', answer_offset=.925, long_answer_offset=3.425)
    first = propose_ack(turn, ack_frame(FS, b'text', 0, Kind.LONG))
    assert first.kind == Kind.WORD
    turn.refused('deadline', now=first.stream_sample)
    assert turn._deferred[1]['due'] == first.stream_sample+n(3.75)
    assert not turn._deferred[1]['current_slot_accepted']


def test_granted_short_precedes_speculative_packet_read(tmp_path, monkeypatch):
    bench = robust._Bench(seconds=70)
    tx, host = robust.station(tmp_path, bench, 'W9SSJ')
    host.arq._enter_connected()
    host.arq.on_host_data(TEXT)
    tx.p4_link_host, tx.p4_link_mail = host, None
    probe = tx.p4_probe = robust.EntryProbe(values=(), trigger_word='T27')
    args = tx.p4_link_options = onair._p4_callee_options(onair.build_parser().parse_args([]))
    args.p4_link_timeout = 5
    first = n(58.784)
    bench.pos = bench.now = first
    rx = tx.sessrx.p4
    probe.emissions.append(dict(audio_start=first, audio_end=first+n(.242)))
    rx.note_emission(Emission(Kind.WORD, Role.IRS, first, .242, word='T27'))
    rx.expect_peer_packets(n(59.109))

    def seed(turn, *args, **kwargs):
        turn._opening = False
        turn._next = Proposal(Kind.WORD, first, word='T27', state=State.IRS_ANSWER)
        turn.keyed()

    monkeypatch.setattr(P4Turn, 'seed_opening', seed)
    answer = robust_word('V27', word_render='stock')
    for at in (n(59.709), n(60.959)):
        bench.audio[at:at+len(answer)] = answer
    cycle = P4Turn.peer_cycle

    def held(turn, silent, at):
        cycle(turn, silent, at)
        # The second V27 was confirmed behind T27 on the old packet clock.
        if abs(at - n(60.959)) < n(.01):
            rx.expect_peer_packets(n(61.609))

    monkeypatch.setattr(P4Turn, 'peer_cycle', held)
    partial, window = rx.read_partial, rx.read_window

    def timed_partial(*a, **kw):
        bench.spend(n(.095 if bench.pos < n(60) else .01))
        return partial(*a, **kw)

    def timed_window(*a, **kw):
        bench.spend(n(.091 if bench.pos > n(62) else .012))
        return window(*a, **kw)

    rx.read_partial, rx.read_window = timed_partial, timed_window
    grid = onair._MasterGrid(0, n(1.25), 0, packet_n=36000, cs_n=5760, d_max_n=4800)
    with ExitStack() as stack:
        robust.declared(stack, bench)
        onair._run_p4_link(tx, bench, grid)
    keys = [e for e in probe.link_events if e['event'] == 'Keyed']
    assert [(e['kind'], e['at']) for e in keys[:2]] == [
        (Kind.WORD, n(61.284)), (Kind.SHORT, n(62.534))]
    assert keys[1]['value'] == 13
