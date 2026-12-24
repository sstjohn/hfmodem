# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Charged-time link admission: a cached chirp must key its original slot."""
import numpy as np
import pytest

from hfmodem.shrike import onair, p4chirp, p4breakintx, p4robusttx
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import P4Turn, State
from hfmodem.tests.shrike.p4_declared_clock_1111 import declared_time
from hfmodem.tests.shrike.test_p4_link_0927 import FS, Stream, Tx


@pytest.mark.parametrize('deadline,name', [
    (38.766, 'U27'), (54.414, 'X27'), (81.263, 'U27'),
    (29.416, 'X27'), (62.516, 'U27'),
])
@pytest.mark.parametrize('late_source', [False, True])
def test_first_chirp_keys_admitting_slot_with_charged_misses(monkeypatch, deadline, name, late_source):
    anchor = round((deadline-3.75)*FS)
    audio = np.zeros(round((deadline+5)*FS), np.float32)
    # X27 takes v13 (k0003 1474.961) and U27 v49 (S3 4.350); the same X27
    # again would leave v49 unread. A changed plain word takes the announcer
    # v53 itself (row 1): v52 announces the chirp a counter on, and the chirp
    # follows only U27 to it (rows 4/16, 20/20).
    answers = ('X27', 'U27', name) + (('U27',) if name == 'X27' else ())
    for index, answer in enumerate(answers):
        at = anchor+index*60000+round(.930*FS)
        wave = p4robusttx.robust_word(answer)
        audio[at:at+len(wave)] = wave
    stream = Stream(audio)
    stream.wall = 0
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.transmit = True
    stream.key_notice = 1796
    stream.tx_latency_n = 144
    stream._blk = 128
    stream._callback_timing = [(0, 128, 0., 0), (128, 128, .0001, 0),
                               (256, 128, .0002, 0)]
    # Idle rendering is budgeted by the slowest render so far; the charged costs
    # below set it, or a busy machine would leave renders to the decision.
    monkeypatch.setattr(onair, '_render_clock', lambda: stream.sample_now()/FS)
    stream.clamp_late = lambda at: max(0, stream.sample_now()+stream.key_notice-at)
    tx = Tx(stream)
    tx.settle = .037
    lead = onair._prekey_lead(stream, round(tx.settle*FS))
    assert lead == 2276
    tx.p4_link_options.p4_data = 'chirp'
    tx.p4_link_options.p4_link_timeout = 8
    tx.p4_probe.emissions = [dict(audio_start=anchor, audio_end=anchor+36367)]
    stream.pos = anchor+36367
    source = b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;PR: 61139009\r' + b'next field'*8
    if not late_source:
        tx.p4_link_host.arq.on_host_data(source)
    original = len(source)
    machines, misses, confirmations, window_builds = [], [], [], []
    critical = False

    def seed(m, *a, **kw):
        machines.append(m)
        m._word_yield = name == 'X27'
        m.start(anchor)
        assert m.keyed(anchor).value == 13
    monkeypatch.setattr(P4Turn, 'seed_opening', seed)

    def charge(seconds):
        stream.wall = stream.sample_now()+round(seconds*FS)

    for module, method, seconds in ((p4chirp, 'entry_packet', .106/16),
                                    (p4breakintx, 'changeover_packet', .0085/5)):
        build = getattr(module, method)
        def timed(*a, _build=build, _seconds=seconds, **kw):
            if critical:
                window_builds.append((_build.__name__, bytes(a[0])))
            result = _build(*a, **kw)
            if a[0]:
                misses.append((stream.sample_now(), _build.__name__, bytes(a[0])))
                charge(_seconds)
            return result
        monkeypatch.setattr(module, method, timed)
    rx = tx.sessrx.p4
    for method, seconds in (('read_partial', .003), ('read_window', .004)):
        read = getattr(rx, method)
        def timed_read(*a, _read=read, _seconds=seconds, **kw):
            nonlocal critical
            records = _read(*a, **kw)
            charge(_seconds)
            for r in records:
                o = r.observation
                if o.kind == Kind.WORD and (name == 'X27' or not o.provisional):
                    confirmations.append((o.stream_sample, stream.sample_now()))
            return records
        monkeypatch.setattr(rx, method, timed_read)
    observe = P4Turn.observe

    def taken(m, reg, **kw):
        nonlocal critical
        observe(m, reg, **kw)
        o = reg.observation
        # Behind v52 the driver keys on U27's first symbols, no whole read first.
        if (late_source and o.kind == Kind.WORD and not tx.p4_link_host.arq._buffer_raw
                and (name == 'X27' or not o.provisional)
                and abs(o.stream_sample-(anchor+(len(answers)-1)*60000+round(.930*FS))) < 480):
            tx.p4_link_host.arq.on_host_data(source)
            critical = True
    monkeypatch.setattr(P4Turn, 'observe', taken)
    key = tx._tx
    def emit(audio, what):
        nonlocal critical
        assert stream.sample_now() <= tx.raster.boundary(tx.slot)-lead
        key(audio, what)
        stream.pos = max(stream.pos, tx.tx_end)
        stream.wall = max(stream.wall, stream.pos)
        critical = False
    tx._tx = emit
    refuse = P4Turn.refused
    def deferred(m, reason, now=None):
        nonlocal critical
        refuse(m, reason, now=now)
        critical = False
    monkeypatch.setattr(P4Turn, 'refused', deferred)
    # The link timeout too, or a busy machine ends the run between renders.
    with declared_time(stream.sample_now):
        onair._run_p4_link(tx, stream, onair._MasterGrid(anchor, 60000, 0,
            packet_n=36000, cs_n=12000, d_max_n=4800))
    chirps = [e for e in tx.p4_probe.emissions if e.get('status', 0) in range(0x60, 0x64)]
    refusals = [e for e in tx.p4_probe.link_events if e['event'] == 'Refused']
    expected = anchor+len(answers)*60000
    assert chirps and chirps[0]['proposed_at'] == expected, (chirps, refusals)
    # A chirp after a short keys whole, its first sample P4_CHIRP_DELAY_N
    # behind the raster slot (on tape 1.2554-1.2591 s after the short's).
    assert chirps[0]['keyed_at'] == chirps[0]['audio_start'] == expected+onair.P4_CHIRP_DELAY_N
    assert chirps[0]['status'] == (0x62 if name == 'X27' else 0x61)
    assert not refusals
    admission = next(now for at, now in confirmations if abs(at-(expected-round(.320*FS))) < 480)
    keyed = [row for row in misses if admission <= row[0] <= expected-lead]
    if late_source:
        # Source that lands after the admitting word leaves the waits nothing
        # to render: the decision renders the one chirp it keys, alone, and
        # still makes the slot. Nothing else is built between decision and key.
        assert window_builds == [('entry_packet', bytes.fromhex(chirps[0]['payload']))]
        assert [(row[1], row[2]) for row in keyed] == window_builds
    else:
        assert not window_builds and not keyed
    assert any(row[1] == 'entry_packet' for row in misses)
    assert len({(builder, field) for _, builder, field in misses}) >= 4
    from collections import Counter
    counts = Counter((builder, field) for _, builder, field in misses)
    assert all(count == (16 if builder == 'entry_packet' else 5)
               for (builder, field), count in counts.items())
    m = machines[0]
    assert original == tx.p4_link_host.arq._buffer_raw
    assert len(tx.p4_link_host.arq._outbuf)+len(m.outbox.inflight) == original


def test_r2_cache_keypath_never_builds(monkeypatch):
    test_first_chirp_keys_admitting_slot_with_charged_misses(
        monkeypatch, 54.414, 'X27', late_source=True)


@pytest.mark.parametrize('is_request', [False, True])
def test_recorded_replay_checks_device_admission_for_every_emission(is_request):
    import ast
    import inspect
    from types import SimpleNamespace
    from hfmodem.tests.shrike import p4_chirp_deadline_support

    source = ast.parse(inspect.getsource(p4_chirp_deadline_support.replay))
    emit = next(node for node in ast.walk(source)
                if isinstance(node, ast.FunctionDef) and node.name == 'emit')
    admission_lead = 1796
    now = 100000-admission_lead+1
    stream = SimpleNamespace(sample_now=lambda: now, pos=now, wall=now,
                             key_notice=1796)
    tx = SimpleNamespace(raster=SimpleNamespace(boundary=lambda slot: 100000),
                         slot=0, tx_end=111712)
    keyed = []
    scope = dict(stream=stream, tx=tx, lead=2640,
                 key=lambda *args: keyed.append(args))
    exec(compile(ast.Module(body=[emit], type_ignores=[]), '<replay emit>', 'exec'), scope)
    with pytest.raises(AssertionError):
        scope['emit'](None, 'P4 LINK word X27' + (' repeat-request' if is_request else ''))
    assert not keyed

    stream.sample_now = lambda: 100000-admission_lead
    scope['emit'](None, 'P4 LINK word X27' + (' repeat-request' if is_request else ''))
    assert len(keyed) == 1


def test_1045_recorded_grant_keys_a_body():
    """Both-pass control: bounded recorded prefix, actual receiver association.

    Beyond the changed first chirp this is a conditional cache/receive control,
    not a claim about what the peer would transmit in a changed exchange.
    """
    from hfmodem.tests.shrike.p4_chirp_deadline_support import replay
    result = replay('onair-1001-1045', stop=round(80*FS))
    grant = next(e for e in result['events'] if e['event'] == 'Keyed'
                 and e.get('kind') == 'body' and e.get('state') == 'ISS_DATA_ACK')
    # Class B, rule 1: K4MSU-40 10-01 15:45Z's checked
    # request copy at 3,616,530 owns its answer (legacy offset .920 s).
    # The first copy + one cycle phase at 3,660,622 has no stock tape.
    assert grant['at'] == 3660690
    assert grant['status'] == 0
    source = bytes.fromhex(result['source'])
    assert bytes.fromhex(grant['payload']) == source[:31]
    assert result['buffered'] == len(source)
    assert not [e for e in result['events'] if e['event'] == 'Refused'
                and e.get('kind') == 'body' and e['reason'] == 'waveform not prepared']


@pytest.mark.parametrize('arm,stop,pinned,last', [
    # T27 at 19.745 draws v7 again until the X27 at 27.243 takes it to v38/A,
    # each copy on the other header (K4MSU 12-10 17:28Z, 12-11 06:37Z). The
    # X27 that took v13 heard again to v49 at 52.844 leaves it unread (mon
    # 4004.449); that day we went on to v53.
    ('1045', 56, [(None, 7, 'A')] + [('short', 7, 'BA'[i % 2]) for i in range(6)]
     + [('short', 38, 'AB'[i % 2]) for i in range(8)]
     + [('word', w, 'A') for w in ('V27', 'X27', 'X27', 'V27', 'V27', 'X27', 'V27', 'X27', 'V27')]
     + [('body', 0x40, 'A'), ('short', 13, 'A'), ('short', 49, 'A'), ('short', 49, 'B')], 2671874),
    # The X27 that took v13 heard again to v49 leaves it unread (mon 4004.449);
    # that day we went on to v53.
    ('1103', 40, [(None, 7, 'A'), ('word', 'X27', 'A'), ('word', 'V27', 'A'),
                  ('word', 'V27', 'A'), ('word', 'X27', 'A'), ('word', 'V27', 'A'),
                  ('body', 0x40, 'A'), ('short', 13, 'A'), ('short', 49, 'A'),
                  ('short', 49, 'B')], 1891958),
])
def test_recorded_prefix_keys_every_slot_past_our_first_changed_word(arm, stop, pinned, last):
    """Past the changed word the tape answers the flight's own keys, so only
    the words up to it and an unbroken run of keys after it are pinned."""
    from hfmodem.tests.shrike.p4_chirp_deadline_support import replay
    result = replay('onair-1001-'+arm, stop=round(stop*FS))
    sent = result['emissions']
    assert [(e.get('kind'), e.get('word') or e.get('value') or e.get('status'), e['header'])
            for e in sent[:len(pinned)]] == pinned
    starts = [e['audio_start'] for e in sent[len(pinned)-1:]]
    assert starts[-1] == last and all(b-a == 60000 for a, b in zip(starts, starts[1:]))
    assert all(e['proposed_at'] == e['keyed_at'] for e in sent[1:])
    assert not [e for e in result['events'] if e['event'] == 'Refused']


def driver_prepare(m, cache):
    from hfmodem.shrike import p4waveforms
    p4waveforms.prepare(cache, m, word_render='off')


def test_r2_cache_form_roundtrip(monkeypatch):
    from hfmodem.shrike import p4shorttx, p4chirprx, p4waveforms
    from hfmodem.shrike.p4turn import Proposal, State
    from hfmodem.tests.shrike.test_p4turn import machine
    m, arq = machine(data='body')
    arq.on_host_data(b'A'*21+b'\x1e'+b'B'*8+b'\x1c'+b'C'*60)
    raw = arq._buffer_raw
    inflight = m.outbox.transfer(40)
    queued = bytes(arq._outbuf)
    m._data_packet = Proposal(Kind.NORMAL, FS, payload=inflight, status=2, state=State.ISS_DATA)
    body = p4waveforms.prefix(inflight, 31)
    m._next = m._data_packet
    cache = {}
    driver_prepare(m, cache)
    normal_key = p4waveforms.cache_key(Kind.NORMAL, payload=inflight, status=2)
    kept_normal = cache[normal_key]
    m._next = Proposal(Kind.BODY, 2*FS, payload=body, status=0, state=State.ISS_GRANT)
    driver_prepare(m, cache)
    assert normal_key in cache
    assert cache[normal_key] is kept_normal
    body_keys = [p4waveforms.cache_key(Kind.BODY, payload=body, status=s) for s in (*range(4), 0x40)]
    kept_body = [cache[key] for key in body_keys]
    from hfmodem.shrike import p4breakin, p4rx
    from hfmodem.tests.shrike.test_p4shorttx import read_back
    for key in body_keys:
        wave = cache[key]
        z = p4rx.audio_to_baseband(np.r_[wave, np.zeros(FS//10)], FS)
        frame = p4breakin.decode_body(z, first_training_start=432*16)
        assert frame is not None and frame.status.byte == key[5]
        assert frame.data == body.ljust(31, b'\x1e')
    for status in range(4):
        key = p4waveforms.cache_key(Kind.NORMAL, payload=inflight, status=status)
        frame = read_back(cache[key])
        assert frame is not None and frame.status.byte == status
        assert frame.data == inflight.ljust(40, b'\x1e')
    m.data_kind = Kind.CHIRP
    chirp = p4waveforms.prefix(inflight, 22)
    assert len(chirp) == 21 and not chirp.endswith(b'\x1c')
    m._next = Proposal(Kind.CHIRP, 3*FS, payload=chirp, status=0x61, state=State.ISS_DATA)
    m._chirp_origin = 3*FS
    driver_prepare(m, cache)
    assert cache[normal_key] is kept_normal
    assert all(cache[key] is wave for key, wave in zip(body_keys, kept_body))
    for status in range(0x60, 0x64):
        for repeat in (False, True):
            for slot in (0, 1):
                key = p4waveforms.cache_key(Kind.CHIRP, payload=chirp, status=status,
                                          repeat=repeat, chirp_slot=slot)
                r = p4chirprx.decode_packet(cache[key])
                assert r is not None and r.frame.status.byte == status
                assert r.marker == 8+repeat and r.rank0_upper == bool(slot)
                assert r.frame.data[:len(chirp)] == chirp
    m.refused('deadline')
    pending_key = p4waveforms.cache_key(Kind.CHIRP, payload=chirp, status=0x61, chirp_slot=1)
    pending_wave = cache[pending_key]
    m.outbox.requeue()
    m.data_kind = Kind.BODY
    driver_prepare(m, cache)
    assert cache[pending_key] is pending_wave
    assert arq._buffer_raw == raw and bytes(arq._outbuf) == inflight+queued
    assert len([key for key in cache if key[4]]) <= 5*(5+4+16)
    def forbidden(*a, **kw):
        pytest.fail('rebuilt a prepared current/next waveform')
    for module, method in ((p4chirp, 'entry_packet'), (p4breakintx, 'changeover_packet'),
                           (p4shorttx, 'short_packet')):
        monkeypatch.setattr(module, method, forbidden)
    arq.on_host_data(b'tail mutation')
    driver_prepare(m, cache)
    m._next = m._data_packet = None
    driver_prepare(m, cache)
    assert not [key for key in cache if key[0] == Kind.CHIRP]


@pytest.mark.parametrize('arm,stop,expected,status', [
    ('1103', 64, 3000755, 0x61),
])
def test_recorded_chirp_prefix(arm, stop, expected, status):
    """The second 1103 turn is conditional on the earlier changed exchange."""
    from hfmodem.tests.shrike.p4_chirp_deadline_support import replay
    result = replay('onair-1001-'+arm, stop=round(stop*FS))
    chirps = [e for e in result['emissions'] if e.get('status') == status]
    keyed = next((e for e in chirps if e['proposed_at'] >= expected-480), None)
    assert keyed is not None, (chirps, result['events'])
    # The chirp keys 1.256 s behind its announcing short, as on tape.
    assert keyed['proposed_at'] == expected
    assert keyed['keyed_at'] == expected + onair.P4_CHIRP_DELAY_N
    assert not [e for e in result['events'] if e['event'] == 'Refused'
                and e['at'] == expected]
    # The body's X27 opened the ladder and committed nothing (k0003
    # 1473.710, 1477.460), so the chirp carries the turn from its first byte.
    body = next(e for e in reversed(result['emissions'])
                if e.get('kind') == Kind.BODY and e.get('payload'))
    assert keyed['payload'] == body['payload'][:len(keyed['payload'])]
    assert not [m for m in result['misses'] if expected-result['lead']-1200 <= m['at'] <= expected]


def keyed_from(result, first):
    return [(e['proposed_at'], e['kind'], e['status']) for e in result['emissions']
            if e.get('proposed_at', 0) >= first]


def test_1042_w27_to_the_first_body_keys_c1_in_the_next_slot():
    """W27 at 19.696 differs from the word before it and takes c0: c1 keys in
    the next slot, on the word's early read.

    The flight keyed c0 in every slot from 18.766 to 26.266, so the c1 at
    20.016 is where the replay departs: the gateway's W27s from 20.946
    answered the flight's c0 copies. Each is the same word again and leaves
    c1 to go again on header B (rule 3: S2 67.460, k0003 1517.738)."""
    from hfmodem.tests.shrike.p4_chirp_deadline_support import replay
    result = replay('onair-1001-1042', stop=round(40*FS))
    events = result['events']
    end = 1140780
    acks = [(e['word'], e['verdict'], e['responds_to']) for e in events
            if e['event'] == 'IssAck' and 900780 <= e['responds_to'] < end]
    # Class B, rows 2/11/12: the last whole W27
    # arrives behind the lower data cut, so it is an old-form read,
    # not another taking answer for the new form.
    assert acks == [('W27', 'ack', 900780), ('W27', 'repeat', 960780),
                    ('W27', 'repeat', 1020780)]
    assert any(h['word'] == 'W27' and not h['provisional']
               and h.get('responds_to') == 1080780 and h['received_at_sample'] > end
               for h in result['heard'])
    ack = next(e for e in events if e['event'] == 'IssAck' and e['responds_to'] == 900780)
    assert abs(ack['at']-round(19.696*FS)) < round(.020*FS)
    assert 960780 not in [e['at'] for e in events if e['event'] == 'armed-repeat']
    keyed = [k for k in keyed_from(result, 900780) if k[0] <= end]
    # The untaken normal gives way behind v8, the SF16 announcer (rows 3/12,
    # rule 5), not to an unannounced long (fe488d4e9, WS8EOC-40 12-19 22:39Z).
    assert keyed == [(900780, Kind.BODY, 0), (960780, Kind.NORMAL, 1), (1020780, Kind.NORMAL, 1),
                     (1080780, Kind.NORMAL, 1), (1140780, Kind.SHORT, 0)]
    sent = {e['proposed_at']: e for e in result['emissions'] if 'proposed_at' in e}
    assert all(sent[at]['proposed_at'] == sent[at]['keyed_at'] for at, _, _ in keyed)
    assert sent[900780]['payload'] != sent[960780]['payload']
    assert len({sent[at]['payload'] for at, _, _ in keyed[1:4]}) == 1
    assert [sent[at]['header'] for at, _, _ in keyed[1:]] == ['A', 'B', 'B', 'A']
    assert sent[1140780]['value'] == 8
    assert not [e for e in events if e['event'] == 'Refused' and 900780 <= e['at'] <= end]
    assert not [e for e in events if e['event'] == 'Decision' and e['missed_slots']
                and 900780 <= e['scheduled_at'] <= end]


@pytest.mark.parametrize('read_ms', [28, 36])
def test_1042_w27_read_overrunning_its_decision_keys_c1_in_the_owed_slot(read_ms):
    """A confirmation admitted against 4 ms reads that takes 28 or 36 ms ends
    past the decision for 960780 and before its key notice. The slot keys the
    c1 the ACK advanced to; it rolled to 1020780 and left 960780 empty."""
    from hfmodem.tests.shrike.p4_chirp_deadline_support import replay
    word = round(19.696*FS)
    result = replay('onair-1001-1042', stop=round(24*FS), work_costs=dict(
        read_partial=lambda onset, args: .003,
        read_window=lambda onset, args: read_ms/1000 if abs(onset-word) < FS//10 else .004))
    events = result['events']
    decision, = [e for e in events if e['event'] == 'Decision' and e['scheduled_at'] == 960780]
    assert 960780-result['lead'] < decision['now_sample'] <= 960780-1796
    assert decision['proposed_at'] == 960780 and decision['missed_slots'] == 0
    assert 960780 not in [e['at'] for e in events if e['event'] == 'armed-repeat']
    assert keyed_from(result, 900780)[:3] == [
        (900780, Kind.BODY, 0), (960780, Kind.NORMAL, 1), (1020780, Kind.NORMAL, 1)]
    assert not [e for e in events if e['event'] == 'Refused' and e['at'] >= 900780]


def test_1056_unread_normal_cannot_start_a_queued_turn():
    from hfmodem.tests.shrike.p4_chirp_deadline_support import replay
    result = replay('onair-1001-1056', stop=round(54*FS))
    unread = [h for h in result['heard'] if h['kind'] == Kind.NORMAL
              and abs(h['onset_sample']-round(50.993*FS)) <= 48
              and 'status' not in h]
    assert unread
    assert not [e for e in result['events'] if e['event'] == 'Keyed'
                and e.get('state') == State.IRS_BREAKIN
                and abs(e['at']-round(51.913*FS)) <= 48]
