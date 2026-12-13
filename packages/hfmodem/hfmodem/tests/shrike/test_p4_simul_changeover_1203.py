# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG 2026-12-03: an unanswered request does not acquire the ISS raster.

Re-baselined in round four: the first request is again the Y27 + 0x40 body
that gateways grant (WS8EOC 11-28, `test_p4_data_w27_1128`), not a bare Y27.
The body crosses the peer's next packet; the retries under the watch are bare
words. These replays feed the Kiwi witness, which hears the peer through our
body. Our own receiver does not: see the deaf crossings in
`test_p4_changeover_admission_1203`.

The Kiwi hears the peer through our 43.187--43.984 body. Its 43.511 normal
is 0x41, followed on the SAME raster by 0x02, 0x03 and B repeats of 0x03.
Only the peer's affirmative answer to a request grants the local data turn.
"""
from dataclasses import replace
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import pytest
import numpy as np

from hfmodem.shrike import onair, p4rx, p4short, p4shorttx
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, Kind, Observation, Role
from hfmodem.shrike.p4turn import State
from hfmodem.tests import evidence
from hfmodem.tests.shrike.test_p4_client_turn_1125 import at, client, hear, hear_body

FS = 48000
FX = Path(__file__).with_name('fixtures') / 'p4-simul-changeover-1203'


def greeting_chain(m):
    # arm.log: the greeting's normal c3 was ACKed X27 at 41.936542 s.
    # The fixture starts at c0; retain that register, not a new link.
    m._open_receive_epoch(33 * FS)
    m._register = 'X27'
    m.acked_counter = 3


@lru_cache
def recorded_packets():
    meta = evidence.source_fixture_manifest(FX / 'provenance.json')
    if meta is None:
        evidence.require_input(FX / 'provenance.json')
    audio = onair.session.load_wav(str(FX / 'peer.flac'), FS)
    first = round((meta['witness_first_onset_s'] - meta['start_sample'] / meta['sample_rate']) * FS)
    packets = []
    for n, (status, header) in enumerate(zip(meta['statuses'], meta['headers'])):
        start = first + n * 60000
        origin = max(0, start - at(.05))
        z = p4rx.audio_to_baseband(audio[origin:start + at(.86)], FS)
        nominal = round((start - origin) * 28800 / FS) + p4short.GEOM
        coherence, training, cfo = p4short.place_short(z, nominal, -2.4)
        scores = p4short.short_scores(z, first_training_start=training,
                                      frequency_offset=cfo, refine=0)
        frame, _ = p4short.decode_scores(scores[2])
        assert frame is not None and frame.status.byte == status
        assert frame.data == bytes.fromhex(meta['data_hex'])
        assert p4shorttx.read_header(z, training, cfo)[0] == header
        assert abs(training - nominal) / 28800 < .002
        onset = meta['local_first_onset_sample'] + n * 60000
        packets.append(Observation(Kind.NORMAL, FS, 0, onset, onset, .805,
            cfo, coherence, frame=frame, placed=True, form='normal-short/SL5'))
    return tuple(packets)


def setup_request():
    m, a, rx = client(data='long', managed_application=True)
    rx.enable_hold()
    packet = recorded_packets()[0]
    # The flight has already admitted the peer greeting and reached IRS.
    greeting_chain(m)
    rx.clock = Clock(Expect.PACKET, packet.stream_sample, .330, 1.25, packet.cfo_hz)
    rx.peer_onset = packet.stream_sample - 60000
    rx._peer_heads = [packet.stream_sample - 120000, packet.stream_sample - 60000]
    hear(m, rx, packet)
    due = packet.stream_sample + at(.926)
    return m, a, rx, m.decide(due - m.lead)


def key_request(m, rx):
    request = m.keyed()
    rx.note_emission(Emission(request.kind, Role.ISS, request.stream_sample,
                              .798 if request.kind == Kind.BODY else .244,
                              packet_reply=request.kind == Kind.BODY))
    rx.sync_peer_watch(m.peer_watch)
    return request


def test_witness_peer_keeps_its_packet_raster_after_the_collision():
    assert [o.frame.status.byte for o in recorded_packets()] == [0, 0x41, 2, 3, 3, 3, 3, 3, 3]


def test_first_request_is_the_stock_body_and_crosses_the_recorded_changeover():
    # Round one asked with a bare Y27 here. Gateways grant the body, so the
    # body it is again, and nothing heard yet stands in its way. It does run
    # into the 0x41 the peer keyed 324 ms later: that crossing is the case.
    m, _, _, request = setup_request()
    assert (request.kind, request.status, request.state) == (Kind.BODY, 0x40, State.IRS_BREAKIN)
    assert request.stream_sample == 2072961
    assert m.peer_span_fits(request, at(.798), at(.04))
    assert request.stream_sample + at(.798) > recorded_packets()[1].stream_sample


def test_breakin_retains_both_receive_rasters_and_the_receive_epoch():
    m, _, rx, _ = setup_request()
    epoch = m._receive_epoch
    key_request(m, rx)
    assert rx.clock.expects == Expect.WORD  # affirmative grant can still arrive
    assert rx.peer_watch is not None
    assert rx.peer_watch.clock.expects == Expect.PACKET
    assert rx.peer_watch.clock.next_due == recorded_packets()[1].stream_sample
    assert m._receive_epoch == epoch and m._receive_active


def test_simultaneous_offer_yields_to_peer_packets_and_answers_every_slot():
    m, a, rx, _ = setup_request()
    queued = a._buffer_raw
    key_request(m, rx)
    assert rx.peer_watch is not None
    keys = []
    for packet in recorded_packets()[1:]:
        watch = rx.peer_watch
        with (rx.scoped_clock(watch.clock, watch_generation=watch.generation)
              if watch is not None else nullcontext()):
            hear(m, rx, packet)
            rx.sync_peer_watch(m.peer_watch, receiving=m.state == State.IRS_ANSWER)
        due = packet.stream_sample + at(.926)
        p = m.decide(due - m.lead)
        assert p is not None and p.stream_sample == due
        if not keys:
            # The 0x41 offer draws the request in its slot, never an ack word
            # (k0003 1458.161, S2 108.380).
            assert (p.kind, p.status, p.state) == (Kind.BODY, 0x40, State.IRS_BREAKIN)
            keys.append(m.keyed())
            rx.note_emission(Emission(Kind.BODY, Role.ISS, due, .8, packet_reply=True))
            rx.sync_peer_watch(m.peer_watch, receiving=True)
            continue
        assert p.kind == Kind.WORD and p.state == State.IRS_ANSWER
        assert p.word in ('X27', 'V27')
        assert p.stream_sample + at(.244 + .04) < packet.stream_sample + 60000
        keys.append(m.keyed())
        rx.note_emission(Emission(Kind.WORD, Role.IRS, due, .244))
        rx.sync_peer_watch(m.peer_watch, receiving=True)
    # Each read copy draws the word the register is not, c3's repeats too
    # (mon 4064.474 X27, 4068.219 V27).
    assert [p.word for p in keys[1:]] == ['V27', 'X27'] * 3 + ['V27']
    assert a._buffer_raw == queued and a.tx_acked_bytes == 0
    assert m.peer_phase.onset == recorded_packets()[-1].stream_sample


def test_a_second_body_is_rejected_once_the_peer_raster_is_watched():
    # Was: the first uninvited body is rejected. The first body is the stock
    # request and goes out; the guard stands from the watch it opens.
    m, _, rx, request = setup_request()
    key_request(m, rx)
    m.heard = lambda: rx.peer_watch.acquired_raster
    again = replace(request, stream_sample=request.stream_sample + at(1.25))
    assert not m.peer_span_fits(again, at(.798), at(.04))
    assert m.peer_span_fits(replace(again, kind=Kind.WORD, word='Y27'), at(.244), at(.04))


@pytest.mark.parametrize('offset', [.0, .3, .7])
def test_a_word_cannot_key_inside_the_peer_burst(offset):
    # Was asked of the checked phase alone; the guard now stands on the heard raster.
    m, _, _, request = setup_request()
    heard = recorded_packets()[1].stream_sample
    overlapping = replace(request, kind=Kind.WORD, word='Y27', stream_sample=heard + at(offset))
    assert not m.peer_span_fits(overlapping, at(.244), at(.04), packet_raster=(heard, at(1.25)))


def test_actual_body_grant_releases_the_watch_and_sends_queued_b2f_bytes():
    m, a, rx, _ = setup_request()
    request = key_request(m, rx)
    grant = request.stream_sample + at(.924)
    hear_body(m, rx, grant, b'', 0x40)
    p = m.decide(grant + at(.926) - m.lead)
    assert p.kind == Kind.BODY and p.status == 0 and p.payload.startswith(b'[BPQ-')
    assert p.stream_sample == grant + at(.926)
    assert m.peer_watch is None and m.peer_phase is None
    assert m.peer_span_fits(p, at(.798), at(.1))
    assert a.tx_acked_bytes == 0


def test_peer_robust_control_also_retains_the_incumbent_turn():
    m, _, rx, _ = setup_request()
    key_request(m, rx)
    packet = replace(recorded_packets()[1], kind=Kind.SHORT, frame=None,
                     header='A', value=60, walsh_peak=64, form='robust-short')
    watch = rx.peer_watch
    with rx.scoped_clock(watch.clock, watch_generation=watch.generation):
        hear(m, rx, packet)
        rx.sync_peer_watch(m.peer_watch, receiving=m.state == State.IRS_ANSWER)
    p = m.decide(packet.stream_sample + at(.926) - m.lead)
    assert (p.kind, p.word, p.state) == (Kind.WORD, 'U27', State.IRS_ANSWER)
    assert p.stream_sample == packet.stream_sample + at(.926)


@pytest.mark.parametrize('invalid', ['weak', 'unexpected', 'provisional', 'off-grid', 'stale', 'crc'])
def test_only_current_on_grid_valid_peer_packets_win_arbitration(invalid):
    m, _, rx, _ = setup_request()
    key_request(m, rx)
    packet = recorded_packets()[1]
    packet = replace(packet, weak=invalid == 'weak', unexpected=invalid == 'unexpected',
        provisional=invalid == 'provisional', frame=None if invalid == 'crc' else packet.frame,
        stream_sample=packet.stream_sample + (at(.2) if invalid == 'off-grid' else 0))
    watch = rx.peer_watch
    with rx.scoped_clock(watch.clock, watch_generation=watch.generation):
        reg = rx.register(packet)
    if invalid == 'stale':
        reg = replace(reg, peer_watch_generation=watch.generation - 1)
    m.observe(reg, now=packet.stream_sample + at(.81))
    assert m.state == State.IRS_BREAKIN
    assert not any(e['event'] == 'turn' for e in m.link_events)


def test_new_call_has_no_inherited_packet_watch():
    m, _, rx, _ = setup_request()
    key_request(m, rx)
    rx.new_call()
    assert rx.peer_watch is None and rx.clock is None


@pytest.mark.parametrize('unread_repeat', [False, True])
def test_driver_reads_witness_packets_through_breakin_and_keys_only_between_them(monkeypatch, unread_repeat):
    from hfmodem.shrike import p4turn
    from hfmodem.tests.shrike.test_p4_client_turn_1125 import SID, STOCK_LINK
    from hfmodem.tests.shrike.test_p4_link_0927 import Stream, Tx
    from hfmodem.tests.shrike.p4_declared_clock_1111 import declared_time

    meta = evidence.source_fixture_manifest(FX / 'provenance.json')
    if meta is None:
        evidence.require_input(FX / 'provenance.json')
    crop = onair.session.load_wav(str(FX / 'peer.flac'), FS)
    first = round((meta['witness_first_onset_s'] - meta['start_sample'] / meta['sample_rate']) * FS)
    audio = np.r_[np.zeros(meta['local_first_onset_sample'] - first), crop, np.zeros(at(.3))]
    live = Stream(audio)
    live.pos = meta['local_first_onset_sample'] - at(.05)
    tx = Tx(live)
    tx.settle = .025
    tx.p4_probe.emissions.clear()
    vars(tx.p4_link_options).update(STOCK_LINK, p4_data='long', p4_link_timeout=11.3)
    tx.p4_link_host.arq.on_host_data(SID)
    rx = tx.sessrx.p4
    if unread_repeat:
        # Keep the recorded placement/carrier, but withhold the decision CRC.
        # This exercises the driver's NAK path without inventing another burst.
        # The ordinary refine path can still publish it after the key.
        normal = rx._normal
        onset = meta['local_first_onset_sample'] + 4 * 60000

        def unread(*args, **kwargs):
            obs = normal(*args, **kwargs)
            return (replace(obs, frame=None) if obs is not None
                    and abs(obs.stream_sample-onset) < at(.02) else obs)

        monkeypatch.setattr(rx, '_normal', unread)
    rx.clock = Clock(Expect.PACKET, meta['local_first_onset_sample'], .330, 1.25, -2.4)
    rx.peer_onset = meta['local_first_onset_sample'] - 60000
    rx._peer_heads = [rx.peer_onset - 60000, rx.peer_onset]
    turn = p4turn.P4Turn

    def receiving(*args, **kwargs):
        m = turn(*args, **{**kwargs, 'role': 'irs'})
        greeting_chain(m)
        return m

    monkeypatch.setattr(p4turn, 'P4Turn', receiving)
    with declared_time(live.sample_now, fs=FS):
        onair._run_p4_link(tx, live, onair._MasterGrid(0, 60000, 0,
            packet_n=36000, cs_n=12000, d_max_n=at(.04)))
    frames = [r for r in tx.p4_probe.heard if r.get('status') is not None]
    assert [r['status'] for r in frames] == meta['statuses']
    keys = [r for r in tx.p4_probe.link_events if r['event'] == 'Keyed']
    # Was a bare Y27: the request is the stock body, 798 ms into the 0x41.
    assert (keys[0]['kind'], keys[0]['status']) == (Kind.BODY, 0x40)
    slots = list(range(len(meta['statuses'])))
    if unread_repeat:
        # Recovery ended the crossing watch. Ordinary unread reception keeps
        # the trunk repeat-request answer in the same short slot.
        assert [k for k in keys if k['purpose'] == 'repeat-request']
    assert len(keys) == len(slots)
    # The 0x41 offer draws the request in its slot, never an ack word (k0003
    # 1458.161, S2 108.380); every decoded copy after it draws the word the
    # register is not, c3's repeats included (mon 4068.219 V27 to a repeat
    # answered X27), and the unread copy keys the register again.
    assert (keys[1]['kind'], keys[1]['status']) == (Kind.BODY, 0x40)
    alternate = ['V27', 'X27'] * len(slots)
    words = alternate[:2] + ['X27'] + alternate[:len(slots) - 5] if unread_repeat else alternate[:len(slots) - 2]
    assert [k['word'] for k in keys[2:]] == words
    for n, key in zip(slots, keys):
        assert key['at'] == pytest.approx(meta['local_first_onset_sample'] + n * 60000 + at(.926), abs=at(.002))
        if n > 1:
            assert key['kind'] == Kind.WORD
            assert key['at'] + at(.244 + .04) < meta['local_first_onset_sample'] + (n + 1) * 60000
