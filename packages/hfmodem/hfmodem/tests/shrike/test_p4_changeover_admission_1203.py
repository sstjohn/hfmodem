# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Changeover admission regressions, through the offline link driver.

Re-baselined in round four with `test_p4_simul_changeover_1203`: the request
before each crossing is the stock Y27 + 0x40 body again, not a bare Y27, and
the span guard stands on the raster heard since, not on a short phase alone.
"""
from dataclasses import replace

import numpy as np
import pytest

from hfmodem.shrike import onair, p4chirp, p4longtx, p4robustlongtx, p4shorttx, p4turn
from hfmodem.shrike.p4receiver import Clock, Expect, Kind, P4Receiver
from hfmodem.shrike.p4turn import State
from hfmodem.tests import evidence
from hfmodem.tests.shrike.p4_declared_clock_1111 import declared_time
from hfmodem.tests.shrike.test_p4_client_turn_1125 import SID, STOCK, STOCK_LINK, at, hear
from hfmodem.tests.shrike.test_p4_link_0927 import FS, Stream, Tx
from hfmodem.tests.shrike.test_p4_simul_changeover_1203 import (
    FX, greeting_chain, key_request, recorded_packets, setup_request,
)
from hfmodem.tests.shrike.test_p4turn import machine


@pytest.mark.parametrize('queued', [False, True])
def test_normal_offer_admits_its_invited_body_with_or_without_uplink(queued):
    m, arq = machine(role='irs', data='long', prekey_lead=.025, **STOCK)
    if queued:
        arq.on_host_data(SID)
    m.first_body = False
    rx = P4Receiver(FS, admitted=True, breakin=True)
    offer = recorded_packets()[1]
    hear(m, rx, offer)
    due = offer.stream_sample + at(.926)
    answer = m.decide(due - m.lead)
    # Requested with or without bytes, and the turn passes on the peer's answer
    # to it (k0003 1480.887 asked holding nothing; 1460.011, 1472.786 handed over).
    assert (answer.kind, answer.status, answer.payload, answer.state) == (
        Kind.BODY, 0x40, b'', State.IRS_BREAKIN)
    assert answer.stream_sample == due and m.can_key(answer)
    # Was asked of the checked phase alone. With the offer's own burst heard:
    heard = offer.stream_sample, at(1.25)
    assert m.peer_span_fits(answer, at(.798), at(.1), packet_raster=heard)
    # Neither another grant-shaped body nor a stale invitation owns this slot.
    m._invited_at = m._offer_unanswered = None
    assert not m.peer_span_fits(answer, at(.798), at(.1), packet_raster=heard)
    m._invited_at = offer.stream_sample - at(1.25)
    assert not m.peer_span_fits(answer, at(.798), at(.1), packet_raster=heard)


def recorded_start():
    meta = evidence.source_fixture_manifest(FX / 'provenance.json')
    if meta is None:
        evidence.require_input(FX / 'provenance.json')
    crop = onair.session.load_wav(str(FX / 'peer.flac'), FS)
    first = round((meta['witness_first_onset_s'] - meta['start_sample'] / meta['sample_rate']) * FS)
    onset = meta['local_first_onset_sample']
    return onset, np.r_[np.zeros(onset - first), crop]


def replay(monkeypatch, audio, onset, *, queued, settle=.025, prepare=None):
    live = Stream(audio)
    live.pos = onset - at(.05)
    tx = Tx(live)
    tx.settle = settle
    if prepare:
        prepare(tx.sessrx.p4)
    tx.p4_probe.emissions.clear()
    vars(tx.p4_link_options).update(STOCK_LINK, p4_data='long',
                                  p4_link_timeout=(len(audio) - live.pos) / FS)
    if queued:
        tx.p4_link_host.arq.on_host_data(SID)
    rx = tx.sessrx.p4
    rx.clock = Clock(Expect.PACKET, onset, .330, 1.25, -2.4)
    rx.peer_onset = onset - 60000
    rx._peer_heads = [onset - 120000, onset - 60000]
    turn = p4turn.P4Turn

    def receiving(*args, **kwargs):
        m = turn(*args, **{**kwargs, 'role': 'irs'})
        greeting_chain(m)
        return m

    monkeypatch.setattr(p4turn, 'P4Turn', receiving)
    with declared_time(live.sample_now, fs=FS):
        onair._run_p4_link(tx, live, onair._MasterGrid(0, 60000, 0,
            packet_n=36000, cs_n=12000, d_max_n=at(.04)))
    return tx


def test_ordinary_scs_offer_replay_keys_the_request_without_uplink(monkeypatch):
    # Replay the SCS c0 then normal 0x41, with no competing local request.
    # Stop at our first divergent answer; later recorded peer packets belong
    # to the original collision and cannot model the response to this body.
    onset, audio = recorded_start()
    offer = onset + at(1.25)
    audio = audio[:offer + at(1.05)].copy()
    audio[offer + at(.86):] = 0
    probe = replay(monkeypatch, audio, onset, queued=False).p4_probe
    assert [h['status'] for h in probe.heard if h.get('status') is not None] == [0, 0x41]
    keys = [e for e in probe.link_events if e['event'] == 'Keyed']
    assert len(keys) == 2
    assert keys[0]['kind'] == Kind.WORD
    answer = keys[1]
    assert (answer['kind'], answer['status'], answer['payload'], answer['state']) == (
        Kind.BODY, 0x40, '', State.IRS_BREAKIN)
    assert answer['at'] == pytest.approx(offer + at(.926), abs=at(.002))
    assert not any(e['event'] == 'Refused' for e in probe.link_events)


@pytest.mark.parametrize('crc_valid', [True, False])
def test_short_watch_follows_acquired_chirp_length_before_any_key(monkeypatch, crc_valid):
    onset, recorded = recorded_start()
    chirp_at = onset + at(1.25)
    wave = p4chirp.entry_packet(b'continued peer\r', 0x01)
    if not crc_valid:
        # Retain the physical header and burst length, remove the coded body.
        wave[at(.9):] = 0
    audio = np.zeros(chirp_at + len(wave) + at(.25))
    audio[:chirp_at] = recorded[:chirp_at]
    audio[chirp_at:chirp_at + len(wave)] = wave
    tx = replay(monkeypatch, audio, onset, queued=True)
    probe = tx.p4_probe
    # A completed unread body may already have retired its provisional header.
    acquired = [header[0] for header in tx.sessrx.p4._chirp_headers.values()
                if header is not None]
    acquired += [e['at'] for e in tx.sessrx.p4.live_events
                 if e['event'] == 'chirp header unread']
    assert acquired and all(abs(head - chirp_at) < at(.002) for head in acquired)
    keys = [e for e in probe.link_events if e['event'] == 'Keyed']
    assert keys and (keys[0]['kind'], keys[0]['status']) == (Kind.BODY, 0x40)  # was a bare Y27
    assert not [e for e in keys if chirp_at <= e['at'] < chirp_at + len(wave)]
    cycles = [e for e in probe.link_events if e['event'] == 'PeerWatchCycle'
              and abs(e['at'] - chirp_at) < at(.035)]
    assert cycles and all(e['support_end'] >= min(acquired) + len(wave) for e in cycles)
    frames = [h for h in probe.heard if h['kind'] == Kind.CHIRP and h.get('crc_ok')]
    assert bool(frames) == crc_valid
    if crc_valid:
        assert frames[0]['status'] == 1
        answer = next(e for e in keys if e['at'] > chirp_at)
        assert (answer['kind'], answer['state']) == (Kind.WORD, State.IRS_ANSWER)
        assert answer['at'] == pytest.approx(chirp_at + at(3.400), abs=at(.002))


def normal_packet(long):
    render = p4longtx.long_packet if long else p4shorttx.short_packet
    return render(b'continued peer\r', 0x01)


@pytest.mark.parametrize('long', [True, False], ids=['normal-long', 'normal-short'])
def test_normal_crossing_protects_the_whole_packet_and_answers_on_its_raster(monkeypatch, long):
    onset, recorded = recorded_start()
    packet_at = onset + at(1.25)
    wave = normal_packet(long)
    audio = np.zeros(packet_at + len(wave) + at(.25))
    audio[:packet_at] = recorded[:packet_at]
    audio[packet_at:packet_at + len(wave)] = wave
    tx = replay(monkeypatch, audio, onset, queued=True)
    probe = tx.p4_probe
    keys = [e for e in probe.link_events if e['event'] == 'Keyed']
    assert keys and (keys[0]['kind'], keys[0]['status']) == (Kind.BODY, 0x40)  # was a bare Y27
    assert not [e for e in keys if packet_at <= e['at'] < packet_at + len(wave)]
    kind = Kind.LONG if long else Kind.NORMAL
    frames = [h for h in probe.heard if h['kind'] == kind and h.get('status') == 1]
    assert frames and frames[0]['crc_ok']
    assert frames[0]['onset_sample'] == pytest.approx(packet_at, abs=at(.002))
    assert bytes.fromhex(frames[0]['data']).startswith(b'continued peer\r')
    answer = next(e for e in keys if e['at'] > packet_at)
    # The request carries no word, so the packet is answered off the X27 register (S2 29.960).
    assert (answer['kind'], answer['word'], answer['state']) == (Kind.WORD, 'V27', State.IRS_ANSWER)
    assert answer['at'] == pytest.approx(packet_at + at(3.400 if long else .926), abs=at(.002))
    assert len(keys) == 2
    cycles = [e for e in probe.link_events if e['event'] == 'PeerWatchCycle'
              and abs(e['at'] - packet_at) < at(.035)]
    assert cycles and all(e['support_end'] >= packet_at + len(wave) for e in cycles)


@pytest.mark.parametrize('long', [True, False], ids=['normal-long', 'normal-short'])
def test_normal_acquisition_protects_before_observation_publication(long):
    m, _, rx, _ = setup_request()
    key_request(m, rx)
    watch = rx.peer_watch
    onset = watch.clock.next_due
    origin = onset - at(.05)
    audio = np.r_[np.zeros(at(.05)), normal_packet(long), np.zeros(at(.05))][:at(.875)]
    registrations = list(rx.registrations)
    with rx.scoped_clock(watch.clock, watch_generation=watch.generation):
        obs = rx._normal_long(audio, origin, partial=True)[0] if long else rx._normal(audio, origin)
    assert obs is not None and rx.registrations == registrations
    # Was: the unread short took the short raster too. Only a CRC makes a short.
    assert watch.acquired_raster == ((obs.stream_sample, at(3.75)) if long else (watch.onset, at(1.25)))
    assert obs.stream_sample == pytest.approx(onset, abs=at(.002))


@pytest.mark.parametrize('kind', [Kind.NORMAL, Kind.SHORT, Kind.LONG, Kind.CHIRP])
def test_unread_acquisition_sets_span_and_admission_raster_without_turn_authority(kind):
    m, app, rx, _ = setup_request()
    request = key_request(m, rx)
    phase, queued = m.peer_phase, app._buffer_raw
    watch = rx.peer_watch
    # A measured onset may be outside the 35 ms source-acceptance bracket.
    # Physical protection still applies, without granting a turn or bytes.
    onset = watch.clock.next_due + at(.049)
    cycle = at(3.75 if kind in (Kind.LONG, Kind.CHIRP) else 1.25)
    answer_offset = at(3.400 if cycle == at(3.75) else .926)
    obs = replace(recorded_packets()[1], kind=kind, stream_sample=onset,
                  frame=None, provisional=kind in (Kind.LONG, Kind.CHIRP),
                  placed=True, lattice=.7)
    records = []
    with rx.scoped_clock(watch.clock, watch_generation=watch.generation):
        rx._emit(obs, records)
    for reg in records:
        m.observe(reg, now=onset + at(.81))
    assert m.state == State.IRS_BREAKIN and m.peer_phase is phase
    assert app._buffer_raw == queued and app.tx_acked_bytes == 0
    if cycle == at(1.25):
        # Was: the unread short moved the raster. Unchecked, it changes nothing;
        # the slot is left to what is heard of it.
        assert watch.acquired_raster == (watch.onset, at(1.25))
        return
    assert watch.acquired_raster == (onset, cycle)
    assert watch.clock.cycle_s == cycle / FS
    answer = replace(request, stream_sample=onset + answer_offset)
    if cycle != at(1.25):
        retry = replace(request, stream_sample=onset - at(.049) + at(.926))
        # Rule 1 / K4MSU-40 12-17 45.359: the fresh placed long
        # protects its full physical span before CRC and source admission.
        assert not m.peer_span_fits(retry, at(.244), at(.1))
        assert not m.peer_span_fits(retry, at(.244), at(.1), packet_raster=watch.acquired_raster)
    assert m.peer_span_fits(answer, at(.244), at(.1), packet_raster=watch.acquired_raster)
    for offset in (at(.1), answer_offset - at(.2), cycle + at(.1)):
        inside = replace(request, stream_sample=onset + offset)
        assert not m.peer_span_fits(inside, at(.244), at(.1), packet_raster=watch.acquired_raster)
    # A packet too long for the answer gap must not cross the next burst.
    assert not m.peer_span_fits(answer, at(.798), at(.1), packet_raster=watch.acquired_raster)
    # Advancing capture does not replace the last acquired raster with a guess.
    rx.finish_peer_watch(watch, watch.clock.next_due)
    assert watch.acquired_raster == (onset, cycle)
    rx.sync_peer_watch(None)
    # Rule 1 / K4MSU-40 12-17: ending the negotiation's authority
    # still leaves a passive reader beside the outstanding word clock.
    assert rx.peer_watch is not None and rx.peer_watch.passive
    assert rx.peer_watch.generation < 0 and rx.peer_watch.onset == phase.onset
    assert rx.clock.expects == Expect.WORD
    rx.sync_peer_watch(None, receiving=True)
    assert rx.peer_watch is None


@pytest.mark.parametrize('invalid', ['weak', 'unexpected', 'empty', 'off-slot', 'stale-watch'])
def test_unacquired_or_stale_packet_does_not_replace_the_protected_raster(invalid):
    m, _, rx, _ = setup_request()
    key_request(m, rx)
    watch = rx.peer_watch
    raster = watch.acquired_raster
    obs = replace(recorded_packets()[1], kind=Kind.LONG, frame=None,
                  provisional=True, placed=False, weak=invalid == 'weak',
                  unexpected=invalid == 'unexpected', lattice=0 if invalid == 'empty' else .7,
                  stream_sample=watch.clock.next_due + (at(.2) if invalid == 'off-slot' else 0))
    with rx.scoped_clock(watch.clock, watch_generation=watch.generation - (invalid == 'stale-watch')):
        rx._emit(obs, [])
    assert watch.acquired_raster == raster


def crossing(monkeypatch, wave, *, deaf=False, then=(), **options):
    """The recorded c0 and our request, then `wave` in the peer's next slot and
    each `then` (seconds after it, wave) on a channel as noisy as the recording."""
    onset, recorded = recorded_start()
    packet_at = onset + at(1.25)
    floor = np.std(recorded[onset + at(.86):onset + at(.92)])
    last = max([0, *(seconds for seconds, _ in then)])
    audio = floor * np.random.default_rng(3).standard_normal(packet_at + at(last + 3.75 + .9))
    audio[:packet_at] = recorded[:packet_at]
    for seconds, burst in ((0, wave), *then):
        audio[packet_at + at(seconds):packet_at + at(seconds) + len(burst)] += burst
    if deaf:
        # Our receiver hears nothing under our own body, nor for 50 ms after it.
        ours = slice(onset + at(.926), onset + at(.926 + .798 + .050))
        audio[ours] = floor * np.random.default_rng(4).standard_normal(ours.stop - ours.start)
    tx = replay(monkeypatch, audio, onset, queued=True, **options)
    keys = [e for e in tx.p4_probe.link_events if e['event'] == 'Keyed']
    assert (keys[0]['kind'], keys[0]['status']) == (Kind.BODY, 0x40) and keys[0]['at'] < packet_at
    return tx, packet_at, keys[1:]


# Protection can veto +3.400, but cannot invent the old +5.900 answer.
# The next valid long answer is +7.150 on the incumbent's 3.750 s grid.
QUIET = [(7.2, np.zeros(1))]  # room for the next valid answer


def band_noise(seconds):
    """A burst no reader knows: flat 600-2400 Hz noise at the recorded peer's level."""
    onset, recorded = recorded_start()
    spectrum = np.fft.rfft(np.random.default_rng(1203).standard_normal(at(seconds)))
    hz = np.fft.rfftfreq(at(seconds), 1 / FS)
    spectrum[(hz < 600) | (hz > 2400)] = 0
    wave = np.fft.irfft(spectrum, at(seconds))
    return wave * np.std(recorded[onset + at(.1):onset + at(.7)]) / np.std(wave)


def unread_long(kind):
    wave = (p4chirp.entry_packet if kind == 'chirp' else p4longtx.long_packet)(b'continued peer\r', 0x01)
    # The header and the burst's energy stay; its coded body cannot check.
    wave[at(.9):] = np.roll(wave[at(.9):], 7777)
    return wave


LONG_CROSSINGS = {
    'robust-sl2': lambda: p4robustlongtx.robust_long(b'continued peer\r', 0x01, 2),
    'robust-sl3': lambda: p4robustlongtx.robust_long(b'continued peer\r', 0x01, 3),
    'robust-sl4': lambda: p4robustlongtx.robust_long(b'continued peer\r', 0x01, 4),
    'normal-unread': lambda: unread_long('normal'),
    'chirp-unread': lambda: unread_long('chirp'),
    'unknown': lambda: band_noise(3.3),
}


@pytest.mark.parametrize('kind', LONG_CROSSINGS)
def test_any_long_burst_is_left_whole_until_its_grid_is_known(monkeypatch, kind):
    wave = LONG_CROSSINGS[kind]()
    tx, packet_at, keys = crossing(monkeypatch, wave, then=QUIET)
    assert not [e for e in keys if e['at'] < packet_at + len(wave)]
    frames = [h for h in tx.p4_probe.heard if h['kind'] == Kind.LONG and h.get('crc_ok')]
    if kind in ('robust-sl4', 'unknown'):
        # No acquired head resolves the interior onsets. The former +7.150
        # answer satisfied only the oldest hypothesis, so now it must wait.
        assert not frames
        assert_uncertain_grid_waits(tx, keys)
        return
    answer = keys[0]
    if kind in ('robust-sl2', 'robust-sl3'):
        # Heard to run on, the slot gets its long reads: the packet checks.
        assert frames and frames[0]['status'] == 1
        assert bytes.fromhex(frames[0]['data']).startswith(b'continued peer\r')
        # Answered off the X27 register our request left standing (S2 29.960).
        assert (answer['kind'], answer['word'], answer['state']) == (Kind.WORD, 'V27', State.IRS_ANSWER)
        assert answer['at'] == pytest.approx(packet_at + at(3.400), abs=at(.002))
    else:
        # Training/header acquisition can locate an unread body's onset, and
        # the request is keyed in the slot that burst is owed.
        assert not frames
        assert (answer['kind'], answer['word'], answer['state']) == (Kind.WORD, 'Y27', State.IRS_BREAKIN)
        assert answer['at'] == pytest.approx(packet_at + at(3.400), abs=at(.002))


def test_an_empty_slot_keeps_the_short_answer_grid(monkeypatch):
    tx, packet_at, keys = crossing(monkeypatch, np.zeros(0))
    assert [e['word'] for e in keys[:3]] == ['Y27'] * 3
    for n, key in enumerate(keys[:3]):
        assert key['at'] == pytest.approx(packet_at + n * at(1.25) + at(.926), abs=at(.002))
    extents = [e for e in tx.sessrx.p4.live_events if e['event'] == 'peer extent']
    assert len(extents) >= 3 and all(e['reason'] == 'empty' for e in extents)


def extent(wave, *, peer=1., floor=.1, seed=5):
    """One checked short at `peer` over a `floor`, then `wave` in the watched slot."""
    m, _, rx, _ = setup_request()
    key_request(m, rx)
    rx.emissions.clear()  # the unit asks about the capture, not our own body over it
    watch = rx.peer_watch
    checked, slot = watch.onset, watch.clock.next_due
    origin = checked - at(.05)
    audio = floor * np.random.default_rng(seed).standard_normal(at(.05 + 1.25 + 3.75))
    burst = band_noise(.84)
    audio[at(.05):at(.05) + len(burst)] += peer * burst / np.std(burst)
    audio[slot - origin:slot - origin + len(wave)] += peer * wave / (np.std(wave) or 1)
    return rx, watch, slot, rx.hear_peer_extent(watch, audio[:slot - origin + at(.905)], origin)


@pytest.mark.parametrize('seconds, on', [(3.3, True), (1.5, True), (.83, True), (.2, True), (0, False)])
def test_only_a_slot_with_no_energy_anywhere_proves_off(seconds, on):
    rx, watch, slot, heard = extent(band_noise(seconds) if seconds else np.zeros(1))
    assert heard is on
    assert watch.heard_on == (slot if on else None)
    assert watch.acquired_raster == ((slot, at(3.75)) if on else (watch.onset, at(1.25)))
    assert watch.clock.cycle_s == (3.75 if on else 1.25)
    # An on keeps its one reading. An off is asked again until its whole cycle is heard.
    assert rx.hear_peer_extent(watch, np.zeros(1), 0, slot) is True


@pytest.mark.parametrize('start, seconds', [(.50, .39), (.10, .70), (.845, .045), (.06, .83)])
def test_energy_resuming_anywhere_in_the_slot_vetoes_off(start, seconds):
    assert extent(faded(band_noise(3.3), start, seconds))[3] is True


def test_heard_extent_holds_at_the_flight_margin():
    # VE3KPG 1203 on 80 m: the peer's bursts stood 3.5 dB over the channel in
    # the modem's band. A burst never reads as off there. An empty slot reads
    # as off most of the time; the rest costs answer slots, not a collision.
    wideband = (FS / 2 / 1800 / (10 ** .35 - 1)) ** .5
    for seed in range(40):
        assert extent(band_noise(3.3), floor=wideband, seed=seed)[3] is True
        assert extent(faded(band_noise(3.3), .5, .39), floor=wideband, seed=seed)[3] is True
    empty = [extent(np.zeros(1), floor=wideband, seed=seed)[3] for seed in range(40)]
    assert sum(heard is False for heard in empty) >= 30


def test_what_the_capture_cannot_show_is_on_for_that_slot():
    # The peer does not stand clear of the channel, or no checked packet is captured.
    assert extent(np.zeros(1), peer=.01)[3] is True
    m, _, rx, _ = setup_request()
    key_request(m, rx)
    watch = rx.peer_watch
    slot = watch.clock.next_due
    late = np.random.default_rng(5).standard_normal(at(.9))
    assert rx.hear_peer_extent(watch, late, slot - at(.02)) is True
    # Rule 1, WS8EOC 12-15 15:41Z 24.437: unheard long predictions
    # retain a read horizon without claiming a measured protective span.
    assert (watch.acquired_raster, watch.heard_on) == ((watch.onset, at(1.25)), None)
    # Rule 1: absent a measured head, reading keeps the conservative long
    # hypothesis. This read-horizon policy has no stock tape.
    rx.finish_peer_watch(watch, slot)
    assert (watch.clock.next_due, watch.clock.cycle_s) == (slot + at(3.75), 3.75)


def test_breakin_retries_on_the_answer_raster():
    m, _, rx, request = setup_request()
    key_request(m, rx)
    phase = m.peer_phase
    now = phase.onset + at(1.25 + .8)
    assert m.breakin_due(now) == phase.onset + at(1.25 + .926)
    # A long heard in the next slot, checked or not, moves the retry to its end.
    long_at = phase.onset + at(1.25) + 37
    m.answer_raster = m.heard = lambda: (long_at, at(3.75))
    assert m.breakin_due(now) == long_at + at(3.400)
    assert m.breakin_due(long_at + at(3.5)) == long_at + at(3.75 + 3.400)
    assert not m.peer_span_fits(replace(request, stream_sample=long_at + at(.926)), at(.244), at(.04))
    assert m.peer_span_fits(replace(request, stream_sample=long_at + at(3.400)), at(.244), at(.04))
    # A short heard there keeps the short grid on its measured onset.
    m.answer_raster = m.heard = lambda: (long_at, at(1.25))
    assert m.breakin_due(now) == long_at + at(.926)
    # A hold can veto a slot but cannot restore a different answer grid.
    m.answer_raster = lambda: (long_at, at(3.75))
    m.heard = lambda: (long_at, at(3.75), True)
    assert m.breakin_due(now) == long_at + at(3.400)
    assert m.breakin_due(long_at + at(3.5)) == long_at + at(3.75 + 3.4)
    assert not m.peer_span_fits(replace(request, stream_sample=long_at + at(2.176)), at(.244), at(.04))
    assert m.peer_span_fits(replace(request, stream_sample=long_at + at(3.75 + .926)), at(.244), at(.04))


@pytest.mark.parametrize('kind', ['normal-unread', 'robust-sl3', 'unknown'])
def test_a_long_whose_head_our_own_body_covered_is_still_left_whole(monkeypatch, kind):
    # On the air the request body hides the first 475 ms of the crossing burst.
    wave = LONG_CROSSINGS[kind]()
    tx, packet_at, keys = crossing(monkeypatch, wave, deaf=True, then=QUIET)
    assert not [e for e in keys if e['at'] < packet_at + len(wave)]
    # The covered head leaves several candidate grids; silence cannot select
    # the oldest of them to permit the former +7.150 answer.
    assert_uncertain_grid_waits(tx, keys)
    extent = next(e for e in tx.sessrx.p4.live_events if e['event'] == 'peer extent')
    assert extent['runs_on']


def test_a_short_whose_head_our_own_body_covered_cannot_be_proven_ended(monkeypatch):
    # No reader can read a short whose head we covered, so it stays on for its
    # slot and is answered at the long slot: slots lost, nothing keyed over.
    _, packet_at, keys = crossing(monkeypatch, band_noise(.8), deaf=True)
    assert (keys[0]['kind'], keys[0]['word']) == (Kind.WORD, 'Y27')
    assert keys[0]['at'] == pytest.approx(packet_at + at(3.400), abs=at(.002))


def faded(wave, start=.83, seconds=.06):
    wave = wave.copy()
    wave[at(start):at(start + seconds)] = 0
    return wave


@pytest.mark.parametrize('kind', ['unknown', 'robust-sl3'])
@pytest.mark.parametrize('fade', [.03, .06])
def test_a_fade_across_the_answer_gap_does_not_prove_a_long_burst_ended(monkeypatch, kind, fade):
    wave = faded(LONG_CROSSINGS[kind](), .875 - fade, fade)
    tx, packet_at, keys = crossing(monkeypatch, wave, then=QUIET)
    assert not [e for e in keys if e['at'] < packet_at + len(wave)]
    if kind == 'unknown':
        assert_uncertain_grid_waits(tx, keys)
        return
    assert keys[0]['at'] == pytest.approx(packet_at + at(3.400), abs=at(.002))


def test_a_long_prekey_lead_cannot_admit_a_key_ahead_of_the_reading(monkeypatch):
    wave = band_noise(3.3)
    _, packet_at, keys = crossing(monkeypatch, wave, settle=.074)
    assert not [e for e in keys if e['at'] < packet_at + len(wave)]


def test_an_acquired_short_after_a_checked_long_is_answered_on_the_short_grid():
    m, _, rx, request = setup_request()
    key_request(m, rx)
    long = replace(m.peer_phase, kind=Kind.LONG, cycle=at(3.75))
    m.peer_phase = long
    short_at = long.onset + at(3.75)
    m.answer_raster = m.heard = lambda: (short_at, at(1.25))
    for slot in range(3):
        due = short_at + at(.926 + 1.25 * slot)
        assert m.breakin_due(due - m.lead - at(.05)) == due
        assert m.peer_span_fits(replace(request, kind=Kind.WORD, word='Y27', stream_sample=due),
                                at(.244), at(.04))


def test_empty_slots_do_not_invent_a_short_grid_after_a_heard_long(monkeypatch):
    # Silence clears protection, not the incumbent's established answer grid.
    _, packet_at, keys = crossing(monkeypatch, band_noise(.8), then=[(5.0, np.zeros(1))])
    assert not [e for e in keys if e['at'] < packet_at + at(.9)]
    assert [round((e['at'] - packet_at) / FS, 2) for e in keys[:3]] == [3.4, 7.15]


def inside(keys, start, wave):
    return [round((e['at'] - start) / FS, 3) for e in keys if start <= e['at'] < start + len(wave)]


@pytest.mark.parametrize('deaf', [True, False])
@pytest.mark.parametrize('start, seconds', [(.50, .39), (.60, .25), (.80, .065), (.45, .40)])
def test_a_long_that_fades_and_resumes_is_never_an_empty_slot(monkeypatch, deaf, start, seconds):
    # Single fades of 65 to 400 ms are ordinary HF. Energy anywhere in what
    # was heard of the slot, up to the key's own capture, vetoes "off".
    wave = faded(band_noise(3.3), start, seconds)
    _, packet_at, keys = crossing(monkeypatch, wave, deaf=deaf)
    assert not inside(keys, packet_at, wave)


@pytest.mark.parametrize('kind', ['robust-sl2', 'robust-sl3', 'robust-sl4', 'normal', 'chirp'])
@pytest.mark.parametrize('start, seconds', [(.83, .07), (.80, .10), (.70, .20), (.35, .50)])
def test_no_unchecked_short_reading_of_a_long_admits_a_key(monkeypatch, kind, start, seconds):
    # A valid SL3 or a faded long can place as a short and read a header or a
    # value without a CRC. Only a checked short is a short.
    render = dict(normal=lambda: p4longtx.long_packet(b'continued peer\r', 0x01),
                  chirp=lambda: p4chirp.entry_packet(b'continued peer\r', 0x01))
    wave = faded(render.get(kind, LONG_CROSSINGS.get(kind))(), start, seconds)
    _, packet_at, keys = crossing(monkeypatch, wave)
    assert not inside(keys, packet_at, wave)


@pytest.mark.parametrize('later', [1.25, 2.5])
@pytest.mark.parametrize('short', ['normal', 'unread'])
def test_a_slot_held_on_still_watches_the_onsets_inside_it(monkeypatch, later, short):
    # A covered short reads as on. The long that starts a slot or two later is
    # a new burst: it is left whole and answered at its own long slot.
    long = p4robustlongtx.robust_long(b'continued peer\r', 0x01, 3)
    wave = normal_packet(False) if short == 'normal' else band_noise(.8)
    _, packet_at, keys = crossing(monkeypatch, wave, deaf=True,
                                  then=[(later, long), (later + 7.2, np.zeros(1))])
    long_at = packet_at + at(later)
    assert not inside(keys, long_at, long)
    answers = [e for e in keys if e['at'] >= long_at + len(long)]
    assert len(answers) >= 2
    # The masked short's conservative long hold is not this later long's
    # onset. Retaining that old grid produced off-grid +5.900/+9.650 replies.
    for answer in answers:
        assert (answer['kind'], answer['word']) == (Kind.WORD, 'Y27')
        slot = round((answer['at'] - long_at - at(3.400)) / at(3.75))
        assert slot >= 0
        assert answer['at'] == pytest.approx(long_at + at(3.400 + slot * 3.75), abs=at(.002))


def test_a_quiet_approach_without_a_heard_burst_keeps_the_answer_grid():
    m, _, rx, _ = setup_request()
    key_request(m, rx)
    watch = rx.peer_watch
    # A continuing hold may be required when capture has not reached a slot.
    # Quiet before it cannot turn that missing reading into a new long onset.
    onset = watch.clock.next_due
    raster = onset, at(3.75)
    watch.answer_raster = watch.acquired_raster = raster
    watch.heard_on = onset
    watch.reference = (1., .01)
    later = onset + at(1.25)
    audio = .1 * np.random.default_rng(5).standard_normal(at(.4))
    assert rx.hear_peer_extent(watch, audio, later - at(.4), later)
    assert watch.answer_raster == raster


@pytest.mark.parametrize('kind', [Kind.NORMAL, Kind.SHORT])
def test_an_unchecked_short_reading_leaves_the_slot_on(kind):
    # Header B without a CRC, or a robust value under an unread header, over a
    # burst whose answer gap a fade emptied: nothing here establishes a short.
    m, _, rx, _ = setup_request()
    key_request(m, rx)
    rx.emissions.clear()
    watch = rx.peer_watch
    slot = watch.clock.next_due
    origin = watch.onset - at(.05)
    audio = .1 * np.random.default_rng(5).standard_normal(at(.05 + 1.25 + 3.75))
    for start, seconds in ((watch.onset, .84), (slot, .84), (slot + at(.90), 2.4)):
        burst = band_noise(seconds)
        audio[start - origin:start - origin + len(burst)] += burst / np.std(burst)
    obs = replace(recorded_packets()[1], kind=kind, stream_sample=slot, frame=None, placed=True,
                  lattice=.7, **(dict(header='?', value=12, walsh_peak=64) if kind == Kind.SHORT else {}))
    with rx.scoped_clock(watch.clock, watch_generation=watch.generation):
        rx._emit(obs, [])
    assert watch.acquired_raster == (watch.onset, at(1.25))
    assert rx.hear_peer_extent(watch, audio[:slot - origin + at(.901)], origin) is True
    assert watch.acquired_raster == (slot, at(3.75)) and watch.clock.cycle_s == 3.75


@pytest.mark.parametrize('later', [1.25, 2.5])
@pytest.mark.parametrize('qrm', [.03, .06, .12])
def test_interference_before_a_long_cannot_pass_it_off_as_the_burst_already_held(monkeypatch, later, qrm):
    # Our request masks a short's head; 30 to 120 ms of interference then runs
    # into an SL3 long 19 dB over the channel. Nothing about the approach may
    # shorten what that onset protects.
    long = p4robustlongtx.robust_long(b'continued peer\r', 0x01, 3)
    _, packet_at, keys = crossing(monkeypatch, band_noise(.8), deaf=True,
                                  then=[(later - qrm, band_noise(qrm)), (later, long)])
    assert not inside(keys, packet_at + at(later), long)


@pytest.mark.parametrize('held_offset', [0, 1.25, 2.5])
def test_protection_cannot_move_the_incumbents_long_answer_grid(held_offset):
    m, _, rx, _ = setup_request()
    key_request(m, rx)
    onset = m.peer_phase.onset + at(1.25)
    m.answer_raster = lambda: (onset, at(3.75))
    m.heard = lambda: (onset + at(held_offset), at(3.75), True)
    # Protection may veto 3.400, but the next answer is 7.150, never 5.900.
    assert m.breakin_due(onset + at(.8)) == onset + at(3.4)
    assert m.breakin_due(onset + at(3.5)) == onset + at(7.15)
    assert m.breakin_due(onset + at(7.2)) == onset + at(10.9)


def test_unacquired_crossing_waits_while_latest_onset_grids_disagree(monkeypatch):
    tx, _, keys = crossing(monkeypatch, band_noise(3.3), then=[(7.2, np.zeros(1))])
    assert_uncertain_grid_waits(tx, keys)


@pytest.mark.parametrize('crossed', [False, True], ids=['ordinary', 'recovered'])
def test_repeated_unacquired_longs_keep_the_ordinary_answers(monkeypatch, crossed):
    # A checked long establishes the SCS 3.750 s cycle. Its next three
    # audible but unacquired repeats must each get the held ACK/NAK. They run
    # backwards: a packet's level and band, with no header to acquire.
    onset, recorded = recorded_start()
    long_at = onset + at(1.25)
    floor = np.std(recorded[onset + at(.86):onset + at(.92)])
    audio = floor * np.random.default_rng(3).standard_normal(long_at + at(4 * 3.75))
    audio[:long_at] = recorded[:long_at]
    for n in range(4):
        wave = normal_packet(True) if n == 0 else LONG_CROSSINGS['robust-sl4']()[::-1]
        start = long_at + at(n * 3.75)
        audio[start:start + len(wave)] += wave
    tx = replay(monkeypatch, audio, onset, queued=crossed)
    keys = [e for e in tx.p4_probe.link_events if e['event'] == 'Keyed' and e['at'] > long_at]
    assert len(keys) == 4
    # The checked long draws the word other than the register: X27 after our V27 to the c0,
    # V27 after a request (S2 29.960). Each unread repeat keys that word again (mon 3946.367).
    word = 'V27' if crossed else 'X27'
    assert [(e['kind'], e['word'], e['state']) for e in keys] == [
        (Kind.WORD, word, State.IRS_ANSWER)] * 4
    for n, key in enumerate(keys):
        assert key['at'] == pytest.approx(long_at + at(n * 3.75 + 3.4), abs=at(.002))


def test_ordinary_long_does_not_open_a_crossing_watch():
    m, _ = machine(role='irs', data='long', prekey_lead=.025, **STOCK)
    rx = P4Receiver(FS, admitted=True, breakin=True)
    packet = replace(recorded_packets()[0], kind=Kind.LONG)
    hear(m, rx, packet)
    assert m.peer_phase.kind == Kind.LONG
    assert m.peer_watch is None


def assert_long_answer_grid(keys, onset):
    assert keys
    for key in keys:
        slot = round((key['at'] - onset - at(3.400)) / at(3.750))
        assert slot >= 0
        assert key['at'] == pytest.approx(onset + at(3.400 + slot * 3.750), abs=at(.035))


def assert_uncertain_grid_waits(tx, keys):
    """Disjoint onset hypotheses cost all answer slots until a head resolves them."""
    assert not keys
    extents = [e for e in tx.sessrx.p4.live_events if e['event'] == 'peer extent']
    candidates = extents[-1]['answer_candidates']
    assert len({head % cycle for head, cycle in candidates}) > 1
    assert any(e['event'] == 'Refused' and e['at'] >= max(head for head, _ in candidates)+at(3.365)
               for e in tx.p4_probe.link_events)


@pytest.mark.parametrize('heard', [False, True], ids=['checked-watch', 'heard-long'])
def test_crossing_admission_rejects_every_off_grid_proposal(heard):
    m, _, rx, request = setup_request()
    key_request(m, rx)
    onset = m.peer_phase.onset + at(1.25)
    if heard:
        m.answer_raster = lambda: (onset, at(3.75))
    else:
        # Admission also owns the interval before receiver synchronization.
        m.peer_watch = replace(m.peer_watch, onset=onset, cycle=at(3.75))
    # Sweep the entire keying interval, including each tolerance boundary.
    for offset in [*range(at(2.0), at(15.), at(.010)),
                   *(at(3.4 + slot * 3.75) + delta
                     for slot in range(3) for delta in (-1681, -1680, 1680, 1681))]:
        proposal = replace(request, kind=Kind.WORD, word='Y27', payload=b'',
                           stream_sample=onset + offset)
        m._next = proposal
        slot = round((offset - at(3.4)) / at(3.75))
        expected = slot >= 0 and abs(offset - at(3.4 + slot * 3.75)) <= at(.035)
        assert m.can_key(proposal) is expected


def test_ordinary_admission_never_consults_the_crossing_grid():
    m, _ = machine(role='irs', data='long', prekey_lead=.025, **STOCK)
    rx = P4Receiver(FS, admitted=True, breakin=True)
    packet = recorded_packets()[0]
    hear(m, rx, packet)
    proposal = m.decide(packet.stream_sample + at(.926) - m.lead)
    assert proposal is not None and m.peer_watch is None
    def crossing_grid():
        pytest.fail('ordinary answer consulted crossing admission')
    m.answer_raster = crossing_grid
    assert m.can_key(proposal)


@pytest.mark.parametrize('kind', [Kind.NORMAL, Kind.SHORT, Kind.LONG, Kind.CHIRP])
@pytest.mark.parametrize('stale', [False, True])
def test_latest_burst_owns_the_grid_even_when_an_older_read_finishes_last(kind, stale):
    m, _, rx, request = setup_request()
    key_request(m, rx)
    watch = rx.peer_watch
    older = watch.clock.next_due
    latest = older + at(1.25)
    watch.clock.next_due = latest
    with rx.scoped_clock(watch.clock, watch_generation=watch.generation):
        rx._protect_peer_packet(latest, kind, checked=True)
    cycle = at(3.75 if kind in (Kind.LONG, Kind.CHIRP) else 1.25)
    expected = latest, cycle
    assert watch.answer_raster == expected
    if stale:
        watch.clock.next_due = older
        # A quiet slot may already have cleared physical protection. That
        # cannot let an old decoder completion restore its answer grid.
        watch.acquired_raster = watch.onset, at(1.25)
        with rx.scoped_clock(watch.clock, watch_generation=watch.generation):
            rx._protect_peer_packet(older, Kind.LONG, checked=True)
    assert watch.answer_raster == expected
    assert watch.answer_candidates == (expected,)
    m.answer_raster = lambda: watch.answer_raster
    m.answer_candidates = lambda: watch.answer_candidates
    assert m.breakin_due(latest+at(.8)) == latest+at(3.4 if cycle == at(3.75) else .926)
    if cycle == at(3.75):
        proposal = replace(request, kind=Kind.WORD, word='Y27', stream_sample=latest+at(.5))
        m._next = proposal
        assert not m.can_key(proposal)


@pytest.mark.parametrize('delta', [.040, .070, .071, 1.25, 2.5, 3.75])
def test_uncertain_latest_onset_requires_every_candidate_grid(delta):
    m, _, rx, request = setup_request()
    key_request(m, rx)
    onset = rx.peer_watch.clock.next_due
    candidates = ((onset, at(3.75)), (onset+at(delta), at(3.75)))
    m.answer_raster = lambda: candidates[-1]
    m.answer_candidates = lambda: candidates
    now = onset+at(delta+.8)
    due = m.breakin_due(now)
    proposal = replace(request, kind=Kind.WORD, word='Y27', stream_sample=due)
    m._next = proposal
    compatible = delta <= .070 or delta == 3.75
    assert m.can_key(proposal) is compatible
    if compatible:
        assert_long_answer_grid([{'at': due}], candidates[0][0])
        assert_long_answer_grid([{'at': due}], candidates[1][0])
    # An old grid by itself never authorizes a key under uncertainty.
    for offset in range(at(3.3), at(11.), at(.010)):
        proposal = replace(proposal, stream_sample=onset+offset)
        m._next = proposal
        expected = all(m._in_answer_slot(proposal.stream_sample,
                       replace(proposal, kind=Kind.LONG, stream_sample=head), repeated=True, keyed=True)
                       for head, _ in candidates)
        assert m.can_key(proposal) is expected


@pytest.mark.parametrize('kind', [Kind.LONG, Kind.CHIRP])
def test_late_acquisition_cannot_reintroduce_an_ended_bursts_grid(kind):
    m, _, rx, request = setup_request()
    key_request(m, rx)
    watch = rx.peer_watch
    older = watch.clock.next_due
    latest = older+at(5.0)  # beyond the older long's full physical span
    watch.acquired_raster = watch.answer_raster = latest, at(3.75)
    watch.answer_candidates = (watch.answer_raster,)
    watch.heard_on = latest
    # A delayed acquisition can explain the earlier burst, but that burst
    # ended before the newer energy and cannot be the latest onset anymore.
    with rx.scoped_clock(watch.clock, watch_generation=watch.generation):
        rx._protect_peer_packet(older, kind, checked=True)
    m.answer_raster = lambda: watch.answer_raster
    m.answer_candidates = lambda: watch.answer_candidates
    due = latest+at(3.4)
    proposal = replace(request, kind=Kind.WORD, word='Y27', stream_sample=due)
    m._next = proposal
    assert m.breakin_due(latest+at(.8)) == due
    assert m.can_key(proposal)


def test_reviewed_masked_sl3_dropout_waits_for_grid_certainty(monkeypatch):
    wave = faded(LONG_CROSSINGS['robust-sl3'](), .890, .230)
    tx, _, keys = crossing(monkeypatch, wave, deaf=True, then=[(11., np.zeros(1))])
    assert_uncertain_grid_waits(tx, keys)


@pytest.mark.parametrize('later', [1.25, 2.5])
@pytest.mark.parametrize('kind', ['robust-sl2', 'robust-sl3', 'robust-sl4'])
def test_reviewed_200ms_interference_before_later_long(monkeypatch, later, kind):
    wave = LONG_CROSSINGS[kind]()
    _, onset, keys = crossing(monkeypatch, band_noise(.8), deaf=True,
        then=[(later - .200, band_noise(.200)), (later, wave),
              (later + 11., np.zeros(1))])
    assert_long_answer_grid([key for key in keys if key['at'] >= onset + at(later)],
                            onset + at(later))


@pytest.mark.parametrize('position', [.15, .45, .70, .89, 1.05, 1.50, 2.50, 3.10])
@pytest.mark.parametrize('impairment', ['dropout', 'interference'])
@pytest.mark.parametrize('kind', [*LONG_CROSSINGS, 'normal', 'chirp'])
def test_crossing_key_grid_property_sweeps_channel_impairments(monkeypatch, position, impairment, kind):
    render = dict(LONG_CROSSINGS, normal=lambda: normal_packet(True),
                  chirp=lambda: p4chirp.entry_packet(b'continued peer\r', 0x01))
    wave = render[kind]()
    if impairment == 'dropout':
        tx, onset, keys = crossing(monkeypatch, faded(wave, position, .230), deaf=True,
                                  then=[(11., np.zeros(1))])
    else:
        later = 3.75
        tx, onset, keys = crossing(monkeypatch, band_noise(.8), deaf=True,
            then=[(later - position, band_noise(.200)), (later, wave),
                  (later + 11., np.zeros(1))])
        onset += at(later)
        keys = [key for key in keys if key['at'] >= onset]
        if kind == 'chirp-unread':
            # The chirp's header places it: its own answer slot is keyed.
            assert keys and keys[0]['at'] == pytest.approx(onset + at(3.400), abs=at(.002))
    if keys:
        assert_long_answer_grid(keys, onset)
    else:
        assert_uncertain_grid_waits(tx, keys)


def test_recovery_retires_the_crossing_watch():
    m, _, rx, _ = setup_request()
    key_request(m, rx)
    m._recover_peer_turn()
    assert m.state == State.IRS_ANSWER
    assert m.peer_watch is None


@pytest.mark.parametrize('kind, count, normalize', [
    ('unknown', 3, False), ('robust-sl4', 3, True),
    ('robust-sl4', 4, False), ('unknown', 4, False),
], ids=['reviewer1-noise', 'reviewer1-sl4', 'reviewer2-sl4', 'reviewer2-noise'])
def test_reviewers_repeated_longs_after_short_recovery(monkeypatch, kind, count, normalize):
    # Exact reviewer replay construction: c0/request, crossing checked 0x41,
    # then three or four unacquired longs on the SCS 3.750 s cycle.
    onset, recorded = recorded_start()
    start = onset + at(2.5)
    wave = LONG_CROSSINGS[kind]()
    if normalize:
        wave *= np.std(band_noise(3.3)) / np.std(wave)
    floor = np.std(recorded[onset + at(.86):onset + at(.92)])
    audio = floor * np.random.default_rng(3).standard_normal(start + at(count * 3.75 + 3.4))
    audio[:start] = recorded[:start]
    for n in range(count):
        p = start + at(n * 3.75)
        audio[p:p + len(wave)] += wave
    tx = replay(monkeypatch, audio, onset, queued=True)
    keys = [e for e in tx.p4_probe.link_events if e['event'] == 'Keyed' and e['at'] > start]
    words = [e for e in keys if e['kind'] == Kind.WORD]
    requests = [e for e in keys if e['kind'] != Kind.WORD]
    # The 0x41 offer is never acked: it draws the request, in every slot we
    # own until a packet that does not offer is read (k0003 1458.161, S2
    # 108.380; k0003 1533.338, 1535.188, 1537.038).
    assert requests
    assert all((e['kind'], e['status'], e['state']) ==
               (Kind.BODY, 0x40, State.IRS_BREAKIN) for e in requests)
    slots = [e['at'] for e in requests]
    assert slots[0] == pytest.approx(onset + at(3.427), abs=at(.002))
    assert all(b - a == pytest.approx(at(1.25), abs=at(.002)) for a, b in zip(slots, slots[1:]))
    if normalize:
        # Class B / rule 3, WS8EOC-80 12-17 14:14:47Z: the first
        # long retires the crossing watch; its copies retain taking V27.
        assert all(e['at'] < words[0]['at'] for e in requests)
        assert all(e['state'] == State.IRS_ANSWER for e in words)
        assert [key['word'] for key in words] == ['V27'] * len(words)
        assert len(words) == count + 1
        for n, key in enumerate(words):
            assert key['at'] == pytest.approx(start + at(3.4 + n * 3.75), abs=at(.002))
        assert not [e for e in tx.sessrx.p4.live_events
                    if e['event'] == 'peer extent' and e['at'] >= words[0]['at']]
    else:
        # Noise or a long too weak to read is no packet: the offer stands
        # and no slot goes empty.
        assert not words
        assert requests[-1]['at'] >= start + at(count * 3.75)
