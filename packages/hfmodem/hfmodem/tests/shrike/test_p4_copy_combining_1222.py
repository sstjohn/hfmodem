# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Repeated P4 longs, added copy to copy, on recorded flights.

Each run is one packet a gateway repeated because no copy of it read alone.
"""
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.core import wav
from hfmodem.shrike import p4combine, p4frame, p4longdecode, p4receiver, p4robustlongtx, p4robustrx
from hfmodem.shrike.p4receiver import Clock, Expect, Kind, P4Receiver, Registered
from hfmodem.shrike.p4observation import Observation
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_p4_long_decode_1111 import encoded

FS = 48000
CYCLE = 180000


def receive(flight, first, cfo, copies):
    """Each consecutive slot's frame, how many copies read it, and its job."""
    origin = first-FS
    path = require_input(OPERATOR_DATA / 'captures' / flight) / 'stream.wav'
    audio = wav.read(path, start=origin, stop=first+(copies-1)*CYCLE+round(3.4*FS))
    rx = P4Receiver(FS, admitted=True, cfo_hz=cfo, breakin=True)
    rx.enable_hold()
    for onset in first+CYCLE*np.arange(copies):
        rx.clock = Clock(Expect.PACKET, int(onset), .33, 3.75, cfo)
        start = int(onset)-round(.5*FS)

        def through(seconds):
            return audio[start-origin:int(onset)+round(seconds*FS)-origin]

        rx.read_partial(through(.845), start, deadline=int(onset)+round(.845*FS))
        rx.prepare_sf8(through(3.230), start)
        records = rx.read_window(through(3.300), start, whole=True)
        frame = next((r.observation.frame for r in records
                      if r.outcome != Registered.EXPIRED and r.observation.kind == Kind.LONG
                      and r.observation.frame is not None), None)
        event = next((e for e in reversed(rx.live_events) if e['event'] == 'long-engine'), {})
        yield frame, event.get('copies'), list(rx._long_jobs.values())[-1]
        rx.finish_cycle(int(onset))


FLIGHT_0348 = 'onair-20261220T034735220078Z-123a2368-f9c5-4379-8035-f4b7eedce2e1'
FLIGHT_0452 = 'onair-20261219T045229966234Z-a82fda02-8791-4481-9e00-dee81d4ccc59'
FLIGHT_1027 = 'onair-20261027T063407663476Z-3435ae7d-f8b1-4b34-b8ea-b1b8e916e6f1'
FLIGHT_0405 = 'onair-20261220T040552041056Z-bb054e8f-9997-4e7a-a177-6a2d8d4d3c75'


@pytest.mark.parametrize('flight, first, cfo, status, text, reads', [
    # VE3KPG-40 12-20 03:48Z, the SL4 trial at 63.515 that lost the link.
    (FLIGHT_0348, 3048707, 5.749, 0x61, b's Harmen,VA3OU/VE3EMA\rMTD Co', 2),
    # 12-19 04:52Z, c0 at SL4, first placed at 500.804.
    (FLIGHT_0452, 24038615, 1.837, 0x60, b'X\x02\xfap\xd6$W\x01_Te\x1a', 2),
])
def test_an_sf8_packet_reads_from_the_sum_of_two_copies(flight, first, cfo, status, text, reads):
    results = list(receive(flight, first, cfo, reads))
    assert [row[0] for row in results[:-1]] == [None]*(reads-1)
    frame, copies, _ = results[-1]
    assert copies == reads
    assert frame.status.byte == status and frame.data.startswith(text)


def test_an_sl6_long_reads_from_two_copies_without_the_full_domain():
    # VE3KPG-80 12-20 04:05Z: c3 at 1113.916 and 1117.666. The full
    # domain is 24 members, more than a slot can search.
    _, (frame, copies, job) = receive(FLIGHT_0405, 53467972, -.189, 2)
    assert copies == 2 and frame.status.byte == 0x63
    assert frame.data.startswith(b'\xb0\xbb\x13\x7f\xa2\xc9')
    assert job['search'] is None and len(job['trials'][0].search.members) == 1


def test_an_sf8_copy_is_read_at_its_own_symbol():
    # 04:52Z c3 at 452.054 and 455.804. The second despreads as well one whole
    # symbol early, at 7872 for 8000, and only its own start agrees with the first.
    results = list(receive(FLIGHT_0452, 21698615, 1.837, 2))
    assert [frame.status.byte for frame, _, _ in results] == [0x63]*2
    assert results[0][0].data == results[1][0].data


def test_the_header_settles_a_carrier_one_training_spacing_off():
    # This copy's trainings fit best 7.5 Hz high, where the one-member trial
    # and any sum the copy joined would be read with the wrong carrier.
    (frame, copies, job), = receive(FLIGHT_1027, 3888641, 1.018, 1)
    assert copies == 1 and job['search'] is None
    assert job['obs'].cfo_hz == pytest.approx(1.018, abs=.5)
    assert frame.status.byte == 0xc0


def test_the_full_domain_is_built_a_group_at_a_time_up_to_the_deadline(monkeypatch):
    g = p4longdecode.geometry(6)
    noise = p4longdecode.LongMember(g, np.random.default_rng(8).normal(0, 2, g.serialized_size))
    trial = p4combine.Trial((noise,))
    assert trial.advance(None).frame is None
    now, built = [0.], []
    monkeypatch.setattr(p4receiver, 'monotonic', lambda: now[0])

    def domain():
        for _ in range(4):
            now[0] += .030
            built.append(now[0])
            yield (noise,)

    rx = P4Receiver(FS, admitted=True, breakin=True)
    obs = Observation(Kind.LONG, FS, 0, FS, FS, 3.3, 0., .8, provisional=True, form='normal-long')
    job = rx._start_long((FS, 0., 'normal'), domain, obs,
                         trials=(trial,))
    rx._advance_long(job, deadline=.080, relaxed=True)
    assert built == pytest.approx([.030, .060, .090]) and job['search'] is None
    assert job['result'].state == 'incomplete'
    # A later read builds only what is left.
    rx._advance_long(job, deadline=5., relaxed=True)
    assert len(built) == 4 and len(job['search'].members) == 4


def rows(count, *, seed=1222):
    rng = np.random.default_rng(seed)
    body = np.exp(.5j*np.pi*rng.integers(0, 4, 348))
    return body, [body+rng.normal(0, 1, (348, 2)) @ (1, 1j) for _ in range(count)]


def short_text(level, *, seed=9):
    """The codewords and symbols of two packets of five characters and idle fill."""
    g = p4longdecode.geometry(level)
    rng = np.random.default_rng(seed)
    coded, fields = [], []
    for status in (0x61, 0x62):
        data = rng.bytes(5)+bytes(g.data_bytes-5)
        frame = p4frame.decode_field(p4frame.encode_field(data, p4frame.Status.from_byte(status)),
                                     data_bytes=g.data_bytes)
        word = p4longdecode.codeword(frame, g)
        pairs = (1-2.*word).reshape(-1, 2)
        field = np.empty(len(pairs), complex)
        field[p4robustrx._SYMBOL_ORDER] = pairs @ (1+1j, 1-1j)/2
        coded.append(word)
        fields.append(field)
    return g, coded, fields


def test_a_reread_replaces_its_own_copy():
    _, (a, b, better) = rows(3)
    copies = p4combine.Copies(FS)
    copies.add(p4combine.Copy(0, a))
    copies.add(p4combine.Copy(CYCLE, b))
    run = copies.add(p4combine.Copy(CYCLE+40, better))
    assert [copy.at for copy in run] == [0, CYCLE+40]
    # A late read of the first copy keeps the second for the next one.
    assert len(copies.add(p4combine.Copy(0, a))) == 1
    assert len(copies.add(p4combine.Copy(2*CYCLE, b))) == 3


@pytest.mark.parametrize('case', ['other text', 'off the raster', 'opens a packet', 'too old'])
def test_a_copy_of_something_else_is_left_out(case):
    _, (a, b) = rows(2)
    at = CYCLE
    if case == 'other text':
        b = rows(1, seed=7)[1][0]
    elif case == 'off the raster':
        at += FS//20
    elif case == 'too old':
        at *= p4combine.MAX_MISSED+2
    copies = p4combine.Copies(FS)
    copies.add(p4combine.Copy(0, a))
    run = copies.add(p4combine.Copy(at, b, opens=case == 'opens a packet'))
    assert len(run) == 1


def test_a_run_crosses_a_lost_slot_and_ends_at_eight_copies():
    _, fields = rows(11)
    copies = p4combine.Copies(FS)
    for k, field in enumerate(fields):
        if k == 1:
            continue
        run = copies.add(p4combine.Copy(k*CYCLE, field, opens=not k, level=3 if not k else None))
        assert len(run) == min(k if k else 1, p4combine.MAX_COPIES)
        assert p4combine.level(run) == (3 if run[0].at == 0 else None)


def test_a_packet_once_read_leaves_the_next_ones_sums():
    """Two packets with the same idle fill, the first copy of the second lost."""
    g, coded, fields = short_text(3)
    copies = p4combine.Copies(FS)

    def own(field):
        return lambda sl: p4robustrx.field_members(field, (sl,))

    for k in range(3):
        copies.add(p4combine.Copy(k*CYCLE, fields[0]), own(fields[0]))
    assert p4combine.likeness(*fields) > p4combine.SAME_PACKET
    copies.read(2*CYCLE, coded[0], g)
    assert len(copies.add(p4combine.Copy(3*CYCLE, fields[0]), own(fields[0]))) == 4
    assert len(copies.add(p4combine.Copy(4*CYCLE, fields[1]), own(fields[1]))) == 1
    assert len(copies.add(p4combine.Copy(5*CYCLE, fields[1]), own(fields[1]))) == 2


def test_a_repeat_after_a_faded_copy_keeps_the_read_packets_sums():
    g, coded, fields = short_text(3)
    noise = np.random.default_rng(2).normal(size=(348, 2)) @ (1, 1j)
    copies = p4combine.Copies(FS)
    copies.add(p4combine.Copy(0, fields[0]))
    copies.read(0, coded[0], g)
    for k, field, count in ((1, noise, 1), (2, fields[0], 2)):
        run = copies.add(p4combine.Copy(k*CYCLE, field),
                         lambda sl, field=field: p4robustrx.field_members(field, (sl,)))
        assert len(run) == count


def test_a_late_read_leaves_out_only_the_copies_up_to_it():
    g, coded, fields = short_text(3)
    copies = p4combine.Copies(FS)
    for k, field in enumerate((fields[0], fields[1])):
        copies.add(p4combine.Copy(k*CYCLE, field))
    copies.read(0, coded[0], g)
    run = copies.add(p4combine.Copy(2*CYCLE, fields[1]),
                     lambda sl: p4robustrx.field_members(fields[1], (sl,)))
    assert [copy.at for copy in run] == [CYCLE, 2*CYCLE]


@pytest.mark.parametrize('level, snr_db', [(2, -11.), (3, -8.), (4, -6.)])
def test_a_packet_whose_first_copy_was_lost_reads_as_soon_as_after_silence(level, snr_db):
    capacity = p4longdecode.geometry(level).data_bytes
    rng = np.random.default_rng(level)
    texts = [bytes(rng.integers(32, 126, capacity//5, dtype=np.uint8)) for _ in range(2)]
    rx = P4Receiver(FS, admitted=True, cfo_hz=0., breakin=True)
    rx.enable_hold()
    reads = []
    for slot in range(10):
        audio = rng.normal(0, np.sqrt(8/10**(snr_db/10)), round(3.9*FS))
        packet = int(slot > 5)
        if slot != 5:
            wave = p4robustlongtx.robust_long(texts[packet], 0x61+packet, level,
                                              repeat=slot > 0, fs=FS)
            wave = wave/np.sqrt(np.mean(wave**2))
            audio[FS//2:FS//2+len(wave)] += wave*(3 if slot == 4 else 1)
        onset = 2*FS+slot*CYCLE
        start = onset-FS//2
        rx.clock = Clock(Expect.PACKET, onset, .33, 3.75, 0.)
        rx.read_partial(audio[:FS//2+round(.845*FS)], start, deadline=onset+round(.845*FS))
        rx.prepare_sf8(audio[:FS//2+round(3.23*FS)], start)
        rx.read_window(audio[:FS//2+round(3.3*FS)], start, whole=True)
        frames = [job['obs'].frame for job in rx._long_jobs.values()
                  if job['obs'].frame and abs(job['obs'].stream_sample-onset) < FS//10]
        assert all(frame.data.startswith(texts[packet]) for frame in frames)
        if frames and packet:
            reads.append(slot-5)
            break
        rx.finish_cycle(onset)
    assert reads and reads[0] <= 4


def test_a_gap_inside_a_copy_drops_it_and_one_after_it_does_not():
    _, (a, _) = rows(2)
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx._long_run('sf16', p4combine.Copy(FS, a), None)
    rx.note_gap(FS+round(3.306*FS), FS+round(3.65*FS))
    rx.invalidate_long_phase()
    assert len(rx._long_copies['sf16'].rows) == 1
    rx.note_gap(2*FS, 2*FS+1)
    assert rx._long_copies['sf16'].rows == []


def test_a_sum_cannot_answer_with_another_packets_frame():
    """Packets that share idle fill correlate, so their sum can read as either."""
    g, _, coded, frame = encoded(5)
    clean = 8*(1-2.*coded)
    current = clean.copy()
    _, lo, hi = g.regions[1]
    current[lo:hi] = np.random.default_rng(3).normal(0, 8, hi-lo)
    def member(fields):
        return p4longdecode.LongMember(g, fields)
    assert p4combine.Trial((member(clean),)).advance(None).frame == frame
    result = p4combine.Trial((member(clean+current),), (member(current),), 2).advance(None)
    assert result.frame is None and result.state == 'unread'


@pytest.mark.parametrize('level, each_db', [(2, -10.), (5, -13.)])
def test_eight_weak_copies_read(level, each_db):
    """Each symbol's energy over noise in one copy; the sum has 9 dB more."""
    g = p4longdecode.geometry(level)
    rng = np.random.default_rng(level)
    mean = np.sqrt(2*10**(each_db/10))
    read = 0
    for _ in range(20):
        frame = p4frame.decode_field(p4frame.encode_field(
            rng.bytes(g.data_bytes), p4frame.Status(1)), data_bytes=g.data_bytes)
        coded = p4longdecode.codeword(frame, g)
        copies = 2*mean*(mean*(1-2.*coded)+rng.normal(size=(8, len(coded))))
        result = p4combine.Trial((p4longdecode.LongMember(g, copies.sum(0)),),
                                 (p4longdecode.LongMember(g, copies[-1]),), 8).advance(None)
        assert result.frame in (None, frame)
        read += result.frame is not None
    assert read >= 18


@pytest.mark.parametrize('level', range(2, 11))
@pytest.mark.parametrize('change', [1, 2, 3])
def test_a_changed_counter_is_another_packet(level, change):
    """The next packet with the same text and only its counter changed."""
    g = p4longdecode.geometry(level)
    data = np.random.default_rng(level).bytes(g.data_bytes)
    old, new = (p4longdecode.codeword(p4frame.decode_field(
        p4frame.encode_field(data, p4frame.Status.from_byte(status)), data_bytes=g.data_bytes), g)
        for status in (0x60, 0x60 ^ change))
    assert p4combine.supports(1-2.*new, new, g, p4combine.MAX_COPIES)
    assert not p4combine.supports(1-2.*new, old, g, p4combine.MAX_COPIES)


def test_a_copy_that_reads_alone_reads_when_its_sum_does_not():
    g, _, coded, frame = encoded(5)
    noise = np.random.default_rng(4).normal(0, 8, len(coded))
    single = (p4longdecode.LongMember(g, 8*(1-2.*coded)),)
    trials = (p4combine.Trial((p4longdecode.LongMember(g, noise),), single, 2),
              p4combine.Trial(single))
    obs = SimpleNamespace(sf8=False)
    assert P4Receiver._trial_members(trials) == single  # Repeat agreement never sees a sum.
    trial, result = P4Receiver._run_trials(dict(obs=obs, trials=trials), None)
    assert result.frame == frame and trial.copies == 1
    # Out of time in the first trial: it is the one to go on with.
    trials = p4combine.Trial(single, copies=2), p4combine.Trial(single)
    trial, result = P4Receiver._run_trials(dict(obs=obs, trials=trials), 0.)
    assert trial is trials[0] and result.state == 'incomplete' and not trial.search.done
    trial, result = P4Receiver._run_trials(dict(obs=obs, trials=trials), None)
    assert trial is trials[0] and result.frame == frame


def test_an_sf8_trial_starts_no_constituent_work_in_the_last_ten_ms():
    g, _, coded, frame = encoded(4)
    fields = 10*(1-2.*coded)+np.random.default_rng(6).normal(0, 4.5, len(coded))
    trials = p4combine.Trial((p4longdecode.LongMember(g, fields),)),
    entry = dict(obs=SimpleNamespace(sf8=True), trials=trials)
    trial, result = P4Receiver._run_trials(entry, monotonic()+.009)
    assert result.frame is None and trial.search.calls == 0 and not trial.search.done
    trial, result = P4Receiver._run_trials(entry, monotonic()+5)
    assert result.frame == frame


@pytest.mark.parametrize('name', ['RQ', 2, 3, 4])
def test_the_robust_header_names_the_level_and_the_field(name):
    steps = np.exp(1j*np.radians(p4robustlongtx.HEADER_STEPS[name]))
    rng = np.random.default_rng(5)
    field = np.exp(.5j*np.pi*rng.integers(0, 4, 352))
    received = np.r_[np.ones(2), steps, 1, field]
    header = p4robustrx.read_header(received+rng.normal(0, .3, (len(received), 2)) @ (1, 1j))
    assert header.clear and (header.name, header.start) == (name, 22)
    assert not p4robustrx.read_header(rng.normal(size=(368, 2)) @ (1, 1j)).clear


def idle_codeword(level, text, status=0x61):
    g = p4longdecode.geometry(level)
    return p4longdecode.codeword(p4frame.decode_field(p4frame.encode_field(
        text+bytes(g.data_bytes-len(text)), p4frame.Status.from_byte(status)),
        data_bytes=g.data_bytes), g)


def test_a_weak_copy_does_not_support_the_same_text_with_another_counter():
    # The 58 parity symbols of SL3 agree by .37 through chance and noise: over
    # the .32 that eight copies ask of a long region, and over half the best.
    g = p4longdecode.geometry(3)
    copy = (1-2.*idle_codeword(3, b'k', 0x62))*.5
    copy += np.random.default_rng(234).normal(size=len(copy))
    assert not p4combine.supports(copy, idle_codeword(3, b'k', 0x61), g, 8)


def test_a_clean_copy_does_not_support_another_short_text():
    # Idle fill gives the systematic bits and the first parity .9 and more, and
    # the second parity what the limit asks of a weak copy.
    g = p4longdecode.geometry(5)
    assert not p4combine.supports(1-2.*idle_codeword(5, b'ni', 0x62), idle_codeword(5, b'zt'), g, 8)
