# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import hashlib
import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.besra.burst import discovery, waveform, wire
from hfmodem.besra.burst.acquire import HeadingFinder, _Columns
from hfmodem.besra.burst.code import discovery_code, interleaver, stream_code
from hfmodem.besra.burst.demod import analytic
from hfmodem.besra.burst.formats import (BODY, CALL, CALL_SLOW, CARRIERS, SAMPLE_RATE, SYMBOL,
                                         format_at, format_ids, synced_ids)
from hfmodem.besra.burst.link import BurstLink
from hfmodem.besra.burst.receiver import BurstReceiver
from hfmodem.besra.burst.stream import Stream, reads_at
from hfmodem.besra.burst.waveform import render
from hfmodem.core import mark
from hfmodem.core.wav import read_pcm
from hfmodem.tests.evidence import require_input
from hfmodem.tests.float_reference import assert_fingerprint, fingerprint

VECTOR_FILE = Path(__file__).parent / 'fixtures/burst_vectors.json'
VECTORS = json.loads(VECTOR_FILE.read_text())


def pack(fmt, session, position, payload):
    if fmt.control:
        return wire.pack_control(payload, session)
    if not fmt.long_word:
        return wire.pack_data(fmt, wire.DataWord(position, payload), session)
    place, step, last = payload[:3]
    return wire.pack_data(fmt, wire.DataWord(
        position, payload[3:], 0, place & 3, (place >> 4 & 3) + 1, step & 7, bool(last & 1)),
        session)


def reference_frame(v):
    fmt = format_at(v['format'], v['width'])
    return render(fmt, v['session'], v['descriptor'], [
        wire.word_bits(pack(fmt, v['session'], position, bytes.fromhex(payload)))
        for position, payload in v['words']])


def levelled(v, samples):
    """A frame of tones alone at a peak of one: its level is the transmitter's choice."""
    return samples / np.abs(samples).max() if format_at(v['format'], v['width']).synced else samples


def regenerated():
    return {**VECTORS, 'frames': [
        {**v, 'reference': v['reference'] and fingerprint(levelled(v, reference_frame(v)))}
        for v in VECTORS['frames']]}


@pytest.mark.parametrize('v', VECTORS['frames'],
                         ids=lambda v: f"{v['width']}-{v['format']}x{len(v['words'])}")
def test_transmitter_matches_the_reference_frames(v):
    samples = reference_frame(v)
    assert len(samples) == v['samples'] == format_at(v['format'], v['width']).samples(
        len(v['words']))
    if v['reference'] is not None:
        assert_fingerprint(levelled(v, samples), v['reference'])


@pytest.mark.parametrize('fid', [32, 33, 36, 37, 38, 42])
def test_tones_reach_the_peak_of_the_heading_before_them(fid):
    fmt = format_at(fid, 2400)
    _, samples = a_frame(fid, 2400, 1, 77, np.random.default_rng(fid))
    keyed = BurstLink._shape(samples).astype(float)
    head, tones = np.split(keyed, [fmt.head_symbols * SYMBOL])
    assert np.abs(keyed).max() == 30000 and np.abs(tones).max() > 29000
    if len(head):
        assert np.abs(head).max() > 29000
        assert 0 < 20 * np.log10(np.std(tones) / np.std(head)) < 4


def test_the_code_of_the_dense_tone_format_is_the_published_one():
    fmt = format_at(42, 2400)
    assert (fmt.k, fmt.n, fmt.payload) == (5664, 6480, 697)
    columns = stream_code(fmt.k, fmt.n)._var.astype('<i4')
    assert len(columns) == 24055
    assert hashlib.sha256(columns.tobytes()).hexdigest() == (
        '6087fbb043d4ebae59a77cde3f32cb9bc5089c3624ec319cb2268f64582e5f64')


def test_format_42_is_tones_when_wide_and_carriers_at_500_hz():
    for width in (2000, 2400):
        fmt = format_at(42, width)
        assert fmt.synced and not fmt.long and fmt.head_symbols == 0
        assert synced_ids(width) == (38, 39, 40, 41, 42)
    fmt = format_at(42, 500)
    assert fmt.long and not fmt.tone and (fmt.k, fmt.n, fmt.repeat) == (1616, 6480, 2)
    assert synced_ids(500) == synced_ids(1000) == (38, 39, 40, 41)
    with pytest.raises(ValueError):
        format_at(42, 1000)


@pytest.mark.parametrize('v', VECTORS['discovery'], ids=lambda v: str(v['mode']))
def test_discovery_word_matches_the_reference(v):
    word, capsule = bytes.fromhex(v['word']), bytes.fromhex(v['capsule'])
    assert discovery.unpack(v['mode'], word) == (v['session'], capsule)
    assert discovery.unpack(v['mode'], discovery.pack(v['mode'], v['session'], capsule)) == (
        v['session'], capsule)
    assert np.packbits(discovery.coded_bits(v['mode'], word)).tobytes().hex() == v['bits']


def test_marked_challenges():
    for fresh, check in (('00000000', '951a2e01'), ('01020304', 'ed1a1feb'),
                         ('ffffffff', 'b3ecd1eb')):
        assert wire.mark(bytes.fromhex(fresh)).hex() == fresh + check
    good = wire.fresh_mark()
    assert wire.marked(good)
    for i in range(64):
        bad = bytearray(good)
        bad[i // 8] ^= 1 << i % 8
        assert not wire.marked(bytes(bad))


def test_answer_to_an_offer_is_keyed_to_the_two_stations():
    from hfmodem.besra import crc
    assert wire.reply_value(crc.session_id('W9SSJ', 'K1ABC'), 'W9SSJ', 'K1ABC') == 0x67c2
    assert wire.reply_value(crc.session_id('K1ABC', 'W9SSJ'), 'K1ABC', 'W9SSJ') == 0x9d75


def test_an_answers_key_may_be_zero_and_a_streams_may_not(monkeypatch):
    assert wire.session_value(bytes(16)) == 1
    monkeypatch.setattr(wire.hashlib, 'sha256', lambda _: SimpleNamespace(digest=lambda: bytes(32)))
    assert wire.reply_value(1, 'W9SSJ', 'K1ABC') == 0


@pytest.mark.parametrize('call', ['W9SSJ', 'K1ABC-7', 'G8BPQ-10', 'VK2ABCD-15', 'A'])
def test_callsigns_survive_a_burst_call(call):
    assert wire.unpack_call(wire.pack_call(call)) == call
    offer = wire.fresh_mark()
    body = wire.pack_burst_call(call, 'W9SSJ', offer[:4], 0x6f, limited=True, attempt=2)
    caller, target, capsule, attempt = wire.unpack_burst_call(body)
    assert (caller, target, attempt) == (call, 'W9SSJ', 0x60)
    assert capsule == wire.Capsule(wire.OFFER, offer, kind=0x6f, limited=True)


def test_what_does_not_fit_or_check_is_refused():
    assert wire.pack_call('PJ4/K1ABC-15') is None
    assert wire.pack_call('') is None
    fmt = format_at(4, 1000)
    with pytest.raises(ValueError):
        wire.pack_data(fmt, wire.DataWord(0, bytes(fmt.payload + 1)), 1)
    raw = wire.pack_data(fmt, wire.DataWord(5, b'here'), 0x1234)
    assert wire.checks(fmt, raw, 0x1234) and not wire.checks(fmt, raw, 0x1235)
    assert wire.unpack_data(fmt, raw) == wire.DataWord(5, b'here')
    assert wire.Capsule.unpack(bytes(18)) is None


def test_control_word_round_trip():
    said = wire.Control(wire.ANSWERING, 7, 0b1011, 70000, 1234, 2, True, True, -12., True,
                        short=True, joined=True)
    assert wire.Control.unpack(said.pack()) == said
    shut = wire.Control(wire.CLOSED, 7, sent_digest=b'sent', received_digest=b'rcvd', finished=True)
    assert wire.Control.unpack(shut.pack()) == shut


@pytest.mark.parametrize('width', CARRIERS)
def test_every_format_decodes_its_own_code(width):
    rng = np.random.default_rng(width)
    for k, n in sorted({(format_at(f, width).k, format_at(f, width).n) for f in format_ids(width)}):
        code = stream_code(k, n)
        bits = rng.integers(0, 2, k, dtype=np.uint8)
        sent = code.encode(bits)
        assert sorted(interleaver(n)) == list(range(n))
        llr = 6 * (1 - 2 * sent.astype(float))
        llr[rng.permutation(n)[:n // 40]] *= -.3
        assert np.array_equal(code.decode(llr), bits), (k, n)
        assert code.decode(rng.normal(0, 4, n)) is None


def test_the_discovery_code_is_the_published_one():
    code = discovery_code()
    table = np.array(code.rows)
    assert table.shape == (256, 4)
    assert (np.bincount(table.ravel(), minlength=256) == 4).all()
    published = (table.T + 1).astype('<u2').tobytes()
    assert hashlib.sha256(published).hexdigest() == (
        '30185f1c3985257f2982a79c5e035f79ba807e67bfcaefba6c5636f5ce39245f')
    checks = np.zeros((256, 512), dtype=int)
    checks[np.arange(256)[:, None], table] = 1
    checks[:, 256:] = np.eye(256, dtype=int) + np.eye(256, k=-1, dtype=int)
    shared = checks @ checks.T
    assert (shared[~np.eye(256, dtype=bool)] < 2).all()


def through_air(samples, rng, snr, offset=0., drift=0.):
    x = np.concatenate((np.zeros(int(rng.integers(2500, 5000))), samples, np.zeros(7200)))
    z = analytic(x) * np.exp(2j * np.pi * offset * np.arange(len(x)) / SAMPLE_RATE)
    if drift:
        at = np.arange(len(z)) * (1 + drift * 1e-6)
        z = np.interp(at, np.arange(len(z)), z.real) + 1j * np.interp(at, np.arange(len(z)), z.imag)
    return z.real + rng.normal(0, np.sqrt(np.mean(samples ** 2) * 2 / 10 ** (snr / 10)), len(x))


def a_frame(fid, width, words, session, rng):
    fmt = format_at(fid, width)
    if fmt.control:
        raw = [wire.pack_control(rng.bytes(18), session)]
        value = fid
    else:
        raw = [wire.pack_data(fmt, wire.DataWord(i * fmt.payload, rng.bytes(fmt.payload), 3, i,
                                                 words), session) for i in range(words)]
        named = fid - 50 if fmt.short else fid & 31
        value = 0 if fmt.long_word else named | words - 1 << 5 | 3 << 11
    return raw, render(fmt, session, value, [wire.word_bits(r) for r in raw], shape=True)


def recorded_burst(filename):
    clip = Path(__file__).parent / 'fixtures' / filename
    audio = np.frombuffer(read_pcm(require_input(clip))[1], '<i2').astype(np.float32)
    about = json.loads(clip.with_suffix('.json').read_text())
    session = wire.session_value(uuid.UUID(about['stream']).bytes_le)
    width = about['bandwidth']
    return BurstReceiver(width, session, formats=set(format_ids(width)) - {CALL, CALL_SLOW}), audio


def read(receiver, audio, step=2400):
    events = []
    for at in range(0, len(audio), step):
        events += receiver.push(audio[at:at + step], at)
    return events


@pytest.mark.parametrize('fid,width,words,snr', [
    (0, 2000, 3, 2), (4, 1000, 2, 5), (8, 500, 2, 9), (11, 2000, 4, 22), (13, 2000, 6, 28),
    (15, 1000, 1, -5), (19, 2000, 1, -8), (24, 1000, 1, -13), (42, 500, 1, -9), (56, 2000, 3, 11),
    (16, 500, 1, -2), (18, 2000, 1, -3), (21, 1000, 1, -10), (23, 500, 1, -11),
    (38, 2000, 1, -9), (0, 2400, 3, 2), (11, 2400, 4, 22), (21, 2400, 1, -7), (25, 2400, 2, 14),
    (28, 2000, 4, 26), (31, 500, 3, 34),
    *((f, 2000, 1, 5) for f in range(32, 38)), (32, 500, 1, 5), (36, 1000, 1, 8),
    *((f, 2000, 1, 5) for f in range(39, 42)), (42, 2000, 1, 0), (42, 2400, 2, 5)])
def test_receiver_reads_noisy_mistuned_frames(fid, width, words, snr):
    rng = np.random.default_rng(fid * 100 + width)
    raw, samples = a_frame(fid, width, words, 0x3a71, rng)
    offset = rng.uniform(-45, 45)
    heard = through_air(samples, rng, snr, offset, drift=rng.choice([-60, 60]))
    events = read(BurstReceiver(width, 0x3a71, formats={fid} if fid in (21, 23) else None), heard)
    assert [w.body for what, _, ws in events if what == 'words' for w in ws] == raw
    frame = next(f for what, f, _ in events if what == 'end')
    assert frame.fmt.id == fid and abs(frame.hz - offset) < 3
    assert events[-1][0] == 'over'


@pytest.mark.parametrize('fid,width', [(4, 2400), (16, 500), (18, 500), (24, 500), (38, 2400),
                                       (42, 2400)])
@pytest.mark.parametrize('offset', [-70, 70])
def test_a_frame_is_found_with_both_stations_at_the_edge_of_their_tolerance(fid, width, offset):
    rng = np.random.default_rng(fid)
    raw, samples = a_frame(fid, width, 1, 77, rng)
    events = read(BurstReceiver(width, 77), through_air(samples, rng, 8, offset))
    assert [w.body for what, _, ws in events if what == 'words' for w in ws] == raw


@pytest.mark.parametrize('fid,width', [(24, 1000), (42, 2000), (42, 500)])
def test_a_robust_word_ends_its_frame_when_it_says_it_is_the_last(fid, width):
    rng = np.random.default_rng(fid)
    raw, samples = a_frame(fid, width, 1, 77, rng)
    receiver, events = BurstReceiver(width, 77), []
    heard = through_air(samples, rng, 10)
    for at in range(0, len(heard), 1200):
        for event in receiver.push(heard[at:at + 1200], at):
            events.append(event)
            if event[0] == 'words':
                event[1].count = 1
    assert [what for what, *_ in events] == ['begin', 'words', 'end', 'over']
    assert events[1][2][0].body == raw[0]


@pytest.mark.parametrize('fid,words', [(4, 2), (24, 1), (17, 1)])
def test_a_frame_that_was_read_ends_whatever_comes_after_it(fid, words):
    rng = np.random.default_rng(fid)
    fmt = format_at(fid, 2000)
    raw, _ = a_frame(fid, 2000, words, 9, rng)
    if fmt.control:
        raw = [wire.pack_control(wire.Control(wire.ANSWERING).pack(), 9)]
    samples = render(fmt, 9, 0 if fmt.long_word else fid | words - 1 << 5,
                     [wire.word_bits(r) for r in raw], shape=True)
    after = rng.normal(0, samples.std(), 12000)
    receiver, events = BurstReceiver(2000, 9), []
    heard = through_air(np.r_[samples, after], rng, 15)
    for at in range(0, len(heard), 1200):
        for event in receiver.push(heard[at:at + 1200], at):
            events.append((event[0], at))
            if event[0] == 'words' and fmt.long_word:
                event[1].count = 1
    assert [what for what, _ in events][-2:] == ['end', 'over']
    assert events[-1][1] < len(heard) - 7200 - 6000


def test_columns_come_and_go_like_an_array_copied_each_time():
    rng = np.random.default_rng(3)
    held, plain = _Columns(3, np.float32), np.empty((3, 0), np.float32)
    for _ in range(400):
        new = rng.normal(size=(3, rng.integers(0, 90))).astype(np.float32)
        keep = max(plain.shape[1] - rng.integers(0, 40), 0)
        held.put(new, keep)
        plain = np.concatenate((plain[:, :keep], new), axis=1)
        drop = max(plain.shape[1] - 300, 0)
        held.drop(drop)
        plain = plain[:, drop:]
        assert np.array_equal(held.now, plain)
    assert held._held.shape[1] < 1200


@pytest.mark.parametrize('trimmed', [100, 5000, 40000])
def test_a_candidate_whose_audio_is_gone_is_forgotten(trimmed):
    finder = HeadingFinder(1000, 77)
    audio = np.random.default_rng(1).normal(0, 1, 48000)
    finder.feed(audio, 0)
    row = len(finder.correlator.shifts) // 2
    finder.candidates = [(0, row, 9., name) for name in (('H', 1), ('L', 24))]
    assert finder.resolve(audio[trimmed:], trimmed) is None
    assert not finder.candidates


def test_long_blocks_never_reach_back_past_the_audio_kept(monkeypatch):
    cells, early = HeadingFinder._cells, []

    def spy(self, audio, base, start, hz, rows):
        early.append(start < base)
        return cells(self, audio, base, start, hz, rows)

    monkeypatch.setattr(HeadingFinder, '_cells', spy)
    rng = np.random.default_rng(12)
    audio = np.concatenate([
        through_air(a_frame(fid, 500, words, 77, rng)[1] / 3000, rng, rng.uniform(-12, 2))
        for fid, words in ((16, 1), (4, 4), (23, 1), (24, 1), (18, 1), (0, 4))])
    read(BurstReceiver(500, 77), audio, 24000)
    assert early and not any(early)


def limited(fid, width, shape):
    fmt = format_at(fid, width)
    rng = np.random.default_rng(fid)
    raw = [wire.pack_control(rng.bytes(18), 77)] if fmt.control else [
        wire.pack_data(fmt, wire.DataWord(i * fmt.payload, rng.bytes(fmt.payload), 3, i, 3), 77)
        for i in range(3)]
    plain, audio = (render(fmt, 77, 0, [wire.word_bits(r) for r in raw], shape=how)
                    for how in (False, shape))
    sent, cells = (np.fft.rfft(x.reshape(-1, SYMBOL)[:, 60:]) for x in (plain, audio))
    gain = np.vdot(sent, cells) / np.vdot(sent, sent)
    error = np.mean(np.abs(cells / gain - sent) ** 2) / np.mean(np.abs(sent) ** 2)
    first = 64 - fmt.data_carriers // 2
    inside = cells[:-1, first:first + fmt.data_carriers]
    outside = 1 - np.sum(np.abs(inside) ** 2) / np.sum(np.abs(cells[:-1]) ** 2)
    return np.abs(analytic(audio)).max() / np.std(audio), error, outside


@pytest.mark.parametrize('width', [2000, 2400])
@pytest.mark.parametrize('fid', [16, 18, 23, 0, 5, 7, 10, 13])
def test_a_wide_frame_gains_average_power_under_the_same_envelope_peak(monkeypatch, fid, width):
    fmt = format_at(fid, width)
    peak, error, outside = limited(fid, width, True)
    monkeypatch.setattr(waveform, 'envelope_limited', lambda fmt: False)
    before, was, _ = limited(fid, width, True)
    assert 20 * np.log10(before / peak) > (1. if fmt.bits == 2 else .3)
    assert error < was and outside < 1e-12


@pytest.mark.parametrize('fid,width', [(23, 500), (7, 500), (13, 1000), (0, 1000), (42, 2000)])
def test_a_narrow_frame_and_a_frame_of_tones_are_limited_by_their_samples(fid, width):
    assert not waveform.envelope_limited(format_at(fid, width))


@pytest.mark.parametrize('fid,width', [(23, 2000), (13, 2400), (23, 500)])
def test_a_frame_is_keyed_to_the_same_peak_whatever_it_carries(fid, width):
    fmt = format_at(fid, width)
    _, samples = a_frame(fid, width, 2, 77, np.random.default_rng(fid))
    out = BurstLink._shape(samples, waveform.envelope_limited(fmt)).astype(float)
    if width == 500:
        assert np.abs(out).max() == 30000
    else:
        assert abs(np.abs(analytic(out)).max() - 32700) < 2 and np.abs(out).max() <= 32700


@pytest.mark.parametrize('fid', [20, 21])
def test_a_marked_call_keeps_its_envelope_peak(fid):
    _, samples = a_frame(fid, 2000, 1, wire.CALLING, np.random.default_rng(fid))
    plain = BurstLink._shape(samples, True)
    marked = BurstLink._shape(mark.put(plain, SAMPLE_RATE), True).astype(float)
    assert abs(np.abs(analytic(marked)).max() - 32700) < 3 and np.abs(marked).max() <= 32700
    assert abs(20 * np.log10(np.std(marked) / np.std(plain))) < .01


@pytest.mark.parametrize('fid,width,words,ratio', [
    (4, 1000, 3, 1.3), (6, 500, 2, 1.5), (6, 1000, 6, 1.7), (7, 2000, 6, 2.1)])
def test_a_senders_own_clipping_is_not_reported_as_noise(monkeypatch, fid, width, words, ratio):
    monkeypatch.setattr(waveform, 'crest_ratio', lambda fmt: ratio)
    rng = np.random.default_rng(fid)
    raw, samples = a_frame(fid, width, words, 77, rng)
    cells = 10 * np.log10(3000 / (format_at(fid, width).carriers * SAMPLE_RATE / 512))
    for snr in (12, 30):
        events = read(BurstReceiver(width, 77), through_air(samples, rng, snr))
        frame = next(f for what, f, _ in events if what == 'end')
        assert [w.body for w in frame.words] == raw
        path = snr + cells
        if snr == 30:
            assert frame.path_snr > max(18, frame.snr + 5)
        else:
            assert path - 4 < frame.path_snr
        assert frame.path_snr < path + .7


@pytest.mark.parametrize('width', CARRIERS)
def test_a_steady_path_uses_only_carriers_within_the_session_width(width):
    stream = Stream(width, 5, bytearray(9000), caller=True, snr=60., deliver=None,
                    confirm=None, now=0.)
    for snr in range(0, 60, 3):
        stream.path = float(snr)
        fmt = stream._choose(9000, 30.)
        assert not fmt.tone and fmt.occupied <= width


def test_lost_words_leave_the_reported_noise_alone():
    events = read(*recorded_burst('offair_burst_1223_weak_word.flac'))
    frame, = [f for what, f, _ in events if what == 'end']
    assert frame.fmt.id == 4 and [w.body for w in frame.words] == [None]
    assert not frame.good and frame.path_snr == frame.snr


@pytest.mark.parametrize('width,fid', [
    (500, 42), (1000, 24), (2000, 1), (1000, 5), (2000, 10), (2400, 13),
    (2000, 31), (2400, 57), (2000, 62), (2000, 63)])
def test_a_step_in_signal_level_preserves_the_words_and_both_reports(width, fid):
    fmt = format_at(fid, width)
    rng = np.random.default_rng([628, width, fid])
    raw, samples = a_frame(fid, width, fmt.group, 77, rng)
    first = fmt.head_symbols * SYMBOL
    low = max(8, round(reads_at(fmt)) + 4)
    power = np.mean(samples[first:] ** 2)
    noise = rng.normal(size=len(samples)) * np.sqrt(
        power * BODY / (2 * fmt.data_carriers) * 10 ** (-low / 10))
    reports = []
    observer = SimpleNamespace(modem_speed=lambda _: None, modem_sn=reports.append)
    link = BurstLink(SimpleNamespace(_observer=observer))
    for fraction in (.2, .5, .8):
        at = first + round(fraction * (len(samples) - first))
        for strong in (slice(None, at), slice(at, None)):
            sent = samples.copy()
            sent[strong] *= 10 ** (12 / 20)
            receiver = BurstReceiver(width, 77, formats={fid}, synced=())
            events = read(receiver, np.pad(sent + noise, (2400, 8000)), step=9600)
            frame, = [f for what, f, _ in events if what == 'end']
            assert [word.body for word in frame.words] == raw
            assert low - 2 < frame.path_snr < low + 13
            link._report(frame)
            assert reports.pop() == pytest.approx(fmt.sn_3k(frame.path_snr))
            peer = Stream(width, 77, bytearray(), caller=False, snr=None, deliver=lambda _: None,
                          confirm=None)
            peer.begins(frame)
            peer.words(frame, frame.words)
            peer.over(frame, 0.)
            answer = wire.Control.unpack(peer.next(0.)[0][2][0][:18])
            band = 10 * np.log10(fmt.data_carriers / fmt.carriers)
            assert answer.measured and answer.snr == round(frame.path_snr + band)


@pytest.mark.parametrize('width,fid,high,drop', [(1000, 5, 16, 12), (2000, 1, 9, 24)])
def test_the_strong_half_still_counts_when_the_other_falls_into_noise(width, fid, high, drop):
    fmt = format_at(fid, width)
    rng = np.random.default_rng([44, width, fid])
    raw, samples = a_frame(fid, width, fmt.group, 77, rng)
    start = fmt.head_symbols * SYMBOL
    power = np.mean(samples[start:] ** 2)
    noise = rng.normal(size=len(samples)) * np.sqrt(
        power * BODY / (2 * fmt.data_carriers) * 10 ** (-high / 10))
    samples[(start + len(samples)) // 2:] *= 10 ** (-drop / 20)
    events = read(BurstReceiver(width, 77), np.pad(samples + noise, (2400, 8000)))
    frame, = [f for what, f, _ in events if what == 'end']
    assert [w.body for w in frame.words] == raw
    assert high - 7 < frame.path_snr < high


def test_a_group_that_arrives_late_is_read_as_it_comes_in():
    rng = np.random.default_rng(6)
    raw, samples = a_frame(4, 1000, 8, 77, rng)
    fmt = format_at(4, 1000)
    first = (fmt.head_symbols + fmt.rows(6)) * 572
    late = np.concatenate((samples[:first], np.zeros(38), samples[first:]))
    events = read(BurstReceiver(1000, 77), through_air(late, rng, 25), step=7)
    assert [w.body for what, _, ws in events if what == 'words' for w in ws] == raw


@pytest.mark.parametrize('fid,width,words', [
    (2, 2000, 9), (5, 2000, 18), (9, 2000, 27), (11, 2400, 36), (58, 1000, 12), (58, 500, 12)])
def test_a_silent_group_costs_only_its_own_words(fid, width, words):
    rng, fmt = np.random.default_rng(6), format_at(fid, width)
    _, samples = a_frame(fid, width, words, 77, rng)
    heard = through_air(samples, rng, 32)
    group = fmt.rows(fmt.group)
    second = len(heard) - 7200 - len(samples) + (fmt.head_symbols + group) * SYMBOL
    heard[second - 520:second + group * SYMBOL + 520] = 0
    frame = next(f for what, f, _ in read(BurstReceiver(width, 77), heard) if what == 'end')
    assert [w.body is None for w in frame.words] == [
        fmt.group <= i < 2 * fmt.group for i in range(words)]


def hold(fid, width, words, gain, *, claimed=None, snr=18., after=1., readable=True):
    """Seconds from a frame's start until its receiver is free, and the words it read.

    `gain` scales the frame at each second; None there ends it, and noise `after`
    times as strong follows."""
    rng, fmt = np.random.default_rng(7), format_at(fid, width)
    raw, _ = a_frame(fid, width, words, 77, rng)
    if not readable:
        raw = [rng.bytes(len(r)) for r in raw]
    value = (fid - 50 if fmt.short else fid) | (claimed or words) - 1 << 5 | 1 << 11
    samples = render(fmt, 77, value, [wire.word_bits(r) for r in raw], shape=True)
    noise = np.sqrt(np.mean(samples ** 2) * 2 / 10 ** (snr / 10))
    gains = [gain(at / SAMPLE_RATE) for at in range(0, len(samples), 100)]
    sent = gains.index(None) * 100 if None in gains else len(samples)
    heard = samples[:sent] * np.repeat(gains, 100)[:sent].astype(float)
    heard = np.concatenate((np.zeros(6000), heard, np.zeros(70 * SAMPLE_RATE)))
    level = np.full(len(heard), noise)
    level[6000 + sent:] *= after
    heard += level * rng.normal(size=len(heard))
    receiver, good, begun = BurstReceiver(width, 77), set(), False
    for at in range(0, len(heard), 1200):
        for what, _, new in receiver.push(heard[at:at + 1200], at):
            good |= {w.index for w in new if w.body}
            begun |= what == 'begin'
        if begun and not receiver.busy:
            return (at + 1200 - 6000) / SAMPLE_RATE, good
    assert not begun
    return 0., good


@pytest.mark.parametrize('fid', [0, 1, 2])
@pytest.mark.parametrize('snr', [6., 18.])
def test_a_fading_frame_holds_the_channel_to_its_announced_end(fid, snr):
    length = format_at(fid, 2000).seconds(9)
    free, words = hold(fid, 2000, 9, lambda t: .056 if 7.6 < t < 13.6 else 1., snr=snr)
    assert length <= free < length + 1 and words >= {0, 1, 2, 6, 7, 8}
    free, words = hold(fid, 2000, 9, lambda t: .316 if t > 7 else 1., snr=snr)
    assert length <= free < length + 1 and words >= {0, 1, 2}


@pytest.mark.parametrize('after', [0., 1., 8.])
def test_a_frame_cut_short_frees_the_channel_at_its_announced_end(after):
    length = format_at(2, 2000).seconds(9)
    free, words = hold(2, 2000, 9, lambda t: 1. if t < 8 else None, after=after)
    assert length - .5 <= free < length + 1 and words >= {0, 1, 2}


@pytest.mark.parametrize('fid,width,words,heard_s', [
    (2, 2000, 6, 11.), (5, 1000, 12, 20.), (4, 2400, 12, 8.), (58, 2000, 12, 2.)])
def test_a_misread_length_does_not_hold_the_channel(fid, width, words, heard_s):
    def cut(t):
        return 1. if t < heard_s else None
    for after in (0., 1.):
        free, good = hold(fid, width, words, cut, claimed=64, after=after)
        assert good and free < max(31, heard_s + 13)
    # A receiver's gain may rise until the noise is as strong as the signal was.
    assert hold(fid, width, words, cut, claimed=64, after=8.)[0] < 51


@pytest.mark.parametrize('after', [0., 1., 8.])
def test_a_heading_with_no_readable_word_does_not_hold_the_channel(after):
    free, words = hold(2, 2000, 12, lambda t: 1. if t < 14 else None, claimed=64,
                       after=after, readable=False)
    assert not words and free < 31


def test_a_frame_whose_heading_is_lost_leaves_the_channel_free():
    head = format_at(2, 2000).head_symbols * SYMBOL / SAMPLE_RATE
    assert hold(2, 2000, 9, lambda t: None if t > 8 else 0. if t < head else 1.) == (0., set())


LONG = [(24, 2000), (37, 1000), (39, 2400), (40, 500), (41, 2400), (42, 500)]


def long_frame(fid, width, count, snr, lost=(), sent=None, gain=.01):
    """The words read of a long frame whose `lost` words fade by `gain` and which stops after
    `sent` words, and the seconds past its last sound until the channel is free."""
    rng, fmt = np.random.default_rng(fid + count), format_at(fid, width)
    raw, _ = a_frame(fid, width, 1, 77, rng)
    raw = [wire.pack_data(fmt, wire.DataWord(i * fmt.payload, rng.bytes(fmt.payload), 3, i, count),
                          77) for i in range(count)]
    samples = render(fmt, 77, 0, [wire.word_bits(r) for r in raw], shape=True)
    noise = np.sqrt(np.mean(samples ** 2) * 2 / 10 ** (snr / 10))
    word = fmt.rows(1) * SYMBOL
    head = len(samples) - count * word
    for i in lost:
        skip = 16 * (fmt.tone_body + fmt.tone_guard) if fmt.synced and not i else 0
        samples[head + i * word + skip:head + (i + 1) * word] *= gain
    if sent is not None:
        samples = samples[:head + int(sent * word)]
    heard = np.concatenate((np.zeros(6000), samples, np.zeros(125 * SAMPLE_RATE)))
    heard += rng.normal(0, noise, len(heard))
    receiver, good, begun, end = BurstReceiver(width, 77), {}, False, 6000 + len(samples)
    for at in range(0, len(heard), 2400):
        for what, frame, new in receiver.push(heard[at:at + 2400], at):
            begun |= what == 'begin'
            good.update((w.index, w.body == raw[w.index]) for w in new if w.body)
        if begun and not receiver.busy and at > end - 2 * word - SAMPLE_RATE:
            break
    assert all(good.values())
    return sorted(good), (at + 2400 - end) / SAMPLE_RATE


@pytest.mark.parametrize('count', [1, 2, 3, 4])
@pytest.mark.parametrize('fid,width', LONG)
def test_every_word_of_a_long_frame_is_read(fid, width, count):
    for snr in (10., {24: -8.}.get(fid, 0.)):
        words, free = long_frame(fid, width, count, snr)
        assert words == list(range(count)) and -.5 < free < 1


@pytest.mark.parametrize('lost', [0, 1])
@pytest.mark.parametrize('fid,width', LONG)
def test_a_lost_long_word_costs_only_itself(fid, width, lost):
    words, free = long_frame(fid, width, 3, 10., lost=[lost])
    assert words == [i for i in range(3) if i != lost] and -.5 < free < 1


@pytest.mark.parametrize('count,lost', [(n, i) for n in (1, 2, 4) for i in range(n)])
@pytest.mark.parametrize('gain', [.5, .01])
@pytest.mark.parametrize('fid,width', [(24, 2000), (41, 2400)])
def test_a_weaker_or_lost_long_word_never_frees_the_channel_early(fid, width, count, lost, gain):
    words, free = long_frame(fid, width, count, 5., lost=[lost], gain=gain)
    assert {*range(count)} - {lost} <= {*words} and -.5 < free < 3


@pytest.mark.parametrize('fid,width', [(24, 2000), (39, 2400)])
def test_a_long_frame_cut_short_is_held_for_the_words_it_named(fid, width):
    word = format_at(fid, width).rows(1) * SYMBOL / SAMPLE_RATE
    words, free = long_frame(fid, width, 4, 10., sent=1)
    assert words == [0] and abs(free - 3 * word) < 1
    words, free = long_frame(fid, width, 4, 10., sent=.03)
    assert not words and free < word + 1


def test_a_frame_that_fades_and_comes_back_is_read_to_its_end():
    rng, fmt = np.random.default_rng(8), format_at(2, 2000)
    raw, samples = a_frame(2, 2000, 9, 77, rng)
    heard = through_air(samples, rng, 60)
    start = len(heard) - 7200 - len(samples) + (fmt.head_symbols + fmt.rows(3) + 5) * SYMBOL
    heard[start:start + 5 * SAMPLE_RATE] *= 10 ** (-12 / 20)
    heard += rng.normal(0, np.sqrt(np.mean(samples ** 2) * 2 / 100), len(heard))
    events = read(BurstReceiver(2000, 77), heard)
    frame = next(f for what, f, _ in events if what == 'end')
    assert len(frame.words) == 9 and all(w.body for w in (*frame.words[:3], *frame.words[6:]))


@pytest.mark.parametrize('step', [120, 1200])
def test_faded_short_close_needs_a_checked_word(step):
    session = 0xf7f2
    fmt = format_at(16, 500)
    closed = wire.Control(wire.CLOSED, 0, in_order=2048, finished=True, snr=-2,
                          sent_digest=bytes.fromhex('e3b0c442'),
                          received_digest=bytes.fromhex('252da9ee'))
    raw = wire.pack_control(closed.pack(), session)
    samples = render(fmt, session, fmt.id, [wire.word_bits(raw)], shape=True)
    samples[:fmt.head_symbols * SYMBOL] *= .2
    audio = np.pad(samples, (1200, 2436))
    audio += np.random.default_rng(1).normal(0, .5, len(audio))
    assert SAMPLE_RATE == 12000 and len(audio) == 19080
    events = read(BurstReceiver(500, session), audio, step)
    assert [what for what, _, _ in events] == ['begin', 'words', 'end', 'over']
    _, frame, (word,) = events[1]
    assert frame.fmt.id == 16 and frame.good == 1
    assert frame.faint
    assert word.body == bytes.fromhex('243e000000e3b0c442252da9ee0008000000bb6a6b7d')
    reply = wire.Control.unpack(word.body[:18])
    assert (reply.kind, reply.in_order) == (wire.CLOSED, 2048)

    assert not read(BurstReceiver(500, session ^ 1), audio, step)
    missing = audio.copy()
    missing[round(frame.start) + 4 * SYMBOL:] = 0
    assert not any(words or what == 'over'
                   for what, _, words in read(BurstReceiver(500, session), missing, step))


@pytest.mark.parametrize('fid', [16, 17, 18, 20, 22])
@pytest.mark.parametrize('count', [2, 3, 64])
def test_a_multiword_control_heading_leaves_the_next_frame_free(fid, count):
    fmt = format_at(fid, 500)
    false = waveform.symbols(waveform.heading(fmt, 77, fid | (count - 1) << 5))
    raw, good = a_frame(16, 500, 1, 77, np.random.default_rng(7))
    samples = np.r_[np.zeros(2400), false, np.zeros(1200), good, np.zeros(7200)]
    events = read(BurstReceiver(500, 77), samples)
    assert [f.value for what, f, _ in events if what == 'begin'] == [16]
    assert [w.body for _, _, words in events for w in words] == raw


def test_receiver_ignores_noise_and_frames_keyed_to_others():
    rng = np.random.default_rng(3)
    assert not read(BurstReceiver(1000, 0x3a71), rng.normal(0, 3000, 40 * SAMPLE_RATE))
    for fid, snr in ((4, 20), (24, 0), (24, 30)):
        _, samples = a_frame(fid, 1000, 1, 0x3a72, rng)
        assert not read(BurstReceiver(1000, 0x3a71), through_air(samples, rng, snr)), fid


def test_receiver_ignores_band_noise_and_words_for_another_stream():
    receiver, audio = recorded_burst('offair_burst_1223_unread_control.flac')
    assert not read(receiver, audio[-6 * SAMPLE_RATE:])
    for filename in ('offair_burst_1223_weak_word.flac', 'offair_burst_1224_joined_answer.flac'):
        receiver, audio = recorded_burst(filename)
        assert not read(BurstReceiver(receiver.width, receiver.session - 1), audio), filename


@pytest.mark.parametrize('fid', [4, 15, 24, 38])
def test_a_strong_frame_is_found_once_and_where_it_starts(fid):
    rng = np.random.default_rng(fid)
    _, samples = a_frame(fid, 1000, 1, 77, rng)
    x = np.concatenate((np.zeros(4000), samples, np.zeros(7200)))
    x += rng.normal(0, 1e-3 * np.std(samples), len(x))
    starts = [f.start for what, f, _ in read(BurstReceiver(1000, 77), x) if what == 'begin']
    assert len(starts) == 1 and abs(starts[0] - 4000) < 24


def test_static_on_a_few_symbols_does_not_cost_the_frame():
    rng = np.random.default_rng(5)
    raw, samples = a_frame(4, 1000, 6, 77, rng)
    heard = through_air(samples, rng, 20)
    for at in (12000, 20000, 33000):
        heard[at:at + 1144] += rng.normal(0, 3 * np.std(samples), 1144)
    events = read(BurstReceiver(1000, 77), heard)
    assert [w.body for what, _, ws in events if what == 'words' for w in ws] == raw


@pytest.mark.parametrize('fid', [2, 4, 8, 13])
def test_a_heading_is_clipped_as_hard_as_its_words(fid):
    fmt = format_at(fid, 2000)
    _, samples = a_frame(fid, 2000, 3, 77, np.random.default_rng(fid))
    head = fmt.head_symbols * 572
    crest = [np.abs(analytic(x)).max() / np.std(x) for x in (samples[:head], samples[head:])]
    assert crest[0] < 1.1 * crest[1]
    assert max(crest) < 1.35 * waveform._ENVELOPE * waveform.crest_ratio(fmt)


@pytest.mark.parametrize('snr', [40, 24])
@pytest.mark.parametrize('session,position,line', [
    (0x66d9, 13, b'Fine here\r'), (0xdac6, 13, b'Fine here\r'), (0x49e3, 23, b'Goodbye\r')])
def test_a_strong_word_with_a_few_bits_surely_wrong_is_read(session, position, line, snr):
    """Peak limiting makes the errors, so these exact words hold them at any signal level."""
    fmt = format_at(11, 500)
    raw = wire.pack_data(fmt, wire.DataWord(position, line), session)
    samples = render(fmt, session, 11, [wire.word_bits(raw)], shape=True)
    receiver = BurstReceiver(500, session, formats={11})
    events = read(receiver, through_air(samples, np.random.default_rng(snr), snr))
    assert [w.body for _, _, ws in events for w in ws] == [raw]


@pytest.mark.parametrize('width,session,fid,word,snr', [
    (500, 15898, 11, wire.DataWord(0, b'Good morning\r', 1), 60),
    (2000, 477, 16, wire.Control(wire.ANSWERING, 5, 1, 419, snr=23., short=True), 25)])
def test_a_weak_likeness_of_a_heading_does_not_delay_the_strong_one(width, session, fid, word, snr):
    """Under some names a heading is a little like another that begins near it."""
    fmt = format_at(fid, width)
    raw = (wire.pack_control(word.pack(), session) if fmt.control else
           wire.pack_data(fmt, word, session))
    value = fid if fmt.control else fid | 1 << 11 | 1 << 16
    samples = BurstLink._shape(render(fmt, session, value, [wire.word_bits(raw)], shape=True))
    audio = np.concatenate((np.zeros(6000), samples, np.zeros(7200)))
    rng = np.random.default_rng(0)
    noise = np.sqrt(np.mean(samples.astype(float) ** 2) * 3 / 10 ** (snr / 10))
    receiver = BurstReceiver(width, session, formats=set(format_ids(width)) - {CALL, CALL_SLOW})
    events = read(receiver, audio + rng.normal(size=len(audio)) * noise, step=1200)
    assert [(f.fmt.id, w.body) for _, f, ws in events for w in ws] == [(fid, raw)]
    assert events[-1][0] == 'over'


def test_receiver_follows_a_data_frame_behind_a_control_word():
    receiver, audio = recorded_burst('offair_burst_1224_joined_answer.flac')
    answer = wire.Control(wire.ANSWERING, 1, 1, 95, 5, 4, gap=True, snr=-7, measured=True,
                          short=True, joined=True)
    data = wire.DataWord(168, b'FS Y\r')
    events = read(receiver, audio)
    assert [(f.fmt.id, w.body) for _, f, ws in events for w in ws] == [
        (23, wire.pack_control(answer.pack(), receiver.session)),
        (14, wire.pack_data(format_at(14, receiver.width), data, receiver.session))]
    assert [what for what, _, _ in events] == [
        'begin', 'words', 'end', 'begin', 'words', 'end', 'over']


@pytest.mark.parametrize('mode,snr', [(discovery.SPREAD, 0), (discovery.TONES, -8),
                                      (discovery.PENDING, -10)])
def test_discovery_frame_through_noise(mode, snr):
    rng = np.random.default_rng(mode)
    capsule = wire.Capsule(wire.OFFER, wire.fresh_mark(), limited=True).pack()
    samples = discovery.render(mode, discovery.pack(mode, 0x93, capsule))
    heard = through_air(samples, rng, snr, 31.)
    receiver, got = discovery.DiscoveryReceiver(), []
    for at in range(0, len(heard), 1200):
        got += receiver.push(heard[at:at + 1200], at)
    assert [(d.mode, d.session, d.capsule) for d in got] == [(mode, 0x93, capsule)]
    assert abs(got[0].hz - 31) < 3


@pytest.mark.parametrize('offset', [-70., -41.5, -36., 36., 41.5, 70.])
@pytest.mark.parametrize('mode', discovery.MODES)
def test_a_call_or_answer_is_read_off_tune(mode, offset):
    rng = np.random.default_rng(mode)
    capsule = wire.Capsule(wire.OFFER, wire.fresh_mark(), limited=True).pack()
    samples = discovery.render(mode, discovery.pack(mode, 0x93, capsule))
    got = read(discovery.DiscoveryReceiver(), through_air(samples, rng, 5, offset), step=1200)
    assert [(d.mode, d.session, d.capsule) for d in got] == [(mode, 0x93, capsule)]
    assert abs(got[0].hz - offset) < 3


def test_welch_sync_rows():
    rows = b''.join(bytes(waveform._SYNC[frame]) for frame in range(38, 42))
    assert hashlib.sha256(rows).hexdigest() == 'f3f9cf40a60905a368401baf0a2785ef8b10b88c565290aaba35cba6305795d4'
