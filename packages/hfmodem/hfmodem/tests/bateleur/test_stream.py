# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The streaming receivers, fed the card's rate in uneven blocks, against the
batch receivers that decode the same audio whole."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from hfmodem.bateleur import fec, interleave, mil110, s4285, sim, spec, stream
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.resample import for_card

MSG = bytes(np.random.default_rng(21).integers(0, 256, 700, dtype=np.uint8))


def _card(audio_fs, **ch):
    y = sim.channel(audio_fs, **ch)
    return for_card(y * 0.3, 9600)


def _feed(rx, card, seed=0):
    """Blocks of 256-4096 card samples, as a sound card's callbacks vary."""
    fe = stream.FrontEnd(CARD_RATE_HZ)
    rng = np.random.default_rng(seed)
    events, i = [], 0
    while i < card.size:
        n = int(rng.integers(256, 4096))
        events += rx.push(fe.push(card[i:i + n]))
        i += n
    # Silence after, so a receiver that waits on the signal to end sees it end.
    for _ in range(40):
        events += rx.push(fe.push(np.zeros(4096, np.float32)))
    return events


def _payload(events):
    return b"".join(e.data for e in events if isinstance(e, stream.Data))


def _pad(a, lead=4000, tail=4000):
    return np.concatenate([np.zeros(lead), a, np.zeros(tail)])


@pytest.mark.parametrize("mode", ["2400S", "600S", "4800N", "150S", "600Z", "75S"])
def test_110_stream_matches_the_message(mode):
    data = MSG[:60] if mode.startswith("75") else MSG
    card = _card(_pad(mil110.transmit(data, mode)), snr_db=18, freq_hz=-22.0, seed=1)
    ev = _feed(stream.Receiver110(zero_interleave=mode.endswith("Z")), card)
    kinds = [type(e).__name__ for e in ev]
    assert kinds[0] == "Started" and ev[0].mode == mode
    assert kinds[-1] == "Ended" and ev[-1].complete
    assert _payload(ev) == data


def test_110_bytes_arrive_before_the_end():
    """A long-interleave message is released block by block, not at the EOM."""
    data = MSG * 3
    card = _card(_pad(mil110.transmit(data, "1200L")), snr_db=20, seed=2)
    ev = _feed(stream.Receiver110(), card)
    datas = [i for i, e in enumerate(ev) if isinstance(e, stream.Data)]
    assert len(datas) > 1
    assert _payload(ev) == data


def test_110_back_to_back_transmissions():
    a = _pad(mil110.transmit(b"one", "600S"), tail=2000)
    b = _pad(mil110.transmit(b"two", "2400S"), lead=0)
    ev = _feed(stream.Receiver110(), _card(np.concatenate([a, b]), snr_db=25, seed=3))
    starts = [e.mode for e in ev if isinstance(e, stream.Started)]
    ends = [e.complete for e in ev if isinstance(e, stream.Ended)]
    assert starts == ["600S", "2400S"] and ends == [True, True]
    assert _payload(ev) == b"onetwo"


def test_110_on_the_poor_channel():
    card = _card(_pad(mil110.transmit(MSG, "600S")), snr_db=12, preset="poor",
                 freq_hz=30.0, clock_ppm=-60, seed=4)
    assert _payload(_feed(stream.Receiver110(), card)) == MSG


def test_110_msb_first():
    card = _card(_pad(mil110.transmit(MSG, "1200S")), snr_db=25, seed=5)
    got = _payload(_feed(stream.Receiver110(bit_order="msb"), card))
    flip = bytes(int(f"{b:08b}"[::-1], 2) for b in MSG)
    assert got == flip


def _interrupted(mode, data, start_s, stop_s):
    """``data`` at 15 dB with nothing but the noise between the two times."""
    x = np.concatenate([mil110.transmit(data, mode), np.zeros(12 * spec.FS)])
    t = np.arange(x.size) / spec.FS
    noise = np.random.default_rng(11).normal(0, 0.05, x.size)
    y = sim.channel(x, snr_db=np.inf, freq_hz=12.0, clock_ppm=20, seed=1)
    y = np.resize(y, x.size) * ((t < start_s) | (t > stop_s)) + noise
    return for_card(y * 0.3, 9600)


@pytest.mark.parametrize("mode,n_bytes", [("75S", 120), ("600S", 900)])
def test_110_rides_through_a_long_fade(mode, n_bytes):
    """Four seconds gone from a twelve-second message: the bytes either side
    arrive in their places, and the message ends at its EOM."""
    data = (MSG * 2)[:n_bytes]
    ev = _feed(stream.Receiver110(), _interrupted(mode, data, 5.0, 9.0))
    got = _payload(ev)
    assert sum(isinstance(e, stream.Faded) for e in ev) == 1
    assert [e.complete for e in ev if isinstance(e, stream.Ended)] == [True]
    assert len(got) == len(data)
    per_s = spec.MODES110[mode].rate / 8
    first, last = int((5.0 - 0.6 - 1.2) * per_s), int((9.0 - 0.6 + 1.2) * per_s)
    assert got[:first] == data[:first] and got[last:] == data[last:]


@pytest.mark.parametrize("mode,n_bytes", [("75S", 120), ("600S", 900)])
def test_110_a_lost_signal_leaves_no_junk(mode, n_bytes):
    """The signal stops without an EOM: what is delivered is the message as
    far as it came."""
    data = (MSG * 2)[:n_bytes]
    ev = _feed(stream.Receiver110(), _interrupted(mode, data, 6.0, 1e9))
    got = _payload(ev)
    assert [(e.complete, e.why) for e in ev if isinstance(e, stream.Ended)] \
        == [(False, "signal lost before EOM")]
    assert got == data[:len(got)]
    assert len(got) >= (6.0 - 0.6 - 1.2) * spec.MODES110[mode].rate / 8


@pytest.mark.parametrize("n_bytes", range(300, 304))
def test_110_flush_finds_an_eom_in_the_last_symbols(n_bytes):
    data = (MSG * 9)[:n_bytes]
    fe, rx = stream.FrontEnd(spec.FS), stream.Receiver110(zero_interleave=True)
    ev = rx.push(fe.push(mil110.transmit(data, "2400Z"))) + rx.flush()
    assert _payload(ev) == data
    assert [e.complete for e in ev if isinstance(e, stream.Ended)] == [True]


@pytest.fixture(scope="module")
def acquired():
    """``acquired(mode)``: a receiver at the start of the data."""
    def of(name):
        fe, rx = stream.FrontEnd(spec.FS), stream.Receiver110()
        rx.push(fe.push(mil110.transmit(b"", name)[:int((spec.MODES110[name].preamble_blocks * 0.2
                                                         + 0.15) * spec.FS)]))
        assert rx.receiving and rx._window == 0
        return rx
    made = {}
    return lambda name: copy.deepcopy(made.get(name) or made.setdefault(name, of(name)))


@pytest.mark.parametrize("mode", ["600S", "600L", "2400L"])
@pytest.mark.parametrize("fade_s", [1.4, 60.0])
def test_110_an_eom_received_before_a_fade_ends_the_message(mode, fade_s, acquired):
    """An EOM that starts anywhere in an interleaver block (at 2400L, in its
    last 30 bytes), and a fade that begins a second into the next, where there is only
    fill. With 96 bits to go, the block holds the EOM and its flush whole."""
    m = spec.MODES110[mode]
    info = m.block_bits // (2 * m.repeat)
    windows = m.frames_per_block * (m.unknown + m.known) // 480
    for left in range(8, 248 if mode == "2400L" else info + 8, 8):
        data = np.random.default_rng(left).bytes((info - left) // 8)
        bits = np.zeros(4 * info, np.uint8)
        body = mil110._message_bits(m, data)
        bits[:body.size] = body
        chan = np.repeat(fec.encode(bits)[0].reshape(-1, 2), m.repeat, axis=0).ravel()
        chan = interleave.interleave110(chan, m.rows, m.cols, m.row_step, m.col_step)
        llr = (4.0 - 8.0 * chan).reshape(4 * windows, -1)
        rx, ev = acquired(mode), []
        for n in range(4 * windows + 60):
            away = windows + 5 <= n < windows + 5 + round(fade_s * 5)
            if rx._hear(not away, llr[min(n, len(llr) - 1)] * (not away), ev):
                break
        got = _payload(ev)
        if left >= 96 or mode.endswith("L") and fade_s < 2:
            assert got == data, left
            assert ev[-1].complete, left
        else:
            assert got[:len(data)] == data, left


def test_110_the_s_n_follows_the_signal():
    data = (MSG * 60)[:1500]
    x = mil110.transmit(data, "600S")
    sd = np.sqrt(np.mean(x ** 2) / 10 ** 1.5 / 3000 * spec.FS / 2)
    noise = np.random.default_rng(3).normal(0, sd, x.size)
    noise[5 * spec.FS:] *= 10 ** 0.5
    end = _feed(stream.Receiver110(), for_card(np.r_[x + noise, np.zeros(4000)], 9600))[-1]
    assert end.complete and 4 < end.snr_db < 11


def test_110_a_new_preamble_ends_the_wait():
    broken = mil110.transmit(MSG, "600S")[:4 * spec.FS]
    whole = mil110.transmit(b"again", "600S")
    audio = np.concatenate([broken, np.zeros(2 * spec.FS), whole, np.zeros(4000)])
    ev = _feed(stream.Receiver110(), _card(audio, snr_db=15, seed=3))
    assert [e.complete for e in ev if isinstance(e, stream.Ended)] == [False, True]
    assert _payload(ev).endswith(b"again")


@pytest.mark.parametrize("mode", ["1200S", "2400L", "300S"])
def test_4285_stream_frames_the_message(mode):
    audio = _pad(s4285.transmit(MSG, mode))
    card = _card(audio, snr_db=20, freq_hz=17.0, seed=6)
    ev = _feed(stream.Receiver4285(mode), card)
    assert isinstance(ev[0], stream.Started)
    assert isinstance(ev[-1], stream.Ended) and ev[-1].complete
    assert _payload(ev) == MSG


def test_4285_uncoded_stream():
    audio = _pad(s4285.transmit(MSG, "3600U"))
    ev = _feed(stream.Receiver4285("3600U"), _card(audio, snr_db=20, seed=6))
    assert _payload(ev)[:len(MSG)] == MSG


def test_4285_back_to_back():
    a = _pad(s4285.transmit(b"first", "600S"), tail=2000)
    b = _pad(s4285.transmit(b"second", "600S"), lead=0)
    ev = _feed(stream.Receiver4285("600S"), _card(np.concatenate([a, b]), snr_db=25, seed=8))
    assert [e.complete for e in ev if isinstance(e, stream.Ended)] == [True, True]
    assert _payload(ev) == b"firstsecond"


def test_noise_starts_nothing():
    card = for_card(np.random.default_rng(7).normal(0, 0.05, 9600 * 8), 9600)
    ev = _feed(stream.Receiver110(), card) + _feed(stream.Receiver4285("600S"), card)
    assert ev == []


# --------------------------------------------------------------------------
# The 39-tone mode

from hfmodem.bateleur import tone39  # noqa: E402

TEXT39 = b"THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG 0123456789\r\n" * 3


def _feed39(rx, card, seed=0, tail_s=10):
    """As ``_feed``, handing the receiver the front end's real audio."""
    fe = stream.FrontEnd(CARD_RATE_HZ)
    rng = np.random.default_rng(seed)
    events, i = [], 0
    while i < card.size:
        n = int(rng.integers(256, 4096))
        fe.push(card[i:i + n])
        events += rx.push(fe.audio)
        i += n
    for _ in range(tail_s * CARD_RATE_HZ // 4096):
        fe.push(np.zeros(4096, np.float32))
        events += rx.push(fe.audio)
    return events


@pytest.mark.parametrize("mode,given", [("600/33/A10.8", True), ("600/33/A10.8", False),
                                        ("2400/36/A9.7", False), ("75/12/A10.8", False)])
def test_39_stream_matches_the_message(mode, given):
    """Given the mode, or finding it from the data."""
    audio = _pad(tone39.transmit(TEXT39, mode), lead=9600)
    ev = _feed39(stream.Receiver39(mode if given else None),
                 _card(audio, snr_db=20, freq_hz=14.0, seed=2))
    starts = [e for e in ev if isinstance(e, stream.Started)]
    ends = [e for e in ev if isinstance(e, stream.Ended)]
    assert [(s.standard, s.mode) for s in starts] == [("39", tone39.mode(mode).name)]
    assert abs(starts[0].freq_hz - 14.0) < 1.0
    assert [e.complete for e in ends] == [True]
    assert abs(ends[0].snr_db - 20) < 3.0
    want = bytes(b & ((1 << tone39.mode(mode).data_bits) - 1) for b in TEXT39)
    assert _payload(ev) == want


def test_39_synchronous_through_fading():
    audio = _pad(tone39.transmit(MSG, "1200/63/S"), lead=9600)
    ev = _feed39(stream.Receiver39("1200/63/S"),
                 _card(audio, snr_db=20, freq_hz=-30.0, paths=sim.two_paths(2.0, 2.0), seed=3))
    assert _payload(ev)[:len(MSG)] == MSG
    assert [e.why for e in ev if isinstance(e, stream.Ended)] == ["signal lost"]


def test_39_stream_follows_the_sender_s_clock():
    """400 ppm walks a 30 s message 115 samples, past the guard: the reading
    follows the clock as it measures it."""
    data = MSG * 3
    audio = _pad(tone39.transmit(data, "600/33/S"), lead=9600)
    ev = _feed39(stream.Receiver39("600/33/S"),
                 _card(audio, snr_db=15, freq_hz=6.0, clock_ppm=400.0, seed=4))
    assert _payload(ev)[:len(data)] == data


def test_39_back_to_back_and_msb_first():
    a = _pad(tone39.transmit(b"first", "600/33/A10.8", order="msb"), lead=9600, tail=9600)
    b = _pad(tone39.transmit(b"second", "600/33/A10.8", order="msb"), lead=0)
    ev = _feed39(stream.Receiver39("600/33/A10.8", bit_order="msb"),
                 _card(np.concatenate([a, b]), snr_db=25, seed=8))
    assert [e.complete for e in ev if isinstance(e, stream.Ended)] == [True, True]
    assert _payload(ev) == b"firstsecond"


def test_39_noise_starts_nothing():
    card = for_card(np.random.default_rng(7).normal(0, 0.05, 9600 * 12), 9600)
    assert _feed39(stream.Receiver39(None), card, tail_s=1) == []
