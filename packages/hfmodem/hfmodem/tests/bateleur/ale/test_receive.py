# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Acquisition and agreement of the two ALE receive windows."""
import numpy as np
import pytest

from hfmodem.bateleur.ale import fsk, sim, words as W


def _receive(audio, step=800):
    rx = fsk.DualReceiver()
    audio = np.pad(audio, (0, fsk.FS))
    for i in range(0, audio.size, step):
        for event in rx.push(audio[i:i + step]):
            if isinstance(event, fsk.Received):
                yield event, rx.samples


def _call(offset=0, seed=2):
    tx = fsk.modulate(W.call("JOE", "SAMUEL", scan_words=4))
    return sim.air(tx, snr_db=3, freq_hz=offset, seed=seed)


def _addresses(audio):
    return [(r.frame.to, r.frame.caller) for r, _ in _receive(audio)]


@pytest.mark.parametrize("hz,db", [(2750, 0), (500, 0), (2900, 6), (3000, 10),
                                    (400, 10), (2750, -6), (2750, -10), (1375, 0)])
def test_call_beside_a_carrier(hz, db):
    audio = _call()
    audio += 10 ** (db / 20) * np.cos(2 * np.pi * hz * np.arange(audio.size) / fsk.FS)
    assert _addresses(audio) == [(["JOE"], "SAMUEL")]


def test_carrier_persists_as_the_call_raises_total_power():
    audio = _call(seed=12)
    phase = np.random.default_rng(789).uniform(0, 2 * np.pi)
    audio += 10 ** (-6 / 20) * np.cos(2 * np.pi * 2750 * np.arange(audio.size) / fsk.FS + phase)
    assert _addresses(audio) == [(["JOE"], "SAMUEL")]


@pytest.mark.parametrize("pair,baud,db,seed", [
    ((2750, 2920), 45.45, -6, 2), ((2750, 2920), 45.45, -6, 4),
    ((450, 650), 100, -3, 2), ((450, 650), 100, -3, 6)])
def test_call_beside_fsk(pair, baud, db, seed):
    audio = _call(seed=seed)
    symbols = (np.arange(audio.size) * baud / fsk.FS).astype(int)
    tones = np.random.default_rng(777 + seed).choice(pair, symbols[-1] + 1)
    audio += 10 ** (db / 20) * np.cos(2 * np.pi * np.cumsum(tones[symbols]) / fsk.FS)
    assert _addresses(audio) == [(["JOE"], "SAMUEL")]


def _beside_voice(seed):
    audio = _call(seed=seed)
    rng = np.random.default_rng(777 + seed)
    t = np.arange(audio.size) / fsk.FS
    pitch = rng.uniform(100, 160)
    voice = np.zeros_like(t)
    for f in np.arange(pitch, 3000, pitch):
        gain = (np.exp(-((f - 600) / 220) ** 2) + 0.6 * np.exp(-((f - 1500) / 340) ** 2)
                + 0.3 * np.exp(-((f - 2400) / 300) ** 2))
        voice += gain * np.cos(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    voice *= 1 + 0.9 * np.sin(2 * np.pi * 7 * t)
    return audio + 10 ** (6 / 20) * voice / np.sqrt(2 * np.mean(voice ** 2))


def test_calls_beside_voiced_interference():
    heard = sum((["JOE"], "SAMUEL") in _addresses(_beside_voice(seed)) for seed in range(20))
    assert heard >= 5


@pytest.mark.parametrize("hz", [-500, -250, -125, 125, 200, 500])
def test_shifted_call_with_a_carrier_on_a_nominal_tone(hz):
    audio = _call(hz)
    audio += np.cos(2 * np.pi * 1500 * np.arange(audio.size) / fsk.FS)
    assert _addresses(audio) == [(["JOE"], "SAMUEL")]


def test_two_callers_60_hz_apart():
    audio = _call()
    second = fsk.modulate(W.call("JOE", "ROBERT", scan_words=4), freq_hz=60)
    start = fsk.FS // 2
    audio[start:start + second.size] += second
    assert _addresses(audio) in ([(["JOE"], "SAMUEL")], [(["JOE"], "ROBERT")])


def test_a_repeated_last_word_with_high_ber():
    words = W.call("JOE", "ABCDEF", scan_words=2)

    def reading(ws, snr):
        audio = sim.air(fsk.modulate(ws), snr_db=snr, preset="moderate", seed=2)
        (r, _), = _receive(audio)
        return r

    clean = reading(words, 10)
    repeated = reading(words + [words[-1]], -4)
    assert clean.frame.caller == "ABCDEF" and repeated.frame.caller == "ABCDEFDEF"
    assert clean.ber + 10 < repeated.ber
    for a, b in ((clean, repeated), (repeated, clean)):
        assert fsk._merged(a, b).frame.caller == "ABCDEF"


def test_a_complete_call_is_reported_at_the_first_missed_word():
    tx = fsk.modulate(W.call("JOE", "SAM", scan_words=2))
    tx[-(W.TRIPLE_BITS // 3 * fsk.SPS):] *= 0.07
    audio = sim.air(tx, snr_db=14, seed=2)
    (r, at), = _receive(audio, step=160)
    assert (r.frame.to, r.frame.caller) == (["JOE"], "SAM")
    assert at - (fsk.FS // 2 + tx.size) <= 0.42 * fsk.FS


def test_noise_after_the_last_word_does_not_extend_a_caller():
    tx = fsk.modulate(W.call("JOE", "SAMUEL", scan_words=4))
    audio = sim.air(tx, snr_db=0, seed=7)
    assert _addresses(audio) == [(["JOE"], "SAMUEL")]


def test_a_faded_call_uses_both_copies_of_the_leading_address():
    tx = fsk.modulate(W.call("93D", "SAMUEL", scan_words=2))
    audio = sim.air(tx, snr_db=2, preset="ale-poor", seed=15)
    (r, _), = _receive(audio, step=160)
    assert (r.frame.to, r.frame.caller) == (["93D"], "SAMUEL")
    assert len(set(fsk._slots(r.words))) == 6


def test_a_gap_among_identical_to_words_is_one_destination():
    tx = fsk.modulate(W.call("93D", "SAM", scan_words=4))
    audio = sim.air(tx, snr_db=2, preset="ale-poor", seed=11)
    (r, _), = _receive(audio, step=160)
    assert (r.frame.to, r.frame.caller) == (["93D"], "SAM")


def test_a_call_ends_while_a_carrier_continues_on_an_ale_tone():
    tx = fsk.modulate(W.call("JOE", "SAMUEL", scan_words=4))
    audio = np.pad(sim.air(tx, snr_db=10, seed=0), (0, 19 * fsk.FS))
    start = fsk.FS // 2 + tx.size // 2
    audio[start:] += np.cos(2 * np.pi * 1500 * np.arange(audio.size - start) / fsk.FS)
    (r, at), = _receive(audio, step=160)
    assert (r.frame.to, r.frame.caller) == (["JOE"], "SAMUEL")
    assert at - r.end <= 2 * W.TRIPLE_BITS // 3 * fsk.SPS + 160


def test_a_noisy_call_is_reported_within_the_reply_interval():
    tx = fsk.modulate(W.call("JOE", "SAMUEL", scan_words=4))
    audio = sim.air(tx, snr_db=-7, seed=0)
    (r, at), = _receive(audio, step=160)
    assert (r.frame.to, r.frame.caller) == (["JOE"], "SAMUEL")
    assert at - (fsk.FS // 2 + tx.size) <= 0.65 * fsk.FS


def test_the_peer_conclusion_is_merged_at_two_words():
    rx = fsk.DualReceiver()
    word = W.TRIPLE_BITS // 3 * fsk.SPS
    ws = W.call("JOE", "SAMUEL")
    words = [fsk.Heard(w, i * word, 0, 40, 1.0) for i, w in enumerate(ws, 1)]
    short = fsk.Received(W.parse(ws[:-1]), words[:-1], 0, words[-2].end, 8, 10, 0)
    rx.push(np.zeros(short.end + 2 * word))
    rx._held = [(0, short)]
    peer = rx.parts[1]
    peer._frame = words
    peer._concluded = True
    (report,) = rx.push(np.zeros(0))
    assert report.frame.caller == "SAMUEL"


@pytest.mark.parametrize("blocks", [W.dtm_blocks, W.dbm_blocks])
def test_a_block_is_repaired_from_the_peer_without_waiting_for_its_conclusion(blocks):
    data = b"HELLO"
    tx = fsk.modulate(W.call("JOE", "SAM", message=blocks(data)[0]))
    (call, _), = _receive(sim.air(tx, snr_db=14, seed=2))
    rx = fsk.DualReceiver()
    rx.push(np.zeros(call.end + 2 * W.TRIPLE_BITS // 3 * fsk.SPS))
    peer = rx.parts[1]
    peer._frame = call.words[:-1]
    peer._dbm_done = call.frame.dbm
    if call.frame.dbm:
        call.frame.dbm = W.parse([h.word for h in call.words]).dbm
    else:
        from dataclasses import replace
        call.words[-3] = replace(call.words[-3], errors=-1, word=0)
        call.frame = W.parse([h.word for h in call.words], {len(call.words) - 3})
    assert not (call.frame.dtm or call.frame.dbm)[0].ok
    rx._held = [(0, call)]
    (report,) = rx.push(np.zeros(0))
    block, = report.frame.dtm or report.frame.dbm
    assert block.ok and block.data == data
    assert report.frame.caller == "SAM"
