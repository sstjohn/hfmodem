# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""HF packet at 300 baud, our transmitter to our receiver."""
import numpy as np
import pytest

from hfmodem.ax25.frame import ui_frame
from hfmodem.bateleur import sim
from hfmodem.brubru import fsk

RAW = ui_frame('W9SSJ', 'APRS', b'!4300.00N/08900.00W-300 baud, two tones', ('WIDE1-1',))
QUIET = np.zeros(4800)


def burst(form='ax25', centre=fsk.CENTRE, raw=RAW):
    return np.concatenate((QUIET, fsk.modulate(fsk.line(raw, form), centre), QUIET))


def read(audio, **options):
    return fsk.receive(audio, **options)


@pytest.mark.parametrize('form', fsk.FORMS)
@pytest.mark.parametrize('off', (-140, -100, -37, 0, 62, 100, 140))
def test_every_form_is_read_off_tune(form, off):
    audio = sim.channel(burst(form, 1500 + off), snr_db=3, seed=off + 200)
    got = read(audio)
    assert {f for d in got for f in d.frames} == {RAW}
    # An FX.25 block holds a plain frame, which an ordinary receiver reads as one.
    assert len(got) == 1
    assert got[0].centre == pytest.approx(1500 + off, abs=26)


@pytest.mark.parametrize('form,snr', (('ax25', 0), ('fx25', -1), ('il2p', -2)))
def test_every_form_is_read_in_noise(form, snr):
    good = sum(any(RAW in d.frames for d in read(sim.channel(burst(form), snr_db=snr, seed=seed)))
               for seed in range(10))
    assert good >= 9


@pytest.mark.parametrize('preset,snr,least', (('good', 15, 8), ('moderate', 15, 7)))
def test_frames_are_read_through_fading(preset, snr, least):
    good = sum(any(RAW in d.frames for d in read(sim.channel(burst('ax25', 1530), snr_db=snr, preset=preset, seed=seed)))
               for seed in range(12))
    assert good >= least


@pytest.mark.parametrize('weak', (1400, 1600))
def test_a_frame_is_read_while_one_tone_is_faded(weak):
    audio = burst()
    spectrum = np.fft.rfft(audio)
    tones = np.fft.rfftfreq(len(audio), 1 / fsk.RATE)
    spectrum[np.abs(tones - weak) < 100] *= 10 ** (-14 / 20)
    faded = np.fft.irfft(spectrum, len(audio))
    assert any(RAW in d.frames for d in read(sim.channel(faded, snr_db=10, seed=3)))


def test_frames_back_to_back_and_in_pieces():
    raws = [ui_frame('W9SSJ', 'N0CALL', bytes([65 + n]) * (3 + 9 * n)) for n in range(4)]
    audio = np.concatenate([part for raw in raws for part in (fsk.modulate(fsk.line(raw)), np.zeros(700))] + [QUIET])
    receiver, got = fsk.Receiver(), []
    for at in range(0, len(audio), 777):
        got += receiver.feed(audio[at:at + 777])
    assert [d.frames[0] for d in got + receiver.finish()] == raws


def test_noise_and_steady_tones_make_no_frames():
    rng = np.random.default_rng(20)
    receiver = fsk.Receiver()
    for second in range(60):
        audio = rng.standard_normal(fsk.RATE)
        if second > 30:
            audio += 3 * np.cos(2 * np.pi * 1400 * np.arange(fsk.RATE) / fsk.RATE)
        assert receiver.feed(audio) == []


def test_repair_reads_more_frames_and_no_wrong_ones():
    rng = np.random.default_rng(5)
    raws = [ui_frame('W9SSJ', 'APRS', bytes(rng.integers(32, 126, 40).astype(np.uint8))) for _ in range(60)]
    audio = np.concatenate([part for raw in raws for part in (fsk.modulate(fsk.line(raw, lead=40)), np.zeros(1200))])
    noisy = sim.channel(audio, snr_db=-3, seed=9)
    got, plain = ([f for d in read(noisy, repair=repair) for f in d.frames] for repair in (True, False))
    assert set(plain) < set(got) <= set(raws)


def test_held_from_the_first_flags_to_the_end():
    receiver = fsk.Receiver()
    audio = burst()
    end = len(audio) - len(QUIET)
    assert not receiver.held
    receiver.feed(audio[:len(QUIET) + 4800])
    assert receiver.held and receiver.preambles
    receiver.feed(audio[len(QUIET) + 4800:end - 3000])
    assert receiver.held
    receiver.feed(np.concatenate((audio[end - 3000:], QUIET)))
    assert not receiver.held


def test_bad_audio_and_forms_are_refused():
    with pytest.raises(ValueError):
        fsk.Receiver().feed(np.array([np.nan]))
    with pytest.raises(ValueError):
        fsk.line(RAW, 'afsk')
