# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Aviation SELCAL: codes, calls through what HF and a radio do to them, and what must
not be taken for a call."""
from __future__ import annotations

import socket
import tomllib

import numpy as np
import pytest
from scipy.signal import hilbert, resample_poly

from hfmodem.bateleur.measure import spectrum
from hfmodem.bateleur.selcall import fsk
from hfmodem.bateleur.selcall.code import Call
from hfmodem.core import config
from hfmodem.core.occupied import keyed_hz
from hfmodem.peregrine import selcal as S
from hfmodem.peregrine.selcal_station import SelcalHost, SelcalModem
from hfmodem.tests.core.test_link import _repo

T = 1.0 / S.FS


def _on_air(x, *, snr_db=20.0, offset=0.0, clock=1.0, before=1.0, after=1.0, seed=0):
    """A call in noise, ``snr_db`` in 3 kHz, tuned ``offset`` Hz off."""
    rng = np.random.default_rng(seed)
    if clock != 1.0:
        x = np.interp(np.arange(0, x.size - 1, clock), np.arange(x.size), x)
    x = np.real(hilbert(x) * np.exp(2j * np.pi * offset * np.arange(x.size) * T))
    x = np.concatenate([np.zeros(round(before * S.FS)), x, np.zeros(round(after * S.FS))])
    return x + rng.normal(size=x.size) * 0.45 * np.sqrt(4 / 3) * 10 ** (-snr_db / 20)


def _heard(x, chunk=1024):
    rx = S.Receiver()
    return [h for k in range(0, x.size, chunk) for h in rx.push(x[k:k + chunk])] + rx.flush()


def _codes(x):
    return [h.code for h in _heard(x)]


def _speech(seconds, seed):
    """Voiced syllables: harmonics of a wandering pitch under two moving formants."""
    rng = np.random.default_rng(seed)
    out = []
    while sum(map(len, out)) < seconds * S.FS:
        n = int(rng.uniform(0.12, 0.7) * S.FS)
        pitch = np.interp(np.arange(n), [0, n // 2, n], rng.uniform(90, 230) * rng.uniform(0.93, 1.07, 3))
        ph = 2 * np.pi * np.cumsum(pitch) * T
        f1, f2 = rng.uniform(300, 800), rng.uniform(900, 2300)
        x = sum(np.sin(k * ph) * sum(np.exp(-((k * pitch - f) / 130) ** 2) for f in (f1, f2))
                for k in range(1, 25))
        out += [x * np.sin(np.linspace(0, np.pi, n)) ** 0.5, np.zeros(int(rng.uniform(0, 0.25) * S.FS))]
    return np.concatenate(out)


# -- codes and the call --------------------------------------------------------------


@pytest.mark.parametrize("written, code", [("AB-CD", "AB-CD"), ("cdab", "CD-AB"), ("S9-T1", "S9-T1"), ("AZ-18", "AZ-18")])
def test_a_code_reads_as_written(written, code):
    assert S.parse(written) == code


@pytest.mark.parametrize("bad", ["BA-CD", "AB-DC", "1A-BC", "AB-AC", "AA-BC", "AB-C", "AI-BC", "AB-C0", "ABC-D", ""])
def test_what_is_not_a_code_is_refused(bad):
    with pytest.raises(ValueError):
        S.parse(bad)


def test_there_are_as_many_codes_as_are_published():
    def count(tones):
        n = len(tones)
        return n * (n - 1) // 2 * ((n - 2) * (n - 3) // 2)
    assert count("ABCDEFGHJKLMPQRS") == 10920
    assert set(S.TONES) == set("ABCDEFGHJKLMPQRSTUVWXYZ123456789")


def test_a_call_keeps_to_the_standard():
    x = S.call_audio("AS-T9")
    on = np.flatnonzero(np.abs(x) > 1e-3)
    gap = np.diff(on).max() * T
    assert 0.75 <= (on[-1] - on[0]) * T / 2 - gap / 2 <= 1.25 and 0.1 <= gap <= 0.3
    assert np.abs(x).max() <= 0.9
    for pulse, tones in ((x[:S.FS], "AS"), (x[-S.FS:], "T9")):
        p = np.abs(np.fft.rfft(pulse * np.hanning(pulse.size), 16 * S.FS)) ** 2
        hz = np.arange(p.size) / 16
        near = [np.abs(hz - S.TONES[t]) < 5 for t in tones]
        for t, k in zip(tones, near):
            assert hz[k][np.argmax(p[k])] == pytest.approx(S.TONES[t], rel=0.0005)
        assert abs(10 * np.log10(p[near[0]].max() / p[near[1]].max())) < 0.5
        assert p[near[0] | near[1]].sum() > 0.99 * p.sum()


def test_a_call_keeps_to_its_band():
    lo, hi = spectrum(resample_poly(np.concatenate([S.call_audio("AS-T9")] * 3), 6, 5))
    assert keyed_hz("air-selcal")[0] <= lo and hi <= keyed_hz("air-selcal")[1]


# -- hearing it ----------------------------------------------------------------------


@pytest.mark.parametrize("code", ["AB-CD", "RS-PQ", "JK-DR", "89-7S", "AS-T9", "GZ-H1"])
def test_every_part_of_the_alphabet_is_heard(code):
    code = S._write(*code.split("-"))
    x = _on_air(S.call_audio(code))
    (h,) = _heard(x)
    assert (h.code, h.others) == (code, ())
    assert abs(h.offset_hz) < 1 and h.start == pytest.approx(S.FS, abs=0.1 * S.FS)


@pytest.mark.parametrize("offset", [-90, -35, 12, 80])
@pytest.mark.parametrize("code", ["AB-CD", "KR-CH", "AT-BU", "LW-29"])
def test_a_mistuned_receiver_still_reads_the_code(code, offset):
    (h,) = _heard(_on_air(S.call_audio(code), offset=offset))
    assert code in (h.code, *h.others)
    if h.code == code:
        assert h.offset_hz == pytest.approx(offset, abs=3)


def test_neighbouring_tones_that_fit_two_codes_say_so():
    (h,) = _heard(_on_air(S.call_audio("AT-BU")))
    assert h.code == "AT-BU" and "BT-CU" in h.others


@pytest.mark.parametrize("pulse, gap", [(0.75, 0.1), (0.75, 0.3), (1.25, 0.1), (1.25, 0.3)])
def test_the_timing_the_standard_allows_is_heard(pulse, gap):
    assert _codes(_on_air(S.call_audio("FM-BG", pulse_s=pulse, gap_s=gap))) == ["FM-BG"]


def test_a_weak_call_and_a_wrong_clock_are_heard():
    assert _codes(_on_air(S.call_audio("DK-PR"), snr_db=-10)) == ["DK-PR"]
    assert _codes(_on_air(S.call_audio("DK-PR"), clock=1.006)) == ["DK-PR"]


def test_a_call_through_a_carrier_and_an_am_detector_is_heard():
    x = _on_air(S.call_audio("AS-BQ"), snr_db=25)
    assert _codes(x + 0.5 * np.sin(2 * np.pi * 1000 * np.arange(x.size) * T)) == ["AS-BQ"]
    assert _codes(x + 0.25 * x ** 2) == ["AS-BQ"]


def test_a_call_after_speech_and_one_sent_twice_are_heard():
    call = S.call_audio("EQ-CF")
    x = np.concatenate([_speech(3, 1), np.zeros(800), call, np.zeros(3200), call, np.zeros(800), _speech(3, 2)])
    assert _codes(x) == ["EQ-CF", "EQ-CF"]


# -- what is not a call --------------------------------------------------------------


def test_noise_and_speech_are_not_calls():
    rng = np.random.default_rng(3)
    assert _codes(rng.normal(size=60 * S.FS)) == []
    x = _speech(90, 4)
    assert _codes(x + 0.05 * rng.normal(size=x.size)) == []


def test_part_of_a_call_is_not_a_call():
    x = S.call_audio("AB-CD")
    assert _codes(_on_air(x[:round(1.1 * S.FS)])) == []
    held = np.concatenate([x[:S.FS]] * 3)
    assert _codes(_on_air(held)) == []


def test_marine_and_land_selcall_is_another_thing():
    assert _codes(fsk.call_audio(Call("selcall", "1234", "5678"))) == []
    assert fsk.receive(_on_air(S.call_audio("RS-79"))) == []


# -- on a station --------------------------------------------------------------------


def _modem(codes=(), end=1):
    sent = []
    m = SelcalModem(codes, send=lambda audio, rate: sent.append((audio, rate)) or end, card_rate=S.FS)
    return m, SelcalHost(m, port=0), sent


def test_a_station_says_which_calls_are_its_own():
    m, host, _ = _modem(["AB-CD"])
    at = 0
    for code in ("AB-CD", "CD-AB"):
        x = _on_air(S.call_audio(code))
        x = np.concatenate([x, np.zeros(2 * S.FS)])
        m._audio(at, x.astype(np.float32))
        at += x.size
    assert list(host.log) == ["CALL AB-CD MINE OFFSET +0", "CALL CD-AB OFFSET +0"]


def test_a_station_sends_a_call_and_does_not_hear_itself():
    m, host, sent = _modem(["AB-CD"], end=3 * S.FS)
    m.call("ab-cd")
    (audio, rate), = sent
    assert rate == S.FS and _codes(_on_air(audio)) == ["AB-CD"]
    m._audio(0, np.concatenate([audio, np.zeros(5 * S.FS)]).astype(np.float32))
    assert list(host.log) == ["SENT AB-CD"]


def test_a_refused_call_is_told():
    m, host, _ = _modem(end="channel busy")
    m.call("AB-CD")
    assert list(host.log) == ["SEND FAILED AB-CD transmission refused: channel busy"]


def test_the_port_takes_commands():
    m, host, sent = _modem(["AB-CD"])
    m.start()
    host.start_background()
    try:
        with socket.create_connection(("127.0.0.1", host.port), timeout=10) as s:
            f = s.makefile("rw", newline="\r\n")
            def ask(line):
                f.write(line + "\n")
                f.flush()
                return f.readline().strip()
            assert ask("STATUS") == "OK STATUS CODES AB-CD"
            assert ask("CALL BA-CD").startswith("ERR 'BA-CD' is not a SELCAL code: it would be written AB-CD")
            assert ask("CALL").startswith("ERR CALL <code>")
            assert ask("HOP").startswith("ERR unknown command")
            assert {ask("CALL AB-CD"), f.readline().strip()} == {"OK CALL AB-CD", "SENT AB-CD"}
    finally:
        host.stop()
        m.stop()
    assert len(sent) == 1


def test_the_example_station_file_and_a_bad_code():
    raw = tomllib.loads((_repo() / "examples" / "station.toml").read_text())
    raw["protocols"]["air-selcal"]["enabled"] = True
    assert config.parse(raw).protocols["air-selcal"].addresses
    raw["protocols"]["air-selcal"]["addresses"] = ["BA-CD"]
    with pytest.raises(config.ConfigError, match="AB-CD"):
        config.parse(raw)
