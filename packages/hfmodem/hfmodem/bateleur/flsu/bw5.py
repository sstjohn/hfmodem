# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Burst waveform 5: 256 lead-in symbols, 576 of preamble and 1600 of data, 8-PSK
at 2400 a second on 1800 Hz.

The receiver finds the preamble at any carrier offset within 75 Hz, takes
the channel from it, and follows the channel through the data."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.linalg import hadamard
from scipy.special import logsumexp

from .. import phy
from ..fec import encode_tailbiting, viterbi_tailbiting
from ..spec import BAUD, FS, SPS, psk8
from ..stream import FrontEnd
from . import pdu as P


def _tribits(digits: str) -> np.ndarray:
    return np.array([int(c) for c in digits])


LEAD_IN = _tribits(
    "2616163060115006262162327643023527515176171544072262226333773245"
    "0747772316765705107624027554151567302766407432266747202721546232"
    "1607112622022367171715772220434206760507174123467220644664226534"
    "2357710003120162744325456425622470623725424155361132757073500120")
PREAMBLE = _tribits(
    "4473771047166550640601622735154556602040702637152323711700074523"
    "2373103425666523276766101265651435265652520026704225025152123417"
    "4105114162652231710604623361504251467215414771541702624711306421"
    "7325404454677267114605166123253452041465263223077022166605134516"
    "7222137570665724030614340154515765647701435615715310550422252453"
    "6263504007351455252663760271435261206517106304760504157046617051"
    "6064661463321441467262461050405442527244736475656553234757271553"
    "0354213715443755547077105470467100345470332220327003053714235357"
    "1331011651515070257677310314235140217117450100366663732603751016")
SPREAD = _tribits(
    "0243364576705543543707626246724755707333733142370277351014050000"
    "6501276552733321256134210123647522627652465472510077354214270340"
    "0077354214270340105260351051525632371220713642627437672317415154"
    "7112367766122417755477507375775066613444033214545311125171572006")
WALSH = 64
BLOCKS = 25
DATA = BLOCKS * WALSH
SYMBOLS = 256 + 576 + DATA
SHORT_S = (576 + DATA) / BAUD
_ORDER = np.arange(100).reshape(10, 10).T.ravel()
_CHIPS = np.tile(4 * (hadamard(16) < 0), 4)

EACH, ONCE, NONE = "each", "once", "none"


def _walsh(bits) -> np.ndarray:
    return np.roll(encode_tailbiting(bits), 12)[_ORDER].reshape(BLOCKS, 4) @ (8, 4, 2, 1)


def symbols(bits, *, lead_in: bool = True) -> np.ndarray:
    chips = _CHIPS[_walsh(bits)].ravel() + np.resize(SPREAD, DATA)
    return np.concatenate([LEAD_IN if lead_in else LEAD_IN[:0], PREAMBLE, chips % 8])


def audio(messages, *, lead_in: str = EACH, trim: bool = True) -> np.ndarray:
    """Messages back to back at ``FS``, each a `pdu.Pdu` or 50 bits. The lead-in
    goes before every burst, or only before the first, as Harris radios do it."""
    if lead_in not in (EACH, ONCE, NONE):
        raise ValueError(f"lead_in is each, once or none, not {lead_in!r}")
    return phy.modulate(np.concatenate([
        symbols(P.encode(m) if isinstance(m, P.Pdu) else m,
                lead_in=lead_in == EACH or lead_in == ONCE and not i)
        for i, m in enumerate(messages)]), trim)


@dataclass(frozen=True)
class Heard:
    bits: str
    pdu: P.Pdu | None                          # None: the check failed, or it is scrambled
    start: int                                 # sample of the preamble's first symbol
    end: int
    freq_hz: float
    quality: float                             # agreement with the code, 1 at best


_SPS = 2
_PART = 16
_PARTS = PREAMBLE.size // _PART
_NFFT = 128
_BANKS_HZ = (-37.5, 37.5)
_FOUND = 28.0
_CHECKED, _UNCHECKED = 0.8, 0.98                # agreement asked of a message
_REACH = 28                                    # half-symbols of channel either side
_NEAR = 48
_SCAN = 2048
_BEYOND = _TAIL = 3                            # blocks checked after the data
_LONGER = 0.5
_SPAN = (PREAMBLE.size + DATA + _BEYOND * WALSH) * _SPS + _REACH
_MEMORIES = (8.0, 2.5, 1.0)
_ZERO = [np.arange(16) >> j & 1 == 0 for j in (3, 2, 1, 0)]


class _Search:
    """How far above noise the preamble stands at each half-symbol."""

    def __init__(self) -> None:
        self.span = PREAMBLE.size * _SPS
        self.size = next_fast_len(_SCAN + self.span)
        n = np.arange(PREAMBLE.size)
        self.refs = []
        for bank in _BANKS_HZ:
            ref = np.zeros((_PARTS, self.size), complex)
            ref[n // _PART, n * _SPS] = psk8(PREAMBLE) * np.exp(2j * np.pi * bank * n / BAUD)
            self.refs.append(np.conj(fft(ref)))
        self.bins = np.fft.fftfreq(_NFFT, _PART / BAUD)

    def __call__(self, y: np.ndarray):
        """Score and carrier offset at the first ``_SCAN`` half-symbols of ``y``."""
        y = y[:_SCAN + self.span]
        spec = fft(y, self.size)
        power = np.cumsum(np.r_[0.0, np.abs(y) ** 2])
        at = np.arange(_SCAN)
        energy = (power[at + self.span] - power[at]) / _SPS + 1e-20
        score, freq = np.zeros(_SCAN), np.zeros(_SCAN)
        for bank, ref in zip(_BANKS_HZ, self.refs):
            tone = np.abs(fft(ifft(spec * ref)[:, :_SCAN], _NFFT, axis=0)) ** 2
            best = tone.argmax(axis=0)
            got = tone[best, at] / energy
            freq = np.where(got > score, bank + self.bins[best], freq)
            score = np.maximum(score, got)
        return score, freq


def _taps(y: np.ndarray, ref: np.ndarray, at: int, lags: np.ndarray) -> np.ndarray:
    rows = y[at + lags[:, None] + _SPS * np.arange(ref.shape[-1])]
    return rows @ np.conj(ref.T) / ref.shape[-1]


def _read(y: np.ndarray, at: int, freq_hz: float):
    """The 50 bits after a preamble at ``at``, the refined offset, and how well
    the bits agree with the code, and how far the blocks seem to run on past
    25, as the longer bursts that share the preamble do."""
    lags = np.arange(-_REACH, _REACH + 1)
    ref, n = psk8(PREAMBLE), PREAMBLE.size
    t = np.arange(y.size) / (BAUD * _SPS)
    z = y * np.exp(-2j * np.pi * freq_hz * t)
    known = np.array([_taps(z, ref[k:k + WALSH], at + k * _SPS, lags) for k in range(0, n, WALSH)])
    step = np.angle(np.sum(known[1:] * np.conj(known[:-1])))
    turn = step / (2 * np.pi) * BAUD / WALSH
    known *= np.exp(-1j * step * np.arange(len(known)))[:, None]
    z, freq_hz = z * np.exp(-2j * np.pi * turn * (t - at / (BAUD * _SPS))), freq_hz + turn
    heard = np.array([_taps(z, psk8(_CHIPS + SPREAD[b % 4 * WALSH:][:WALSH]),
                            at + (n + b * WALSH) * _SPS, lags) for b in range(BLOCKS + _BEYOND)])
    power = np.mean(np.abs(z[at:at + (n + DATA) * _SPS]) ** 2)
    level = np.mean(np.abs(known) ** 2, axis=0) - power / WALSH
    keep = level > max(0.02 * level.max(), 2.5 * power / WALSH / np.sqrt(len(known)))
    keep[np.argmax(level)] = True
    known, heard = known[:, keep], heard[:, keep]
    beyond, heard = heard[BLOCKS:], heard[:BLOCKS]
    noise = max(power - level[keep].sum() / _SPS, 0.02 * power)
    best = None
    for memory in _MEMORIES:
        got = _follow(known, heard, noise, memory)
        if best is None or got[1] > best[1]:
            best = got
        if got[1] > _CHECKED and P.decode(got[0]) is not None:
            best = got
            break
    return best[0], freq_hz, best[1], _runs_on(heard, beyond, best[0])


def _runs_on(heard, beyond, bits) -> float:
    """How far the blocks after the 25th look like more of them: 0 for noise, 1
    for blocks as strong as the last data."""
    sent = _walsh(bits)
    last = np.arange(BLOCKS - _TAIL, BLOCKS)
    h = heard[last, :, sent[last]].mean(axis=0)
    h /= np.linalg.norm(h) + 1e-20
    data = np.real(np.einsum("l,blw->bw", np.conj(h), heard))
    other = np.ones(data.shape, bool)
    other[np.arange(BLOCKS), sent] = False
    floor = 1.77 * data[other].std()
    level = data[last, sent[last]].mean()
    after = np.real(np.einsum("l,blw->bw", np.conj(h), beyond[:_TAIL])).max(axis=1).mean()
    return float((after - floor) / max(level - floor, 1e-20))


def _follow(known, heard, noise, memory):
    """Decode with a channel remembered for ``memory`` blocks: first forwards,
    then from both sides of each block with the bits just decoded. A block has no
    say in its own channel, so agreement is evidence."""
    b = np.arange(-len(known), BLOCKS)
    kernel = np.exp(-np.abs(b[:, None] - b) / memory)
    np.fill_diagonal(kernel, 0.0)
    kernel /= kernel.sum(axis=0)
    forward = np.exp(-1 / memory)
    h = np.zeros(known.shape[1], complex)
    total = 0.0
    for row in known:
        h, total = forward * h + row, forward * total + 1
    like = np.empty((BLOCKS, 16))
    for i, block in enumerate(heard):
        like[i] = 2 * WALSH / noise * np.real(np.conj(h / total) @ block)
        weight = np.exp(like[i] - logsumexp(like[i]))
        h, total = forward * h + block @ weight, forward * total + 1
    bits, agrees = _decide(like)
    for _ in range(3):
        sent = _walsh(bits)
        rows = np.concatenate([known, heard[np.arange(BLOCKS), :, sent]])
        smooth = (kernel.T @ rows)[len(known):]
        like = 2 * WALSH / noise * np.real(np.einsum("bl,blw->bw", np.conj(smooth), heard))
        again, agrees = _decide(like)
        if np.array_equal(again, bits):
            break
        bits = again
    return bits, agrees


def _decide(like: np.ndarray):
    soft = np.stack([logsumexp(like[:, zero], axis=1) - logsumexp(like[:, ~zero], axis=1)
                     for zero in _ZERO], axis=1)
    coded = np.empty(100)
    coded[_ORDER] = soft.ravel()
    coded = np.roll(coded, -12)
    bits = viterbi_tailbiting(coded)
    signs = 1.0 - 2.0 * encode_tailbiting(bits)
    return bits, float(coded @ signs / (np.sum(np.abs(coded)) + 1e-20))


class Receiver:
    """Audio in (at ``FS``, any chunk size), messages out."""

    def __init__(self) -> None:
        self._front = FrontEnd(FS)
        self._search = _Search()
        self._y = np.zeros(_REACH, complex)
        self._base = -_REACH                   # half-symbol number of _y[0]
        self._phase = 0

    def push(self, audio: np.ndarray) -> list[Heard]:
        y = self._front.push(audio)
        self._y = np.r_[self._y, y[self._phase::_SPS]]
        self._phase = (self._phase - y.size) % _SPS
        out = []
        while self._y.size >= _REACH + _SCAN + _SPAN:
            out += self._step()
        return out

    def flush(self) -> list[Heard]:
        return self.push(np.zeros((_SCAN + 2 * _SPAN) * _SPS))

    def _step(self) -> list[Heard]:
        score, freq = self._search(self._y[_REACH:])
        over = np.flatnonzero(score > _FOUND)
        if not over.size:
            return self._drop(_SCAN)
        if over[0] and over[0] + _NEAR > _SCAN:
            return self._drop(int(over[0]))
        at = int(over[0] + np.argmax(score[over[0]:over[0] + _NEAR]))
        bits, freq_hz, agrees, runs_on = _read(self._y, at + _REACH, freq[at])
        pdu = P.decode(bits)
        start = (self._base + _REACH + at) * _SPS - phy.PULSE_SPAN * SPS
        if agrees < (_UNCHECKED if pdu is None else _CHECKED) or pdu is None and runs_on > _LONGER:
            return self._drop(at + _NEAR)
        size = (PREAMBLE.size + DATA) * _SPS
        self._drop(at + size - _NEAR)
        return [Heard("".join(map(str, bits)), pdu, start, start + size * _SPS, float(freq_hz), agrees)]

    def _drop(self, n: int) -> list[Heard]:
        self._y = self._y[n:]
        self._base += n
        return []
