# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The Reed-Solomon identifier: a 1.4 s burst of 16-tone MFSK that names the
mode sent after it.

A code is 12 bits, sent as fifteen tones of a (15,3) Reed-Solomon codeword over
GF(16). Codes above the first list follow ``ESCAPE`` and ten tones of silence.
"""
from __future__ import annotations

import numpy as np

from hfmodem.core.rates import CARD_RATE_HZ

TONES = 16
SYMBOLS = 15
SYMBOL_S = 1024 / 11025
SPACING_HZ = 11025 / 1024
#: The tone that sits on the announced centre.
CENTRE_TONE = 7
ESCAPE = 6
ESCAPE_GAP = 10
#: Silence between the burst and the mode it announces, in tones.
TRAIL = 5
RAMP_S = 0.005

MODES = {
    1: "BPSK31", 2: "BPSK63", 3: "QPSK63", 4: "BPSK125", 5: "QPSK125", 7: "PSKFEC31",
    8: "PSK10", 9: "MT63-500-LG", 10: "MT63-500-ST", 11: "MT63-500-VST", 12: "MT63-1000-LG",
    13: "MT63-1000-ST", 14: "MT63-1000-VST", 15: "MT63-2000-LG", 17: "MT63-2000-ST",
    18: "MT63-2000-VST", 19: "PSKAM10", 20: "PSKAM31", 21: "PSKAM50", 22: "PSK63F",
    23: "PSK220F", 24: "CHIP-64", 25: "CHIP-128", 26: "CW", 27: "CCW-OOK-12",
    28: "CCW-OOK-24", 29: "CCW-OOK-48", 30: "CCW-FSK-12", 31: "CCW-FSK-24", 33: "CCW-FSK-48",
    34: "PACTOR1-FEC", 35: "PACKET-300", 36: "PACKET-1200", 37: "ASCII-7", 38: "ASCII-8",
    39: "RTTY-45", 40: "RTTY-50", 41: "RTTY-75", 42: "AMTOR-FEC", 43: "THROB-1",
    44: "THROB-2", 45: "THROB-4", 46: "THROBX-1", 47: "THROBX-2", 49: "CONTESTIA-8-250",
    50: "CONTESTIA-16-500", 51: "CONTESTIA-32-1000", 52: "CONTESTIA-8-500",
    53: "CONTESTIA-16-1000", 54: "CONTESTIA-4-500", 55: "CONTESTIA-4-250", 56: "VOICE",
    57: "MFSK16", 60: "MFSK8", 61: "RTTYM-8-250", 62: "RTTYM-16-500", 63: "RTTYM-32-1000",
    65: "RTTYM-8-500", 66: "RTTYM-16-1000", 67: "RTTYM-4-500", 68: "RTTYM-4-250",
    69: "OLIVIA-8-250", 70: "OLIVIA-16-500", 71: "OLIVIA-32-1000", 72: "OLIVIA-8-500",
    73: "OLIVIA-16-1000", 74: "OLIVIA-4-500", 75: "OLIVIA-4-250", 76: "PAX", 77: "PAX2",
    78: "DOMINOF", 79: "FAX", 81: "SSTV", 84: "DOMINOEX-4", 85: "DOMINOEX-5",
    86: "DOMINOEX-8", 87: "DOMINOEX-11", 88: "DOMINOEX-16", 90: "DOMINOEX-22",
    92: "DOMINOEX-4-FEC", 93: "DOMINOEX-5-FEC", 97: "DOMINOEX-8-FEC", 98: "DOMINOEX-11-FEC",
    99: "DOMINOEX-16-FEC", 101: "DOMINOEX-22-FEC", 104: "FELD-HELL", 105: "PSK-HELL",
    106: "HELL-80", 107: "FM-HELL-105", 108: "FM-HELL-245", 110: "QPSK31", 113: "PACKET-110",
    114: "141A", 116: "OLIVIA-8-1000", 117: "CONTESTIA-8-1000", 119: "RTTYM-8-1000",
    123: "DTMF", 125: "ALE400", 126: "BPSK250", 127: "QPSK250", 131: "FDMDV", 132: "JT65-A",
    134: "JT65-B", 135: "JT65-C", 136: "THOR-4", 137: "THOR-8", 138: "THOR-16", 139: "THOR-5",
    143: "THOR-11", 145: "THOR-22", 146: "THROBX-4", 147: "MFSK32", 148: "MFSK11",
    152: "MFSK22", 153: "CALL-ID", 155: "PACKET-PSK1200", 156: "PACKET-PSK250",
    159: "PACKET-PSK63", 163: "OLIVIA-8-125", 169: "CONTESTIA-8-125", 170: "RTTYM-8-125",
    172: "110A-8N1", 173: "BPSK500", 183: "PSK125R", 186: "PSK250R", 187: "PSK500R",
    189: "PACKET-PSK31", 191: "CONTESTIA-64-2000", 193: "CONTESTIA-64-1000",
    194: "CONTESTIA-64-500", 201: "CONTESTIA-32-2000", 203: "OLIVIA-4-125",
    204: "CONTESTIA-4-125", 211: "OLIVIA-64-2000", 214: "OLIVIA-8-2000",
    221: "OLIVIA-32-2000", 229: "OLIVIA-4-1000", 234: "OLIVIA-16-2000",
    238: "OLIVIA-4-2000", 247: "CONTESTIA-8-2000", 254: "CONTESTIA-4-2000",
    255: "CONTESTIA-4-1000", 259: "CONTESTIA-16-2000", 263: "END", 275: "CONTESTIA-16-250",
}
EXTENDED = {
    450: "4xPSK63R", 457: "5xPSK63R", 458: "10xPSK63R", 460: "20xPSK63R", 462: "32xPSK63R",
    467: "4xPSK125R", 497: "5xPSK125R", 513: "10xPSK125R", 519: "12xPSK125",
    522: "12xPSK125R", 527: "16xPSK125R", 529: "2xPSK250R", 533: "3xPSK250R",
    539: "5xPSK250R", 541: "6xPSK250", 545: "6xPSK250R", 551: "7xPSK250R", 553: "2xPSK500R",
    558: "3xPSK500R", 564: "4xPSK500R", 566: "2xPSK500", 569: "4xPSK500", 570: "PSK1000",
    580: "PSK1000R", 587: "2xPSK1000", 595: "2xPSK1000R", 604: "2xPSK800R", 610: "2xPSK800",
    620: "MFSK64", 625: "MFSK128", 639: "THOR-25x4", 649: "THOR-50x1", 653: "THOR-50x2",
    658: "THOR-100", 662: "DOMINOEX-44", 681: "DOMINOEX-88", 687: "MFSK31",
    691: "DOMINOEX-MICRO", 693: "THOR-MICRO", 1026: "MFSK64L", 1029: "MFSK128L",
    1037: "8PSK125F", 1038: "8PSK250F", 1043: "8PSK500F", 1047: "8PSK1000", 1058: "8PSK1200F",
    1066: "8PSK125", 1071: "8PSK250", 1076: "8PSK500", 1078: "8PSK1000F", 1171: "IFKP",
    1239: "8PSK125FL", 2052: "8PSK250FL", 2053: "OFDM-500F", 2094: "OFDM-750F",
    2110: "OFDM-2000F", 2118: "OFDM-2000", 2119: "THOR-32", 2156: "THOR-44", 2157: "THOR-56",
}

#: Keyed RTTY, by (baud, shift). A rate that is not here has no code.
RTTY = {(45.45, 170.0): 39, (50.0, 170.0): 40, (75.0, 850.0): 41}

_EXP = [1]
for _ in range(14):
    _EXP.append(_EXP[-1] << 1 ^ (0x19 if _EXP[-1] & 8 else 0))
_LOG = {v: i for i, v in enumerate(_EXP)}


def _mul(a: int, b: int) -> int:
    return _EXP[(_LOG[a] + _LOG[b]) % 15] if a and b else 0


def symbols(code: int) -> list[int]:
    """The fifteen tones of a code, in the order sent."""
    if not 0 <= code < 4096:
        raise ValueError(f"{code} is not a 12-bit RSID code")
    word = [code >> 8, code >> 4 & 15, code & 15]
    for root in _EXP[1:13]:
        word = [_mul(root, a) ^ b for a, b in zip([*word, 0], [0, *word])]
    return word


def audio(code: int, centre_hz: float, fs: int = CARD_RATE_HZ, amplitude: float = 0.5) -> np.ndarray:
    """The burst that announces ``code``, and the silence before its mode."""
    if code not in MODES and code not in EXTENDED:
        raise ValueError(f"RSID code {code} is not assigned")
    slots = [*symbols(code), *[None] * TRAIL]
    if code in EXTENDED:
        slots = [*symbols(ESCAPE), *[None] * ESCAPE_GAP, *slots]
    edges = np.rint(np.arange(len(slots) + 1) * SYMBOL_S * fs).astype(int)
    counts = np.diff(edges)
    hz = np.repeat([centre_hz + ((s or 0) - CENTRE_TONE) * SPACING_HZ for s in slots], counts)
    keyed = np.repeat([float(s is not None) for s in slots], counts)
    n = max(1, round(RAMP_S * fs))
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(n) + 0.5) / n)
    for at in np.flatnonzero(np.diff(np.r_[0.0, keyed, 0.0])):
        if at < len(keyed) and keyed[at]:
            keyed[at:at + n] = ramp
        else:
            keyed[at - n:at] = ramp[::-1]
    return (amplitude * keyed * np.sin(2 * np.pi * np.cumsum(hz) / fs)).astype(np.float32)
