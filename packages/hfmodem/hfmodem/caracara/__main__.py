# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""python -m hfmodem.caracara rx|tx: RADE V2 between WAV files."""
from __future__ import annotations

import argparse
import json
import sys
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import hilbert, resample_poly

from . import checks, speech, waveform
from .receiver import Receiver
from .sender import Sender
from .weights import load, place


def _read(path: str, rate: int) -> np.ndarray:
    was, samples = wavfile.read(path)
    if samples.ndim > 1:
        samples = samples[:, 0]
    if samples.dtype.kind == 'i':
        samples = samples / -float(np.iinfo(samples.dtype).min)
    common = gcd(was, rate)
    return resample_poly(samples.astype(float), rate // common, was // common)


def _write(path: str, rate: int, samples: np.ndarray) -> None:
    peak = np.abs(samples).max(initial=1e-9)
    wavfile.write(path, rate, np.round(samples / peak * .89 * 32767).astype(np.int16))


def receive(args) -> None:
    samples = _read(args.modem, waveform.RATE)
    nets = load(args.weights)
    overs = Receiver(nets, checks.code(nets)).hear(hilbert(samples) if len(samples) else samples)
    out = np.zeros(len(samples) * speech.RATE // waveform.RATE)
    for over in overs:
        voice = speech.sound(over.spectrum)
        at = max(0, round(over.start * speech.RATE))
        voice = voice[:len(out) - at]
        out[at:at + len(voice)] += voice
    _write(args.speech, speech.RATE, out)
    if args.events:
        sync = [{'at_s': round(at, 3), 'in_sync': on}
                for over in overs for at, on in ((max(0, over.start), True), (over.end, False))]
        said = [{'at_s': round(over.end, 3), 'text': over.text} for over in overs if over.text]
        with open(args.events, 'w', encoding='utf-8') as file:
            json.dump({'sync': sync, 'text': said}, file)
    for over in overs:
        print(f'{over.start:.1f}-{over.end:.1f} s  {over.offset:+.1f} Hz  {over.text or "no text"}')


def transmit(args) -> None:
    nets = load(args.weights)
    signal = Sender(nets, checks.code(nets)).send(_read(args.speech, speech.RATE), args.callsign)
    _write(args.modem, waveform.RATE, signal.real)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m hfmodem.caracara', description=__doc__)
    ways = parser.add_subparsers(required=True)
    rx = ways.add_parser('rx', help='modem WAV to speech WAV')
    rx.add_argument('modem')
    rx.add_argument('speech')
    rx.add_argument('--events', help='write sync changes and decoded text here, as JSON')
    rx.set_defaults(run=receive)
    tx = ways.add_parser('tx', help='speech WAV to modem WAV')
    tx.add_argument('speech')
    tx.add_argument('modem')
    tx.add_argument('--callsign', default='', help='sent in the text channel')
    tx.set_defaults(run=transmit)
    for way in (rx, tx):
        way.add_argument('--weights', default=place(), help='trained nets, .npz (default: the installed ones)')
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError, KeyError) as error:
        print(f'caracara: {error}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
