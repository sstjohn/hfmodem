# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""python -m hfmodem.caracara rx|tx: RADE V2, NORA V2 and PACE V1 between WAV files."""
from __future__ import annotations

import argparse
import json
import sys
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import hilbert, resample_poly

from . import checks, speech, waveform, weights
from .nora import Tables, receiver as nora_rx, sender as nora_tx
from .pace import receiver as pace_rx, sender as pace_tx
from .receiver import Receiver
from .sender import Sender
from .weights import load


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


def _modem(args, sending):
    path = args.weights
    if args.waveform == 'pacev1':
        return (pace_tx.Sender if sending else pace_rx.Receiver)(path or weights.pace_path())
    if args.waveform == 'norav2':
        return (nora_tx.Sender if sending else nora_rx.Receiver)(Tables(), path or weights.nora_path())
    nets = load(weights.place() if path is None else path)
    return (Sender if sending else Receiver)(nets, checks.code(nets))


def receive(args) -> None:
    samples = _read(args.modem, waveform.RATE)
    overs = _modem(args, False).hear(hilbert(samples) if len(samples) else samples)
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
        said = [dict(at_s=round(over.end, 3), text=over.text, **({'grid': over.grid} if over.grid else {}))
                for over in overs if over.text]
        with open(args.events, 'w', encoding='utf-8') as file:
            json.dump({'sync': sync, 'text': said}, file)
    for over in overs:
        print(f'{over.start:.1f}-{over.end:.1f} s  {over.offset:+.1f} Hz  {over.text or "no text"} {over.grid or ""}'.rstrip())


def transmit(args) -> None:
    sender = _modem(args, True)
    samples = _read(args.speech, speech.RATE)
    if args.waveform == 'radev2':
        if args.grid:
            raise ValueError('--grid needs NORA V2 or PACE V1')
        signal = sender.send(samples, args.callsign)
    else:
        if args.grid and not args.callsign:
            raise ValueError('--grid needs --callsign')
        options = dict(closing_grid=True) if args.waveform == 'pacev1' else {}
        signal = sender.send(samples, args.callsign, args.grid[:4] or None, **options)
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
    tx.add_argument('--grid', default='', help='send the four-character grid with the call on NORA V2 or PACE V1')
    tx.set_defaults(run=transmit)
    for way in (rx, tx):
        way.add_argument('--waveform', choices=('radev2', 'norav2', 'pacev1'), default='radev2')
        way.add_argument('--weights', help='trained nets, .npz (default: the installed ones)')
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError, KeyError) as error:
        print(f'caracara: {error}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
