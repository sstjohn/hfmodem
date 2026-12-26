# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Print the Aether HF frames in a WAV recording: `python -m hfmodem.kite FILE`."""
import argparse

from scipy.io import wavfile

from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.resample import for_card
from hfmodem.core.wav import source
from . import draft, link
from .receiver import Receiver


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m hfmodem.kite', description=__doc__)
    parser.add_argument('file')
    parser.add_argument('--centre', type=float, default=draft.AUDIO_CENTRE_HZ, metavar='HZ',
                        help='audio frequency of the passband centre (default %(default)s)')
    args = parser.parse_args(argv)
    rate, audio = wavfile.read(source(args.file))
    audio = audio if audio.ndim == 1 else audio[:, 0]
    if rate % draft.RATE:
        audio, rate = for_card(audio, rate), CARD_RATE_HZ
    receiver = Receiver(rate, centre=args.centre)
    for at in range(0, len(audio), rate):
        show(receiver.feed(audio[at:at + rate].astype(float)))
    show(receiver.flush())


def show(frames):
    for frame in frames:
        try:
            said = str(link.read(frame))
        except ValueError as error:
            said = f'{len(frame.payload)} bytes {frame.payload[:16].hex()}… ({error})'
        print(f'{frame.start / draft.RATE:9.2f} s  {frame.kind:13} {frame.snr_db:+5.1f} dB '
              f'{frame.offset_hz:+6.1f} Hz  {said}')


if __name__ == '__main__':
    main()
