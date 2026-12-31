# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Which modem two stations should talk through, from what a probe measured.

For typed conversation the turn matters more than the speed: of the modems that
have signal to spare, the one that hands the turn over soonest is chosen. A long
message waiting changes that: the one that has it across soonest is. With none to
spare, the one that reads the weakest signal is.
"""
from dataclasses import dataclass

import numpy as np

STEADY, SLOW, FAST = 1, 2, 3
FADING = {STEADY: 'steady', SLOW: 'slow fading', FAST: 'fast fading'}
#: Signal above a modem's need, in dB, before its shorter turn counts.
SPARE_DB = 3
MARGINS = (0, 3, 6, 12, 21)
LENGTHS = (600, 3000)


@dataclass(frozen=True)
class Modem:
    #: Its bit in a probe's list of modems.
    bit: int
    #: Seconds from Enter to the other station's turn, for one short line, reckoned
    #: from frame lengths; ARDOP's is ARDOP Burst at 500 Hz with the two taking turns, timed on
    #: simulated links.
    turn_s: float | None = None
    #: S/N in 3 kHz at which about half its most robust frames, its call included, read, by `FADING`. Measured
    #: on simulated channels; docs/protocols/sabir/SOUNDING.md has the table.
    need_db: dict | None = None
    #: Bytes per second for the whole message, by fading, then LENGTHS, then MARGINS in dB.
    text_rate: dict | None = None
    #: The narrowest it runs.
    width_hz: int = 500

    def seconds(self, spare_db, text=0, fading=SLOW):
        """From Enter to the other station's turn, with `text` bytes to carry."""
        if not text:
            return self.turn_s
        rates = [np.interp(spare_db, MARGINS, row) for row in self.text_rate[fading or SLOW]]
        if text >= LENGTHS[-1]:
            return text / float(rates[-1])
        # The measured times already include the turn.
        times = [length / rate for length, rate in zip(LENGTHS, rates)]
        return float(np.interp(text, (0, *LENGTHS), (self.turn_s, *times)))


MODEMS = {
    'pactor': Modem(1 << 1, 2.5, {STEADY: 0, SLOW: 3, FAST: 5}, {
        STEADY: ((15.53, 23.18, 23.18, 23.18, 23.18), (22.28, 56.73, 73.38, 73.38, 73.38)),
        SLOW: ((12.15, 17.45, 21.14, 22.63, 23.07), (17.86, 32.12, 49.17, 70.99, 73.15)),
        FAST: ((15.43, 19.58, 22.01, 22.53, 22.53), (25.83, 42.47, 58.52, 72.05, 71.41)),
    }),
    'ardop': Modem(1 << 2, 7.4, {STEADY: -6, SLOW: 1, FAST: 0}, {
        STEADY: ((15.54, 24.22, 48.15, 53.1, 74.53), (20.3, 35.6, 57.58, 101.25, 149.7)),
        SLOW: ((20.05, 34.66, 36.06, 47.81, 52.49), (31.79, 41.74, 55.82, 89.47, 113.9)),
        FAST: ((22.2, 30.06, 38.56, 42.37, 48.35), (29.55, 47.83, 69.9, 104.09, 103.52)),
    }),
    'vara': Modem(1 << 0, 6.5, {STEADY: -5, SLOW: -3, FAST: -3}, {
        STEADY: ((3.65, 17.58, 19.58, 29.39, 29.39), (12.5, 25.72, 26.5, 52.23, 80.31)),
        SLOW: ((4.37, 13.09, 16.85, 20.53, 26.8), (12.5, 15.17, 20.88, 32.71, 62.94)),
        FAST: ((3.39, 7.31, 10.5, 18.33, 25.38), (12.5, 14.87, 19.07, 25.31, 44.09)),
    }),
    'mercury': Modem(1 << 3, 10.5, {STEADY: -12, SLOW: -11, FAST: -9}, {
        STEADY: ((2.94, 2.51, 4.05, 9.42, 21.6), (12.5, 12.5, 12.5, 14.01, 37.92)),
        SLOW: ((2.58, 2.5, 2.5, 6.46, 17.22), (12.5, 12.5, 12.5, 12.55, 24.93)),
        FAST: ((2.5, 2.5, 4.63, 6.7, 10.86), (12.5, 12.5, 12.5, 12.5, 16.64)),
    }),
    'data2g': Modem(1 << 4, 7.1, {STEADY: -14, SLOW: -10, FAST: -11}, {
        STEADY: ((2.5, 2.5, 2.5, 7.06, 20.78), (12.5, 12.5, 12.5, 12.5, 35.28)),
        SLOW: ((2.5, 2.5, 2.5, 8.36, 25.12), (12.5, 12.5, 12.5, 12.52, 40.65)),
        FAST: ((2.5, 2.5, 2.5, 8, 19.01), (12.5, 12.5, 12.5, 13.44, 32.1)),
    }),
    'aether': Modem(1 << 5, 9.3, {STEADY: -13, SLOW: -12, FAST: -10}, {
        STEADY: ((5.11, 6.51, 8.75, 20.76, 75.06), (12.5, 12.5, 12.5, 30.76, 127.26)),
        SLOW: ((2.5, 3.47, 7.41, 12.57, 54.29), (12.5, 12.5, 12.5, 14.21, 63.51)),
        FAST: ((3.05, 5.28, 5.75, 13.15, 62.29), (12.5, 12.5, 12.5, 14.84, 79.08)),
    }),
    'ion': Modem(1 << 9, 7.1, {STEADY: -13, SLOW: -10, FAST: -10}, {
        STEADY: ((2.5, 2.5, 2.69, 9.08, 66.86), (12.5, 12.5, 12.5, 12.5, 134.43)),
        SLOW: ((2.5, 2.5, 3.08, 7.83, 21.72), (12.5, 12.5, 12.5, 12.5, 18.58)),
        FAST: ((2.5, 2.5, 3.56, 7.84, 9.12), (12.5, 12.5, 12.5, 12.5, 12.69)),
    }, width_hz=2450),
    # No measured turn and message times yet.
    'sabir': Modem(1 << 11),
    'ohf2800': Modem(1 << 12),
    'modem73': Modem(1 << 13, width_hz=2400),
    # An operator picks these by name.
    'js8': Modem(1 << 6),
    'rpr': Modem(1 << 7),
    'sitor': Modem(1 << 8),
    'packet': Modem(1 << 10),
}


def bits(names):
    return sum(MODEMS[name].bit for name in set(names) if name in MODEMS)


def names(bitmap):
    return [name for name, modem in MODEMS.items() if modem.bit & bitmap]


def choose(ours, theirs, snr_db, fading, width_hz=0, text=0):
    """(the modem's name, why), of `ours` that the bitmap `theirs` also has, or None.

    `snr_db` is the weaker direction's, and `width_hz` the room there is, 0 when nobody said.
    `text` is how many bytes wait to be sent.
    """
    shared = {name: MODEMS[name] for name in ours if name in MODEMS and MODEMS[name].bit & theirs
              and (not width_hz or MODEMS[name].width_hz <= width_hz)}
    both = {name: modem for name, modem in shared.items() if modem.need_db}
    if not both:
        if 'sabir' in shared:
            return 'sabir', 'both stations have Sabir'
        if 'modem73' in shared:
            return 'modem73', 'both stations have MODEM73'
        if 'ohf2800' in shared:
            return 'ohf2800', 'both stations have OHF 2800'
        return None
    spare = {name: snr_db - modem.need_db[fading or SLOW] for name, modem in both.items()}
    ready = [name for name in both if spare[name] >= SPARE_DB]
    best = min(ready, key=lambda name: both[name].seconds(spare[name], text, fading)) if ready else max(both, key=spare.get)
    why = f'{snr_db:.0f} dB, {FADING.get(fading, "fading unknown")}'
    return best, why + (': reads the weakest signal' if len(ready) < 2 else ': soonest done with the message' if text
                        else ': shortest turns')
