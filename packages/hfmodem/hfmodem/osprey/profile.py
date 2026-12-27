# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Air times are charges in seconds, independent of sound-card duration."""
from dataclasses import dataclass

VERSION = "1.9.28"
RATE = 8000
KEYDOWN = 30.
CONTROL = "DATAC16"
FAST_CONTROL = "PSKC"
NARROW = "MFSK_N32"
WIDE = "MFSK"
LADDERS = {
    500: (NARROW, "DATAC15", "DATAC4", "DATAC3", "DATAN1", "QAM16N1", "QAM16N2"),
    2300: (WIDE, "MFSK2K", "PSK3", "DATAC3", "DATAC1", "DATAC17", "QAM16C2", "QAM64C2"),
}
LADDERS[2750] = LADDERS[2300][:5] + tuple(s+"W" for s in LADDERS[2300][5:])


@dataclass(frozen=True)
class Mode:
    name: str
    air: float
    n: int
    k: int
    carriers: int
    blocks: int
    w: int
    marker: int

    @property
    def rows(self):
        return 5 if self.n in (768, 2048, 8192) else 8

    @property
    def period(self):
        return 176 if self.rows == 5 else 160

    @property
    def cells(self):
        return self.carriers * (self.rows-1) * self.blocks

    @property
    def payload(self):
        shortened = self.n - (self.cells*self.w-self.marker) if self.blocks else 0
        return (self.k-shortened)//8-2

    @property
    def samples(self):
        if self.blocks:
            return (self.blocks+2)*self.rows*self.period
        if self.w == 5:
            return 410*self.carriers
        return (self.carriers+11)*80+1

    @property
    def width(self):
        """Hz between the points 6 dB down, to the nearest ten."""
        if self.blocks:
            return round(self.carriers*6.25)*10
        # Three carriers 600 Hz apart, each 200 Hz wide with its raised-cosine pulse.
        return round(3.2*RATE/self.carriers)*10 if self.w == 5 else 1400

    @property
    def gap(self):
        return .2 if self.w in (5, 6) or self.name == "QAM16C2" else .1

    @property
    def delay(self):
        return 4.5 if self.w == 5 else 1.

    @property
    def maximum(self):
        return min(3 if self.name in ("DATAC15", "DATAC4") else 15, int(KEYDOWN/self.air))

    def charge(self, count):
        return self.air*count+self.gap*(count-1)


def fits(mode, limit, count=1):
    return mode.charge(count)+.3 <= limit


MODES = {m.name: m for m in (
    Mode(NARROW, 27, 1600, 800, 512, 0, 5, 0),
    Mode(WIDE, 13.5, 1600, 800, 256, 0, 5, 0),
    Mode("MFSK2K", 6.95, 1600, 800, 128, 0, 5, 0),
    Mode("PSK3", 4.30, 2172, 1080, 375, 0, 2, 12),
    Mode(FAST_CONTROL, 1.86, 648, 128, 133, 0, 2, 24),
    Mode(CONTROL, 3.74, 768, 256, 3, 28, 2, 32),
    Mode("DATAC15", 4.40, 768, 256, 3, 34, 2, 48),
    Mode("DATAC4", 5.80, 2048, 1024, 4, 47, 2, 32),
    Mode("DATAC3", 3.82, 2048, 1024, 9, 29, 2, 40),
    Mode("DATAC1", 4.81, 8192, 4096, 27, 38, 2, 16),
    Mode("DATAC17", 5.90, 16200, 9720, 36, 32, 2, 160),
    Mode("DATAC17W", 4.95, 16200, 9720, 44, 26, 2, 160),
    Mode("QAM16C2", 3.30, 16200, 9720, 36, 16, 4, 168),
    Mode("QAM16C2W", 2.85, 16200, 9720, 44, 13, 4, 168),
    Mode("QAM64C2", 2.37, 16200, 10800, 36, 10, 6, 168),
    Mode("QAM64C2W", 2.05, 16200, 10800, 44, 8, 6, 168),
    Mode("DATAN1", 4.60, 3072, 2048, 9, 24, 2, 40),
    Mode("QAM16N1", 2.70, 3072, 1536, 9, 12, 4, 40),
    Mode("QAM16N2", 2.70, 3072, 2048, 9, 12, 4, 48),
)}
