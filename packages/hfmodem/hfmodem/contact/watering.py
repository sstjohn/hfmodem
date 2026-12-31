# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Where weak signals are listened for, and where in a band test tones disturb nobody."""
from __future__ import annotations

from hfmodem.core.band import AMATEUR_HF_BANDS
from hfmodem.core.regulatory import Emission, NotPermitted
from hfmodem.harrier.slot import MODES
from hfmodem.melierax.beacon import BANDS as NCDXF_HZ

from .chat_channels import JS8_HZ
from .pchat import CALLING_HZ as PACTOR_CALLING_HZ
from .vchat import CALLING_HZ as VARA_CALLING_HZ

#: USB dials for RADE V2.
RADEV2_HZ = {40: 7_178_500, 20: 14_236_000}
#: WSJT-X's dials for FT4.
FT4_HZ = (3_575_000, 7_047_500, 10_140_000, 14_080_000, 18_104_000, 21_140_000, 24_919_000, 28_180_000)
#: What an upper-sideband receiver passes above its dial, and the space kept on both sides of it.
PASSBAND_HZ = 3000
MARGIN_HZ = 3000
STEP_HZ = 500


def _spans():
    dials = {mode.name.rstrip("0123456789") if mode.name.startswith("ohfd") else mode.name: mode.dials
             for mode in MODES.values()}
    dials |= {"RADE V2 calling": (7_177_000, *RADEV2_HZ.values()), "ft4": FT4_HZ, "js8": JS8_HZ.values(),
              "VARA calling": VARA_CALLING_HZ.values(),
              "PACTOR calling": PACTOR_CALLING_HZ.values()}
    for name, each in dials.items():
        for dial in each:
            yield dial - MARGIN_HZ, dial + PASSBAND_HZ + MARGIN_HZ, name if " " in name else name.upper()
    for hz in NCDXF_HZ.values():
        yield hz - MARGIN_HZ, hz + MARGIN_HZ, "the NCDXF beacons"


SPANS = tuple(_spans())


def disturbs(dial_hz: int, audio: tuple[float, float]) -> str | None:
    """Whose frequencies audio between these limits would fall on or near, or None."""
    lo, hi = dial_hz + audio[0], dial_hz + audio[1]
    return next((name for start, stop, name in SPANS if lo < stop and hi > start), None)


def refusal(cfg, dial_hz: int, audio: tuple[float, float], watts: float) -> str | None:
    """Why test tones may not go out here, or None."""
    if name := disturbs(dial_hz, audio):
        return f"on or near the frequencies of {name}"
    try:
        cfg.profile.check(Emission(dial_hz, *audio, power_w=watts), control=cfg.control)
    except NotPermitted as exc:
        return f"not open to this station: {exc}"
    return None


def elsewhere(cfg, dial_hz: int, audio: tuple[float, float], watts: float):
    """Dials in the same band where test tones may go out, the nearest first."""
    lo, hi = next(((lo * 1e6, hi * 1e6) for lo, hi, _ in AMATEUR_HF_BANDS if lo * 1e6 <= dial_hz <= hi * 1e6), (0, 0))
    dials = range(round(lo), round(hi - audio[1]) + 1, STEP_HZ)
    for dial in sorted(dials, key=lambda dial: abs(dial - dial_hz)):
        if lo <= dial + audio[0] and refusal(cfg, dial, audio, watts) is None:
            yield dial
