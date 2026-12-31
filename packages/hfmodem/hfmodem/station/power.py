# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The rig's RF power setting, in watts, over the station's own CAT, and power below its lowest setting."""
from __future__ import annotations

from contextlib import contextmanager
import math
import time

from hfmodem.core import audio_endpoints, volume
from hfmodem.core.cat import RigctldCat, power_scale
from hfmodem.core.config import LowPower, clamp_power, spell_power
from hfmodem.core.rig import RigError
from hfmodem.core.rigs import CAT_BACKENDS, RIGS

#: The lowest peak of a tone in dBFS that 16 bits carry well: with dither, its noise is
#: then 24 dB down in the radio's passband.
LEAST_PEAK_DBFS = -76.0


#: How long to wait for the CAT while something else reads the radio.
CAT_S = 1.0


def near(watts: float, wanted: float) -> bool:
    """Whether a power reading is the one asked for, given how coarsely radios set and read it."""
    return abs(watts - wanted) <= min(1.0, max(.05, wanted / 4))


def read(rig, cfg) -> float | None:
    """What the rig is set to, or None when it does not say. The caller holds the CAT."""
    try:
        if CAT_BACKENDS[cfg.rig.cat] == 'guard':
            return None
        if CAT_BACKENDS[cfg.rig.cat] == 'serial':
            value = float(rig.cat.read('PC;', 'PC'))
        else:
            scale = power_scale(cfg.resolved_profile or RIGS[cfg.selected_rig], rig.cat.command, saved=cfg.rig.max_watts)
            if scale is None:
                return None
            value = float(RigctldCat._reading(rig.cat.command('l RFPOWER'), 'Level Value')) * scale
        return value if math.isfinite(value) and value >= 0 else None
    except (RigError, ValueError):
        return None


@contextmanager
def cat_lease(rig):
    """The CAT, once whatever else is using it is done. False if that takes too long."""
    ends = time.monotonic() + CAT_S
    with rig.operations.lease():
        while True:
            with rig.hold(rig.cat.clock() + 48000) as held:
                if held or time.monotonic() >= ends:
                    yield held
                    return
            time.sleep(.02)


def found(rig, cfg) -> float | None:
    """What the rig is set to now, for `Station.borrow` to put back."""
    if rig.cat is None:
        return None
    with cat_lease(rig) as held:
        return read(rig, cfg) if held else None


def _write(rig, cfg, watts, say) -> float | None:
    """Set the power and read it back; the caller holds the CAT."""
    if CAT_BACKENDS[cfg.rig.cat] == 'serial':
        watts = math.floor(watts)      # its command counts in whole watts
    try:
        rig.cat.set_power(watts)
    except RigError as exc:
        say(f'warning: the rig did not take {spell_power(watts)} ({exc})')
    now = read(rig, cfg)
    if now is None:
        say(f'warning: asked the rig for {spell_power(watts)}; it did not read back')
    elif not near(now, watts):
        say(f'warning: asked the rig for {spell_power(watts)}; it reads {spell_power(now)}')
    return now


def hold(rig, cfg, watts: float | None = None, *, say=print) -> float | None:
    """Set the rig to `watts`, or with none given only bring it down to the station's
    clamp; what it then reads. A rig with no CAT, or that will not set, is said."""
    clamp = cfg.rig.power_clamp_w
    if rig.cat is None:
        if watts is not None:
            say(f'warning: there is no CAT to set the power with; set the radio to {spell_power(watts)} yourself')
        return None
    with cat_lease(rig) as held:
        if not held:
            say('warning: the CAT is busy, so the power setting is not known')
            return None
        if watts is None:
            now = read(rig, cfg)
            if clamp is None or now is None or now <= clamp + min(.5, clamp / 4):
                return now
            say(f'the rig is set to {spell_power(now)}, above the {spell_power(clamp)} station clamp; lowering it')
            watts = clamp
        else:
            watts, warning = clamp_power(watts, clamp, '--power')
            if warning:
                say(warning)
            if read(rig, cfg) == watts:
                return watts
        return _write(rig, cfg, watts, say)


def is_low(cfg, watts: float | None) -> bool:
    """Whether `watts` is below the radio's own settings, so that the audio has to be lowered for it."""
    return watts is not None and watts < cfg.lowest_power_w * .99


def strong_w(cfg) -> float:
    """The setting low power is measured at: no more than the radio's meter needs, and within the clamp."""
    most = min(25., cfg.full_scale_w / 2, cfg.rig.power_clamp_w or 25.)
    return most if most > 2 * cfg.lowest_power_w else cfg.lowest_power_w


def measured(cfg, watts: float, band_m: int | None) -> LowPower:
    """The measurement on this band that `watts` is sent by. A RigError says why there is none."""
    lowest, asked = spell_power(cfg.lowest_power_w), spell_power(watts)
    if cfg.rig.cat == 'none':
        raise RigError(f'{asked} is below the lowest setting taken for this radio, {lowest}, and without CAT '
                       'that setting cannot be made')
    if cfg.rig.ptt.backend == 'vox':
        raise RigError(f'{asked} needs quieter audio than VOX keys on; the lowest here is {lowest}')
    row = next((row for row in cfg.low_power if row.band_m == band_m and row.output == cfg.audio.output), None)
    if row is None:
        if (cfg.audio.output or '').startswith(audio_endpoints.PREFIX):
            raise RigError(f'{asked} is below the lowest radio setting of {lowest}. '
                           'hfmodem cannot measure low power on Windows.')
        raise RigError(f"this radio's own power setting is used down to {lowest}. To send {asked}, the audio has to be "
                       f'measured first: put the radio on {f"{band_m} m" if band_m else "the band"} and run '
                       f'`hfmodem console rig drive --low-power`')
    if watts < row.least_w * .99:
        raise RigError(f'{asked} is too low to be sure of: on {band_m} m this radio was measured good down to '
                       f'{spell_power(row.least_w)}')
    if watts > row.most_w * 1.01:
        raise RigError(f'{asked} is not to be had on {band_m} m: lowering the audio gives {spell_power(row.most_w)} '
                       f'or less, and the radio itself {lowest} or more')
    return row


def lower(rig, cfg, *, say=print) -> float:
    """Set the radio to its lowest setting, which low power starts from; what it reads."""
    now = None
    with cat_lease(rig) as held:
        if held:
            now = _write(rig, cfg, cfg.lowest_power_w, say)
    if now is None or not near(now, cfg.lowest_power_w):
        raise RigError(f'the radio did not go to {spell_power(cfg.lowest_power_w)}, so nothing was sent')
    return now


def drive(cfg, row: LowPower, watts: float, *, say=print) -> float:
    """The peak that sends `watts`, at the output volume as it is now."""
    db = volume.output_db(cfg.audio.output)
    if db is None or not math.isfinite(db):
        raise RigError(f'{volume.unread(cfg.audio.output)}, so the power would not be known; nothing sent')
    if abs(db - row.volume_db) > .5:
        say(f'the output volume is {db:.1f} dB, and was {row.volume_db:.1f} dB when low power was measured; '
            'the audio level allows for it')
    peak = row.level_dbfs(watts) - db
    if peak > 0:
        raise RigError(f'the output volume is {peak:.0f} dB too low for {spell_power(watts)}; nothing sent')
    if peak < LEAST_PEAK_DBFS:
        raise RigError(f'the audio for {spell_power(watts)} is too faint for a 16-bit sound card; lower the '
                       f"computer's output volume by {math.ceil(LEAST_PEAK_DBFS - peak)} dB. Nothing sent")
    return 10 ** (peak / 20)
