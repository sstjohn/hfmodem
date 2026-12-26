# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The rig's RF power setting, in watts, over the station's own CAT."""
from __future__ import annotations

import math

from hfmodem.core.config import clamp_power
from hfmodem.core.rig import RigError
from hfmodem.core.rigs import CAT_BACKENDS


def read(rig, cfg) -> float | None:
    """What the rig is set to, or None when it does not say. The caller holds the CAT."""
    try:
        if CAT_BACKENDS[cfg.rig.cat] == 'serial':
            value = float(rig.cat.read('PC;', 'PC'))
        else:
            values = [line.strip() for line in rig.cat.command('l RFPOWER').splitlines()
                      if line.strip() and ':' not in line and not line.startswith('RPRT ')]
            if len(values) != 1:
                return None
            value = float(values[0]) * cfg.full_scale_w
        return value if math.isfinite(value) and value >= 0 else None
    except (RigError, ValueError):
        return None


def hold(rig, cfg, watts: float | None = None, *, say=print) -> float | None:
    """Set the rig to `watts`, or with none given only bring it down to the station's
    clamp; what it then reads. A rig with no CAT, or that will not set, is said."""
    clamp = cfg.rig.power_clamp_w
    if rig.cat is None:
        if watts is not None:
            say(f'warning: there is no CAT to set the power with; set the radio to {watts:g} W yourself')
        return None
    with rig.operations.lease(), rig.hold(rig.cat.clock() + 48000) as held:
        if not held:
            say('warning: the CAT is busy, so the power setting is not known')
            return None
        found = read(rig, cfg)
        if watts is None:
            if clamp is None or found is None or found <= clamp + .5:
                return found
            say(f'the rig is set to {found:g} W, above the {clamp:g} W station clamp; lowering it')
            watts = clamp
        else:
            watts, warning = clamp_power(watts, clamp, '--power')
            if warning:
                say(warning)
        try:
            rig.cat.set_power(watts)
        except RigError as exc:
            say(f'warning: the rig did not take {watts:g} W ({exc})')
        found = read(rig, cfg)
        if found is None:
            say(f'warning: asked the rig for {watts:g} W; it did not read back')
        elif abs(found - watts) > 1:
            say(f'warning: asked the rig for {watts:g} W; it reads {found:g} W')
        return found
