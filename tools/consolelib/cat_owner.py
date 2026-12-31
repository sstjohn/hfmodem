# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Launcher diagnostics through the station's CAT owner under its launch claim."""
import sys

from . import station
from hfmodem.core import dialcheck


def report_power(selection, driver):
    from hfmodem.core.cat import power_scale
    level = driver._reading(driver.command('l RFPOWER'), 'Level Value')
    cfg = selection._STATION_CONFIG
    scale = power_scale(selection.RIG_PROFILE, driver.command, saved=cfg.rig.max_watts if cfg else None)
    setting = f'-> {float(level) * scale:.1f} W setting' if scale else '(setting)'
    print(f'  TX power: RFPOWER {level} {setting}', flush=True)


def run(argv):
    selection = station.resolve_selection()
    if not station.cat_ptt(selection.RIG_PROFILE):
        if argv[0] in ('tune', 'power'):
            from hfcapture import device_claim, device_opened
            from .launch import Launcher
            launcher = Launcher()
            with device_claim('CAT') as admission:
                launcher.descriptor = admission.claim
                # The shell waits for this before it goes on with the call.
                device_opened()
                action = launcher.power if argv[0] == 'power' else launcher.tune_channel
                action(int(argv[1]))
            return 0
        raise ValueError('CAT owner bridge requires the helper CAT backend')
    with station.driver_session(selection) as driver:
        if argv[0] == 'tune':
            dialcheck.owner(driver, int(argv[1]), generic=selection.RIG_NAME == 'generic')
        elif argv[0] == 'power':
            report_power(selection, driver)
        else:
            raise ValueError('unknown CAT owner operation')
    return 0


if __name__ == '__main__':
    raise SystemExit(run(sys.argv[1:]))
