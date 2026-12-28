# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Put the station rig on a dial in packet mode and prove it by readback."""
from __future__ import annotations

import time
from contextlib import nullcontext

from hfmodem.core import keying
from hfmodem.core.band import QSY_TOLERANCE_HZ, centre_hz
from hfmodem.core.rig import RigError
from hfmodem.core.rigs import RIGS


def tune(station, hz, *, deadline, check=lambda: None, say=print, bandwidth=500, lane=None,
         retuned=lambda: None, error=RuntimeError):
    """Tune, set packet mode and its filters, then read dial, mode and filters back.

    The caller holds the arbiter's retune lease. Raises `error` unless the
    readback matches; `verified` is False only where the rig cannot be read.
    """
    rig = station.rig
    profile = RIGS.get(rig.model, {})
    packet = keying.profile('generic')['mode'] if rig.model == 'generic' else 'PKTUSB'
    desired_width = profile.get('rx_width_hz', 3000)
    attempted = False
    with lane.moving_dial() if lane is not None else nullcontext():
        try:
            # The rig and CAT leases keep shutdown from closing resources
            # between dial movement, band-stack restoration and readback.
            with rig.operations.lease(), rig.hold(
                    rig.cat.clock() + max(0., deadline-time.monotonic()) * 48000) as cat_held:
                if not cat_held:
                    raise error('station CAT lease refused')
                check()
                attempted = True
                rig.tune(centre_hz(hz))
                if rig.cat.set_mode(packet, 0 if 'rx_width_hz' in profile else desired_width) is False:
                    if rig.model != 'generic':
                        raise error('station CAT refused packet mode')
                if rig.model == 'ftdx10':
                    from hfmodem.core.ftdx10 import filter_commands
                    for command in filter_commands(profile):
                        rig.cat.write(command)
                    # The band's filter stack answers setters before it
                    # settles. Recheck authority throughout that interval.
                    settle = time.monotonic() + 1.
                    while time.monotonic() < settle:
                        check()
                        if time.monotonic() >= deadline:
                            raise error('station band setup deadline expired')
                        time.sleep(max(0., min(.05, settle-time.monotonic())))
                try:
                    mode, roof = rig.cat.receiver_filters()
                except RigError as exc:
                    if not getattr(rig, "asynchronous", False) and rig.model != 'generic':
                        raise
                    say(f'warning: CAT mode/filter readback unavailable ({exc}); requested packet mode unverified')
                    mode, roof = None, None
                read = rig.dial if getattr(rig, "asynchronous", False) else rig.cat.freq
                dial = read()
                assumed = getattr(rig, "asynchronous", False) and rig.dial_provenance != 'read'
                if not assumed and abs(dial - hz) > QSY_TOLERANCE_HZ:
                    rig.tune(centre_hz(hz))     # The mode change can have moved it.
                    dial = read()
                if rig.model == 'generic' and mode is not None and mode.mode != packet:
                    say(f'warning: the radio reads {mode.mode}; set {packet} on it by hand')
                    mode = None
                if (not assumed and abs(dial - hz) > QSY_TOLERANCE_HZ
                        or mode is not None and rig.model != 'generic'
                        and (mode.mode != packet or (mode.passband_hz or 0) < 500)):
                    raise error('station tune/mode/filter readback failed')
                if rig.model == 'ftdx10':
                    shift = rig.cat.read('IS0;', 'IS0')
                    if (mode.passband_hz != desired_width or roof != profile['roofing_hz']
                            or shift != f"0{profile['if_shift_hz']:+05d}"):
                        raise error('station band filter/roofing/shift readback failed')
                check()
                if time.monotonic() >= deadline:
                    raise error('station tune readback deadline expired')
                if mode is not None and mode.passband_hz < int(bandwidth):
                    say(f'warning: rig passband {mode.passband_hz} Hz is narrower than '
                        f'the {bandwidth} Hz session')
        finally:
            if attempted:
                retuned()
    return dict(verified=(mode is not None and
                (not getattr(rig, "asynchronous", False) or rig.dial_provenance == 'read')),
                atu_match_known=False)


def retune(station, hz, *, protocol, bandwidth=2400, error=RigError):
    """`tune` for a caller that holds nothing yet, under the arbiter's own lease where there is a transmitter."""
    with nullcontext(True) if station.arbiter is None else station.arbiter.try_hold(protocol=protocol) as held:
        if not held:
            raise error("the station is busy; not tuned")
        tune(station, hz, deadline=time.monotonic() + 10, bandwidth=bandwidth, error=error)
