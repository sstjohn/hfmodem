# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Put the station rig on a dial in packet mode and prove it by readback."""
from __future__ import annotations

import time
from contextlib import nullcontext

from hfmodem.core import dialcheck, keying, rxwidth
from hfmodem.core.band import QSY_TOLERANCE_HZ, centre_hz
from hfmodem.core.rig import RigError
from hfmodem.core.rigs import RIGS


def tune(station, hz, *, deadline, check=lambda: None, say=print, bandwidth=500, lane=None,
         retuned=lambda: None, error=RuntimeError, report_filter=None):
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
                def guard():
                    check()
                    if time.monotonic() >= deadline:
                        raise error('station tune readback deadline expired')

                guard()
                attempted = True
                moved = rig.tune(centre_hz(hz))
                asynchronous = getattr(rig, 'asynchronous', False)

                def confirm():
                    guard()
                    dial = rig.dial() if asynchronous else rig.cat.freq()
                    if asynchronous and rig.dial_provenance != 'read':
                        return
                    if abs(dial - hz) > QSY_TOLERANCE_HZ:
                        rig.tune(centre_hz(hz))
                        if abs(rig.cat.freq() - hz) > QSY_TOLERANCE_HZ:
                            raise error('station tune readback failed')

                if moved is None:
                    confirm()

                def read():
                    try:
                        return rig.cat.receiver_filters()[0]
                    except RigError as exc:
                        if not asynchronous and rig.model != 'generic':
                            raise
                        say(f'warning: CAT mode/filter readback unavailable ({exc}); requested packet mode unverified')

                def write(name, width):
                    if rig.cat.set_mode(name, width) is False and rig.model != 'generic':
                        raise error('station CAT refused packet mode')

                if profile.get('rx_filters'):
                    from hfmodem.core.rxreadiness import RadioMode
                    exchange = dialcheck.raw_exchange(rig.cat)
                    if (profile['answers_vs'] and rig.cat.read('VS;', 'VS') != '0'
                            or dialcheck.raw_mode(exchange, 'C', confirm, check=guard) != 'C'):
                        raise error('station VFO/mode readback failed')
                    try:
                        rxwidth.apply_filter(exchange, profile, rxwidth.listening(profile),
                                             shift='if_shift_hz' in profile, check=guard)
                    except RigError as exc:
                        raise error(f'station band filter/roofing/shift readback failed: {exc}') from exc
                    mode = RadioMode(packet, desired_width, '')
                else:
                    mode = dialcheck.mode(packet, desired_width, read, write, after=confirm, check=guard)
                    if rig.model == 'generic' and mode is not None and mode.mode != packet:
                        say(f'warning: the radio reads {mode.mode}; set {packet} on it by hand')
                        mode = None
                    if mode is not None and rig.model != 'generic' and (
                            mode.mode != packet or (mode.passband_hz or 0) < 500):
                        raise error('station tune/mode/filter readback failed')
                guard()
                if mode is not None and mode.passband_hz < int(bandwidth):
                    say(f'warning: rig passband {mode.passband_hz} Hz is narrower than '
                        f'the {bandwidth} Hz session')
        finally:
            if attempted:
                retuned()
    if report_filter is not None:
        report_filter(mode.passband_hz if mode else None)
    return dict(verified=(mode is not None and
                (not getattr(rig, "asynchronous", False) or rig.dial_provenance == 'read')),
                atu_match_known=False)


def retune(station, hz, *, protocol, bandwidth=2400, error=RigError):
    """`tune` for a caller that holds nothing yet, under the arbiter's own lease where there is a transmitter."""
    with nullcontext(True) if station.arbiter is None else station.arbiter.try_hold(protocol=protocol) as held:
        if not held:
            raise error("the station is busy; not tuned")
        tune(station, hz, deadline=time.monotonic() + 10, bandwidth=bandwidth, error=error)
