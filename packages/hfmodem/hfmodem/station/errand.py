# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Take the station for one piece of work, and hand it back."""
from __future__ import annotations

from dataclasses import replace

from hfmodem.core.audio import BurstInvalidated
from hfmodem.core.identification import identifies
from hfmodem.core.rig import RigError


def run(cfg, path, work, *, hand_on=None, protocols=None) -> int:
    """`work(station)` with the station owned and able to key. The exit code: 128 and the
    signal's number when one ended it, which unkeys at once and leaves nothing more to send.
    No modem runs but those of `protocols`.
    With `hand_on` the radio is borrowed: see `Station.borrow`."""
    from hfmodem.station.process import Station
    station = Station(replace(cfg, protocols=protocols or {}), station_file=path, ownership_preflight=False,
                      graceful_signals=True, stop_unkeys=True)
    station.starts_rigctld = True

    def aboard(station):
        try:
            station.own()
            if station.arbiter is None:
                raise RigError("this station file names no rig to key")
            if hand_on is not None:
                station.borrow(hand_on)
            work(station)
        except (BurstInvalidated, RigError):
            if not station._stop.is_set():
                raise
        finally:
            identity = getattr(station.arbiter, "identity", None)
            station.closing_cwid = (identifies(cfg.station.id_mode) and identity is not None
                                    and identity.unnamed and not station._stop.is_set())
            station._stop.set()

    return station.run(on_ready=aboard, detach=True)


def receive(cfg, path, work, *, hand_on=None) -> int:
    """`work(station)` with the station's receiver owned. The transmitter is never opened.
    With `hand_on` the radio is borrowed: see `Station.borrow`."""
    from hfmodem.station.process import Station
    station = Station(replace(cfg, station=replace(cfg.station, transmit=False), protocols={}), station_file=path,
                      ownership_preflight=False, graceful_signals=True)
    station.starts_rigctld = True

    def aboard(station):
        try:
            station.own(receive=True)
            if hand_on is not None:
                station.borrow(hand_on)
            work(station)
        except (BurstInvalidated, RigError):
            if not station._stop.is_set():
                raise
        finally:
            station._stop.set()

    return station.run(on_ready=aboard, detach=True)


def put_back(cfg, path, found) -> int:
    """Take the radio only to set it as an earlier errand found it. The transmitter is never opened."""
    from hfmodem.station.process import Station
    station = Station(replace(cfg, station=replace(cfg.station, transmit=False), protocols={}), station_file=path,
                      ownership_preflight=False, graceful_signals=True)
    station.starts_rigctld = True

    def aboard(station):
        try:
            station.own(receive=True)
            station.borrow(found=found)
        finally:
            station._stop.set()

    return station.run(on_ready=aboard, detach=True)
