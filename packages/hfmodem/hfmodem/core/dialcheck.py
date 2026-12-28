# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The radio's dial, checked just before a call: nothing keys on another frequency than the one asked for."""
from __future__ import annotations

from .band import QSY_TOLERANCE_HZ, centre_hz
from .rig import RigBusy, RigError


def hold_dial(asked, read, tune, *, got=None, error=RigError, say=print):
    """The dial a call is about to transmit on, read from the radio.

    One that is not `asked` is set once more and read again, and then stops the
    call. `read` gives Hz, or None where the radio does not say; `got` is a reading
    already taken. Only while unkeyed.
    """
    def wrong(hz):
        return hz is None or abs(hz - asked) > QSY_TOLERANCE_HZ

    def said(hz):
        return "no frequency" if hz is None else f"{hz / 1e6:.6f} MHz"

    if got is None:
        got = read()
    if wrong(got):
        say(f"  the radio reads {said(got)}, not {said(asked)}; setting it once more", flush=True)
        tune(asked)
        got = read()
    if wrong(got):
        raise error(f"NOT KEYING: the radio reads {said(got)}, and this call is on {said(asked)}")
    return got


def hold_station_dial(rig, asked, *, error=RigError):
    """`hold_dial` on a `core.rig.Rig`; None for a CAT-keyed radio that gives no dial."""
    if rig.keyed:
        raise RigBusy("refusing to read the dial while keyed")
    got = rig.dial()
    if rig.asynchronous and rig.dial_provenance != "read":
        return None

    def tune(hz):
        if rig.cat is None:
            rig.tune(centre_hz(hz))
        else:
            rig.cat.set_freq(hz)

    return hold_dial(asked, rig.dial, tune, got=got, error=error)
