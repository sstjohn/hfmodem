# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The radio's dial, checked just before a call: nothing keys on another frequency than the one asked for."""
from __future__ import annotations

import time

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


def settle(read, matches, *, check=lambda: None, stable=False):
    """Poll a changed control. A band stack can answer once from the old bank."""
    end = time.monotonic() + 1
    previous = False
    for _ in range(41):
        check()
        got = read()
        good = matches(got)
        if got is None or good and (previous or not stable):
            return got
        left = end - time.monotonic()
        if left <= 0:
            return got
        previous = good
        time.sleep(min(.025, left))
    return got


def point(hz, read, write, *, got=None, check=lambda: None):
    """Return the observed dial. Only a live reading can save a write."""
    if got is None:
        got = read()
    if got != hz:
        check()
        write(hz)
        got = settle(read, lambda n: n is None or abs(n - hz) <= QSY_TOLERANCE_HZ, check=check, stable=True)
    return got


def owner(driver, dial, *, generic, error=RigError):
    def read():
        try:
            return driver.freq()
        except RigError:
            return None

    got = point(dial, read, driver.set_freq)
    if got is None:
        if generic:
            raise error('DIAL UNVERIFIED -- the radio did not give its frequency')
        print(f'  warning: dial {dial} configured; CAT readback unavailable', flush=True)
    elif abs(got - dial) > QSY_TOLERANCE_HZ:
        raise error(f'DIAL MISMATCH -- asked {dial}, rig reads {got}')
    else:
        print(f'  dial requested {dial}, CAT reads {got}', flush=True)


def mode(name, width, read, write, *, after=None, check=lambda: None, accepts=None):
    """A nonpositive width leaves the passband to the radio."""
    def matches(actual):
        return actual is not None and actual.mode == name and (
            width <= 0 or actual.passband_hz == width or accepts and accepts(actual.passband_hz))

    actual = read()
    if not matches(actual):
        check()
        if write(name, width) is False:
            raise RigError(f'CAT refused {name} mode')
        # Hamlib can round a requested width to a supported filter.
        actual = settle(read, lambda row: row is None or row.mode == name, check=check)
        if after:
            after()
    return actual


def registers(exchange, wanted, *, known=None, check=lambda: None):
    """Apply (register, setter, answer) triples in order, checking only affected registers."""
    wanted = list(wanted)
    values = dict(known or {})
    missing = [key for key, _, _ in wanted if key not in values]
    if missing:
        values.update(exchange([], missing))
    changed = []
    expected = {}
    for key, value, answer in wanted:
        if key == 'SH0' and 'RF0' in expected:
            # The FTDX10 loads 3000 Hz on a roofing change.
            values[key] = '018'
            expected[key] = answer
        if values.get(key) != answer:
            changed.append(f'{key}{value};')
            expected[key] = answer
    if changed:
        check()
        keys = list(expected)
        answers = exchange(changed, keys)
        if all(v is not None for v in answers.values()):
            answers = settle(lambda: exchange([], keys), lambda got: got == expected,
                             check=check, stable=answers != expected)
        values.update(answers)
    return values


def raw_mode(exchange, code, confirm, *, check=lambda: None, known=None):
    current = known if known and 'MD0' in known else exchange([], ['MD0'])
    if current['MD0'] != code:
        current = registers(exchange, [('MD0', code, code)], known=current, check=check)
        confirm()
    return current['MD0']


def raw_exchange(cat):
    def exchange(commands, keys):
        for command in commands:
            cat.write(command)
        return {key: cat.read(key + ';', key) for key in keys}
    return exchange


def channel(rig, dial, name, width, *, generic=False):
    """Rig clients return a single frequency/mode/passband snapshot."""
    if getattr(rig, 'keyed', False):
        raise RigBusy('refusing to retune while keyed')
    state = rig.state()

    def point_dial():
        def read():
            nonlocal state
            state = rig.state()
            return state['frequency_hz']
        point(dial, read, rig.set_freq, got=state['frequency_hz'])

    if dial:
        point_dial()
    if name and (state['mode'] != name or width > 0 and state['passband_hz'] != width):
        try:
            rig.set_mode(name, width)
        except RigError:
            if not generic:
                raise
        state = settle(rig.state, lambda row: row['mode'] == name or generic)
        if dial and (state['frequency_hz'] is None or abs(state['frequency_hz'] - dial) > QSY_TOLERANCE_HZ):
            point_dial()
    return state


def packet(rig, dial, profile):
    """A one-shot QSY reads the dial in the same process that moved it."""
    from .occupied import FILTER_HZ
    from .rigs import mode_passband
    got = rig.get_freq()
    if got != dial:
        got = rig.qsy(dial)
    if got is None or abs(got - dial) > QSY_TOLERANCE_HZ:
        return got
    name = profile['mode']
    actual = mode(name, mode_passband(profile, FILTER_HZ), rig.get_mode, rig.set_mode,
                  after=lambda: hold_dial(dial, rig.get_freq, rig.qsy))
    if actual is not None and actual.mode != name and profile.get('audio_chain') != 'generic':
        raise RigError(f'NOT KEYING: CAT mode reads {actual.mode}, expected {name}')
    if actual is None or actual.mode != name:
        print(f'warning: CAT mode unverified; check {name} on the radio')
    return got


def rigctl_mode(reply, rc):
    from .rxreadiness import parse_mode_readback, ReceiverReadbackError
    try:
        return parse_mode_readback(reply, rc)
    except ReceiverReadbackError:
        return None
