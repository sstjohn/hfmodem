# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Getting the radio from a station console for a session in another process.

The rig claim says who has the radio. A console that does not hold it is never
an obstacle: not when it serves another station file, not when it is too busy
to answer, not when the port belongs to something else entirely.
"""
from __future__ import annotations

import os
import sys
import time

from hfmodem.core import claim
from . import client as station_client

POLL_S = .1


def hand_over(station_file, *, timeout=45.0, confirm=None, resume=True, borrower=None):
    """Have the station console on this file's port let go of the radio.

    Returns its client, or None when no console there has the radio. The console
    takes the radio back when the process ``borrower`` ends (this one by default),
    if it had it, unless ``resume`` is false. ``confirm`` is asked with the
    console's state before a session of its own is ended.
    """
    known = os.path.isfile(station_file)
    client = station_client.Client(station_file, port=None if known else station_client.wire.DEFAULT_PORT,
                                   read_station=known)
    deadline = time.monotonic() + timeout
    asked = False
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError('the station console did not let go of the radio in time')
        try:
            snapshot = client.state(timeout=min(client.timeout, remaining))
        except station_client.PortConflict as error:
            other = _holder_at(client)
            if other is None:
                return None
            if other.station_file == client.station_file:
                raise error
            client = other
            continue
        except ConnectionRefusedError:
            return None
        except OSError:
            holder = claim.current_holder()
            if holder is None or holder.kind != 'station':
                return None
            time.sleep(POLL_S)
            continue
        service = snapshot['service']
        if (service['state'] in ('observing', 'starting') and not _holds(snapshot)
                and (resume or not service.get('lent'))):
            return client
        if not asked and snapshot.get('owner'):
            if confirm is not None and not confirm(snapshot):
                raise RuntimeError('station release declined; nothing claimed')
            asked = True
        try:
            client.release(timeout=max(.001, deadline - time.monotonic()), resume_after=_process(borrower) if resume else None)
        except station_client.CommandFailed as error:
            if error.result.get('reason') != 'transitioning':
                raise
            time.sleep(min(POLL_S, max(0, deadline - time.monotonic())))


def ask(snapshot=None):
    return input('The station console is in a session of its own. End it and hand over the radio? [y/N] '
                 ).strip().lower() == 'y'


def borrow(station_file, borrower=None):
    """What a launcher does before it claims the rig: get the radio from a console that has it.

    A launcher's own input can be piped text for the session, so only a terminal is asked.
    """
    holder = claim.current_holder()
    if holder is None or holder.kind != 'station':
        return
    try:
        hand_over(station_file, borrower=borrower,
                  confirm=ask if sys.stdin is not None and sys.stdin.isatty() else lambda snapshot: False)
    except (RuntimeError, EOFError, OSError, station_client.ClientError) as error:
        raise claim.ClaimError(f'the station console has the radio: {error or "no answer"}') from error


def _process(pid):
    pid = os.getpid() if pid is None else pid
    return {'pid': pid, 'started': claim.process_started(pid)}


def _holds(snapshot):
    # A console part way through taking the radio still reports observing.
    pid = snapshot['service'].get('pid')
    if pid is None:
        return False
    holder = claim.current_holder()
    return holder is not None and holder.pid == pid


def _holder_at(client):
    """A client for the console on this port when it has the radio under another station file."""
    holder = claim.current_holder()
    if holder is None or holder.kind != 'station':
        return None
    try:
        snapshot = client._json('GET', station_client.wire.STATE)
        if snapshot['service']['pid'] != holder.pid:
            return None
        return station_client.Client(snapshot['station']['station_file'], port=client.port, read_station=False)
    except (station_client.ClientError, OSError, ValueError, KeyError, TypeError):
        return None


def main(argv):
    try:
        borrow(argv[1], int(argv[0]))
    except claim.ClaimError as error:
        print(f'CLAIM REFUSED {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
