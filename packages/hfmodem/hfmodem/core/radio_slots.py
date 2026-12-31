# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Coordinate independent POSIX station claims under one account."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time

from . import hamlib, posix

fcntl = posix.module('fcntl')


def enabled():
    return os.environ.get('HFMODEM_MULTI_RADIO') == '1'


def paths():
    station = os.environ.get('HFMODEM_STATION')
    data = os.environ.get('HFMODEM_DATA_DIR')
    if not station or not data or not Path(station).is_absolute() or not Path(data).is_absolute():
        raise ValueError('Set HFMODEM_STATION and HFMODEM_DATA_DIR to absolute paths for each radio.')
    return Path(station).resolve(), Path(data).resolve()


def directory(root):
    if not enabled():
        return root
    if os.name == 'nt':
        raise ValueError('Multiple radios require macOS or Linux.')
    identity = b'\0'.join(map(os.fsencode, paths()))
    return root / 'radios' / hashlib.sha256(identity).hexdigest()


def resources(devices, *, cleanup):
    from . import claim, config

    station, data = paths()
    result = {f'station {station}', f'data {data}'}
    try:
        cfg = config.load(station)
    except (OSError, ValueError):
        if not cleanup:
            raise
        # Cleanup can run during an unfinished station edit. Protect its actual
        # fallback endpoints too, even if another station owns a default port.
        from .down import endpoint_inventory
        settings, audio = endpoint_inventory(station)
        ports = {settings.station_port}
        tuning = {settings.port}
        serial = [settings.cat_port, settings.ptt_port]
        endpoints = list(audio)
    else:
        ports = host_ports(cfg, result)
        tuning = {cfg.rig.port}
        serial = [cfg.resolved_profile.get('cat_port'), cfg.rig.ptt.port]
        endpoints = [cfg.audio.input, cfg.audio.output]
    if devices:
        serial.extend((devices.cat_port, devices.ptt_port))
        endpoints.extend((devices.capture, devices.playback))
    for name in serial:
        if hamlib.networked(name):
            tuning.add(int(name.rpartition(':')[2]))
        else:
            result.update('device ' + node for node in claim.serial_nodes(name))
    for name in endpoints:
        if name is not None:
            result.add('audio ' + str(name).strip().casefold())
    if ports & tuning:
        raise ValueError(f'Port {min(ports & tuning)} is used by both rigctld and a station service.')
    result.update(f'port {port}' for port in ports | tuning)
    return result


def host_ports(cfg, result):
    ports = {cfg.station.port}
    for name, protocol in cfg.protocols.items():
        if not protocol.enabled:
            continue
        ports.update((protocol.port, protocol.cmd_port, protocol.data_port, protocol.kiss_port))
        if name in ('vara', 'ardop', 'aether') and protocol.cmd_port and not protocol.data_port:
            ports.add(protocol.cmd_port + 1)
        if name == 'mercury' and protocol.host:
            ports.update((protocol.cmd_port or 8400, protocol.data_port or 8401))
        if protocol.pty:
            endpoint = Path(protocol.pty).expanduser()
            result.add('pty ' + str(endpoint.parent.resolve() / endpoint.name))
        if protocol.wmhi_port:
            ports.update((protocol.wmhi_port, protocol.wmhi_port + 1))
    if cfg.wmhi.port:
        ports.update((cfg.wmhi.port, cfg.wmhi.port + 1))
    ports.discard(0)
    return ports


def exclusive(path):
    """The descriptor may survive the publisher. Only the kernel lock decides."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


@contextmanager
def register(root, path, devices, *, cleanup):
    """Publish the endpoints of a new claim or cleanup lock before device I/O.

    Serialize the overlap check and publication. Stale records on disk confer
    no rights. A traditional single-radio claim excludes every other station.
    """
    from . import claim

    radios = root / 'radios'
    ours = path.parent
    alone = not enabled()
    if alone:
        yield
        if not radios.exists():
            return
    wanted = resources(devices, cleanup=cleanup) if not alone else None
    gate = claim._open(radios / 'inventory.lock')
    try:
        end = time.monotonic() + 2
        while True:
            try:
                fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= end:
                    raise claim.ClaimBusy('Radio inventory is busy.')
                time.sleep(.01)
        if not alone:
            yield
        for folder in (root, *radios.iterdir()):
            if folder == ours or not folder.is_dir():
                continue
            for filename in ('rig.claim', 'rig.claim.cleanup'):
                if not exclusive(folder / filename):
                    continue
                record = folder / (filename + '.json')
                if wanted is None or folder == root:
                    raise claim.ClaimBusy('Another radio is busy. Set HFMODEM_MULTI_RADIO=1 for both, '
                                          'and HFMODEM_STATION and HFMODEM_DATA_DIR for this one.')
                if not record.exists():
                    raise claim.ClaimBusy('Another radio is starting.')
                held = json.loads(record.read_text())
                if not isinstance(held, list) or not held or not all(isinstance(v, str) for v in held):
                    raise claim.ClaimBusy('Cannot identify the other radio.')
                common = wanted.intersection(held)
                if common:
                    raise claim.ClaimBusy(f'Another radio uses {min(common)}.')
        if wanted is not None:
            target = path.with_name(path.name + '.json')
            draft = target.with_suffix('.tmp')
            draft.write_text(json.dumps(sorted(wanted)))
            os.replace(draft, target)
    finally:
        os.close(gate)


def ardop_port():
    """The private ARDOP client uses the port immediately after control for data."""
    import socket
    if not enabled():
        return 8515
    for _ in range(32):
        with socket.socket() as control, socket.socket() as data:
            control.bind(('127.0.0.1', 0))
            port = control.getsockname()[1]
            if port == 65535:
                continue
            try:
                data.bind(('127.0.0.1', port + 1))
            except OSError:
                continue
            return port
    raise OSError('No free pair of ARDOP ports.')


def serving(pid, *ports):
    """A closed probe leaves a race. Check the listener before sending a command."""
    from .down_posix import listeners
    return all(listeners(port) == {pid} for port in ports)
