# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Emergency cleanup reaches worker stop and line clearing after a station edit."""
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest

from hfmodem.core import claim, config, down, down_posix


@pytest.mark.parametrize('platform', ['posix', 'nt'])
@pytest.mark.parametrize('body', [
    '[rig]\nport="unfinished"\n', '[rig', 'rig="unfinished"\n',
    'station=[]\naudio=42\n[rig]\nptt="unfinished"\nprofiles=[]\n',
    '[rig]\nmodel="generic"\n[rig.ptt]\nline="dtr"\nport="stale-port"\n',
])
def test_down_stops_workers_and_clears_known_line_after_config_edit(
        tmp_path, monkeypatch, platform, body):
    path = tmp_path / 'station.toml'
    path.write_text(body)
    monkeypatch.setenv('HFMODEM_STATION', str(path))
    monkeypatch.setenv('HFMODEM_RIG', 'generic')
    monkeypatch.setenv('PTT_PORT', 'fixture-line')
    monkeypatch.setenv('RIGCTLD_PORT', '14599')
    monkeypatch.setattr(config, 'load', lambda *a, **kw: pytest.fail('cleanup loaded startup config'))
    events = []
    entry = NS(pid=123, identity=(123, 'fixture'))
    class Backend:
        def __init__(self, settings, *args):
            self.stopped = False
        def received(self):
            return None
        def recover(self):
            pass
        def gate(self):
            return 'gate'
        def issue(self):
            pass
        def inventory(self, deadline):
            return down.Inventory([] if self.stopped else [entry])
        def stop(self, worker):
            assert worker is entry
            events.append('stop worker')
            self.stopped = True
            return NS(requested_at=0, deadline=1, kill_deadline=None,
                      poll=lambda: True, result=True)
        def wait(self, *args):
            pass
        def proof(self):
            return nullcontext()
        def close(self):
            events.append('close backend')
    monkeypatch.setattr(down, 'Windows', Backend)
    monkeypatch.setattr(down_posix, 'Posix', Backend)
    monkeypatch.setattr(down, 'os', NS(name=platform, environ=down.os.environ))
    monkeypatch.setattr(claim, 'bootstrap', lambda: None)
    def acquire(kind, operation, *, cleanup, publish):
        assert (kind, operation, cleanup, publish) == ('cleanup', 'down', 'gate', False)
        events.append('acquire unpublished claim')
        return 'descriptor'
    def release(descriptor, *, cleanup):
        assert (descriptor, cleanup) == ('descriptor', 'gate')
        events.append('release claim')
    def mutex_release(gate):
        assert gate == 'gate'
        events.append('release gate')
    monkeypatch.setattr(claim, 'acquire', acquire)
    monkeypatch.setattr(claim, 'release', release)
    monkeypatch.setattr(claim, 'mutex_release', mutex_release)
    def factory(port, *, line):
        assert (port, line) == ('fixture-line', 'rts')
        return 'fake both-low transport'
    monkeypatch.setattr(claim, 'line_factory', factory)
    monkeypatch.setattr(claim, 'line_proof', lambda factory: events.append('clear both lines') or 'low')
    monkeypatch.setattr(down.Settings, 'cat_proof', lambda self: 'none')
    def record(line, cat):
        assert (line, cat) == ('low', 'none')
        events.append('record proof')
    monkeypatch.setattr(down, '_record', record)
    assert down.run(path, None) == 0
    assert events == ['stop worker', 'acquire unpublished claim', 'clear both lines',
                      'record proof', 'release claim', 'release gate', 'close backend']


@pytest.mark.parametrize('body', ['[rig', 'station="unfinished"\n', '[rig]\nport="unfinished"\n'])
def test_cleanup_station_client_with_known_port_does_not_parse_config(tmp_path, body):
    from hfmodem.station.client import Client
    path = tmp_path / 'station.toml'
    path.write_text(body)
    client = Client(path, port=18737, read_station=False)
    assert client.port == 18737
    assert client.station_file == str(path)


def test_normal_client_still_requires_its_station_file(tmp_path):
    from hfmodem.station.client import Client, ClientError
    with pytest.raises(ClientError, match='cannot read station file'):
        Client(tmp_path / 'missing.toml', port=18737)


@pytest.mark.parametrize('failure', [True, False])
def test_posix_inventory_joins_all_probes_before_proof(monkeypatch, failure):
    import threading
    import time
    together = threading.Barrier(4, timeout=5)
    checks = []
    backend = down_posix.Posix(NS(backend='rigctld', port=1234, station_port=4567,
                                 cat_port=None, ptt_port=None), ('', ''), None)

    def probe(port):
        together.wait()
        if failure and port == 4567:
            raise claim.ClaimError('station inventory failed')
        return set()

    def holders(deadline):
        together.wait()
        return None, set()

    monkeypatch.setattr(backend, 'table', lambda deadline: {})
    monkeypatch.setattr(backend, '_claim_holders', holders)
    monkeypatch.setattr(down_posix, 'listeners', probe)
    monkeypatch.setattr(down_posix, 'device_holders', lambda devices, deadline: probe(None))
    monkeypatch.setattr(claim, 'verify_cleanup', lambda cleanup: None)
    monkeypatch.setattr(claim, 'check_devices', lambda devices, deadline: checks.append(devices))
    deadline = time.monotonic() + 10
    if failure:
        with pytest.raises(claim.ClaimError, match='station inventory failed'):
            backend.inventory(deadline)
        assert not checks
    else:
        assert backend.inventory(deadline).targets == []
        assert len(checks) == 1
