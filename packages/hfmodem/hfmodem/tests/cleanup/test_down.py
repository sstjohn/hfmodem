# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from concurrent.futures import Future
from contextlib import nullcontext
import os
from types import SimpleNamespace as NS

import pytest

from hfmodem import cli
from hfmodem.core import claim, down, winproc


@pytest.mark.skipif(os.name == 'nt', reason='POSIX backend selection')
@pytest.mark.parametrize('argument', [[], ['candidate.toml']])
def test_posix_down_uses_shared_flow(argument, monkeypatch):
    from hfmodem.core import down_posix
    settings, audio, backend = object(), object(), NS()
    def load(path):
        assert str(path) == argument[0] if argument else path is None
        return settings, audio
    def posix(selected, devices, client):
        assert (selected, devices, client.__name__) == (settings, audio, 'hfmodem.station.client')
        return backend
    monkeypatch.setattr(down_posix, 'load_settings', load)
    monkeypatch.setattr(down_posix, 'Posix', posix)
    monkeypatch.setattr(down.Flow, 'run', lambda self: 0 if
                        (self.settings, self.backend) == (settings, backend) else 99)
    assert cli.main(['down', *argument]) == 0


class Immediate:
    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def submit(self, function, *args):
        future = Future()
        try:
            future.set_result(function(*args))
        except BaseException as exc:
            future.set_exception(exc)
        return future


@pytest.mark.parametrize('unresolved', [False, True])
def test_shutdown_deadlines_survive_rounds(monkeypatch, capsys, unresolved):
    clock, requests, kills = [100.0], [], []
    timer = NS(monotonic=lambda: clock[0])
    monkeypatch.setattr(down, 'time', timer)
    monkeypatch.setattr(winproc, 'time', timer)
    monkeypatch.setattr(down, 'ThreadPoolExecutor', Immediate)

    class Entry:
        def __init__(self, pid, grace):
            self.pid, self.grace, self.identity = pid, grace, (pid, 'win:1')
            self.ends = float('inf')

        def wait(self):
            return clock[0] >= self.ends

        def terminate(self):
            kills.append((self.pid, clock[0]))
            if not unresolved:
                self.ends = clock[0]

    entries = [Entry(1, 50), Entry(2, 50)]
    def request(entry):
        requests.append((entry.pid, clock[0]))
        return entry.grace
    monkeypatch.setattr(winproc, 'request_stop', request)

    class Backend:
        def issue(self):
            pass

        def inventory(self, deadline):
            available = entries if clock[0] >= 110 else entries[:1]
            return down.Inventory([entry for entry in available if not entry.wait()])

        def stop(self, entry):
            return winproc.Stopper(entry)

        def wait(self, stoppers, timeout):
            clock[0] += timeout

    flow = down.Flow(None, Backend())
    if unresolved:
        with pytest.raises(down.Refusal, match='termination unresolved for pid 1'):
            flow.settle()
        assert len(kills) == 1
    else:
        flow.settle()
        assert clock[0] < 162
        assert {pid for pid, _ in kills} == {1, 2}
        assert all(at >= dict(requests)[pid] + 51 for pid, at in kills)
    assert [pid for pid, _ in requests] == [1, 2]
    assert len(kills) == len({pid for pid, _ in kills})


@pytest.mark.parametrize('inherited', [False, True])
@pytest.mark.parametrize('failure', [None, 'line', 'cat'])
def test_proof_and_descriptor_lifetime(monkeypatch, tmp_path, inherited, failure):
    actions = []
    descriptor, gate = object(), object()
    monkeypatch.setattr(claim, 'bootstrap', lambda: actions.append('bootstrap'))
    monkeypatch.setattr(claim, 'state_dir', lambda: tmp_path)
    def acquire(*args, **kwargs):
        assert kwargs == {'cleanup': gate, 'publish': False}
        actions.append('acquire')
        return descriptor
    monkeypatch.setattr(claim, 'acquire', acquire)
    monkeypatch.setattr(claim, 'line_factory', lambda port, *, line: 'factory')
    def line(factory):
        assert factory == 'factory'
        actions.append('line')
        if failure == 'line':
            raise claim.ClaimError('line failed')
        return 'low'
    monkeypatch.setattr(claim, 'line_proof', line)
    monkeypatch.setattr(claim, 'close', lambda d: actions.append(('close', d)))
    monkeypatch.setattr(claim, 'release', lambda d, **kw: actions.append(('release', d)))
    monkeypatch.setattr(claim, 'mutex_release', lambda d: actions.append(('gate-release', d)))
    def cat():
        actions.append('cat')
        if failure == 'cat':
            raise claim.ClaimError('CAT failed')
        return 'none'
    backend = NS(received=lambda: descriptor if inherited else None,
                 recover=lambda: actions.append('recover'), gate=lambda: gate,
                 proof=nullcontext, close=lambda: actions.append('backend-close'))
    flow = down.Flow(NS(ptt_port='COM41', backend='none', vox=False, cat_proof=cat), backend)
    def settle(acquire=None):
        actions.append('settle')
        return acquire() if acquire else None
    monkeypatch.setattr(flow, 'settle', settle)
    if failure == 'line':
        with pytest.raises(claim.ClaimError):
            flow.run()
        assert not (tmp_path / 'cleanup.json').exists()
    else:
        assert flow.run() == 0
        import json
        record = json.loads((tmp_path / 'cleanup.json').read_text())
        assert set(record) == {'pid', 'at', 'line', 'cat'}
        assert record['line'] == 'low'
        assert record['cat'] == ('failed' if failure == 'cat' else 'none')
    assert ('acquire' in actions) != inherited
    assert actions[-3:] == [('close' if inherited or failure == 'line' else 'release', descriptor),
                            ('gate-release', gate), 'backend-close']


@pytest.mark.parametrize('line,cat,confirmed', [
    ('none', 'none', False), ('none', 'unverified', False), ('none', 'skipped', False),
    ('low', 'none', True), ('low', 'skipped', True), ('none', 'ok', True),
])
def test_cleanup_requires_a_reading_before_completion(monkeypatch, tmp_path, capsys,
                                                    line, cat, confirmed):
    from hfmodem.core import down_posix
    monkeypatch.setattr(claim, 'bootstrap', lambda: None)
    monkeypatch.setattr(claim, 'state_dir', lambda: tmp_path)
    monkeypatch.setattr(claim, 'close', lambda *a: None)
    monkeypatch.setattr(claim, 'line_factory', lambda *a, **kw: None)
    monkeypatch.setattr(claim, 'line_proof', lambda *a: line)
    settings = NS(ptt_port=None, backend='none', vox=False, cat_proof=lambda: cat)
    backend = NS(received=lambda: object(), recover=lambda: None, gate=lambda: None,
                 proof=nullcontext, close=lambda: None)
    monkeypatch.setattr(down_posix, 'load_settings', lambda *a: (settings, ()))
    monkeypatch.setattr(down_posix, 'Posix', lambda *a: backend)
    monkeypatch.setattr(down.Settings, 'load', lambda *a: settings)
    monkeypatch.setattr(down, 'Windows', lambda *a: backend)
    monkeypatch.setattr(down.Flow, 'settle', lambda *a: None)
    assert down.run(None, None) == (0 if confirmed else 1)
    output = capsys.readouterr().out
    assert ('CLEANUP COMPLETE' in output) == confirmed
    assert ('NOT CONFIRMED' in output) != confirmed


def test_daemon_stop_evidence_is_claim_scoped(monkeypatch, tmp_path):
    for name in ('record_daemon_stop', 'clear_daemon_stop', '_daemon_stopped'):
        assert callable(getattr(down, name, None)), f'claim-scoped daemon stop evidence requires down.{name}'
    owner = NS(nonce=123)
    monkeypatch.setattr(claim, 'state_dir', lambda: tmp_path)
    monkeypatch.setattr(claim, 'holder', lambda descriptor: owner)
    descriptor = object()
    assert not down._daemon_stopped(descriptor)
    down.record_daemon_stop(descriptor)
    assert down._daemon_stopped(descriptor)
    owner.nonce = 456
    assert not down._daemon_stopped(descriptor)
    down.clear_daemon_stop()
    assert not down._daemon_stopped(descriptor)


def test_proof_uses_existing_port_evidence(monkeypatch):
    monkeypatch.setattr(winproc, '_port_holder', lambda *args: pytest.fail('proof started another inventory'))
    with winproc.port_refusals({'COM41': 'COM41 is open in pid 12 (foreign.exe)'}):
        port = r'\\.\COM41' if os.name == 'nt' else 'COM41'
        assert winproc.port_refusal(port, deadline=0) == 'COM41 is open in pid 12 (foreign.exe)'
        assert winproc.port_refusal('COM42', deadline=0) == 'COM42 is open in another process'
    assert winproc._port_refusals.get() is None


def test_cat_worker_uses_only_its_proof_evidence(monkeypatch, tmp_path):
    import serial
    from serial.tools import list_ports
    from hfmodem.core import serialline
    from hfmodem.core.cat import RigError
    from hfmodem.core.rigs import RIGS
    monkeypatch.setattr(serialline, 'os', NS(**{**vars(serialline.os), 'name': 'nt'}))
    # A valid CAT interface gets as far as the denied open. Role admission must
    # not replace this proof's saved holder evidence with a fresh process walk.
    monkeypatch.setattr(list_ports, 'comports', lambda: [NS(
        device='COM41', vid=0x10c4, pid=0xea70, location='1-2:1.0')])
    walked = []
    monkeypatch.setattr(winproc, '_port_holder', lambda *a: walked.append(a))

    class Port:
        def __init__(self, **kwargs):
            pass

        def open(self):
            failure = OSError('denied')
            failure.winerror = 5
            raise failure

        def close(self):
            pass

    monkeypatch.setattr(serial, 'Serial', Port)
    settings = down.Settings(tmp_path / 'station.toml', 0, 'serial', '', 0,
                             'COM41', None, RIGS['ft891'])
    for evidence in ('COM41 is held by your hfmodem station (pid 42)',
                     'COM41 is open in pid 43 (foreign.exe)'):
        with winproc.port_refusals({'COM41': evidence}):
            with pytest.raises(RigError) as caught:
                settings.cat_proof()
            assert str(caught.value) == f'CAT open failed: {evidence}'
        assert winproc._port_refusals.get() is None
    assert walked == []


@pytest.mark.parametrize('station_port,override,expected', [
    (14533, None, 14533), (14533, '14599', 14599), (None, None, 4532),
    (None, '14599', 14599),
])
def test_settings_resolve_station_profile_and_environment(tmp_path, monkeypatch, station_port, override, expected):
    path = tmp_path / 'station.toml'
    path.write_text('''schema = 1
[station]
port = 18737
mycall = "K1ABC"
control = "local"
regulatory = "unregulated"
because = "fake endpoints"
transmit = false
[rig]
model = "ft891"
cat = "rigctld"
host = "127.0.0.1"
[rig.profiles.ft891]
cat_port = "COM41"
ptt_port = "COM42"
''')
    if station_port is not None:
        path.write_text(path.read_text().replace('[rig]\n', f'[rig]\nport = {station_port}\n'))
    monkeypatch.delenv('RIGCTLD_PORT', raising=False)
    if override is not None:
        monkeypatch.setenv('RIGCTLD_PORT', override)
    for key in ('HFMODEM_RIG', 'CAT_PORT', 'PTT_PORT'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('HFMODEM_STATION', str(path))
    settings = down.Settings.load()
    assert settings.path == path
    assert (settings.station_port, settings.backend, settings.host, settings.port) == (18737, 'rigctld', '127.0.0.1', expected)
    from hfmodem.core import down_posix
    assert down_posix.load_settings(path)[0].port == expected
    assert settings.devices == {'COM42'} and settings.cat_port == 'COM41'
    monkeypatch.setenv('PTT_PORT', 'COM43')
    assert down.Settings.load(path).ptt_port == 'COM43'
    monkeypatch.delenv('PTT_PORT')
    path.write_text(path.read_text().replace('ptt_port = "COM42"', 'ptt_port = ""'))
    assert down.Settings.load(path).ptt_port is None


@pytest.mark.wall_clock
def test_recorded_target_is_requested_before_inspection_finishes(monkeypatch):
    import threading
    stopped = threading.Event()
    entry = NS(pid=1, identity=(1, 'win:1'), wait=lambda: True)
    monkeypatch.setattr(winproc, 'request_stop', lambda entry: 2)

    class Backend:
        def issue(self):
            pass

        def inventory(self, deadline):
            self.offer(entry)
            assert stopped.wait(2), 'inventory delayed the stop request'
            return down.Inventory([])

        def stop(self, entry):
            stopped.set()
            return winproc.Stopper(entry)

        def wait(self, stoppers, timeout):
            stopped.wait(timeout)

    down.Flow(None, Backend()).settle()
    assert stopped.is_set()


@pytest.mark.parametrize('ancestry', [False, True])
def test_record_only_inventory_does_not_pin_children(tmp_path, monkeypatch, ancestry):
    import json
    directory = tmp_path / 'rig.claim.launch.d'
    directory.mkdir()
    path = directory / '12-100.json'
    record = dict(child=dict(pid=12, started='win:100', image='python.exe'),
                  launcher=dict(pid=10, started='win:90', image='python.exe'),
                  role='python', phase='created')
    if ancestry:
        record['ancestry'] = [record['launcher'],
                              dict(pid=8, started='win:80', image='console.exe')]
    path.write_text(json.dumps(record))
    monkeypatch.setattr(claim, 'state_dir', lambda: tmp_path)
    monkeypatch.setattr(winproc, '_read_json', lambda path: json.loads(path.read_text()))
    monkeypatch.setattr(winproc, 'open', lambda *args: pytest.fail('record read pinned a child'))
    assert list(winproc.launch_records()) == [(path, record)]


@pytest.mark.parametrize('ancestry', [False, True])
def test_record_inventory_refuses_missing_launcher(tmp_path, monkeypatch, ancestry):
    import json
    directory = tmp_path / 'rig.claim.launch.d'
    directory.mkdir()
    record = dict(child=dict(pid=12, started='win:100', image='python.exe'),
                  role='python', phase='created')
    if ancestry:
        record['ancestry'] = [dict(pid=10, started='win:90', image='python.exe')]
    (directory / '12-100.json').write_text(json.dumps(record))
    monkeypatch.setattr(claim, 'state_dir', lambda: tmp_path)
    monkeypatch.setattr(winproc, '_read_json', lambda path: json.loads(path.read_text()))
    monkeypatch.setattr(winproc, 'open', lambda *args: pytest.fail('record read pinned a child'))
    with pytest.raises(claim.ClaimError, match='invalid launch ancestry'):
        list(winproc.launch_records())


@pytest.mark.parametrize('kind', ['launch', 'ports'])
def test_record_inventory_accepts_vanished_snapshot(tmp_path, monkeypatch, kind):
    from hfmodem.core import winclaim
    directory = tmp_path / f'rig.claim.{kind}.d'
    directory.mkdir()
    path = directory / '12-100.json'
    path.touch()
    monkeypatch.setattr(claim, 'state_dir', lambda: tmp_path)
    opened = winclaim.open_handle
    def vanished(path, *args):
        path.unlink()
        if os.name == 'nt':
            return opened(path, *args)
        return os.open(path, os.O_RDONLY)
    monkeypatch.setattr(winclaim, 'open_handle', vanished)
    inventory = winproc.launch_records() if kind == 'launch' else winproc.recorded_devices([], None)
    assert list(inventory) == []


@pytest.mark.parametrize('kind', ['launch', 'ports'])
def test_record_readers_do_not_create_directories(tmp_path, monkeypatch, kind):
    from hfmodem.core import winclaim
    path = tmp_path / f'rig.claim.{kind}.d' / '12-100.json'
    monkeypatch.setattr(claim, 'state_dir', lambda: tmp_path)
    if os.name != 'nt':
        def missing(path, *args):
            raise FileNotFoundError(path)
        monkeypatch.setattr(winclaim, 'open_handle', missing)
    assert winproc._read_json(path) is None
    assert list(winproc.launch_records()) == []
    assert winproc.live_launches() == ([], set())
    assert list(winproc.recorded_devices([], None)) == []
    winproc._prune_record(path)
    if kind == 'launch':
        entry = winproc.Pinned(None, 12, 'win:100', 'python.exe')
        entry.wait = lambda timeout=0: True
        assert winproc.read_launch(entry) is None
        assert winproc._update_launch(entry, grace=15) is None
        assert winproc.advance_launch(entry, 'exited') is None
        assert winproc._reap_inspector(entry, path) == 'exited'
    assert not path.parent.exists()


@pytest.mark.parametrize('kind', ['launch', 'ports'])
def test_record_pruning_unlinks_while_reader_is_open(tmp_path, monkeypatch, kind):
    import ctypes as C
    from hfmodem.core import winclaim
    path = tmp_path / f'rig.claim.{kind}.d' / '12-100.json'
    path.parent.mkdir()
    path.write_text('record')
    locks = []
    monkeypatch.setattr(winproc, '_record_lock', lambda path: locks.append(path) or nullcontext(True))
    monkeypatch.setattr(winproc, '_replace', lambda *args: pytest.fail('pruning renamed a record'))
    if os.name == 'nt':
        import msvcrt
        reader = os.fdopen(msvcrt.open_osfhandle(winclaim.open_handle(path, 1, 7), os.O_RDONLY))
    else:
        def deleting(handle, kind, data, size):
            assert kind == 21
            assert C.cast(data, C.POINTER(winproc.W.DWORD)).contents.value == 3
            assert size == C.sizeof(winproc.W.DWORD)
            path.unlink()
            return True
        monkeypatch.setattr(winclaim, 'open_handle', lambda path, access, share: os.open(path, os.O_RDONLY))
        monkeypatch.setattr(winclaim, 'close_handle', os.close)
        monkeypatch.setattr(winproc, '_api', lambda: NS(SetFileInformationByHandle=deleting))
        reader = path.open()
    with reader:
        winproc._prune_record(path)
        assert not path.exists()
        winproc._prune_record(path)
        assert reader.read() == 'record'
    assert locks == [path, path]
    assert not list(path.parent.iterdir())


@pytest.mark.parametrize('phase', [None, 'resuming', 'exited', 'unresolved'])
@pytest.mark.parametrize('present', [True, False])
def test_launch_update_accepts_completed_recovery(tmp_path, monkeypatch, phase, present):
    entry = winproc.Pinned(None, 12, 'win:100', 'python.exe')
    record = dict(child=winproc._identity(entry), role='inspector', phase='exited') if present else None
    monkeypatch.setattr(claim, 'state_dir', lambda: tmp_path)
    monkeypatch.setattr(winproc, '_record_lock', lambda path: nullcontext(True))
    monkeypatch.setattr(winproc, 'read_launch', lambda entry: record)
    monkeypatch.setattr(winproc, '_write_json', lambda *args: pytest.fail('completed recovery rewritten'))
    assert winproc._update_launch(entry, phase, grace=15) == record
    if record is not None:
        assert record['phase'] == 'exited' and 'grace' not in record
    assert winproc.advance_launch(entry, 'exited') == record
    if not present:
        with pytest.raises(claim.ClaimError, match='missing launch record'):
            winproc.advance_launch(entry, 'resuming')


@pytest.mark.parametrize('present', [True, False])
def test_inspector_reap_accepts_completed_recovery(tmp_path, monkeypatch, present):
    entry = winproc.Pinned(None, 12, 'win:100', 'python.exe')
    entry.wait = lambda timeout=0: False
    record = dict(child=winproc._identity(entry), phase='exited') if present else None
    monkeypatch.setattr(winproc, '_record_lock', lambda path: nullcontext(True))
    monkeypatch.setattr(winproc, '_read_json', lambda path: record)
    monkeypatch.setattr(winproc, '_write_json', lambda *args: pytest.fail('completed recovery rewritten'))
    assert winproc._reap_inspector(entry, tmp_path / '12-100.json') == 'exited'


@pytest.fixture
def reader_inventory(monkeypatch):
    reader = NS(pid=12, started='win:10', identity=(12, 'win:10'), image='python.exe',
                wait=lambda timeout=0: False)
    own = NS(pid=os.getpid(), identity=(os.getpid(), 'win:20'), wait=lambda timeout=0: False)
    backend = down.Windows(NS(devices={'COM41'}, backend='none', station_port=12345), None)
    backend.entries = {entry.pid: entry for entry in (own, reader)}
    backend.issued = {entry.identity for entry in (own, reader)}
    backend.gate_fd = 99
    backend.lineage = NS(ancestors=lambda entry: set(), descendants=lambda entry: set())
    monkeypatch.setattr(backend, 'refresh', lambda: None)
    monkeypatch.setattr(backend, 'station', lambda deadline: (set(), False))
    monkeypatch.setattr(backend, 'publication', lambda **kwargs: None)
    monkeypatch.setattr(claim, 'verify_cleanup', lambda fd: None)
    monkeypatch.setattr(winproc, 'live_launches', lambda **kwargs: ([], set()))
    monkeypatch.setattr(winproc, 'using', lambda path: [(reader.pid, reader.image)] if path == claim.claim_path() else [])
    return backend, reader


@pytest.mark.parametrize('disappears', ['walk', 'station-refresh', None])
def test_observed_reader_is_named_before_it_disappears(reader_inventory, monkeypatch, capsys, disappears):
    backend, reader = reader_inventory
    if disappears == 'station-refresh':
        monkeypatch.setattr(backend, 'station', lambda deadline: ({123}, False))
        station = NS(pid=123, identity=(123, 'win:1'), wait=lambda: False)
        backend.entries[123] = station
        calls = []
        def using(path):
            if path != claim.claim_path():
                return []
            calls.append(path)
            return [(reader.pid, reader.image)] if len(calls) == 1 else []
        monkeypatch.setattr(winproc, 'using', using)
    def walk(entries, devices, **kwargs):
        if disappears == 'walk':
            reader.wait = lambda timeout=0: True
        return winproc.DeviceHolders({entry.pid: winproc.DeviceWalk(complete=True) for entry in entries}, 'complete')
    monkeypatch.setattr(winproc, 'device_holders', walk)
    inventory = backend.inventory(down.time.monotonic() + 45)
    name = f'unidentified claim holder pid {reader.pid} python.exe'
    assert name in capsys.readouterr().out
    assert inventory.readers == ((name,) if disappears is None else ())
    assert not inventory.targets


@pytest.mark.parametrize('status', ['busy', 'incomplete', 'deadline'])
@pytest.mark.parametrize('expired', [False, True])
def test_incomplete_reader_evidence_names_its_cause(reader_inventory, monkeypatch, status, expired):
    backend, reader = reader_inventory
    monkeypatch.setattr(down, 'time', NS(monotonic=lambda: 100))
    monkeypatch.setattr(winproc, 'device_holders', lambda *args, **kwargs:
        winproc.DeviceHolders({reader.pid: winproc.DeviceWalk(handles={4: 'blocked'})}, status))
    with pytest.raises(down.Refusal) as caught:
        backend.inventory(100 if expired else 145)
    assert f'unidentified claim holder pid {reader.pid}' in str(caught.value)
    assert f'({status}; 1 handles checked, 1 blocked)' in str(caught.value)
    assert ('did not settle within 45 s' in str(caught.value)) == (expired and status == 'deadline')


def test_plain_reader_settle_expiry(reader_inventory, monkeypatch):
    backend, reader = reader_inventory
    clock = [100.0]
    monkeypatch.setattr(down, 'time', NS(monotonic=lambda: clock[0]))
    monkeypatch.setattr(down, 'ThreadPoolExecutor', Immediate)
    monkeypatch.setattr(backend, 'issue', lambda: None)
    monkeypatch.setattr(backend, 'wait', lambda stoppers, timeout: clock.__setitem__(0, clock[0] + timeout))
    monkeypatch.setattr(winproc, 'device_holders', lambda *args, **kwargs:
        winproc.DeviceHolders({reader.pid: winproc.DeviceWalk(complete=True)}, 'complete'))
    with pytest.raises(down.Refusal, match='did not settle within 45 s: unidentified claim holder pid 12'):
        down.Flow(None, backend).settle()
    assert clock[0] == pytest.approx(145)


@pytest.mark.parametrize('final', ['busy', 'expired'])
def test_inventory_cut_by_the_settle_deadline_gets_the_final_bound(monkeypatch, final):
    clock = [100.0]
    bounds = []
    monkeypatch.setattr(down, 'time', NS(monotonic=lambda: clock[0]))
    monkeypatch.setattr(down, 'ThreadPoolExecutor', Immediate)

    class Backend:
        def issue(self):
            pass

        def inventory(self, deadline):
            # Discovery takes a second, and stops at the deadline it is given.
            bounds.append(deadline)
            if deadline - clock[0] < 1 or final == 'expired' and len(bounds) > 1 and clock[0] >= 145:
                clock[0] = deadline
                raise claim.ClaimError('holder discovery deadline expired')
            clock[0] += 1
            return down.Inventory([])

        def wait(self, stoppers, timeout):
            clock[0] += timeout

    def acquire():
        raise claim.ClaimBusy('rig claimed: pid 12')

    with pytest.raises(claim.ClaimError) as caught:
        down.Flow(None, Backend()).settle(acquire)
    if final == 'busy':
        assert str(caught.value) == 'cleanup inventory did not settle within 45 s: rig claimed: pid 12'
        assert bounds[-1] - bounds[-2] == pytest.approx(5 - down.POLL_S)
    else:
        assert str(caught.value) == 'holder discovery deadline expired'


@pytest.mark.parametrize('holds', [False, True])
def test_a_silent_station_blocks_cleanup_only_while_it_holds_the_claim(reader_inventory, monkeypatch, holds):
    backend, _ = reader_inventory
    console = NS(pid=123, started='win:1', identity=(123, 'win:1'), image='python.exe',
                 wait=lambda timeout=0: False)
    backend.entries[123] = console
    backend.settings.path = None
    def silent(*args, **kwargs):
        raise TimeoutError
    backend.client = NS(Client=lambda *args, **kwargs: NS(state=silent), ClientError=RuntimeError)
    monkeypatch.setattr(down, 'listeners', lambda port: {123})
    monkeypatch.setattr(backend, 'station', lambda deadline: down.Windows.station(backend, deadline))
    monkeypatch.setattr(winproc, 'using', lambda path:
        [(123, 'python.exe')] if holds and path == claim.claim_path() else [])
    monkeypatch.setattr(winproc, 'device_holders', lambda entries, devices, **kwargs:
        winproc.DeviceHolders({entry.pid: winproc.DeviceWalk(complete=True) for entry in entries}, 'complete'))
    if holds:
        with pytest.raises(down.Refusal, match='station not released, held by pid 123'):
            backend.inventory(down.time.monotonic() + 45)
    else:
        assert not backend.inventory(down.time.monotonic() + 45).targets


@pytest.mark.parametrize('station_exits', [False, True])
def test_station_protection_survives_listener_loss(reader_inventory, monkeypatch, station_exits):
    backend, _ = reader_inventory
    station = winproc.Pinned(123, 123, 'win:1', 'station.exe')
    child = winproc.Pinned(124, 124, 'win:2', 'recorder.exe')
    own = winproc.Pinned(125, os.getpid(), 'win:20', 'down.exe')
    backend.entries.update((entry.pid, entry) for entry in (station, child, own))
    backend.issued.update((station.identity, child.identity))
    backend.lineage = winproc.Lineage()
    backend.lineage.links[child.identity] = station.identity
    monkeypatch.setattr(station, 'wait', lambda: False)
    monkeypatch.setattr(child, 'wait', lambda: False)
    monkeypatch.setattr(own, 'wait', lambda: False)
    monkeypatch.setattr(winproc, 'using', lambda path: [])
    monkeypatch.setattr(winproc, 'live_launches', lambda **kwargs: ([dict(
        child=dict(pid=child.pid, started=child.started, image=child.image),
        role='recorder', phase='acknowledged')], set()))
    monkeypatch.setattr(winproc, 'device_holders', lambda *args, **kwargs:
        winproc.DeviceHolders({}, 'complete'))
    monkeypatch.setattr(backend, 'station', lambda deadline: ({station.pid}, False))
    monkeypatch.setattr(backend, 'same_account', lambda entry: True)
    monkeypatch.setattr(backend, 'stop', lambda entry: pytest.fail('protected child stopped'))
    monkeypatch.setattr(child, 'terminate', lambda: pytest.fail('protected child terminated'))
    flow = down.Flow(None, backend)
    first = backend.inventory(down.time.monotonic() + 45)
    assert not first.targets
    monkeypatch.setattr(backend, 'station', lambda deadline: (set(), False))
    monkeypatch.setattr(station, 'wait', lambda: station_exits)
    monkeypatch.setattr(backend, 'issue', lambda: None)
    flow.settle()
    assert backend.stations == {station.identity}
    assert not flow.stoppers


@pytest.mark.parametrize('blocker', ['reader', 'incomplete', 'device', 'late'])
def test_final_open_reclassifies_reopened_reader(reader_inventory, monkeypatch, blocker):
    backend, reader = reader_inventory
    clock, issues, attempts, inspections = [100.0], [], [], []
    descriptor = object()
    monkeypatch.setattr(down, 'time', NS(monotonic=lambda: clock[0]))
    monkeypatch.setattr(down, 'ThreadPoolExecutor', Immediate)
    monkeypatch.setattr(backend, 'issue', lambda: issues.append(clock[0]))
    monkeypatch.setattr(backend, 'wait', lambda stoppers, timeout: clock.__setitem__(0, clock[0] + timeout))
    def using(path):
        if path == claim.claim_path() and len(attempts) == 1:
            return [(reader.pid, reader.image)]
        return []
    monkeypatch.setattr(winproc, 'using', using)
    def walk(entries, devices, **kwargs):
        inspections.append(clock[0])
        if len(inspections) == 2:
            monkeypatch.setattr(winproc, 'using', lambda path: [])
        return winproc.DeviceHolders({reader.pid: winproc.DeviceWalk(
            complete=blocker != 'incomplete', devices={'COM41'} if blocker == 'device' else set())}, 'complete')
    monkeypatch.setattr(winproc, 'device_holders', walk)
    def acquire():
        attempts.append(clock[0])
        if len(attempts) == 1:
            if blocker == 'late':
                backend.issued.remove(reader.identity)
            raise claim.ClaimBusy('reader reopened rig.claim')
        assert len(inspections) == 2
        return descriptor
    flow = down.Flow(None, backend)
    if blocker == 'reader':
        assert flow.settle(acquire) is descriptor
        assert len(attempts) == 2
    else:
        reason = {'incomplete': 'negative device evidence incomplete',
                  'device': 'COM41 is open in pid 12', 'late': 'started after this down was issued'}[blocker]
        with pytest.raises(down.Refusal, match=reason):
            flow.settle(acquire)
        assert len(attempts) == 1
    assert issues == [100]


@pytest.mark.parametrize('observed', [False, True])
def test_final_open_retries_share_original_settle_deadline(reader_inventory, monkeypatch, observed):
    backend, reader = reader_inventory
    clock, issues, attempts = [100.0], [], []
    monkeypatch.setattr(down, 'time', NS(monotonic=lambda: clock[0]))
    monkeypatch.setattr(down, 'ThreadPoolExecutor', Immediate)
    monkeypatch.setattr(backend, 'issue', lambda: issues.append(clock[0]))
    monkeypatch.setattr(backend, 'wait', lambda stoppers, timeout: clock.__setitem__(0, clock[0] + timeout))
    monkeypatch.setattr(winproc, 'using', lambda path: [])
    def acquire():
        attempts.append(clock[0])
        if len(attempts) == 1:
            clock[0] += 44
            if observed:
                monkeypatch.setattr(winproc, 'using', lambda path:
                    [(reader.pid, reader.image)] if path == claim.claim_path() else [])
        raise claim.ClaimBusy('reader reopened rig.claim')
    monkeypatch.setattr(winproc, 'device_holders', lambda *args, **kwargs:
        winproc.DeviceHolders({reader.pid: winproc.DeviceWalk(complete=True)}, 'complete'))
    with pytest.raises(down.Refusal, match='did not settle within 45 s'):
        down.Flow(None, backend).settle(acquire)
    assert clock[0] == pytest.approx(145)
    assert issues == [100]
    if observed:
        assert attempts == [100]
    else:
        assert len(attempts) > 1


@pytest.mark.parametrize('denied', ['open', 'terminate'])
@pytest.mark.parametrize('signalled', [True, False])
@pytest.mark.parametrize('initial_denials', [0, 2])
def test_created_recovery_waits_out_access_denied(monkeypatch, capsys, signalled, denied, initial_denials):
    clock, terms, waits, updates = [100.0], [], [], []
    monkeypatch.setattr(down, 'time', NS(monotonic=lambda: clock[0],
        sleep=lambda timeout: clock.__setitem__(0, clock[0] + timeout)))
    class Child(winproc.Pinned):
        def wait(self, timeout=0):
            waits.append(timeout)
            clock[0] += min(timeout, 2) if signalled else timeout
            return signalled and clock[0] >= 103

        def terminate(self):
            terms.append(self.identity)
            clock[0] += 1
            raise winproc.ProcessAccessError(self.pid, winproc.END)

        def close(self):
            pass

    child = Child(99, 12, 'win:10', 'python.exe')
    record = dict(role='python', phase='created', launcher=dict(pid=11, started='win:1'),
                  child=dict(pid=child.pid, started=child.started))
    backend = down.Windows(None, None)
    monkeypatch.setattr(backend, 'recover_inspectors', lambda: None)
    monkeypatch.setattr(backend, 'orphan_admissions', lambda: None)
    monkeypatch.setattr(winproc, '_inspect_checkpoint', lambda point: None)
    monkeypatch.setattr(winproc, '_confirmed_exit', lambda identity: True)
    monkeypatch.setattr(winproc, 'launch_records', lambda: [(None, record)])
    monkeypatch.setattr(winproc, 'live_launches', lambda **kwargs: ([], set()))
    opens = []
    def opening(pid, rights=winproc.IDENTIFY):
        opens.append(rights)
        if denied == 'open' and rights == winproc.END:
            clock[0] += 1
            raise winproc.ProcessAccessError(pid, rights)
        if denied == 'open' and len(opens) <= initial_denials + 1:
            raise winproc.ProcessAccessError(pid, rights)
        return child
    monkeypatch.setattr(winproc, 'open', opening)
    monkeypatch.setattr(winproc, 'read_launch', lambda entry: record)
    monkeypatch.setattr(winproc, '_update_launch', lambda entry, phase: updates.append(phase))
    if signalled:
        backend.recover()
        assert updates == ['exited']
        assert 'recovered never-run child' in capsys.readouterr().out
    else:
        with pytest.raises(down.Refusal, match='cannot end pid 12: access denied'):
            backend.recover()
        assert not updates
    assert terms == ([child.identity] if denied == 'terminate' else [])
    delay = initial_denials * down.POLL_S if denied == 'open' else 0
    assert opens == ([winproc.END] if denied == 'terminate' else
                     [winproc.END] + [winproc.IDENTIFY] * (initial_denials + 1))
    assert waits == pytest.approx([0, 4 - delay])
    assert clock[0] == pytest.approx(103 + delay if signalled else 105)


@pytest.mark.parametrize('reason', ['gone', 'reused', 'signalled', 'denied'])
@pytest.mark.parametrize('initial_denials', [0, 2])
def test_created_recovery_denied_open_checks_incarnation(monkeypatch, reason, initial_denials):
    opens, waits, closed = [], [], []
    clock, sleeps = [100.0], []
    def sleep(timeout):
        sleeps.append(timeout)
        clock[0] += timeout
    monkeypatch.setattr(down, 'time', NS(monotonic=lambda: clock[0], sleep=sleep))
    child = winproc.Pinned(99, 12, 'win:11' if reason == 'reused' else 'win:10', 'python.exe')
    def wait(timeout=0):
        waits.append(timeout)
        return reason == 'signalled'
    child.wait = wait
    child.terminate = lambda: pytest.fail('identify handle used for termination')
    monkeypatch.setattr(winproc.winclaim, 'close_handle', closed.append)
    record = dict(role='python', phase='created', launcher=dict(pid=11, started='win:1'),
                  child=dict(pid=12, started='win:10'))
    backend = down.Windows(None, None)
    monkeypatch.setattr(backend, 'recover_inspectors', lambda: None)
    monkeypatch.setattr(backend, 'orphan_admissions', lambda: None)
    monkeypatch.setattr(winproc, '_inspect_checkpoint', lambda point: None)
    monkeypatch.setattr(winproc, '_confirmed_exit', lambda identity: True)
    monkeypatch.setattr(winproc, 'launch_records', lambda: [(None, record)])
    monkeypatch.setattr(winproc, 'live_launches', lambda **kwargs: ([], set()))
    monkeypatch.setattr(winproc, 'read_launch', lambda entry: pytest.fail('completed recovery read again'))
    def opening(pid, rights=winproc.IDENTIFY):
        assert pid == 12
        opens.append(rights)
        if rights == winproc.END or reason == 'denied' or len(opens) <= initial_denials + 1:
            raise winproc.ProcessAccessError(pid, rights)
        return None if reason == 'gone' else child
    monkeypatch.setattr(winproc, 'open', opening)
    if reason == 'denied':
        with pytest.raises(down.Refusal, match='cannot identify recorded child pid 12: cannot identify pid 12: access denied'):
            backend.recover()
    else:
        backend.recover()
    assert opens[0] == winproc.END
    assert opens[1:] == [winproc.IDENTIFY] * (len(sleeps) + 1)
    if reason == 'denied':
        assert clock[0] == 100 + winproc.KILL_WAIT_S
        assert all(0 < timeout <= down.POLL_S for timeout in sleeps)
    else:
        assert len(sleeps) == initial_denials
    assert waits == ([0] if reason == 'signalled' else [])
    assert closed == ([99] if reason in ('reused', 'signalled') else [])


@pytest.mark.parametrize('outcome', ['gone', 'reused', 'signalled', 'live', 'denied'])
@pytest.mark.parametrize('cleanup', [False, True])
def test_record_bookkeeping_identification_retry(monkeypatch, outcome, cleanup):
    clock, attempts, pruned, closed = [100.0], [], [], []
    monkeypatch.setattr(down, 'time', NS(monotonic=lambda: clock[0],
        sleep=lambda timeout: clock.__setitem__(0, clock[0] + timeout)))
    record = dict(child=dict(pid=12, started='win:10'))
    monkeypatch.setattr(winproc, 'launch_records', lambda: [('record.json', record)])
    monkeypatch.setattr(winproc, '_prune_record', pruned.append)
    child = winproc.Pinned(99, 12, 'win:11' if outcome == 'reused' else 'win:10', 'python.exe')
    child.wait = lambda: outcome == 'signalled'
    monkeypatch.setattr(winproc.winclaim, 'close_handle', closed.append)
    def opening(pid, rights=winproc.IDENTIFY):
        assert pid == 12 and rights == winproc.IDENTIFY
        attempts.append(clock[0])
        if len(attempts) <= 2 or outcome == 'denied':
            raise winproc.ProcessAccessError(pid, rights)
        return None if outcome == 'gone' else child
    monkeypatch.setattr(winproc, 'open', opening)
    records, unresolved = down.Windows(None, None).live_launches() if cleanup else winproc.live_launches()
    if not cleanup or outcome == 'denied':
        assert records == [record] and unresolved == {12}
        assert not pruned and not closed
        assert clock[0] == (105 if cleanup else 100)
        if cleanup:
            assert len(attempts) > 2
        else:
            assert len(attempts) == 1
    else:
        assert len(attempts) == 3 and not unresolved
        assert clock[0] == pytest.approx(100 + 2 * down.POLL_S)
        assert records == ([record] if outcome == 'live' else [])
        assert pruned == ([] if outcome == 'live' else ['record.json'])
        assert closed == ([] if outcome == 'gone' else [99])


@pytest.mark.parametrize('deadline', [None, 99, 102, 145])
@pytest.mark.parametrize('inventory', [False, True])
def test_record_bookkeeping_denials_share_deadline(monkeypatch, deadline, inventory):
    clock, attempts, passes = [100.0], [], []
    monkeypatch.setattr(down, 'time', NS(monotonic=lambda: clock[0],
        sleep=lambda timeout: clock.__setitem__(0, clock[0] + timeout)))
    records = [dict(role='python', child=dict(pid=pid, started='win:10', image='python.exe'))
               for pid in range(12, 24)]
    monkeypatch.setattr(winproc, 'launch_records', lambda: list(enumerate(records)))
    monkeypatch.setattr(winproc, '_prune_record', lambda path: pytest.fail('unresolved record pruned'))
    def opening(pid):
        attempts.append((pid, clock[0]))
        raise winproc.ProcessAccessError(pid, winproc.IDENTIFY)
    monkeypatch.setattr(winproc, 'open', opening)
    backend = down.Windows(NS(backend='none'), None)
    if inventory:
        bookkeeping = backend.live_launches
        def live_launches(limit):
            result = bookkeeping(limit)
            passes.append(result)
            return result
        monkeypatch.setattr(backend, 'live_launches', live_launches)
        monkeypatch.setattr(claim, 'verify_cleanup', lambda fd: None)
        monkeypatch.setattr(backend, 'refresh', lambda: None)
        monkeypatch.setattr(backend, 'station', lambda limit: (set(), False))
        monkeypatch.setattr(backend, 'publication', lambda **kwargs: None)
        monkeypatch.setattr(winproc, 'using', lambda path: [])
        own = winproc.Pinned(None, os.getpid(), 'win:20', 'down.exe')
        backend.entries = {own.pid: own, 12: NS(pid=12)}
        backend.gate_fd = 99
        with pytest.raises(down.Refusal, match='cannot identify recorded child pid 12'):
            backend.inventory(145 if deadline is None else deadline)
    else:
        passes.append(backend.live_launches(deadline))
    assert passes == [(records, set(range(12, 24)))]
    expected = max(100, min(105, deadline if deadline is not None else 145))
    assert clock[0] == pytest.approx(expected)
    assert {pid for pid, _ in attempts} == set(range(12, 24))
    assert all(at == pytest.approx(expected) for pid, at in attempts if pid != 12)


@pytest.mark.parametrize('signalled', [True, False])
def test_down_termination_waits_out_access_denied(monkeypatch, capsys, signalled):
    clock, terms, requests = [100.0], [], []
    monkeypatch.setattr(down, 'time', NS(monotonic=lambda: clock[0]))
    monkeypatch.setattr(winproc, 'time', down.time)
    monkeypatch.setattr(down, 'ThreadPoolExecutor', Immediate)
    entry = NS(pid=12, identity=(12, 'win:10'), wait=lambda: signalled and clock[0] >= 114)
    def terminate():
        terms.append(clock[0])
        raise winproc.ProcessAccessError(entry.pid, winproc.END)
    def request(target):
        requests.append(target.identity)
        return 2
    entry.terminate = terminate
    monkeypatch.setattr(winproc, 'request_stop', request)
    backend = NS(issue=lambda: None,
                 inventory=lambda deadline: down.Inventory([] if entry.wait() else [entry]),
                 stop=lambda entry: winproc.Stopper(entry),
                 wait=lambda stoppers, timeout: clock.__setitem__(0, clock[0] + timeout))
    flow = down.Flow(None, backend)
    if signalled:
        flow.settle()
        assert 114 <= clock[0] < 115
    else:
        with pytest.raises(down.Refusal, match='termination unresolved for pid 12: .*cannot end pid 12: access denied'):
            flow.settle()
        assert 117 <= clock[0] < 118
    assert requests == [entry.identity] and len(terms) == 1
    assert capsys.readouterr().out.count('pid 12 -- terminated') == 1


@pytest.mark.parametrize('denied', [False, True])
def test_process_teardown_pins_and_reaps_all_test_children(tmp_path, monkeypatch, denied):
    from .test_down_windows import Processes
    ended, closed, waited, signals = [], [], [], set()
    class Entry(winproc.Pinned):
        def wait(self, timeout=0):
            return self.identity in signals

        def terminate(self):
            ended.append(self.identity)
            if denied and self.pid == 10:
                raise winproc.ProcessAccessError(self.pid, winproc.END)
            signals.add(self.identity)

        def close(self):
            closed.append(self.handle)

    root = Entry(110, 10, 'win:10', 'launcher.exe')
    monkeypatch.setattr(claim, 'state_dir', lambda: tmp_path)
    monkeypatch.setattr(winproc, '_parents', lambda: {20: 10, 30: 999})
    def census():
        return [Entry(pid + 1000, pid, f'win:{pid}', 'python.exe') for pid in (20, 30, 40)], set()
    monkeypatch.setattr(winproc, 'pinned', census)
    monkeypatch.setattr(winproc, 'launch_records', lambda: [(None, dict(child=dict(pid=pid, started=stamp)))
        for pid, stamp in ((30, 'win:30'), (40, 'win:1'))])
    monkeypatch.setattr(winproc, 'open', lambda pid, rights: Entry(pid + 2000, pid, f'win:{pid}', 'python.exe'))
    monkeypatch.setattr(winproc, '_pin', lambda handle, pid, rights: root)
    monkeypatch.setattr(winproc.winclaim, 'duplicate', lambda handle: handle + 1)
    monkeypatch.setattr('subprocess.Popen', lambda *args, **kwargs:
        NS(pid=10, _handle=109, wait=lambda timeout: waited.append(timeout)))
    owned = Processes(tmp_path)
    process = owned.popen(['launcher'])
    assert process.entry is root
    if denied:
        with pytest.raises(ExceptionGroup, match='test process teardown failed'):
            owned.close()
    else:
        owned.close()
    assert set(ended) == {(10, 'win:10'), (20, 'win:20'), (30, 'win:30')}
    assert len(ended) == 3 and waited == [5]
    assert {110, 2020, 2030, 2040, 1020, 1030, 1040} <= set(closed)
    assert not owned.entries and not owned.tracked


def test_inventory_consumes_identity_checked_port_evidence(reader_inventory, tmp_path, monkeypatch):
    import json
    backend, reader = reader_inventory
    directory = tmp_path / 'rig.claim.ports.d'
    directory.mkdir()
    (directory / '12-10.json').write_text(json.dumps(dict(
        process=dict(pid=reader.pid, started=reader.started, image=reader.image), ports=['COM41'])))
    monkeypatch.setattr(claim, 'state_dir', lambda: tmp_path)
    monkeypatch.setattr(winproc, '_read_json', lambda path: json.loads(path.read_text()))
    pinned = winproc.Pinned(None, reader.pid, reader.started, reader.image)
    pinned.wait = reader.wait
    monkeypatch.setattr(winproc, 'open', lambda pid: pinned)
    monkeypatch.setattr(winproc, 'device_holders', lambda *a, **k:
        winproc.DeviceHolders({reader.pid: winproc.DeviceWalk(complete=True)}, 'complete'))
    backend.inventory(down.time.monotonic() + 45)
    assert backend.evidence == {'COM41': 'COM41 is held by your hfmodem process (pid 12)'}


@pytest.mark.parametrize('source', ['none', 'claim', 'launch', 'both'])
def test_port_role_uses_launch_then_claim_then_process(tmp_path, monkeypatch, source):
    import json
    entry = winproc.Pinned(None, 12, 'win:100', 'python.exe')
    entry.wait = lambda timeout=0: False
    directory = tmp_path / 'rig.claim.ports.d'
    directory.mkdir()
    (directory / '12-100.json').write_text(json.dumps(dict(
        process=winproc._identity(entry), ports=['COM41'])))
    monkeypatch.setattr(claim, 'state_dir', lambda: tmp_path)
    monkeypatch.setattr(winproc, '_read_json', lambda path: json.loads(path.read_text()))
    monkeypatch.setattr(winproc, 'open', lambda pid: entry)
    publisher = NS(pid=12, started='win:100', kind='station') if source in ('claim', 'both') else None
    records = [dict(child=winproc._identity(entry), role='python', phase='acknowledged')] if source in ('launch', 'both') else []
    evidence = [(identity, role, ports) for identity, role, ports in
                winproc.recorded_devices(records, publisher) if ports]
    role = {'none': 'process', 'claim': 'station', 'launch': 'modem', 'both': 'modem'}[source]
    assert evidence == [(entry.identity, role, ['COM41'])]


@pytest.mark.skipif(os.name == 'nt', reason='POSIX signals')
@pytest.mark.parametrize('name', ['SIGINT', 'SIGTERM', 'SIGHUP'])
def test_posix_cleanup_restores_handlers_and_preserves_signal_status(name):
    import signal
    from hfmodem.core.down_posix import Posix
    backend = Posix(None, (), None)
    sig = getattr(signal, name)
    previous = signal.getsignal(sig)
    backend.recover()
    try:
        with pytest.raises(down.Refusal) as stopped:
            signal.getsignal(sig)(sig, None)
        assert stopped.value.code == 128 + sig
    finally:
        backend.close()
    assert signal.getsignal(sig) is previous



@pytest.mark.posix_only('the fake Yaesu is a pty, and Windows has none')
@pytest.mark.parametrize('answers,error,queries', [
    (['?;', '?;', 'FA007103800;'], None, 3),
    (['?;'] * 9, '^radio refused CAT query$', 3),
    (['?;FA007103800;', 'FA007103800;'], None, 2),
    (['?;FA007103800;'] * 9, '^unsolicited or ambiguous CAT reply', 3),
    ([''], '^CAT reply timed out$', 1),
])
def test_cat_proof_retries_a_busy_radio_within_its_bound(answers, error, queries,
                                                          monkeypatch, tmp_path):
    import serial
    import time
    from hfmodem.core.cat import RigError
    from hfmodem.core.rigs import RIGS
    from hfmodem.tests.core.fakeyaesu import FakeYaesu, PtySerial
    answers = iter(answers)
    fake = FakeYaesu(replies={'FA;': lambda command: next(answers)})
    monkeypatch.setattr(serial, 'Serial', PtySerial)
    settings = down.Settings(tmp_path / 'station.toml', 0, 'serial', '', 0,
                             fake.port, None, RIGS['ft891'])
    started = time.monotonic()
    try:
        if error is None:
            assert settings.cat_proof() == 'ok'
        else:
            with pytest.raises(RigError, match=error):
                settings.cat_proof()
    finally:
        fake.close()
    assert time.monotonic() - started < 2.5
    assert fake.log.count('FA;') == queries


@pytest.mark.parametrize('platform', ['posix', 'windows'])
def test_env_only_cleanup_listener_and_cat_proof_port(tmp_path, monkeypatch, platform):
    from hfmodem.core import down_posix
    path = tmp_path / 'station.toml'
    path.write_text('''schema=1
[station]
mycall="N0CALL"
control="local"
regulatory="unregulated"
because="offline cleanup endpoints"
[rig]
model="ft891"
cat="rigctld"
''')
    monkeypatch.setenv('RIGCTLD_PORT', '14599')
    for key in ('HFMODEM_RIG', 'CAT_PORT', 'PTT_PORT'):
        monkeypatch.delenv(key, raising=False)
    if platform == 'posix':
        settings, audio = down_posix.load_settings(path)
        backend = down_posix.Posix(settings, audio, None)
        monkeypatch.setattr(backend, 'table', lambda deadline: {})
        module = down_posix
    else:
        settings = down.Settings.load(path)
        backend = down.Windows(settings, None)
        backend.gate_fd = None
        monkeypatch.setattr(backend, 'refresh', lambda: None)
        monkeypatch.setattr(backend, 'live_launches', lambda deadline: ([], []))
        monkeypatch.setattr(backend, 'station', lambda deadline: (set(), False))
        monkeypatch.setattr(backend.wp, 'using', lambda path: [])
        module = down
    monkeypatch.setattr(claim, 'verify_cleanup', lambda fd: None)
    monkeypatch.setattr(claim, 'claim_path', lambda: tmp_path / 'claim')
    monkeypatch.setattr(claim, 'mutex_path', lambda: tmp_path / 'mutex')
    monkeypatch.setattr(claim, 'audio_nodes', lambda *a: ())
    class Probed(Exception):
        pass
    def listener(port, *host):
        assert port == 14599
        assert not host or host == ('127.0.0.1',)
        raise Probed
    monkeypatch.setattr(module, 'listeners', listener)
    with pytest.raises(Probed):
        backend.inventory(down.time.monotonic() + 5)
    class Connection:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def sendall(self, payload):
            assert payload in (b'f\n', b'\\set_cache 0\n', b't\n')
            self.command = payload
        def settimeout(self, timeout):
            pass
        def recv(self, size):
            if self.command == b'\\set_cache 0\n':
                return b'RPRT 0\n'
            return b'7105000\n' if self.command == b'f\n' else b'0\n'
    def connect(endpoint, **kw):
        assert endpoint == ('127.0.0.1', 14599)
        return Connection()
    monkeypatch.setattr(down.socket, 'create_connection', connect)
    assert settings.cat_proof() == 'ok'


@pytest.mark.parametrize('backend', ['serial', 'rigctld'])
@pytest.mark.parametrize('state', [False, True, None])
def test_cat_cleanup_requires_unkeyed_readback(tmp_path, monkeypatch, backend, state):
    from hfmodem.core import cat
    requests = []

    class Driver:
        def __init__(self, *args):
            pass
        def _run(self):
            pass
        def open(self):
            pass
        def freq(self):
            requests.append('frequency')
            return 7100000
        def ptt_state(self):
            requests.append('PTT')
            return state
        def close(self):
            requests.append('close')

    class Connection:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            requests.append('close')
        def sendall(self, payload):
            self.command = payload
            requests.append(payload)
        def settimeout(self, timeout):
            pass
        def recv(self, size):
            if self.command == b'f\n':
                return b'7100000\n'
            if self.command == b'\\set_cache 0\n':
                return b'RPRT 0\n'
            assert self.command == b't\n'
            return {False: b'0\n', True: b'1\n', None: b'RPRT -1\n'}[state]

    monkeypatch.setattr(cat, 'YaesuCat', Driver)
    monkeypatch.setattr(down.socket, 'create_connection', lambda *a, **kw: Connection())
    settings = down.Settings(None, 0, backend, '127.0.0.1', 14599, 'fake', None, {})
    if state is False:
        assert settings.cat_proof() == 'ok'
    else:
        with pytest.raises(claim.ClaimError, match='CAT PTT .*unkeyed'):
            settings.cat_proof()
    assert ('PTT' if backend == 'serial' else b't\n') in requests
    assert requests[-1] == 'close'


@pytest.mark.parametrize('inherited', [False, True])
@pytest.mark.parametrize('backend_name', ['serial', 'rigctld'])
def test_verified_ptt_line_completes_without_daemon_ptt_support(tmp_path, monkeypatch,
                                                              capsys, inherited, backend_name):
    import json
    from hfmodem.core import cat
    descriptor = object()
    requests = []
    monkeypatch.setattr(claim, 'bootstrap', lambda: None)
    monkeypatch.setattr(claim, 'state_dir', lambda: tmp_path)
    monkeypatch.setattr(claim, 'acquire', lambda *a, **kw: descriptor)
    monkeypatch.setattr(claim, 'close', lambda *a: None)
    monkeypatch.setattr(claim, 'release', lambda *a, **kw: None)
    monkeypatch.setattr(claim, 'line_factory', lambda *a, **kw: None)
    monkeypatch.setattr(claim, 'line_proof', lambda *a: 'low')

    class Driver:
        def __init__(self, *args):
            pass
        def _run(self):
            pass
        def open(self):
            pass
        def freq(self):
            requests.append(b'f\n')
            return 7100000
        def ptt_state(self):
            pytest.fail('verified PTT line needs no CAT PTT query')
        def close(self):
            pass

    monkeypatch.setattr(cat, 'YaesuCat', Driver)

    class Connection:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def sendall(self, command):
            requests.append(command)
            self.command = command
        def settimeout(self, timeout):
            pass
        def recv(self, size):
            # Launchers set ptt_type=None: get_ptt is unavailable.
            return b'7100000\n' if self.command == b'f\n' else b'RPRT -11\n'

    monkeypatch.setattr(down.socket, 'create_connection', lambda *a, **kw: Connection())
    settings = down.Settings(None, 0, backend_name, '127.0.0.1', 14599, None, 'fake', {})
    backend = NS(received=lambda: descriptor if inherited else None,
                 recover=lambda: None, gate=lambda: None, proof=nullcontext, close=lambda: None)
    flow = down.Flow(settings, backend)
    monkeypatch.setattr(flow, 'settle', lambda acquire=None: acquire() if acquire else None)
    assert flow.run() == 0
    assert requests == [b'f\n']
    assert 'CLEANUP COMPLETE' in capsys.readouterr().out
    record = json.loads((tmp_path / 'cleanup.json').read_text())
    assert (record['line'], record['cat']) == ('low', 'ok')


@pytest.mark.parametrize('inherited', [False, True])
@pytest.mark.parametrize('line', ['low', 'none'])
@pytest.mark.parametrize('failure', ['unavailable', 'invalid'])
def test_cat_trouble_is_only_a_note_after_verified_low_line(
        tmp_path, monkeypatch, capsys, inherited, line, failure):
    import json

    descriptor = object()
    monkeypatch.setattr(claim, 'bootstrap', lambda: None)
    monkeypatch.setattr(claim, 'state_dir', lambda: tmp_path)
    monkeypatch.setattr(claim, 'acquire', lambda *a, **kw: descriptor)
    monkeypatch.setattr(claim, 'close', lambda *a: None)
    monkeypatch.setattr(claim, 'release', lambda *a, **kw: None)
    monkeypatch.setattr(claim, 'line_factory', lambda *a, **kw: None)
    monkeypatch.setattr(claim, 'line_proof', lambda *a: line)

    class Connection:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def sendall(self, command):
            pass
        def settimeout(self, timeout):
            pass
        def recv(self, size):
            return b'RPRT -11\n'

    def connect(*a, **kw):
        if failure == 'unavailable':
            raise ConnectionRefusedError('daemon unavailable')
        return Connection()

    monkeypatch.setattr(down.socket, 'create_connection', connect)
    settings = down.Settings(None, 0, 'rigctld', '127.0.0.1', 14599,
                             None, 'fake' if line == 'low' else None, {})
    backend = NS(received=lambda: descriptor if inherited else None,
                 recover=lambda: None, gate=lambda: None, proof=nullcontext, close=lambda: None)
    flow = down.Flow(settings, backend)
    monkeypatch.setattr(flow, 'settle', lambda acquire=None: acquire() if acquire else None)
    if line == 'none':
        with pytest.raises(ConnectionRefusedError if failure == 'unavailable' else claim.ClaimError):
            flow.run()
        assert 'CLEANUP COMPLETE' not in capsys.readouterr().out
        assert not (tmp_path / 'cleanup.json').exists()
        return
    assert flow.run() == 0
    output = capsys.readouterr().out
    assert 'CAT note:' in output and 'NOT CONFIRMED' not in output
    assert 'CAT failed\n' not in output
    assert 'CLEANUP COMPLETE' in output
    record = json.loads((tmp_path / 'cleanup.json').read_text())
    assert (record['line'], record['cat']) == ('low', 'failed')


@pytest.mark.parametrize('ptt_port', [None, 'fake'])
@pytest.mark.parametrize('state', [False, True, None])
def test_standalone_cleanup_reads_saved_serial_backend(
        tmp_path, monkeypatch, capsys, ptt_port, state):
    import json
    from hfmodem.core import cat

    descriptor = object()
    owner = NS(nonce=123)
    requests = []
    monkeypatch.setattr(claim, 'bootstrap', lambda: None)
    monkeypatch.setattr(claim, 'state_dir', lambda: tmp_path)
    holder = claim.holder
    monkeypatch.setattr(claim, 'holder', lambda selected:
                        owner if selected is descriptor else holder(selected))
    monkeypatch.setattr(claim, 'release', lambda *a, **kw: None)
    monkeypatch.setattr(claim, 'close', lambda *a: None)
    monkeypatch.setattr(claim, 'line_factory', lambda *a, **kw: None)
    monkeypatch.setattr(claim, 'line_proof', lambda *a: 'low' if ptt_port else 'none')
    claim.claim_path().write_text('101 started console pactor 123 prior arm\n')
    down.record_cat_backend(descriptor, 'serial')
    down.record_daemon_stop(descriptor)

    def acquire(*a, **kw):
        assert kw['publish'] is False
        return descriptor

    monkeypatch.setattr(claim, 'acquire', acquire)

    class Driver:
        def __init__(self, *args):
            pass
        def _run(self):
            pass
        def open(self):
            requests.append('open')
        def freq(self):
            requests.append('frequency')
            return 7100000
        def ptt_state(self):
            requests.append('PTT')
            return state
        def close(self):
            requests.append('close')

    monkeypatch.setattr(cat, 'YaesuCat', Driver)
    def dead_daemon(*a, **kw):
        raise ConnectionRefusedError('daemon intentionally stopped')
    monkeypatch.setattr(down.socket, 'create_connection', dead_daemon)
    settings = down.Settings(None, 0, 'rigctld', '127.0.0.1', 14599, 'fake', ptt_port, {})
    backend = NS(settings=settings, received=lambda: None, recover=lambda: None,
                 gate=lambda: None, proof=nullcontext, close=lambda: None)
    flow = down.Flow(settings, backend)
    def settle(acquire=None):
        assert backend.settings.backend == 'serial'
        return acquire() if acquire else None
    monkeypatch.setattr(flow, 'settle', settle)
    confirmed = bool(ptt_port) or state is False
    if confirmed:
        assert flow.run() == 0
        record = json.loads((tmp_path / 'cleanup.json').read_text())
        assert (record['line'], record['cat']) == ('low' if ptt_port else 'none', 'ok')
    else:
        with pytest.raises(claim.ClaimError, match='CAT PTT not confirmed unkeyed'):
            flow.run()
        assert not (tmp_path / 'cleanup.json').exists()
    assert ('CLEANUP COMPLETE' in capsys.readouterr().out) == confirmed
    assert requests == ['open', 'frequency', *([] if ptt_port else ['PTT']), 'close']


@pytest.mark.parametrize('publication', ['later-arm', 'missing', 'empty', 'partial'])
@pytest.mark.parametrize('keyed', [False, True])
def test_standalone_cleanup_rejects_saved_backend_without_matching_arm(
        tmp_path, monkeypatch, capsys, publication, keyed):
    import json
    from hfmodem.core import cat

    monkeypatch.setattr(claim, 'state_dir', lambda: tmp_path)
    monkeypatch.setattr(claim, 'bootstrap', lambda: None)
    monkeypatch.setattr(claim, 'release', lambda *a, **kw: None)
    monkeypatch.setattr(claim, 'close', lambda *a: None)
    (tmp_path / 'cat-backend.json').write_text(json.dumps(dict(nonce='123', backend='serial')))
    if publication != 'missing':
        claim.claim_path().write_text({
            'later-arm': '101 started shell cat-only 789 later arm\n',
            'empty': '', 'partial': '101 started shell cat-only 789',
        }[publication])

    def acquire(*a, **kw):
        assert kw['publish'] is False
        return object()

    monkeypatch.setattr(claim, 'acquire', acquire)
    monkeypatch.setattr(cat, 'YaesuCat', lambda *a: pytest.fail('used older arm serial backend'))
    requests = []

    class Connection:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def sendall(self, command):
            requests.append(command)
            self.command = command
        def settimeout(self, timeout):
            pass
        def recv(self, size):
            return {b'f\n': b'7100000\n', b'\\set_cache 0\n': b'RPRT 0\n',
                    b't\n': b'1\n' if keyed else b'0\n'}[self.command]

    monkeypatch.setattr(down.socket, 'create_connection', lambda *a, **kw: Connection())
    settings = down.Settings(None, 0, 'rigctld', '127.0.0.1', 14599, 'fake', None, {})
    backend = NS(received=lambda: None, recover=lambda: None, gate=lambda: None,
                 proof=nullcontext, close=lambda: None)
    flow = down.Flow(settings, backend)
    def settle(acquire=None):
        assert backend.settings.backend == 'rigctld'
        return acquire()
    monkeypatch.setattr(flow, 'settle', settle)
    if keyed:
        with pytest.raises(claim.ClaimError, match='CAT PTT not confirmed unkeyed'):
            flow.run()
        assert not (tmp_path / 'cleanup.json').exists()
    else:
        assert flow.run() == 0
        record = json.loads((tmp_path / 'cleanup.json').read_text())
        assert (record['line'], record['cat']) == ('none', 'ok')
    output = capsys.readouterr().out
    reason = 'nonce does not match cleanup arm' if publication == 'later-arm' else 'arm unavailable'
    assert f'CAT note: saved backend {reason}' in output
    assert 'using configured rigctld' in output
    assert ('CLEANUP COMPLETE' in output) != keyed
    assert requests == [b'f\n', b'\\set_cache 0\n', b't\n']


@pytest.mark.parametrize('keyed', [False, True])
@pytest.mark.parametrize('cache_reply', [b'RPRT 0\n', b'RPRT -1\n', b'0\n', b'',
                                       b'RPRT 0', b'RPRT 0\n0\n'])
def test_daemon_ptt_proof_bypasses_stale_unkeyed_cache(monkeypatch, keyed, cache_reply):
    requests = []

    class Connection:
        cached = True
        def __enter__(self):
            return self
        def __exit__(self, *args):
            requests.append('close')
        def sendall(self, command):
            requests.append(command)
            self.command = command
            if command == b'\\set_cache 0\n' and cache_reply == b'RPRT 0\n':
                self.cached = False
            self.replied = False
        def settimeout(self, timeout):
            pass
        def recv(self, size):
            if self.replied:
                return b''
            self.replied = True
            if self.command == b'f\n':
                return b'7100000\n'
            if self.command == b'\\set_cache 0\n':
                return cache_reply
            assert self.command == b't\n'
            return b'1\n' if keyed and not self.cached else b'0\n'

    monkeypatch.setattr(down.socket, 'create_connection', lambda *a, **kw: Connection())
    settings = down.Settings(None, 0, 'rigctld', '127.0.0.1', 14599, None, None, {})
    if cache_reply == b'RPRT 0\n' and not keyed:
        assert settings.cat_proof() == 'ok'
    else:
        with pytest.raises(claim.ClaimError):
            settings.cat_proof()
    commands = [b'f\n', b'\\set_cache 0\n']
    if cache_reply == b'RPRT 0\n':
        commands.append(b't\n')
    assert requests == [*commands, 'close']


@pytest.mark.parametrize('name', ('x6100', 'x6100_stock', 'x6100_relay'))
def test_helper_cleanup_inventories_cat_without_ptt_or_external_cat_proof(name, tmp_path, monkeypatch, capsys):
    from hfmodem.core import down_posix
    path = tmp_path / 'station.toml'
    path.write_text(f'''schema=1
[station]
mycall="N0CALL"
control="local"
regulatory="unregulated"
because="offline cleanup fixture"
[rig]
model="{name}"
''')
    monkeypatch.setenv('CAT_PORT', str(tmp_path / 'cat3'))
    monkeypatch.setenv('PTT_PORT', str(tmp_path / 'console1'))
    monkeypatch.setenv('HFMODEM_STATION', str(path))
    monkeypatch.delenv('HFMODEM_RIG', raising=False)

    def forbidden(*args, **kwargs):
        pytest.fail('helper cleanup opened an external CAT connection')

    monkeypatch.setattr(down.socket, 'create_connection', forbidden)
    for settings in (down.Settings.load(path), down_posix.load_settings(path)[0]):
        assert settings.backend == 'x6100_pc'
        assert settings.ptt_port is None
        assert settings.devices == {str(tmp_path / 'cat3')}
        assert settings.cat_proof() == 'unverified'
    assert 'RF state unknown' in capsys.readouterr().out
