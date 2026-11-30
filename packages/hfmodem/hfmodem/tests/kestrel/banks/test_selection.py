# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import contextvars
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import shutil
import time

import numpy as np
import pytest

from hfhost.config import ConfigError
from hfmodem.core import config
from hfmodem.kestrel import banks
from hfmodem.kestrel.host import table_bank
from . import synthetic
from .helpers import copy


def test_builtin_unless_installed():
    assert banks.current() is banks.BUILTIN
    bank = copy()
    banks.install(bank)
    assert banks.current() is bank
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(banks.current).result() is bank
    banks.install(banks.BUILTIN)
    assert banks.current() is banks.BUILTIN
    with pytest.raises(TypeError):
        banks.install('bank')


def test_using_binds_this_context_only():
    a, b = copy('a'), copy('b', control_offset=1)
    banks.install(a)
    with banks.using(b):
        assert banks.current() is b
        with banks.using(banks.BUILTIN):
            assert banks.current() is banks.BUILTIN
        assert banks.current() is b
        assert contextvars.Context().run(banks.current) is a
    assert banks.current() is a


def test_cached_keeps_a_cache_per_bank():
    calls = []

    @banks.cached
    def table(n):
        calls.append(banks.current())
        return n, banks.current()

    a = copy('a', control_offset=1)
    assert table(1) == (1, banks.BUILTIN) and table(1) == (1, banks.BUILTIN)
    with banks.using(a):
        assert table(1) == (1, a) and table(1) == (1, a)
    assert calls == [banks.BUILTIN, a]
    table.cache_clear()
    table(1)
    assert len(calls) == 3


@pytest.fixture
def station(tmp_path, monkeypatch):
    from hfmodem.tests.core.test_config import EXAMPLE

    def write(table_bank=None, peers=None):
        text = EXAMPLE.read_text()
        if table_bank is not None:
            text = text.replace('[protocols.vara]', f'[protocols.vara]\ntable_bank = "{table_bank}"')
        if peers is not None:
            text += '\n[protocols.vara.table_banks]\n' + ''.join(f'"{k}" = "{v}"\n' for k, v in peers.items())
        path = tmp_path / 'station.toml'
        path.write_text(text)
        monkeypatch.setenv(config.STATION_ENV, str(path))
        return path
    monkeypatch.delenv(config.STATION_ENV, raising=False)
    return write


@pytest.fixture(scope='module')
def on_disk(tmp_path_factory):
    root = tmp_path_factory.mktemp('banks')
    first, second = synthetic.bank(), synthetic.bank('kestrel-synthetic-2')
    banks.write(first, root / 'first')
    banks.write(second, root / 'second')
    return root, first, second


def started(override=None, **kwargs):
    lines = []
    return table_bank.start(override, log=lines.append, **kwargs), lines


def test_no_setting_keeps_the_builtin_tables_and_logs_nothing(station):
    assert started() == (banks.BUILTIN, [])
    assert started(path=str(station())) == (banks.BUILTIN, [])
    assert started(path=str(station(''))) == (banks.BUILTIN, [])
    assert banks.current() is banks.BUILTIN


def test_without_a_path_the_station_file_is_never_read(station, on_disk, tmp_path, monkeypatch):
    root, _, _ = on_disk
    (tmp_path / 'tables').symlink_to(root / 'first')
    station('tables')
    assert started() == (banks.BUILTIN, [])
    monkeypatch.setenv(config.STATION_ENV, str(tmp_path / 'missing.toml'))
    assert started() == (banks.BUILTIN, [])
    assert banks.current() is banks.BUILTIN


def test_the_station_file_names_a_bank_relative_to_itself(station, on_disk, tmp_path):
    root, first, _ = on_disk
    (tmp_path / 'tables').symlink_to(root / 'first')
    bank, lines = started(path=str(station('tables')))
    assert bank == first and banks.current() is bank
    assert len(lines) == 1


def test_the_flag_loads_a_bank_and_overrides_the_station_file(station, on_disk):
    root, first, second = on_disk
    assert started(str(root / 'second'))[0] == second
    banks.install(banks.BUILTIN)
    path = station(str(root / 'first'))
    assert started(str(root / 'second'), path=str(path))[0] == second
    banks.install(banks.BUILTIN)
    assert started('') == (banks.BUILTIN, [])
    assert banks.current() is banks.BUILTIN


def test_an_invalid_bank_refuses_start_up(station, on_disk, tmp_path):
    root, _, _ = on_disk
    with pytest.raises(ConfigError, match='table bank .*missing'):
        started(str(tmp_path / 'missing'))
    broken = tmp_path / 'broken'
    shutil.copytree(root / 'first', broken)
    (broken / 'psk-phase.bin').write_bytes(b'\0')
    with pytest.raises(ConfigError, match='psk-phase.bin'):
        started(str(broken))
    with pytest.raises(ConfigError, match='table bank'):
        started(path=str(station('broken')))
    assert banks.current() is banks.BUILTIN


def test_table_bank_is_a_path(station):
    path = station()
    path.write_text(path.read_text().replace('[protocols.vara]', '[protocols.vara]\ntable_bank = 3'))
    with pytest.raises(ConfigError, match='table_bank must be a path string'):
        config.load(path)


def test_one_table_bank_line_names_revision_digest_and_coverage(on_disk):
    root, first, _ = on_disk
    bank, lines = started(str(root / 'first'))
    assert lines == [f'TABLE_BANK revision={first.revision} flavor=tables digest={first.digest} coverage '
                     + ' '.join(f'{k}={v}' for k, v in first.coverage.items())
                     + f' vectors=1 unproven={",".join(first.unproven)}']
    assert first.unproven == tuple(f'{bw}/{c}' for bw in (500, 2300, 2750) for c in ('index', 'psk', 'ofdm'))


@pytest.mark.parametrize('instant', ['2001-09-09T01:46:40+00:00', '2033-05-18T03:33:20+00:00'])
def test_the_date_changes_nothing(station, on_disk, monkeypatch, instant):
    root, first, _ = on_disk
    now = datetime.fromisoformat(instant)
    monkeypatch.setattr(time, 'time', now.timestamp)
    monkeypatch.setattr(time, 'time_ns', lambda: int(now.timestamp() * 1e9))
    assert started() == (banks.BUILTIN, [])
    bank, lines = started(str(root / 'first'))
    assert bank == first and len(lines) == 1


@pytest.mark.parametrize('name', ['first', 'missing'])
def test_the_station_starts_under_its_bank_or_not_at_all(on_disk, tmp_path, monkeypatch, capsys, name):
    from hfmodem import cli
    from hfmodem.operator import bootstrap
    from hfmodem.station import process, service, wire
    from hfmodem.tests.station.test_process import configuration
    root, first, _ = on_disk
    path = tmp_path / 'station.toml'
    path.write_text('[station]\n')
    cfg = configuration(protocols={'vara': config.ProtocolConfig(table_bank=str(root / name))})
    monkeypatch.delenv(config.STATION_ENV, raising=False)
    monkeypatch.setattr(bootstrap, 'face', lambda: None)
    monkeypatch.setattr(service.Service, 'bind', lambda self: None)
    monkeypatch.setattr(cli, '_config', lambda path: cfg)
    ran = []
    monkeypatch.setattr(process.Station, 'run', lambda self, **kw: ran.append(banks.current()) or 0)
    code = cli.main(['station', str(path)])
    out, err = capsys.readouterr()
    if name == 'first':
        assert code == 0 and ran == [first]
        assert out.count('TABLE_BANK ') == 1
    else:
        assert code == wire.EXIT_LAUNCH_FAILED and ran == [] and 'table bank' in err
        assert 'TABLE_BANK' not in out


def test_a_peer_entry_selects_the_outbound_bank(station, on_disk):
    root, first, second = on_disk
    path = str(station(str(root / 'first'), peers={'W1AW': str(root / 'second'), 'K0SI-7': ''}))
    bank, lines = started(path=path, peer='W1AW-3')
    assert bank == second and banks.current() == first
    assert lines[1].startswith('TABLE_BANK peer=W1AW revision=kestrel-synthetic-2 ')
    banks.install(banks.BUILTIN)
    assert started(path=path, peer='K0SI-7')[0] is banks.BUILTIN and banks.current() == first
    banks.install(banks.BUILTIN)
    assert started(path=path, peer='K0SI')[0] == first
    banks.install(banks.BUILTIN)
    assert started(path=path)[0] == first


def test_the_exact_entry_wins_over_the_base_call(station, on_disk):
    root, first, second = on_disk
    path = str(station(peers={'W1AW': str(root / 'first'), 'W1AW-5': str(root / 'second')}))
    assert started(path=path, peer='W1AW-5')[0] == second
    assert started(path=path, peer='W1AW')[0] == first
    assert started(path=path, peer='w1aw-9')[0] == first
    assert banks.current() is banks.BUILTIN


def test_the_flag_overrides_the_peer_map(station, on_disk):
    root, first, second = on_disk
    path = str(station(peers={'W1AW': str(root / 'first')}))
    bank, lines = started(str(root / 'second'), path=path, peer='W1AW')
    assert bank == second and banks.current() == second and len(lines) == 1
    banks.install(banks.BUILTIN)
    assert started('', path=path, peer='W1AW') == (banks.BUILTIN, [])


def test_peer_entries_naming_one_call_are_refused(station, on_disk):
    root, _, _ = on_disk
    with pytest.raises(ConfigError, match='two entries name one callsign'):
        config.load(station(peers={'W1AW': str(root / 'first'), 'w1aw': str(root / 'second')}))


def test_a_malformed_description_refuses_start_up_as_a_config_error(on_disk, tmp_path):
    root, _, _ = on_disk
    broken = tmp_path / 'broken'
    shutil.copytree(root / 'first', broken)
    (broken / 'bank.toml').write_text((broken / 'bank.toml').read_text() + '\n[[vector]]\nkind = "connect"\nbw = 500.0\ncall = "N0CALL"\nform = "request"\ntones = [1]\n')
    with pytest.raises(ConfigError, match='bw must be'):
        started(str(broken))


def test_a_bad_peer_entry_refuses_start_up(station, on_disk, tmp_path):
    root, _, _ = on_disk
    path = str(station(peers={'W1AW': str(tmp_path / 'missing')}))
    with pytest.raises(ConfigError, match='table bank .*missing'):
        started(path=path, peer='W1AW')
    assert started(path=path, peer='K0SI')[0] is banks.BUILTIN
    with pytest.raises(ConfigError, match="'not a call' is not a callsign"):
        config.load(station(peers={'not a call': str(root / 'first')}))


def test_the_peer_station_keys_its_bank_from_any_thread(on_disk):
    from hfmodem.kestrel.rx.receive_context import ReceiveContext
    from hfmodem.kestrel.tx import beacon as txbeacon
    from hfmodem.kestrel.vara import vara_arq as arq, vara_frames as vf, vara_mfsk as mk
    from .helpers import IO
    from .strict import strict_sources
    _, _, second = on_disk
    # The process bank keys and hears the built-in beacon header; the peer's bank has no headers.
    context = ReceiveContext()
    with banks.using(second):
        station = arq.VaraStationHandshake(['W9SSJ'], IO(), bw='500')
    station.receive_context, heard = context, []
    station.io.cq_sink = heard.append
    beacon = np.r_[np.zeros(4000), txbeacon.synth_beacon('W9SSJ HEARD'), np.zeros(240000)]
    # A worker thread starts from an empty context, so only the station's own binding reaches it.
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(station.originate, 'W1AW').result()
        for at in range(0, len(beacon), 4096):
            pool.submit(station.on_rx_stream, beacon[at:at + 4096], sample_start=at).result()
    assert station.bank is second and context.detector.bank is banks.BUILTIN
    assert [r.text for r in heard] == ['W9SSJ HEARD']
    kind, band = vf.connect_request('500'), mk.band_for('500')
    audio = np.concatenate(station.io.sent)
    keyed = mk.demod_burst(audio[mk.lock_preamble(audio, kind, band=band):], kind, band)
    with banks.using(second), strict_sources():
        assert keyed == vf.handshake_tones('W1AW', kind)
    assert keyed != vf.handshake_tones('W1AW', kind)
