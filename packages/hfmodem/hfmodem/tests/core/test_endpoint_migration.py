# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Migration writes a fresh fixture file and never opens station hardware."""
import copy
import json
import tomllib

import pytest

from hfmodem.core import config
from hfmodem.tests.core.test_audio_endpoints import api, endpoint


def raw_config():
    return dict(schema=1, station=dict(mycall='N0FIX', control='local', regulatory='unregulated',
        because='offline migration fixture', transmit=False),
        rig=dict(model='ft891'), audio=dict(input='Fixture codec', output='Fixture speaker',
        rate=48000, input_gain=.04, tx_drive=.2, tx_latency_ms=7,
        chains=dict(generic=dict(input='Other ADC', output='Other DAC', rate=48000,
                    calibration_status='MEASURED', calibration_evidence='keep-this'))),
        protocols=dict(pactor=dict(enabled=False)))


def inventory():
    return [endpoint(), endpoint(index=8, name='Fixture speaker', direction='out', stable_id='speaker'),
            endpoint(index=9, name='Other ADC', stable_id='adc'),
            endpoint(index=10, name='Other DAC', direction='out', stable_id='dac')]


def test_migration_preserves_all_choices_and_unrelated_values_without_mutating_source():
    a = api()
    raw = raw_config()
    before = copy.deepcopy(raw)
    migrated = a.migrate_document(raw, endpoints=inventory())
    assert raw == before
    for table in [migrated['audio'], migrated['audio']['chains']['generic']]:
        for key, kind in [('input', 'in'), ('output', 'out')]:
            selected = next(e for e in inventory() if e.name == a.decode_selector(table[key])['name'])
            assert a.resolve_endpoint(table[key], kind, endpoints=inventory()) == selected.index
    normalized = copy.deepcopy(migrated)
    for old, new in [(raw['audio'], normalized['audio']),
                     (raw['audio']['chains']['generic'], normalized['audio']['chains']['generic'])]:
        new.update(input=old['input'], output=old['output'])
    assert normalized == raw
    assert a.migrate_document(migrated, endpoints=inventory()) == migrated
    cfg = config.parse(migrated, environ={})
    assert cfg.audio.input == migrated['audio']['input']
    assert cfg.audio.tx_latency_ms == 7 and cfg.audio.input_gain == .04


@pytest.mark.parametrize('bad', ['missing', '7'])
def test_failed_migration_never_creates_output_or_changes_original(tmp_path, bad):
    a = api()
    source, output = tmp_path / 'old.toml', tmp_path / 'new.toml'
    source.write_text(f'[audio]\ninput={json.dumps(bad)}\n')
    original = source.read_bytes()
    with pytest.raises(a.EndpointError):
        a.migrate_station(source, output, endpoints=inventory())
    assert source.read_bytes() == original and not output.exists()


def test_explicit_rebind_handles_numeric_or_duplicate_legacy_choice(tmp_path):
    a = api()
    raw = raw_config()
    raw['audio']['input'] = '7'
    extra = endpoint(index=20, stable_id='other')
    with pytest.raises(a.EndpointError, match='audio.input.*index'):
        a.migrate_document(raw, endpoints=inventory() + [extra])
    result = a.migrate_document(raw, endpoints=inventory() + [extra],
                                bindings={'audio.input': extra.selector()})
    assert result['audio']['input'] == extra.selector()
    assert raw['audio']['input'] == '7'
    with pytest.raises(a.EndpointError, match='unknown.*binding'):
        a.migrate_document(raw, endpoints=inventory(), bindings={'audio.inpt': extra.selector()})


def test_fresh_output_roundtrips_unicode_and_keeps_original_bytes(tmp_path):
    a = api()
    source, output = tmp_path / 'station.toml', tmp_path / 'migrated.toml'
    original = '# operator comment stays in original\n' + '''schema=1
[station]
mycall="N0FIX"
control="local"
regulatory="unregulated"
because="offline fixture"
name="Fïxture"
[audio]
input="Fixture codec"
output="Fixture speaker"
rate=48000
[voice]
exchange=["report", "location"]
'''
    source.write_text(original, encoding='utf-8')
    a.migrate_station(source, output, endpoints=inventory())
    assert source.read_text(encoding='utf-8') == original
    migrated = tomllib.loads(output.read_text(encoding='utf-8'))
    assert migrated['station']['name'] == 'Fïxture'
    assert migrated['voice']['exchange'] == ['report', 'location']
    assert config.load(output, environ={}).audio.input.startswith(a.PREFIX)
    result = output.read_bytes()
    with pytest.raises(FileExistsError):
        a.migrate_station(source, output, endpoints=inventory())
    assert output.read_bytes() == result
    with pytest.raises(FileExistsError):
        a.migrate_station(source, source, endpoints=inventory())


def test_migration_refuses_rate_mismatch_and_wrong_direction():
    a = api()
    raw = raw_config()
    raw['audio']['rate'] = 44100
    with pytest.raises(a.EndpointError, match='audio.input.*48000.*44100'):
        a.migrate_document(raw, endpoints=inventory())
    raw['audio']['rate'] = 48000
    raw['audio']['input'] = 'Fixture speaker'
    with pytest.raises(a.EndpointError, match='audio.input.*direction'):
        a.migrate_document(raw, endpoints=inventory())


def test_selected_chain_profile_fallback_is_bound_without_losing_operator_choice(monkeypatch):
    a = api()
    raw = raw_config()
    from hfmodem.core.rigs import RIGS
    monkeypatch.setitem(RIGS['ftdx10'], 'audio_device', 'Fixture codec')
    raw['rig'] = dict(model='ftdx10')
    raw['audio']['chains'] = {}
    endpoints = inventory() + [endpoint(index=21, name='Fixture codec', direction='out', stable_id='codec-out')]
    result = a.migrate_document(raw, endpoints=endpoints)
    chain = result['audio']['chains']['ftdx10_usb']
    assert a.decode_selector(chain['input'])['id'] == 'Stable/Aa'
    assert a.decode_selector(chain['output'])['id'] == 'codec-out'
    assert result['rig'] == raw['rig']


@pytest.mark.parametrize('field,selector_kind,rate', [('input', 'out', 48000), ('output', 'in', 48000),
                                                    ('input', 'in', 44100)])
def test_config_validates_endpoint_direction_and_modem_rate_without_enumeration(field, selector_kind, rate):
    raw = raw_config()
    raw['audio'][field] = endpoint(direction=selector_kind).selector()
    raw['audio']['rate'] = rate
    with pytest.raises(config.ConfigError, match='direction|48000'):
        config.parse(raw, environ={})


@pytest.mark.parametrize('selected', ['ft891', 'ftdx10'])
def test_migration_binds_empty_chain_fields_to_effective_profile_device(monkeypatch, selected):
    from hfmodem.core.rigs import RIGS
    a = api()
    monkeypatch.setitem(RIGS['ftdx10'], 'audio_device', 'Fixture codec')
    raw = raw_config()
    raw['rig'] = dict(model=selected)
    raw['audio']['chains'] = dict(ftdx10_usb=dict(input='', output=''))
    before = copy.deepcopy(raw)
    effective = config.parse(raw, environ={'HFMODEM_RIG': 'ftdx10'}).audio
    assert effective.input == effective.output == 'Fixture codec'
    endpoints = inventory() + [endpoint(index=21, direction='out', stable_id='codec-out')]
    migrated = a.migrate_document(raw, endpoints=endpoints)
    chain = migrated['audio']['chains']['ftdx10_usb']
    assert a.decode_selector(chain['input'])['id'] == 'Stable/Aa'
    assert a.decode_selector(chain['output'])['id'] == 'codec-out'
    parsed = config.parse(migrated, environ={'HFMODEM_RIG': 'ftdx10'}).audio
    assert parsed.input == chain['input'] and parsed.output == chain['output']
    assert raw == before
    assert a.migrate_document(migrated, endpoints=endpoints) == migrated


@pytest.mark.parametrize('suffix', ['', ', Windows WASAPI', ', MME'])
@pytest.mark.parametrize('ambiguous', [False, True])
def test_unsafe_output_migration_leaves_station_unmigrated(tmp_path, suffix, ambiguous):
    from dataclasses import replace
    a = api()
    raw = raw_config()
    raw['audio']['input'] = 'Fixture ADC'
    raw['audio']['output'] = 'Fixture codec' + suffix
    endpoints = [replace(inventory()[0], name='Fixture ADC'), *inventory()[1:],
                 endpoint(index=21, name='Extra Fixture codec', direction='out', stable_id='other')]
    if ambiguous:
        endpoints += [endpoint(index=i, direction='out', stable_id=str(i)) for i in (22, 23)]
    source, output = tmp_path / 'old.toml', tmp_path / 'new.toml'
    source.write_text(a._toml_document(raw))
    before = source.read_bytes()
    with pytest.raises(a.EndpointError, match='audio.output.*rebind'):
        a.migrate_station(source, output, endpoints=endpoints)
    assert source.read_bytes() == before and not output.exists()


@pytest.mark.parametrize('ambiguous', [False, True])
def test_unbindable_inherited_output_requires_path_specific_rebind(tmp_path, monkeypatch, ambiguous):
    from hfmodem.core.rigs import RIGS
    a = api()
    monkeypatch.setitem(RIGS['ftdx10'], 'audio_device', 'Fixture codec')
    raw = raw_config()
    raw['rig'] = dict(model='ftdx10')
    raw['audio']['chains'] = dict(ftdx10_usb=dict(input='', output=''))
    other = endpoint(index=21, name='Extra Fixture codec', direction='out', stable_id='other')
    endpoints = inventory() + [other]
    if ambiguous:
        endpoints += [endpoint(index=i, direction='out', stable_id=str(i)) for i in (22, 23)]
    source, output = tmp_path / 'old.toml', tmp_path / 'new.toml'
    source.write_text(a._toml_document(raw))
    before = source.read_bytes()
    with pytest.raises(a.EndpointError, match=r'audio.chains.ftdx10_usb.output.*rebind'):
        a.migrate_station(source, output, endpoints=endpoints)
    assert source.read_bytes() == before and not output.exists()
    migrated = a.migrate_station(source, output, endpoints=endpoints,
        bindings={'audio.chains.ftdx10_usb.output': other.selector()})
    assert migrated['audio']['chains']['ftdx10_usb']['output'] == other.selector()


@pytest.mark.parametrize('key', ['input', 'output'])
@pytest.mark.parametrize('table', ['common', 'chain', 'inherited'])
def test_zero_index_is_not_an_empty_choice(tmp_path, monkeypatch, key, table):
    from hfmodem.core.rigs import RIGS
    a = api()
    raw = raw_config()
    path = 'audio'
    target = raw['audio']
    if table != 'common':
        name = 'generic' if table == 'chain' else 'ftdx10_usb'
        if table == 'inherited':
            monkeypatch.setitem(RIGS['ftdx10'], 'audio_device', 'Fixture codec')
        path += f'.chains.{name}'
        target = raw['audio']['chains'].setdefault(name, {})
    target[key] = 0
    source, output = tmp_path / 'source.toml', tmp_path / 'migrated.toml'
    source.write_text(a._toml_document(raw), encoding='utf-8')
    original = source.read_bytes()
    with pytest.raises(a.EndpointError, match=rf'{path}.{key}:.*index.*changed'):
        a.migrate_station(source, output, endpoints=inventory())
    assert source.read_bytes() == original
    assert not output.exists()


@pytest.mark.parametrize('binding', ['Fixture codec', '7', 0])
def test_explicit_rebind_requires_an_identity_not_another_legacy_choice(binding):
    a = api()
    raw = raw_config()
    before = copy.deepcopy(raw)
    with pytest.raises(a.EndpointError, match='audio.input:.*selector'):
        a.migrate_document(raw, endpoints=inventory(), bindings={'audio.input': binding})
    assert raw == before


def test_migration_uses_one_snapshot_even_for_an_inventory_iterator():
    a = api()
    raw = raw_config()
    expected = a.migrate_document(raw, endpoints=inventory())
    assert a.migrate_document(raw, endpoints=iter(inventory())) == expected
