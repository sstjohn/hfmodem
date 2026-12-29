# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Endpoint identity uses scripted inventories; no audio library or device opens."""
from dataclasses import replace
import sys
from types import SimpleNamespace

import pytest

from hfmodem.core import devices


def api():
    from hfmodem.core import audio_endpoints
    return audio_endpoints


def endpoint(**kw):
    return api().Endpoint(**(dict(index=7, name='Fixture codec', direction='in',
        endpoint_id='Opaque/GetId-A', stable_id='Stable/Aa', rate=48000,
        channels=2, metadata={'interface': 'Fixture USB instance'}) | kw))


def test_selection_survives_index_name_and_getid_changes():
    a = api()
    old = endpoint()
    current = replace(old, index=19, name='Renamed fixture', endpoint_id='New/GetId')
    assert a.resolve_endpoint(old.selector(), 'in', endpoints=[current]) == 19
    saved = a.decode_selector(old.selector())
    assert saved['direction'] == 'in' and saved['hostapi'] == 'Windows WASAPI'
    assert saved['id'] == 'Stable/Aa' and saved['id_type'] == 'stable'
    assert saved['name'] == old.name and saved['metadata'] == old.metadata
    assert 'index' not in saved


def test_getid_fallback_and_case_sensitive_opaque_ids():
    a = api()
    old = endpoint(stable_id='')
    assert a.decode_selector(old.selector())['id_type'] == 'endpoint'
    assert a.resolve_endpoint(old.selector(), 'in', endpoints=[replace(old, index=2)]) == 2
    for current in [replace(old, endpoint_id=old.endpoint_id.lower()),
                    replace(old, endpoint_id='replacement', name=old.name)]:
        with pytest.raises(a.EndpointError, match='stale.*rebind'):
            a.resolve_endpoint(old.selector(), 'in', endpoints=[current])


@pytest.mark.parametrize('change', [dict(stable_id='Stable/aa'), dict(stable_id='')])
def test_stale_stable_id_never_falls_back_to_getid_or_name(change):
    a = api()
    old = endpoint()
    with pytest.raises(a.EndpointError, match='stale.*rebind') as exc:
        a.resolve_endpoint(old.selector(), 'in', endpoints=[replace(old, **change)])
    assert old.name in str(exc.value) and 'Fixture USB instance' in str(exc.value)


def test_duplicate_friendly_names_require_a_specific_identity():
    a = api()
    one, two = endpoint(), endpoint(index=9, stable_id='other', endpoint_id='other')
    with pytest.raises(a.EndpointError, match='ambiguous.*endpoint') as exc:
        a.bind_endpoint('Fixture codec', 'in', endpoints=[one, two])
    assert one.selector() in str(exc.value) and two.selector() in str(exc.value)
    assert a.resolve_endpoint(two.selector(), 'in', endpoints=[one, two]) == 9


def test_duplicate_identity_is_an_error():
    a = api()
    old = endpoint()
    with pytest.raises(a.EndpointError, match='ambiguous.*identity'):
        a.resolve_endpoint(old.selector(), 'in', endpoints=[old, replace(old, index=9)])


@pytest.mark.parametrize('where', ['selector', 'inventory'])
def test_wrong_direction_fails_before_open(where):
    a = api()
    old = endpoint()
    kind = 'out' if where == 'selector' else 'in'
    inventory = [old] if where == 'selector' else [replace(old, direction='out')]
    with pytest.raises(a.EndpointError, match='direction.*out'):
        a.resolve_endpoint(old.selector(), kind, endpoints=inventory)


@pytest.mark.parametrize('requested,actual', [(48000, 44100), (44100, 48000)])
def test_rate_mismatch_is_actionable_and_never_probes_a_stream(requested, actual):
    a = api()
    old = endpoint(rate=actual)
    with pytest.raises(a.EndpointError, match=f'{actual}.*{requested}.*Sound'):
        a.resolve_endpoint(old.selector(), 'in', rate=requested, endpoints=[old])


@pytest.mark.parametrize('legacy', ['7', 7, '-1'])
def test_legacy_index_requires_explicit_current_binding(legacy):
    a = api()
    with pytest.raises(a.EndpointError, match='index.*changed.*bind'):
        a.bind_endpoint(legacy, 'in', endpoints=[endpoint()])


def test_legacy_exact_and_qualified_names_preserve_choice():
    a = api()
    one = endpoint()
    two = endpoint(index=8, name='Extra Fixture codec', stable_id='extra')
    for name in [one.name, one.name + ', Windows WASAPI']:
        assert a.bind_endpoint(name, 'in', endpoints=[two, one]) == one.selector()
    with pytest.raises(a.EndpointError, match='WASAPI.*rebind'):
        a.bind_endpoint(one.name + ', MME', 'in', endpoints=[one])
    with pytest.raises(a.EndpointError, match='direction'):
        a.bind_endpoint(one.name, 'out', endpoints=[one])


@pytest.mark.parametrize('direction', ['in', 'out'])
@pytest.mark.parametrize('suffix', ['', ', Windows WASAPI', ', MME', ', ASIO'])
@pytest.mark.parametrize('replacement', ['Extra Fixture codec', 'fixture codec'])
def test_legacy_binding_never_infers_a_missing_exact_selection(direction, suffix, replacement):
    a = api()
    other = endpoint(name=replacement, direction=direction)
    with pytest.raises(a.EndpointError, match='rebind'):
        a.bind_endpoint('Fixture codec' + suffix, direction, endpoints=[other])


def test_qualified_label_colliding_with_a_literal_name_requires_rebind():
    a = api()
    one = endpoint()
    two = endpoint(index=8, name=one.name + ', Windows WASAPI', stable_id='other')
    with pytest.raises(a.EndpointError, match='ambiguous.*rebind'):
        a.bind_endpoint(two.name, 'in', endpoints=[one, two])


@pytest.mark.parametrize('value', ['wasapi:', 'wasapi:v2:abc', 'wasapi:v1:garbage'])
def test_malformed_selection_never_becomes_a_name(value):
    a = api()
    with pytest.raises(a.EndpointError, match='selector'):
        a.resolve_endpoint(value, 'in', endpoints=[])


@pytest.mark.parametrize('mix_rate', [48000, 44100])
def test_windows_find_device_refuses_legacy_and_resolves_persisted_identity(monkeypatch, mix_rate):
    a = api()
    monkeypatch.setattr(devices.sys, 'platform', 'win32')
    monkeypatch.setattr(a, 'enumerate_endpoints', lambda: [endpoint(index=12, rate=mix_rate)])
    assert devices.find_device(endpoint().selector(), 'in') == 12
    with pytest.raises(SystemExit, match='migrat'):
        devices.find_device('Fixture codec', 'in')
    with pytest.raises(SystemExit, match='index.*bind'):
        devices.find_device('7', 'out')


def test_enumeration_maps_each_wasapi_index_directly_and_ignores_other_apis():
    a = api()
    calls = []
    class Bridge:
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            calls.append('closed')
        def properties(self, index):
            calls.append(index)
            return dict(endpoint_id=f'ID/{index}', stable_id='', direction='in', metadata={})
    sd = SimpleNamespace(query_hostapis=lambda: [{'name': 'MME'}, {'name': 'Windows WASAPI'}],
        query_devices=lambda: [dict(name='Same', hostapi=h, max_input_channels=2,
            max_output_channels=0, default_samplerate=48000) for h in [0, 1, 1]])
    inventory = a.enumerate_endpoints(sd=sd, bridge_factory=lambda sd: Bridge())
    assert calls == [1, 2, 'closed']
    assert [e.endpoint_id for e in inventory] == ['ID/1', 'ID/2']


def test_native_mapping_error_is_dependency_diagnostic():
    a = api()
    def absent(sd):
        raise AttributeError('PaWasapi_GetIMMDevice')
    with pytest.raises(a.EndpointError, match='PaWasapi_GetIMMDevice.*sounddevice'):
        a.enumerate_endpoints(sd=SimpleNamespace(), bridge_factory=absent)


def test_windows_numeric_index_cannot_silently_select_a_reordered_device(monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'win32')
    with pytest.raises(SystemExit, match='index.*bind'):
        devices.find_device('7', 'out', required=True)


def test_missing_audio_dependency_is_actionable(monkeypatch):
    import builtins
    original = builtins.__import__
    def importing(name, *args, **kwargs):
        if name == 'sounddevice':
            raise ModuleNotFoundError('no sounddevice')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', importing)
    with pytest.raises(api().EndpointError, match='Install.*sounddevice'):
        api().enumerate_endpoints()


def test_endpoint_names_containing_commas_are_not_host_api_labels():
    a = api()
    old = endpoint(name='Fixture, USB codec')
    assert a.bind_endpoint(old.name, 'in', endpoints=[old]) == old.selector()


@pytest.mark.parametrize('suffix', ['', ', Windows WASAPI'])
def test_exact_name_in_wrong_direction_cannot_choose_a_longer_name(suffix):
    a = api()
    old = endpoint()
    other = endpoint(index=8, name='Extra Fixture codec', direction='out', stable_id='other')
    with pytest.raises(a.EndpointError, match='direction'):
        a.bind_endpoint(old.name + suffix, 'out', endpoints=[old, other])


@pytest.mark.parametrize('stable', [False, True])
@pytest.mark.parametrize('direction', ['in', 'out'])
def test_name_binding_refuses_a_selector_with_duplicate_identity(stable, direction):
    a = api()
    one = endpoint(direction=direction, stable_id='shared' if stable else '')
    two = replace(one, index=8, name='Different fixture name')
    with pytest.raises(a.EndpointError, match='ambiguous.*identity'):
        a.bind_endpoint(one.name, direction, endpoints=[one, two])
