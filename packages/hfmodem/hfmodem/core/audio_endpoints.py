# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Persistent WASAPI identity and enumeration-only selection. No stream probes."""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json

PREFIX = 'wasapi:v1:'
HOSTAPI = 'Windows WASAPI'
ACTION = 'python -m hfmodem.core.audio_endpoints'


class EndpointError(ValueError):
    """Selection is unsafe or the loaded PortAudio lacks identity support."""


@dataclass(frozen=True)
class Endpoint:
    index: int
    name: str
    direction: str
    endpoint_id: str
    stable_id: str
    rate: float
    channels: int
    metadata: dict = field(default_factory=dict)

    def selector(self) -> str:
        body = dict(hostapi=HOSTAPI, direction=self.direction,
                    id_type='stable' if self.stable_id else 'endpoint',
                    id=self.stable_id or self.endpoint_id, name=self.name,
                    metadata=self.metadata)
        return PREFIX + base64.urlsafe_b64encode(
            json.dumps(body, ensure_ascii=False, separators=(',', ':')).encode()).decode()


def decode_selector(value: str) -> dict:
    try:
        if not isinstance(value, str) or not value.startswith(PREFIX):
            raise ValueError()
        body = json.loads(base64.b64decode(value[len(PREFIX):], altchars=b'-_', validate=True))
        if (set(body) != {'hostapi', 'direction', 'id_type', 'id', 'name', 'metadata'}
                or body['hostapi'] != HOSTAPI or body['direction'] not in ('in', 'out')
                or body['id_type'] not in ('stable', 'endpoint')
                or not isinstance(body['id'], str) or not body['id'] or '\x00' in body['id']
                or not isinstance(body['name'], str) or not isinstance(body['metadata'], dict)):
            raise ValueError()
        return body
    except (ValueError, TypeError, KeyError, UnicodeError) as exc:
        raise EndpointError(f'Invalid WASAPI selector; enumerate and rebind with {ACTION}') from exc


def _kind(kind):
    if kind not in ('in', 'out'):
        raise ValueError("kind is 'in' or 'out'")


def _rate(endpoint, rate):
    if endpoint.rate != rate:
        raise EndpointError(f'{endpoint.name!r} {endpoint.direction} endpoint reports '
            f'{endpoint.rate:g} Hz, requested {rate:g} Hz. Set Windows Sound device '
            'properties to the station rate and enumerate again; no resampling fallback. '
            'This is a property check, not negotiated stream-format proof.')


def resolve_endpoint(selection, kind, *, rate=48000, endpoints=None):
    _kind(kind)
    body = decode_selector(selection)
    if body['direction'] != kind:
        raise EndpointError(f"selector direction {body['direction']} cannot be used for {kind}; rebind")
    inventory = enumerate_endpoints() if endpoints is None else endpoints
    hits = [e for e in inventory if (e.stable_id if body['id_type'] == 'stable'
                                    else e.endpoint_id) == body['id']]
    if not hits:
        raise EndpointError(f"stale {kind} endpoint {body['name']!r} ({body['metadata']}); "
                            f'enumerate and explicitly rebind with {ACTION}; no name fallback')
    if len(hits) != 1:
        raise EndpointError(f'ambiguous endpoint identity {body["id"]!r}; enumerate and rebind')
    endpoint = hits[0]
    if endpoint.direction != kind:
        raise EndpointError(f'endpoint direction {endpoint.direction} cannot be used for {kind}; rebind')
    _rate(endpoint, rate)
    return endpoint.index


def bind_endpoint(legacy, kind, *, rate=48000, endpoints=None):
    """Bind only a unique exact name or host-qualified label in this direction."""
    _kind(kind)
    if isinstance(legacy, str) and legacy.startswith('wasapi:'):
        resolve_endpoint(legacy, kind, rate=rate, endpoints=endpoints)
        return legacy
    try:
        int(legacy)
    except (TypeError, ValueError):
        pass
    else:
        raise EndpointError('legacy index may have changed; enumerate and explicitly bind '
                            f'an endpoint selector with {ACTION}; the old choice cannot be inferred')
    if not isinstance(legacy, str) or not legacy.strip():
        raise EndpointError(f'empty {kind} endpoint; enumerate and explicitly rebind')
    inventory = tuple(enumerate_endpoints() if endpoints is None else endpoints)
    # Compare complete labels, never strip a qualifier and retry a shorter name.
    # Include both representations in one match set: a literal friendly name
    # can collide with another endpoint's host-qualified label.
    exact = [e for e in inventory if legacy in (e.name, f'{e.name}, {HOSTAPI}')]
    hits = [e for e in exact if e.direction == kind]
    if not hits:
        if exact:
            raise EndpointError(f'{legacy!r}: wrong direction for {kind}; enumerate and rebind')
        raise EndpointError(f'{legacy!r}: no exact {kind} {HOSTAPI} endpoint; enumerate and explicitly rebind')
    if len(hits) != 1:
        raise EndpointError('ambiguous name; explicitly rebind with an endpoint selector:\n' + '\n'.join(
            f'{e.index}: {e.name} [{e.direction}] {e.selector()}' for e in hits))
    selector = hits[0].selector()
    # A unique friendly name does not guarantee a unique persistent identity.
    # Validate what will actually be saved against this same inventory snapshot.
    resolve_endpoint(selector, kind, rate=rate, endpoints=inventory)
    return selector


def enumerate_endpoints(*, sd=None, bridge_factory=None):
    """Use indices and IMMDevice pointers from the same loaded PortAudio DLL."""
    if sd is None:
        try:
            import sounddevice as sd
        except (ImportError, OSError, RuntimeError) as exc:
            raise EndpointError(f'Install a working sounddevice/PortAudio WASAPI dependency: {exc}') from exc
    if bridge_factory is None:
        from .wasapi import Bridge
        bridge_factory = Bridge
    try:
        with bridge_factory(sd) as bridge:
            apis = sd.query_hostapis()
            result = []
            for index, device in enumerate(sd.query_devices()):
                if apis[device['hostapi']]['name'] != HOSTAPI:
                    continue
                props = bridge.properties(index)
                direction = props['direction']
                channels = device['max_input_channels' if direction == 'in' else 'max_output_channels']
                if not channels:
                    raise EndpointError(f'PortAudio/MMDevice direction mismatch at index {index}; restart and enumerate')
                result.append(Endpoint(index=index, name=device['name'],
                    rate=device['default_samplerate'], channels=channels, **props))
            if not result:
                raise EndpointError('No Windows WASAPI endpoints; check audio drivers and enumerate again')
            return result
    except EndpointError:
        raise
    except (AttributeError, OSError, RuntimeError) as exc:
        raise EndpointError('Cannot enumerate stable endpoints through PaWasapi_GetIMMDevice '
                            'in the loaded PortAudio DLL. Install a sounddevice/PortAudio build '
                            f'with WASAPI identity support; no name/index fallback. Detail: {exc}') from exc


def migrate_document(raw, *, endpoints=None, bindings=None):
    """Bind explicit and profile-inherited choices, preserving other station values.

    Numeric and ambiguous choices need a path-specific selector in bindings.
    The caller retains the original document for comments and rollback.
    """
    from copy import deepcopy
    from .rigs import RIGS, resolve_profile

    result = deepcopy(raw)
    inventory = tuple(enumerate_endpoints() if endpoints is None else endpoints)
    bindings = dict(bindings or {})
    audio = result.setdefault('audio', {})
    rig = result.get('rig', {})
    _name, profile, _ = resolve_profile(environ={}, legacy_model=rig.get('model'),
                                      profiles=rig.get('profiles', {}))
    chain = profile.get('audio_chain')
    if chain:
        audio.setdefault('chains', {}).setdefault(chain, {})
    defaults = {p['audio_chain']: p.get('audio_device', '')
                for p in RIGS.values() if p.get('audio_chain')}
    if chain:
        defaults[chain] = profile.get('audio_device', '')
    tables = [('audio', audio, '')] + [(f'audio.chains.{name}', table, defaults.get(name, ''))
                                 for name, table in audio.get('chains', {}).items()]
    known = {f'{path}.{key}' for path, _, _ in tables for key in ('input', 'output')}
    unknown = set(bindings) - known
    if unknown:
        raise EndpointError(f'unknown endpoint binding path(s): {", ".join(sorted(unknown))}')
    for path, table, device_default in tables:
        for key, kind in [('input', 'in'), ('output', 'out')]:
            full = f'{path}.{key}'
            # _chain_audio inherits the profile device for missing AND empty
            # fields; common [audio] names are not chain device defaults.
            if table.get(key) in (None, '') and device_default:
                table[key] = device_default
            if full not in bindings and table.get(key) in (None, ''):
                continue
            try:
                if full in bindings:
                    value = bindings.pop(full)
                    decode_selector(value)
                else:
                    value = table[key]
                table[key] = bind_endpoint(value, kind, rate=table.get('rate', audio.get('rate', 48000)),
                                           endpoints=inventory)
            except EndpointError as exc:
                raise EndpointError(f'{full}: {exc}') from exc
    if bindings:
        raise EndpointError(f'unknown endpoint binding path(s): {", ".join(sorted(bindings))}')
    return result


def _toml_value(value):
    from datetime import date, datetime, time
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, list):
        return '[' + ', '.join(_toml_value(item) for item in value) + ']'
    if isinstance(value, dict):
        return '{' + ', '.join(f'{json.dumps(k)} = {_toml_value(v)}' for k, v in value.items()) + '}'
    raise EndpointError(f'Cannot preserve TOML value of type {type(value).__name__}')


def _toml_document(raw):
    lines = ['# Migrated endpoint identities; original station file retained.']
    def table(body, path):
        if path:
            lines.extend(['', '[' + '.'.join(json.dumps(p) for p in path) + ']'])
        for key, value in body.items():
            if not isinstance(value, dict):
                lines.append(f'{json.dumps(key)} = {_toml_value(value)}')
        for key, value in body.items():
            if isinstance(value, dict):
                table(value, path + [key])
    table(raw, [])
    return '\n'.join(lines) + '\n'


def migrate_station(source, output, *, endpoints=None, bindings=None):
    """Write only a new file; failures leave the source and existing output intact."""
    import os
    from pathlib import Path
    import tomllib

    source, output = Path(source), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'{output} already exists; choose a fresh migration output')
    raw = tomllib.loads(source.read_text(encoding='utf-8'))
    migrated = migrate_document(raw, endpoints=endpoints, bindings=bindings)
    text = _toml_document(migrated)
    # Reparse before creating the output so serialization cannot lose a setting.
    if tomllib.loads(text) != migrated:
        raise EndpointError('TOML roundtrip changed station data; original retained')
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as file:
            file.write(text)
    except BaseException:
        output.unlink()
        raise
    return migrated


def build_parser():
    import argparse
    parser = argparse.ArgumentParser(description='WASAPI endpoint enumeration and safe config migration; no streams.')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list', help='list identities and copyable selectors without opening streams')
    migrate = sub.add_parser('migrate', help='bind legacy choices into a fresh station file')
    migrate.add_argument('source')
    migrate.add_argument('--output', required=True, help='new path; existing files are never overwritten')
    migrate.add_argument('--bind', action='append', default=[], metavar='AUDIO.PATH=SELECTOR',
                         help='explicit rebind for a numeric, duplicate or stale choice')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == 'list':
            for endpoint in enumerate_endpoints():
                print(f'{endpoint.index}: {endpoint.name} [{endpoint.direction}] '
                      f'{endpoint.rate:g} Hz / {endpoint.channels} channels\n  {endpoint.selector()}')
        else:
            bindings = {}
            for binding in args.bind:
                path, sep, value = binding.partition('=')
                if not sep or path in bindings:
                    raise EndpointError('--bind requires a unique audio path=selector')
                decode_selector(value)
                bindings[path] = value
            migrate_station(args.source, args.output, bindings=bindings)
            print(f'Saved {args.output}; original station file retained. Review before selecting it.')
    except (EndpointError, OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
