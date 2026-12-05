# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Resolve config without executing a launcher or any configured payload."""
import os
import sys

import pytest

from hfhost import config


def parse(argv, grouped):
    if grouped:
        return config.parse_spawn_groups({'g': {'spawn': argv}})[0].spawn
    return config.parse_modems([dict(name='m', cmd_port=1, data_port=0, spawn=argv)], ())[0].spawn


@pytest.mark.parametrize('grouped', [False, True])
def test_current_interpreter_token_is_frozen_at_config_time(grouped):
    assert parse(['@python', '-m', 'example'], grouped) == (sys.executable, '-m', 'example')


@pytest.mark.parametrize('name', ['python3', 'python', 'py'])
@pytest.mark.parametrize('grouped', [False, True])
def test_windows_bare_interpreter_is_resolved_at_config_time(monkeypatch, tmp_path, name, grouped):
    # Replace only the module's platform view, never pathlib's global os.name.
    from types import SimpleNamespace
    monkeypatch.setattr(config, 'os', SimpleNamespace(name='nt', environ=os.environ), raising=False)
    import shutil
    interpreter = tmp_path / 'Scripts' / 'python.exe'
    interpreter.parent.mkdir()
    interpreter.write_bytes(b'fixture: never executed')
    monkeypatch.setattr(shutil, 'which', lambda command: str(interpreter))
    monkeypatch.setenv('VIRTUAL_ENV', str(tmp_path))
    assert parse([name, '-m', 'example'], grouped)[0] == str(interpreter)


def test_ambiguous_windows_interpreter_has_actionable_config_error(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(config, 'os', SimpleNamespace(name='nt', environ={}), raising=False)
    import shutil
    monkeypatch.setattr(shutil, 'which', lambda command: None)
    for name in ('python3', 'python', 'py'):
        with pytest.raises(config.ConfigError, match=r'\[\[modem\]\].*@python.*absolute.*python.exe'):
            parse([name, '-m', 'example'], False)


@pytest.mark.parametrize('argv', [['py', '-3', '-m', 'example'], ['py', 'script.py'],
                                  ['python3', '-m', 'example']])
def test_windows_selector_or_alias_requires_explicit_interpreter(monkeypatch, tmp_path, argv):
    from types import SimpleNamespace
    monkeypatch.setattr(config, 'os', SimpleNamespace(name='nt', environ=os.environ))
    monkeypatch.setenv('VIRTUAL_ENV', str(tmp_path))
    alias = tmp_path / 'python3.exe'
    alias.write_bytes(b'fixture: never executed')
    monkeypatch.setattr(config.shutil, 'which', lambda command: str(alias))
    with pytest.raises(config.ConfigError, match='@python.*absolute.*python.exe'):
        parse(argv, False)


def test_posix_path_names_are_preserved(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(config, 'os', SimpleNamespace(name='posix'))
    for name in ('python3', 'python', 'py'):
        assert parse([name, '-m', 'example'], False) == (name, '-m', 'example')


@pytest.mark.parametrize('grouped', [False, True])
def test_legacy_single_string_interpreter_command_resolves(monkeypatch, tmp_path, grouped):
    from types import SimpleNamespace
    monkeypatch.setattr(config, 'os', SimpleNamespace(name='nt', environ={}))
    interpreter = tmp_path / 'python.exe'
    interpreter.write_bytes(b'fixture: never executed')
    monkeypatch.setattr(config.shutil, 'which', lambda command: str(interpreter))
    assert parse(['python3 -m example'], grouped) == (str(interpreter), '-m', 'example')


def test_single_absolute_interpreter_with_spaces_stays_one_argv(tmp_path):
    from hfhost.supervisor import ModemProcess
    interpreter = tmp_path / 'space in path' / 'python.exe'
    interpreter.parent.mkdir()
    interpreter.write_bytes(b'fixture: never executed')
    process = ModemProcess('fixture', (str(interpreter),))
    assert process.argv == [str(interpreter)]


@pytest.mark.parametrize('grouped', [False, True])
@pytest.mark.parametrize('argv', [['unused "'], ['unused \\'], [''], ['   '],
                                  ['"" argument'], ['', 'argument'],
                                  ['unused', 'bad\x00argument']])
def test_malformed_spawn_fails_at_config_load(grouped, argv):
    context = r'\[spawn_group.g\]' if grouped else r'\[\[modem\]\] m'
    with pytest.raises(config.ConfigError, match=context + r'.*spawn.*argv'):
        parse(argv, grouped)


@pytest.mark.parametrize('grouped', [False, True])
def test_spawn_argv_preserves_literal_quotes_and_empty_arguments(grouped):
    argv = ['@python', '-c', 'print("hello")', '', 'literal"quote']
    assert parse(argv, grouped) == (sys.executable, *argv[1:])


@pytest.mark.parametrize('grouped', [False, True])
def test_long_legacy_command_is_not_treated_as_an_overlong_filename(grouped):
    payload = "print('" + 'x' * 300 + "')"
    command = '@python -c ' + config.shlex.quote(payload)
    assert parse([command], grouped) == (sys.executable, '-c', payload)
