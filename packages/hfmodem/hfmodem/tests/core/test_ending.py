# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Old spellings and defaults, at stated versions."""
import pytest

from hfmodem import cli
from hfmodem.core import ending, software
from hfmodem.operator import bootstrap

LIVE = ['0.10.3', '0.11.0', '0.11.9', '0.11.0.dev3', '0.11.0rc1']
GONE = ['0.12.0', '0.12.0.dev1', '0.12.0rc1', '0.20.0', '1.0.0']


@pytest.fixture
def ran(monkeypatch):
    calls = []
    monkeypatch.setattr(bootstrap, 'console', lambda argv: calls.append(argv) or 0)
    return calls


@pytest.mark.parametrize('version', LIVE)
def test_an_old_command_runs_the_new_one_with_one_line(monkeypatch, capsys, ran, version):
    monkeypatch.setattr(software, 'VERSION', version)
    assert cli.main(['winlink', 'vara', '--dry-run']) == 0
    assert ran == [['wl', 'mail', 'vara', '--dry-run']]
    out, err = capsys.readouterr()
    assert (out, err) == ('', 'hfmodem winlink is now hfmodem wl mail. The old name works through 0.11.\n')


@pytest.mark.parametrize('version', GONE)
def test_past_its_last_version_an_old_command_is_an_unknown_word(monkeypatch, capsys, ran, version):
    monkeypatch.setattr(software, 'VERSION', version)
    with pytest.raises(SystemExit):
        cli.main(['winlink'])
    assert not ran and "invalid choice: 'winlink'" in capsys.readouterr().err


@pytest.mark.parametrize('version', LIVE + GONE)
def test_help_shows_the_new_commands_only(monkeypatch, version):
    monkeypatch.setattr(software, 'VERSION', version)
    verbs = cli.build_parser()._subparsers._group_actions[0].choices
    assert {'wl', 'rp'} <= set(verbs) and 'winlink' not in verbs


def test_an_old_option_is_read_after_its_own_verb_and_before_the_terminator(monkeypatch, capsys):
    monkeypatch.setattr(software, 'VERSION', '0.11.0')
    fly = ['aether', 'fly', 'N0CALL', '--radiopost', '--sense']
    assert ending.respelled(fly) == ['aether', 'fly', 'N0CALL', '--mail', 'rp', '--sense']
    assert capsys.readouterr().err == '--radiopost is now --mail rp. The old name works through 0.11.\n'
    for other in (['chat', '--radiopost'], ['aether', 'fly', 'N0CALL', '--', '--radiopost']):
        assert ending.respelled(other) == other
    assert not capsys.readouterr().err
    monkeypatch.setattr(software, 'VERSION', '0.12.0')
    assert ending.respelled(fly) == fly


def test_a_default_ends_with_its_last_version(monkeypatch):
    monkeypatch.setattr(software, 'VERSION', '0.11.4')
    assert ending.default('--mail').new == '--mail wl' and ending.after(ending.default('--mail')) == '0.12'
    monkeypatch.setattr(software, 'VERSION', '0.12.0')
    assert ending.default('--mail') is None


@pytest.mark.parametrize('system', ['wl', 'rp'])
def test_both_systems_are_top_level_commands(ran, system):
    assert cli.main([system, 'mail', 'list']) == 0
    assert ran == [[system, 'mail', 'list']]
