# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Shutdown failure isolation with inert owners and links; no device access."""
import io
from types import SimpleNamespace

import pytest

from creance.config import Config, InitiatorConfig, ModemConfig, ResponderConfig, SiteConfig


@pytest.mark.parametrize('entry', ['responder', 'initiator', 'chat', 'conform'])
@pytest.mark.parametrize('error_type', [RuntimeError, KeyboardInterrupt])
def test_shutdown_attempts_every_owner_after_close_and_release_failures(tmp_path, monkeypatch, entry, error_type):
    from creance import responder, initiator, chat, cli
    module = {'responder': responder, 'initiator': initiator, 'chat': chat, 'conform': cli}[entry]
    events, failures = [], []
    def record(name, fail=False):
        def call(*args, **kwargs):
            events.append(name)
            if fail:
                error = error_type(name)
                failures.append(error)
                raise error
        return call
    def abort(*args, **kwargs):
        raise SystemExit('inert fixture exits before protocol work')
    config = Config(site=SiteConfig(name='test', mycall='N0CAL', results_dir=str(tmp_path)),
                    responder=ResponderConfig(), initiator=InitiatorConfig(),
                    modems=tuple(ModemConfig(name=n, cmd_port=i + 1, data_port=0)
                                 for i, n in enumerate(('a', 'b'))))
    sup = SimpleNamespace(ensure=lambda *a: True, acquire=lambda *a: None,
                          release=lambda name: record('release ' + name, name == 'a')(),
                          stop_all=record('stop all', True))
    transcript = SimpleNamespace(close=record('transcript close'), error=lambda *a: None)
    monkeypatch.setattr(module, 'Supervisor', lambda *a, **kw: sup)
    monkeypatch.setattr(module, 'Transcript', lambda *a, **kw: transcript)
    links = [SimpleNamespace(close=record('close ' + n, n == 'a'),
                             set_transcript=lambda *a: None, configure=abort,
                             connected=False, subscribe=abort) for n in ('a', 'b')]
    if entry == 'responder':
        owner = responder.Responder(config)
        owner._links = dict(zip(('a', 'b'), links))
        owner._held = {'a', 'b'}
        action = owner.stop
    elif entry == 'initiator':
        monkeypatch.setattr(module, 'open_link', lambda *a, **kw: links[0])
        action = lambda: initiator.run_session(config, 'a', 'N0DST', 'connect')
    elif entry == 'chat':
        monkeypatch.setattr(module, '_bring_up', lambda *a, **kw: links[0])
        action = lambda: chat.chat(config, 'a', out=io.StringIO(), inp=io.StringIO())
    else:
        monkeypatch.setattr(module, '_load', lambda *a: config)
        monkeypatch.setattr(module, '_attach', lambda *a: None)
        monkeypatch.setattr(module, 'ModemClient', lambda cfg, *a, **kw: links[0 if cfg.name == 'a' else 1])
        args = SimpleNamespace(config='unused', modem=None, pair=('a', 'b'), dst='N0DST',
                               results=str(tmp_path), verbose=False, host='127.0.0.1',
                               timeout=.1, observe=0)
        monkeypatch.setattr(module, '_results_root', lambda *a: tmp_path)
        monkeypatch.setattr(module.conf, 'run_single', abort)
        action = lambda: cli.cmd_conform(args)
    try:
        action()
    except BaseException as error:
        caught = error
    else:
        pytest.fail('shutdown errors were lost')
    assert isinstance(caught, BaseExceptionGroup)
    assert caught.exceptions == tuple(failures)
    expected = (['close a', 'close b', 'release a', 'release b']
                if entry in ('responder', 'conform') else ['close a', 'release a'])
    assert events == expected + ['stop all', 'transcript close']
    assert len(failures) == 3
