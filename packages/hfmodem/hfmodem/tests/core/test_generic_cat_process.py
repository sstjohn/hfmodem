# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A generic radio keyed through its helper, on a simulated rigctld and regular files."""
from contextlib import contextmanager
import os

import pytest

from hfmodem.core import claim, generic_cat, keying, native, x6100_pc as pc
from hfmodem.core.rig import RigError
from hfmodem.tests.core.test_x6100_pc_process import eventually, fake_daemon as fake_daemon, hermetic

pytestmark = [pytest.mark.posix_only('the CAT helper uses POSIX claims and process identity')]


@contextmanager
def radio(fake, *, own=True, **profile):
    values = dict(generic_cat.GenericCat('localhost', 1).profile, model=1036, settle=.01, **profile)
    if own:
        values['cat_port'] = fake.endpoint
    owned = claim.acquire('test', 'generic-helper', devices=claim.Devices(cat='none'))
    cat = generic_cat.GenericCat('127.0.0.1', fake.port, profile=values, baud=19200,
                                 claim_fd=owned, warning=lambda message: None)
    cat.losses = []
    cat.lost = cat.losses.append
    try:
        yield cat
    finally:
        cat._closing = True
        cat._closed.set()
        for child in (cat._helper, cat._daemon):
            if child is not None:
                assert native.end_bounded(child, 5)
        for stream in (cat._helper.stdin, cat._helper.stdout, cat._helper.stderr) if cat._helper else ():
            if stream:
                stream.close()
        claim.release(owned)


def commands(fake):
    return [row['command'] for row in fake.records() if 'command' in row]


@pytest.mark.parametrize('ptt_type,line,on', [('RIG', None, 'T 1'), ('RIGMICDATA', None, 'T 3'),
                                             ('RIG', 'RTS', 'T 1'), ('RIG', 'DTR', 'T 1')])
def test_a_burst_keys_and_unkeys_through_our_own_daemon(fake_daemon, monkeypatch, ptt_type, line, on):
    monkeypatch.setenv('X6100_FAKE_PTT', ptt_type)
    with radio(fake_daemon, **({'ptt_type': line} if line else {})) as cat:
        keyer = keying.CatKeyer(cat, lambda text: None, technique='ardop')
        cat.lost = cat.losses.append
        keyer.arm()
        argv = fake_daemon.records()[0]['argv']
        assert argv[:2] == ['-m', '1036'] and argv[argv.index('-r') + 1] == fake_daemon.endpoint
        assert [arg for arg in argv if 'ptt_type' in arg] == {
            None: [], 'RTS': ['--set-conf=ptt_type=RTS,serial_handshake=None'],
            'DTR': ['--set-conf=ptt_type=DTR']}[line]
        assert keyer.key(True, 'burst') and keyer.confirm_on(wait=True)
        assert keyer.key(False) and keyer.released_low
        daemon = cat._daemon
        keyer.hand_back()
        assert not native.owner_alive(daemon, deadline=pc.time.monotonic() + 5)
        assert commands(fake_daemon).count(on) == 1 and commands(fake_daemon)[-1] == 'T 0'


def test_the_helper_unkeys_when_this_process_goes(fake_daemon):
    with radio(fake_daemon) as cat:
        cat.open()
        assert cat.keying_line().submit(True, 1).wait(10)
        cat._closing = True
        cat._closed.set()
        cat._reader.join(50)
        cat._helper.stdin.close()
        assert cat._helper._process.wait(timeout=20) == 0
        assert commands(fake_daemon)[-1] == 'T 0'


def test_this_process_unkeys_when_the_helper_goes(fake_daemon):
    with radio(fake_daemon) as cat:
        cat.open()
        assert cat.keying_line().submit(True, 1).wait(10)
        cat._helper.kill()
        eventually(lambda: cat.losses)
        assert cat.fatal_cleanup().startswith('daemon accepted recovery OFF')
        assert commands(fake_daemon)[-1] == 'T 0'


@pytest.mark.parametrize('fake_daemon', [{'T 0': 'exit'}], indirect=True)
@pytest.mark.parametrize('line', [None, 'RTS'])
def test_the_radio_is_unkeyed_when_its_daemon_dies(fake_daemon, monkeypatch, line):
    dropped = []
    monkeypatch.setattr(generic_cat, 'drop_rts', lambda port, log: dropped.append(port) or True)

    class Child:
        def __init__(self, argv, **kwargs):
            dropped.append(argv[1:])
            self._process = self
            self.returncode = 0

        def communicate(self, timeout):
            return b'', b''
    monkeypatch.setattr(generic_cat.native, 'spawn_native', Child)
    monkeypatch.setattr(generic_cat.executables, 'executable_path', lambda name: str(fake_daemon.binary)
                        if name == 'rigctld' else '/fixture/rigctl')
    with radio(fake_daemon, **({'ptt_type': line} if line else {})) as cat:
        cat.open()
        key = cat.keying_line()
        assert key.submit(True, 1).wait(10)
        key.submit(False, 1)
        eventually(lambda: cat.losses)
        result = cat.fatal_cleanup()
    if line:
        assert dropped == [fake_daemon.endpoint] and 'read low' in result
    else:
        assert dropped == [['-m', '1036', '-r', fake_daemon.endpoint, '-s', '19200', 'T', '0']]
        assert result.startswith('rigctl sent recovery OFF')


@pytest.mark.parametrize('fake_daemon', [{'T 0': 'exit'}], indirect=True)
def test_the_helper_unkeys_alone_when_everything_else_is_gone(fake_daemon, monkeypatch, tmp_path):
    sent = tmp_path / 'rigctl-sent'
    rigctl = tmp_path / 'rigctl'
    rigctl.write_text(f'#!/bin/sh\necho "$@" >> {sent}\n')
    rigctl.chmod(0o755)
    hermetic.guard.admit([str(rigctl)], os.environ)
    monkeypatch.setattr(generic_cat.executables, 'executable_path', lambda name: str(
        fake_daemon.binary if name == 'rigctld' else rigctl))
    with radio(fake_daemon) as cat:
        cat.open()
        assert cat.keying_line().submit(True, 1).wait(10)
        cat._closing = True
        cat._closed.set()
        cat._reader.join(50)
        cat._helper.stdin.close()
        cat._helper._process.wait(timeout=20)
        assert sent.read_text().split() == ['-m', '1036', '-r', fake_daemon.endpoint, '-s', '19200', 'T', '0']


@pytest.mark.parametrize('profile,says', [
    ({}, 'set model and cat_port in'), ({'model': 1036}, 'set cat_port in'),
    ({'cat_port': '/fixture/cat'}, 'set model in')])
def test_a_missing_setting_is_named(fake_daemon, monkeypatch, profile, says):
    monkeypatch.setattr(generic_cat, '_listening', lambda host, port: False)
    cat = generic_cat.GenericCat('127.0.0.1', fake_daemon.port, profile=dict(
        generic_cat.GenericCat('localhost', 1).profile, **{'model': None, 'cat_port': None, **profile}))
    with pytest.raises(RigError, match=says):
        cat.open()


@pytest.mark.parametrize('external,line,kind,says', [
    (True, 'DTR', 'RIG', 'Start it with --set-conf=ptt_type=DTR'),
    (False, 'DTR', 'RIG', 'backend = "cat"'),
    (False, None, 'RTS', 'backend = "rts", line = "rts"'),
    (False, None, 'NONE', 'line = "rts" or "dtr" and its port')])
def test_a_wrong_ptt_type_says_what_to_change(external, line, kind, says):
    cat = generic_cat.GenericCat('localhost', 1, profile=dict(
        generic_cat.GenericCat('localhost', 1).profile, **({'ptt_type': line} if line else {})))
    cat.external_daemon = external
    cat._ready.set()
    cat.get_conf = lambda *args, **kwargs: f'ptt_type={kind}\n'
    with pytest.raises(RigError) as refused:
        cat.sole_ptt_owner([])
    assert says in str(refused.value)


def test_a_line_the_daemon_does_not_key_is_refused(fake_daemon):
    cat = generic_cat.GenericCat('127.0.0.1', fake_daemon.port, profile=dict(
        generic_cat.GenericCat('localhost', 1).profile, ptt_type='DTR'))
    cat._ready.set()
    cat.get_conf = lambda *args, **kwargs: 'ptt_type=RIG\n'
    with pytest.raises(RigError, match='ptt_type=DTR; this one has RIG'):
        cat.sole_ptt_owner([])


@pytest.mark.parametrize('lines,line,conf', [
    ({}, None, ''),
    ({'dtr': True}, None, 'dtr_state=ON'),
    ({'rts': False, 'dtr': False}, None, 'serial_handshake=None,rts_state=OFF,dtr_state=OFF'),
    ({}, 'RTS', 'ptt_type=RTS,serial_handshake=None'),
    ({}, 'DTR', 'ptt_type=DTR'),
    ({'rts': True, 'dtr': True}, 'RTS', 'ptt_type=RTS,serial_handshake=None,dtr_state=ON'),
])
def test_the_keying_line_is_never_held(lines, line, conf):
    cat = generic_cat.GenericCat('localhost', 1, profile=dict(
        generic_cat.GenericCat('localhost', 1).profile, cat_lines=lines, **({'ptt_type': line} if line else {})))
    assert cat._conf() == conf


def test_helper_wait_includes_the_daemon_open_budget(fake_daemon, monkeypatch):
    with radio(fake_daemon) as cat:
        wait = cat._ready.wait
        budgets = []
        def ready(timeout):
            budgets.append(timeout)
            return wait(timeout)
        monkeypatch.setattr(cat._ready, 'wait', ready)
        monkeypatch.setattr(native, 'rigctld_open_s', lambda argv: 30 if argv else 10)
        cat.open()
        assert budgets == [30 + native.X6100_OPEN_S]
        assert cat.sole_ptt_owner([])
        assert commands(fake_daemon).count('\\get_conf ptt_type') == 2
        cat.close()
