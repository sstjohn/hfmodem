# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""CAT keying through the real helper and Hamlib's simulated radio, on every system.

Hamlib's model 1 has no port: `cat_port` here is a regular file that nothing opens as serial.
It is spelled with forward slashes, as Hamlib takes a name with a colon and none for a network address.
"""
import json
import os
import signal
import socket
import subprocess
import sys
import time

import pytest

from hfhost import executables
from hfmodem.core import claim, native
from hfmodem.core.generic_cat import _listening
from hfmodem.tests import hermetic

RIGCTLD = executables.executable_path('rigctld')
pytestmark = pytest.mark.skipif(not RIGCTLD, reason='needs Hamlib rigctld')

FLIGHT = r'''
import ctypes, json, os, sys, time
from hfmodem.core import claim, generic_cat, keying
claim.audio_nodes = lambda *a, **kw: ()
port, cat_port, ending = int(sys.argv[1]), sys.argv[2], sys.argv[3]
owned = claim.acquire('test', 'cat-helper', devices=claim.Devices(cat='none'))
profile = dict(generic_cat.GenericCat('localhost', 1).profile, model=int(sys.argv[4]), identity='', cat_port=cat_port or None)
cat = generic_cat.GenericCat('127.0.0.1', port, profile=profile, baud=19200, claim_fd=owned,
                             warning=lambda text: None)
keyer = keying.CatKeyer(cat, lambda text: print(text, file=sys.stderr), technique='ardop')
cat.open()
cat.set_freq(7100000)
keyer.arm()
assert keyer.key(True, 'check') and keyer.confirm_on(wait=True)
print(json.dumps(dict(helper=cat._helper.pid, daemon=cat._daemon and cat._daemon.pid)), flush=True)
sys.stdin.readline()
if ending == 'hang':
    # Sleeps with the interpreter's lock held, so that no thread of this process runs.
    ctypes.PyDLL('kernel32').Sleep(20000) if os.name == 'nt' else ctypes.PyDLL(None).usleep(20000000)
if ending == 'lost':
    while (cat._daemon.alive() if cat._daemon else generic_cat._listening('127.0.0.1', port)):
        time.sleep(.05)
    keyer.key(False)
    keyer.hand_back()
if ending == 'close':
    assert keyer.key(False) and keyer.released_low
    keyer.hand_back()
    claim.release(owned)
'''


def ask(port, word):
    with socket.create_connection(('127.0.0.1', port), 2) as link:
        link.settimeout(2)
        link.sendall(word.encode() + b'\n')
        return link.recv(256).decode().split()[0]


def until(what, budget=15):
    end = time.monotonic() + budget
    while not what():
        assert time.monotonic() < end, 'not in time'
        time.sleep(.1)


def running(pid):
    if os.name == 'nt':
        from hfmodem.core import winclaim
        return not winclaim.process_info(pid)[1]
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def reserve():
    with socket.socket() as reserved:
        reserved.bind(('127.0.0.1', 0))
        port = reserved.getsockname()[1]
    hermetic.guard.own_port(port)
    return port


def serve(port, *radio):
    daemon = subprocess.Popen([RIGCTLD, *radio, '-T', '127.0.0.1', '-t', str(port)])
    until(lambda: _listening('127.0.0.1', port))
    return daemon


def fly(tmp_path, port, cat_port, ending, model=1):
    env = dict(os.environ, HFMODEM_STATE_DIR=str(tmp_path / 'state'), HFMODEM_COEXIST_HARNESS='1',
               HFMODEM_COEXIST_RUN='cat-helper')
    said = tmp_path / 'stderr'
    with said.open('wb') as stderr:
        flight = subprocess.Popen([sys.executable, '-c', FLIGHT, str(port), cat_port, ending, str(model)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, env=env)
    line = flight.stdout.readline()
    assert line, said.read_text(errors='replace')
    return flight, json.loads(line)


def end(*children):
    for child in children:
        if child is not None:
            child.kill()
            child.wait(10)


@pytest.mark.parametrize('ending', ['close', 'kill', 'hang'])
@pytest.mark.parametrize('whose', ['their rigctld', pytest.param('our rigctld', marks=pytest.mark.skipif(
    os.name != 'nt', reason='the simulated radio opens no port, which the POSIX launch waits to see held'))])
def test_the_radio_is_unkeyed_however_the_program_ends(tmp_path, whose, ending):
    ours = whose == 'our rigctld'
    port = reserve()
    cat_port = tmp_path / 'cat'
    cat_port.touch()
    theirs = flight = None
    try:
        theirs = None if ours else serve(port, '-m', '1')
        flight, pids = fly(tmp_path, port, cat_port.as_posix() if ours else '', ending)
        helper = pids['helper']
        assert ask(port, 't') == '1' and running(helper)
        if ending == 'kill':
            flight.kill()
        else:
            flight.stdin.write(b'\n')
            flight.stdin.flush()
        # Our rigctld goes with the helper, and only once it has accepted the OFF.
        until(lambda: not _listening('127.0.0.1', port) if ours else ask(port, 't') == '0')
        if ending == 'hang':
            assert flight.poll() is None, 'the program was to be hung still'
            flight.kill()       # it is the one to reap the helper
        until(lambda: not running(helper))
        if theirs:
            assert ask(port, 't') == '0' and theirs.poll() is None
    finally:
        end(flight, theirs)


@pytest.mark.parametrize('whose', ['their rigctld', 'our rigctld'])
def test_the_radio_is_unkeyed_after_its_rigctld_is_killed(tmp_path, whose):
    """The simulated radio is a rigctld of its own, which the one that is killed drives."""
    port, radio_port = reserve(), reserve()
    address = f'127.0.0.1:{radio_port}'
    theirs = flight = None
    radio = serve(radio_port, '-m', '1')
    try:
        if whose == 'their rigctld':
            theirs = serve(port, '-m', '2', '-r', address)
        flight, pids = fly(tmp_path, port, address, 'lost', model=2)
        assert ask(radio_port, 't') == '1'
        flight.stdin.write(b'\n')
        flight.stdin.flush()
        if theirs:
            end(theirs)
        else:
            os.kill(pids['daemon'], signal.SIGTERM if os.name == 'nt' else signal.SIGKILL)
        until(lambda: ask(radio_port, 't') == '0')
        until(lambda: not running(pids['helper']) and flight.poll() is not None)
    finally:
        end(flight, theirs, radio)


@pytest.mark.skipif(os.name != 'nt', reason='a Windows Job is what retires here')
def test_a_rigctld_stopped_at_launch_is_known_to_be_gone(tmp_path, monkeypatch):
    monkeypatch.setenv('HFMODEM_STATE_DIR', str(tmp_path / 'state'))
    monkeypatch.setattr(claim, 'audio_nodes', lambda *a, **kw: ())
    def silent(child, *args):
        raise native.NativeSpawnError('rigctld never answered', child)
    monkeypatch.setattr(native, '_observe_windows', silent)
    owned = claim.acquire('test', 'cat-helper', devices=claim.Devices(cat='none'))
    started = []
    try:
        cat_port = (tmp_path / 'cat').as_posix()
        argv = native.owned_rigctld_argv(RIGCTLD, 1, cat_port, 19200, reserve())
        with pytest.raises(native.NativeSpawnError, match='never answered'):
            native.spawn_owned_rigctld(argv, claim_fd=owned, device=cat_port, published=started.append)
        assert not running(started[0].pid) and native.end_bounded(started[0], .5)
    finally:
        claim.release(owned)
