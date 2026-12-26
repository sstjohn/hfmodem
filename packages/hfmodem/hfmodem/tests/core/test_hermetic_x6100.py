# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The X6100 fake uses the guarded Hamlib launch grammar without new endpoints."""
import importlib.util
from pathlib import Path

import pytest

from hfmodem.core import native
from hfmodem.tests import hermetic


class Refused(Exception):
    pass


@pytest.fixture
def grammar():
    # A separate parser instance leaves the active session guard intact.
    path = Path(hermetic.__file__).with_name('hermetic_py') / 'hermetic_guard.py'
    spec = importlib.util.spec_from_file_location('x6100_guard_grammar', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def refuse(message):
        raise Refused(message)
    module.trip = refuse
    module._owned_ports.add(43123)
    return module


def test_exact_x6100_settings_are_admitted_with_owned_port(grammar, tmp_path):
    endpoint = tmp_path / 'cat3'
    endpoint.touch()
    argv = native.x6100_rigctld_argv('rigctld', str(endpoint), 19200, 43123)
    assert grammar._hamlib_endpoints(argv, daemon=True) == 43123


def test_no_handshake_is_admitted(grammar, tmp_path):
    argv = native.x6100_rigctld_argv('rigctld', str(tmp_path / 'cat3'), 19200, 43123)
    argv[7] += ',serial_handshake=None'
    assert grammar._hamlib_endpoints(argv, daemon=True) == 43123


@pytest.mark.parametrize('bad', ['write_delay=1', 'timeout=0', 'retry=1',
    'timeout_retry=1', 'rts_state=ON', 'dtr_state=ON', 'ptt_pathname=/dev/radio3',
    'serial_handshake=Hardware', 'serial_handshake=XONXOFF', 'serial_handshake=none', 'serial_handshake=None1'])
def test_other_configuration_values_remain_refused(grammar, tmp_path, bad):
    argv = native.x6100_rigctld_argv('rigctld', str(tmp_path / 'cat3'), 19200, 43123)
    argv[7] += ',' + bad
    with pytest.raises(Refused, match='config refused'):
        grammar._hamlib_endpoints(argv, daemon=True)


@pytest.mark.parametrize('host,port', [('0.0.0.0', 43123), ('127.0.0.1', 4532),
                                     ('127.0.0.1', 43124)])
def test_loopback_and_owned_port_checks_remain_required(grammar, tmp_path, host, port):
    argv = native.x6100_rigctld_argv('rigctld', str(tmp_path / 'cat3'), 19200, port)
    argv[9] = host
    with pytest.raises(Refused):
        grammar._hamlib_endpoints(argv, daemon=True)
