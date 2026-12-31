# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from hfmodem.core.ftdx10 import normal, read_filters
from hfmodem.core.rigs import RIGS


def test_profile_defaults_and_configurable_cat_fields():
    assert RIGS['ftdx10']['rx_width_hz'] == 4000
    assert RIGS['ftdx10']['roofing_hz'] == 12000
    assert RIGS['ftdx10']['if_shift_hz'] == 500
    from hfmodem.core.rxwidth import Filter, listening
    profile = RIGS['ftdx10']
    assert list(listening(profile).registers(profile)) == [
        ('RF0', '1', '6'), ('NA0', '0', '0'), ('SH0', '021', '021'), ('IS0', '0+0500', '0+0500')]
    assert list(Filter(3000, -250, 3000).registers(profile)) == [
        ('RF0', '2', '7'), ('NA0', '0', '0'), ('SH0', '018', '018'), ('IS0', '0-0250', '0-0250')]


def test_the_if_shift_reads_from_the_rigs_own_answer():
    from hfmodem.core.ftdx10 import read_shift

    assert read_shift('Reply: IS00+0500;') == 500
    assert read_shift('IS00-0120;') == -120
    assert read_shift('send_cmd: IS00+0500;\nRPRT 0') is None
    assert read_shift('IS00+0500; IS00+0000;') is None


def test_a_profile_that_owns_its_width_asks_hamlib_for_no_passband_change():
    from hfmodem.core.rigs import mode_passband

    assert mode_passband(RIGS['ftdx10'], 3000) == -1
    assert mode_passband(RIGS['ft891'], 3000) == 3000


def test_set_values_are_not_readback_evidence():
    assert read_filters('SH0021; RF01;') == (4000, None)
    assert read_filters('SH0021; SH0018; RF06; RF09;') == (None, None)


def test_ssb_only_index_is_unverified_in_data():
    assert read_filters('SH0023; RF06;') == (None, 12000)


def frequency(reply):
    from hfmodem.core.ftdx10 import daemon_exchange
    value = daemon_exchange(lambda _: reply)([], ['FA'])['FA']
    return str(int(value)) if value else ''


def test_frequency_echo_and_vfo_b_reply_are_not_dial_evidence():
    reply = ('send_cmd: FA007101500;\nRPRT 0\n'
             'send_cmd: FA;\nReply: FB007101500;\nRPRT 0')
    assert frequency(reply) == ''
    assert frequency(reply.replace('FB007101500;', 'FA007101500;')) == '7101500'
    assert frequency(reply.replace('RPRT 0', 'RPRT -6', 1)) == ''


def test_frequency_is_required_before_serial_level_readings():
    from types import SimpleNamespace
    from hfmodem.core.ftdx10 import native_exchange

    failed = SimpleNamespace(stdout='error = dial failed\n0\n0\nSH0021;\nRF06;\nVFOA\nMD0C;', stderr='', returncode=1)
    assert native_exchange(lambda *args: failed)([], ['FA']) == {'FA': None}


# Hamlib rigctld's own answer to `+\\send_cmd MD0; SH0; RF0; IS0;` then `q`, byte for byte
# (rigctl_parse.c): each query's answer ends in a NUL, and q has an RPRT 0 of its own.
READBACK = ('send_cmd: MD0;\nReply: MD0C;\0RPRT 0\nsend_cmd: SH0;\nReply: SH0021;\0RPRT 0\n'
            'send_cmd: RF0;\nReply: RF06;\0RPRT 0\nsend_cmd: IS0;\nReply: IS00+0500;\0RPRT 0\n'
            'RPRT 0\n')


def test_rigctlds_readback_verifies_mode_and_filters():
    from hfmodem.core.ftdx10 import daemon_exchange
    assert daemon_exchange(lambda _: READBACK)([], ['MD0', 'RF0', 'SH0', 'IS0']) == dict(
        MD0='C', RF0='6', SH0='021', IS0='0+0500')


def test_the_quits_status_is_not_part_of_the_last_answer():
    from hfmodem.core.ftdx10 import daemon_part

    assert daemon_part(normal(READBACK), 'send_cmd: IS0;') == (
        'send_cmd: IS0;\nReply: IS00+0500;\nRPRT 0')
    assert daemon_part('get_vfo:\nVFO: VFOA\nRPRT 0\nRPRT 0\n', 'get_vfo:') == (
        'get_vfo:\nVFO: VFOA\nRPRT 0')


def test_mode_set_status_and_other_receiver_are_never_mode_evidence():
    from hfmodem.core.ftdx10 import daemon_exchange

    for value, expected in [('MD1C;', None), ('', None), ('MD02;', '2')]:
        exchange = daemon_exchange(lambda _: READBACK.replace('MD0C;', value))
        assert exchange([], ['MD0']) == {'MD0': expected}


def test_serial_readback_reads_the_one_shot_answers():
    from types import SimpleNamespace
    from hfmodem.core.ftdx10 import native_exchange

    result = SimpleNamespace(stdout='MD0C;\nSH0018;\nRF07;\nIS00+0000;\n', stderr='', returncode=0)
    read = native_exchange(lambda *args: result)
    assert read([], ['MD0', 'RF0', 'SH0', 'IS0']) == dict(MD0='C', RF0='7', SH0='018', IS0='0+0000')
    result.stdout = 'SH0021;\nRF06;\nIS00+0500;\n'
    assert read([], ['MD0', 'RF0', 'SH0', 'IS0']) == dict(MD0=None, RF0='6', SH0='021', IS0='0+0500')


def test_nul_terminated_daemon_replies_read_as_the_plain_form():
    # Debian's Hamlib on shackbook, 2026-10-10: the dial read back as nothing.
    reply = ('send_cmd: FA003589500;\nReply: RPRT 0\n'
             'send_cmd: FA;\nReply: FA003589500;\0RPRT 0\n')
    assert frequency(reply.replace('\0', '')) == ''
    assert frequency(normal(reply)) == '3589500'


def test_only_the_final_dial_query_can_verify_frequency():
    reply = ('send_raw: 0 FA007101500;\nReply: FA007101500;\nRPRT 0\n'
             'send_cmd: FA;\nReply: FA007102000;\nRPRT 0')
    assert frequency(reply) == '7102000'
    assert not frequency(reply.replace('FA007102000;', ''))
    assert not frequency(reply.replace('RPRT 0', 'RPRT -6', 1))


def test_hamlib_tunes_without_waiting_for_silent_setters():
    import os
    import shutil
    import socket
    import subprocess
    import time
    from contextlib import closing

    import pytest

    from hfmodem.core import ftdx10, native
    from hfmodem.tests import hermetic
    from hfmodem.tests.core.fakeyaesu import FakeYaesu

    ctl, daemon = shutil.which('rigctl'), shutil.which('rigctld')
    if os.name != 'posix' or not ctl or not daemon:
        pytest.skip('needs Hamlib and pseudo-terminals')
    with socket.socket() as reservation:
        reservation.bind(('127.0.0.1', 0))
        port = reservation.getsockname()[1]
    hermetic.guard.own_port(port)

    def exchange(batch):
        with socket.create_connection(('127.0.0.1', port), timeout=8) as conn:
            conn.sendall(batch.encode())
            with conn.makefile('rb') as stream:
                return normal(stream.read().decode())

    for tcp in (False, True):
        with closing(FakeYaesu('ftdx10', replies={
                'AI;': 'AI0;', 'PS;': 'PS1;', 'EX030109;': 'EX0301091;', 'KS;': 'KS020;',
                'IF;': 'IF001007100000+000000C00000;', 'FB;': 'FB007100000;', 'BS05;': None,
                'MD0;': 'MD02;', 'RF0;': 'RF07;', 'SH0;': 'SH0018;'})) as radio:
            dial = 14108500
            if tcp:
                argv = native.owned_rigctld_argv(daemon, 1042, radio.port, 38400, port, 'ptt_type=None')
                with subprocess.Popen(argv) as child:
                    try:
                        deadline = time.monotonic() + 10
                        while True:
                            try:
                                exchange('q\n')
                                break
                            except ConnectionRefusedError:
                                assert child.poll() is None and time.monotonic() < deadline
                                time.sleep(.05)
                        start = time.monotonic()
                        got = ftdx10.setup(ftdx10.daemon_exchange(exchange), dial, strict=True)
                        elapsed = time.monotonic() - start
                    finally:
                        child.kill()
            else:
                def run(*words):
                    argv = [ctl, '-P', 'NONE', '-m', '1042', '-r', radio.port, '-s', '38400', *map(str, words)]
                    return subprocess.run(argv, timeout=12, capture_output=True, text=True)
                start = time.monotonic()
                got = ftdx10.setup(ftdx10.native_exchange(run), dial, strict=True)
                elapsed = time.monotonic() - start
            assert elapsed < 6, (elapsed, radio.log)
            assert got == dial and radio.replies['FA;'] == 'FA014108500;'
