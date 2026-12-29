# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A quiet process cannot key: each primitive that keys, or opens what keys, called directly."""
import ast
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import hfmodem
from hfmodem.core import audio, audio_io, posix, ptt, quiet, x6100_pc
from hfmodem.core.cat import RigctldCat, SerialTransport, YaesuCat
from hfmodem.core.rig import RigError
from hfmodem.core.rigs import RIGS

REFUSED = quiet.REFUSED


@pytest.fixture(autouse=True)
def hushed(monkeypatch):
    monkeypatch.setattr(quiet, '_on', True)
    monkeypatch.setenv(quiet.ENV, '1')


@pytest.fixture
def untouched(monkeypatch):
    """Any open or ioctl of a device fails the test."""
    def touched(*args, **kw):
        raise AssertionError(f'touched a device: {args}')
    monkeypatch.setattr(ptt, 'os', SimpleNamespace(**{**vars(os), 'open': touched}))
    monkeypatch.setattr(ptt, 'fcntl', SimpleNamespace(ioctl=touched))
    monkeypatch.setattr(ptt.serialline, 'open_port', touched)


def test_the_ptt_port_never_opens_and_the_line_never_rises(untouched):
    line = ptt.RtsPtt('/dev/null')
    for opens in (line.open, line._open_windows, lambda: line._open_windows(cleanup=True)):
        with pytest.raises(ptt.PttError, match=REFUSED):
            opens()
    line._fd = 99       # as if something had opened it before
    with pytest.raises(ptt.PttError, match=REFUSED):
        line.assert_(True)
    with pytest.raises(ptt.PttError, match=REFUSED):
        line._set(99, 1)


def test_the_last_resort_unkey_leaves_the_port_alone(untouched):
    said = []
    assert ptt.drop_rts('/dev/null', said.append) is False
    assert ptt.drop_unheld_line('/dev/null', said.append) is False
    assert all(REFUSED in line for line in said) and said


def test_the_windows_key_window_refuses():
    for key in (lambda: posix.submit_native_key(lambda: None), lambda: posix.key_line(1, 2),
                lambda: posix.key_socket(None, b'')):
        with pytest.raises(OSError, match=REFUSED):
            key()


def test_no_output_stream_opens(monkeypatch):
    def opened(*args, **kw):
        raise AssertionError('opened an output stream')
    sd = SimpleNamespace(OutputStream=opened, Stream=opened, InputStream=lambda **kw: 'capture',
                         query_devices=lambda *a: dict(max_output_channels=2, name='card'))
    monkeypatch.setitem(sys.modules, 'sounddevice', sd)
    with pytest.raises(quiet.QuietSession, match=REFUSED):
        audio.play_drained(np.zeros(480, np.float32), 48000, 1)
    with pytest.raises(quiet.QuietSession, match=REFUSED):
        audio.hold_output(48000, 1, 1)
    with pytest.raises(quiet.QuietSession, match=REFUSED):
        audio_io.open_stream(sd, None, None, duplex=True)
    assert audio_io.open_stream(sd, None, None, duplex=False) == ('capture', False)


@pytest.mark.parametrize('command', ['TX1;', 'TX2;', 'MX1;', 'AC001;', 'AC002;', 'VX1;', 'PB01;', 'KY1TEST;', 'KP;',
                                     'FA014105000;TX1;', 'EX0101041;', 'TX1', '\nTX1;'])
def test_the_serial_cat_sends_nothing_that_keys(monkeypatch, command):
    sent = []
    monkeypatch.setattr('hfmodem.core.cat.serialline.write', lambda *a: sent.append(a))
    cat = YaesuCat('/dev/null', 'ftdx10')
    with pytest.raises(RigError, match=REFUSED):
        cat._write(command, 1e9)
    assert not sent


@pytest.mark.parametrize('line', ['T 1', 'T 2', 'T 3', '\\set_ptt 1', 'T 1 ', 'G TUNE', 'U VOX 1', 'U TUNER 1',
                                  '\\set_func VOX 1', '\\send_morse CQ', 'b CQ', '\\send_voice_mem 1', 'L VOXGAIN 1',
                                  '\\send_raw 0 TX1;', '\\send_raw ; TX;', '\\send_cmd TX1;', '\\send_raw 0 MX1;',
                                  'f\nT 1', 'f\n', 'C 1000', '\\set_conf ptt_type=RTS'])
def test_rigctld_is_sent_nothing_that_keys(line):
    sent = []
    sock = SimpleNamespace(settimeout=lambda s: None, sendall=sent.append)
    with pytest.raises(RigError, match=REFUSED):
        RigctldCat()._wire(sock, line, 1e12)
    assert not sent


def test_what_a_retune_needs_still_goes():
    from hfmodem.core.ftdx10 import filter_commands
    for command in ('AI0;', 'FA;', 'FA014105000;', 'MD0C;', 'MD0;', 'NA00;', 'SH0;', 'PC;', 'PC040;', 'TX;', 'TX0;',
                    'TX0;TX;', 'ID;', 'VS;', 'IS0;', 'RF0;', *filter_commands()):
        quiet.check_serial(command)
    for line in ('f', 'F 14105000', 'm', 'M PKTUSB 3000', 'M PKTUSB 0', 't', 'T 0', 'l RFPOWER', 'L RFPOWER 0.05',
                 'L RFPOWER 1e-05', '\\power2mW 1.0 14105000 PKTUSB', '\\dump_caps', '\\set_cache 0', '\\get_conf ptt_type', '\\send_raw ; RF0;',
                 *('\\send_raw 0 ' + command for command in filter_commands())):
        quiet.check_rigctld(line)


def test_every_command_the_rig_profiles_name_for_reading_goes():
    for profile in RIGS.values():
        for prefix in ('FA', 'SH0', 'NA0', 'PC', 'AC'):
            quiet.check_serial(prefix + ';')
        for item in profile.get('readback', {}).get('menu_items', ()):
            quiet.check_serial(f'EX{item};')


def test_a_cat_port_whose_lines_are_held_high_is_opened_with_both_low(monkeypatch):
    opened = {}

    def open_port(create, port, **options):
        opened.update(options)
        raise OSError('stop here')
    monkeypatch.setattr('hfmodem.core.cat.serialline.open_port', open_port)
    monkeypatch.setattr('hfmodem.core.cat.claim', SimpleNamespace(), raising=False)
    cat = YaesuCat('/dev/null', 'ft891', serial_factory=lambda **kw: None)
    cat.profile.update(cat_rts=True, cat_dtr=True)
    cat._run(1e12)
    assert opened['rts'] is False and opened['dtr'] is False
    with pytest.raises(RigError, match=REFUSED):
        SerialTransport._raise_lines(cat, ['rts'], 1e12)


def test_the_cat_helper_and_its_line_refuse_a_key():
    receipts = []
    engine = x6100_pc.Scheduler(receipts.append)
    with pytest.raises(ValueError, match=REFUSED):
        engine.request(dict(op='key', generation=0, on=True))
    assert not engine.keys and not receipts
    with pytest.raises(ValueError, match=REFUSED):
        x6100_pc._ordinary_line('U VOX 1')
    line = x6100_pc.CatKeyingLine(SimpleNamespace(endpoint='/dev/null'))
    with pytest.raises(ptt.PttError, match=REFUSED):
        line.submit(True, 0)


@pytest.mark.skipif(os.name == 'nt', reason='the I2C keying register is on the radio itself')
def test_the_keying_register_is_not_opened_or_written():
    from hfmodem.core import x6100_base
    with pytest.raises(ptt.PttError, match=REFUSED):
        x6100_base.I2cBus('/dev/null')
    written = []
    register = x6100_base.Register12(0, SimpleNamespace(write=written.append))
    with pytest.raises(ptt.PttError, match=REFUSED):
        register.write(True)
    assert not written
    assert x6100_base.Register12(0, None).write(False) is False


def test_the_hosts_own_rig_client_refuses_a_key(monkeypatch):
    from hfhost import rig
    client = rig.Rig(host='127.0.0.1', port=1)
    monkeypatch.setattr(client, '_connect', lambda: pytest.fail('connected'))
    for command in ('T 1', '+T 1', '\\set_ptt 3'):
        with pytest.raises(rig.RigError, match=REFUSED):
            client._command(command)


def test_a_child_process_is_quiet_from_its_start():
    code = 'from hfmodem.core import quiet, ptt\nassert quiet.on()\nptt.RtsPtt("/dev/null").open()'
    ran = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=60)
    assert ran.returncode == 1 and REFUSED in ran.stderr


def test_every_place_that_opens_an_output_or_raises_a_line_asks_first():
    """The primitives above are all there are: any other in the package has to ask too."""
    root = Path(hfmodem.__file__).parent
    found = {}
    for path in root.rglob('*.py'):
        if 'tests' in path.parts or not any(word in (text := path.read_text(encoding='utf-8')) for word in (
                'OutputStream(', 'sd.Stream', 'sd.play(', 'TIOCMBIS', 'I2C_RDWR')):
            continue
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.FunctionDef):
                source = ast.unparse(node)
                if any(word in source for word in ('sd.OutputStream(', 'sd.RawOutputStream(', 'sd.Stream', 'sd.play(',
                                                   'termios.TIOCMBIS')):
                    found[f'{path.relative_to(root).as_posix()}:{node.name}'] = 'quiet.check(' in source
    assert set(found) >= {'core/audio.py:play_drained', 'core/audio.py:hold_output', 'core/audio_io.py:open_stream',
                          'core/ptt.py:_set'}
    assert all(found.values()), [place for place, asks in found.items() if not asks]


@pytest.mark.parametrize('device', ['cat', 'vox', '/dev/null'])
def test_no_keyer_is_built(untouched, monkeypatch, device):
    from hfmodem.core import generic_cat, keying
    monkeypatch.setattr(generic_cat.GenericCat, 'open', lambda self: pytest.fail('started the CAT helper'))
    with pytest.raises(ptt.PttError, match=REFUSED):
        keying.keyer(device, print)


def test_no_cat_driver_that_keys_is_built():
    from hfmodem.core import keying
    with pytest.raises(ptt.PttError, match=REFUSED):
        keying.station_cat(print)


def test_vox_passes_no_audio(monkeypatch):
    from hfmodem.core import vox
    monkeypatch.setattr(vox, '_key', None)
    vox.shut()
    with pytest.raises(ptt.PttError, match=REFUSED):
        vox._key.assert_(True)
    block = np.ones((64, 2), np.float32)
    vox.shape(block)
    assert not block.any() and vox.lead(48000) is None
