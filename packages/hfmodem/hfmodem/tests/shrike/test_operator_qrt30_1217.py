# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import os
import signal
import sys
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from hfmodem.core import goodbye
from hfmodem.shrike import onair
from hfmodem.shrike.operator_qrt import OperatorQrt, QrtExpired, QrtStop, flight_interrupt
from hfmodem.tests.shrike import test_graceful_stop as local


def tx_clock():
    live = SimpleNamespace(pos=0, sample_now=lambda: live.pos)
    return SimpleNamespace(live=live, settle=.04)


@pytest.mark.parametrize('ending', ['normal', 'exception', 'interrupt', 'teardown-interrupt'])
def test_ctrl_g_cbreak_keeps_isig_and_restores_terminal(ending, capsys, monkeypatch):
    import pty
    import termios
    master, slave = pty.openpty()
    tx = tx_clock()
    before = termios.tcgetattr(slave)
    previous = signal.getsignal(signal.SIGUSR2)
    try:
        with os.fdopen(os.dup(slave)) as stdin:
            try:
                with flight_interrupt(tx, 'W9SSJ', stdin=stdin):
                    during = termios.tcgetattr(slave)
                    assert during[3] & termios.ISIG
                    assert not during[3] & (termios.ICANON | termios.ECHO)
                    os.write(master, b'\x07')
                    end = time.monotonic() + 2
                    while not tx._operator_qrt.requested and time.monotonic() < end:
                        time.sleep(.005)
                    assert tx._operator_qrt.requested
                    first = tx._operator_qrt.wall
                    os.write(master, b'\x07' * 20)
                    time.sleep(.08)
                    assert tx._operator_qrt.wall == first
                    if ending == 'exception':
                        raise ValueError('test exit')
                    if ending == 'interrupt':
                        os.kill(os.getpid(), signal.SIGINT)
                    if ending == 'teardown-interrupt':
                        reader = next(t for t in threading.enumerate() if t.name == 'operator-qrt-input')
                        monkeypatch.setattr(reader, 'join', lambda *_: os.kill(os.getpid(), signal.SIGINT))
            except (ValueError, KeyboardInterrupt):
                assert ending != 'normal'
        restored = termios.tcgetattr(slave)
        # Darwin marks pending input for retyping when ICANON is restored.
        restored[3] &= ~getattr(termios, 'PENDIN', 0)
        before[3] &= ~getattr(termios, 'PENDIN', 0)
        assert restored == before
        assert signal.getsignal(signal.SIGUSR2) == previous
        end = time.monotonic()+1
        while any(t.name == 'operator-qrt-input' for t in threading.enumerate()) and time.monotonic() < end:
            time.sleep(.005)
        assert not any(t.name == 'operator-qrt-input' for t in threading.enumerate())
        out = capsys.readouterr().out
        assert out.count('Ctrl-G: close the link cleanly (30 s max)') == 1
        assert out.count('Closing the link. This can take up to 30 s. Ctrl-C stops at once.') == 1
        assert out.count('Still closing the link, up to 30 s left. Ctrl-C stops at once.') == 1
    finally:
        os.close(master)
        os.close(slave)


@pytest.mark.parametrize('clock_kind', ['sample', 'wall'])
def test_limit_uses_request_time_and_reserves_identification(clock_kind):
    tx, wall = tx_clock(), [10.]
    qrt = OperatorQrt(tx, 'W9SSJ', clock=lambda: wall[0])
    qrt.request(watchdog=False)
    if clock_kind == 'sample':
        tx.live.pos = round(qrt.protocol_s * onair.FS) + 1
    else:
        wall[0] += qrt.protocol_s + .001
    with pytest.raises(QrtStop):
        qrt.check()
    qrt.phase = 'identification'
    qrt.check(identification=True)
    with pytest.raises(QrtExpired):
        qrt.check(end=round((30 - qrt.cleanup_s) * onair.FS), identification=True)


@pytest.mark.parametrize('confirmed', [False, True])
def test_only_one_operator_verdict(confirmed, capsys):
    qrt = OperatorQrt(tx_clock(), 'W9SSJ')
    qrt.request(watchdog=False)
    qrt.confirmed = confirmed
    qrt.report()
    qrt.report()
    assert capsys.readouterr().out.splitlines() == [
        'closed cleanly' if confirmed else 'QRT not confirmed in 30 s; stopped locally']


@pytest.mark.usefixtures('stop_handler')
@pytest.mark.parametrize('confirmed', [False, True])
@pytest.mark.parametrize('skipped', [False, True])
def test_signal_flight_identifies_then_keys_nothing(tmp_path, monkeypatch, capsys, confirmed, skipped):
    from hfmodem.shrike import pactor1
    from hfmodem.tests.shrike.test_armdefaults import BASE
    from hfmodem.tests.shrike.test_grid import _Rig
    from hfmodem.tests.shrike.test_identify import Clock
    from hfmodem.tests.kestrel.test_station_id import _decode
    clock, rig, current, events = Clock(), _Rig(), {}, []
    requested = []
    shifted = []
    emit = onair.RadioTx._tx
    regrid, tick = onair._regrid, onair.PtcHost.tick

    def delayed_slot(live, raster, tx, *args, **kwargs):
        result = regrid(live, raster, tx, *args, **kwargs)
        if skipped and requested and not shifted:
            slot = raster.next_slot(raster.next_slot(result[0]))
            tx.aim(raster, slot)
            shifted.append(slot)
            return slot, *result[1:]
        return result

    def present_opportunity(host, **kwargs):
        if requested and kwargs.get('elapsed_ticks') is not None:
            assert kwargs['elapsed_ticks'] == 1
        return tick(host, **kwargs)

    def transmit(tx, audio, what, *args, **kwargs):
        current.update(tx=tx, what=what)
        return emit(tx, audio, what, *args, **kwargs)

    def key(on):
        rig.edges.append(on)
        if on:
            events.append((clock.sample_now(), current['what']))
        if (on and current['tx'].host.arq.state == onair.State.CONNECTED
                and not requested):
            requested.append(clock.sample_now())
            os.kill(os.getpid(), signal.SIGUSR2)
        return True

    def peer(clock, end):
        arq = current['tx'].host.arq
        if current['what'].startswith('ID '):
            return
        if not confirmed and arq._inflight is not None and arq._inflight.status & 0x80:
            return
        cs = (pactor1.CS_SPEED if arq.state == onair.State.CONNECTING else
              current['tx'].host._p1_tx.expected(arq._inflight.seq))
        wave = onair._trim_silence(pactor1.control_signal(cs))
        at = end + round(.095 * onair.FS)
        clock.audio[at:at+len(wave)] = wave

    clock.peer = peer
    monkeypatch.setattr(rig, 'ptt', key)
    monkeypatch.setattr(onair.ota, 'Rig', lambda *a, **kw: rig)
    monkeypatch.setattr(onair.ota, 'find_rigctl', lambda *_a: 'fixture-rigctl')
    monkeypatch.setattr(onair.ota, 'ptt_device', lambda *a, **kw: None)
    monkeypatch.setattr(onair, 'find_device', lambda *a, **kw: 0)
    monkeypatch.setattr(onair, '_LiveInput', lambda *a, **kw: clock)
    monkeypatch.setattr(onair, '_save_capture_async', lambda *a, **kw: None)
    monkeypatch.setattr(onair.RadioTx, '_tx', transmit)
    monkeypatch.setattr(onair, '_regrid', delayed_slot)
    monkeypatch.setattr(onair.PtcHost, 'tick', present_opportunity)
    monkeypatch.setattr(sys, 'argv', BASE + [
        '--transmit', '--serial', os.devnull, '--dial', '7100000',
        '--outdir', str(tmp_path / 'capture'), '--pactor1-only',
        '--hold', '30', '--max-cycles', '10', '--max-key', '20', '--cwid-optional'])
    status = onair.main_refusing()
    assert requested and clock.closed
    assert bool(shifted) == skipped
    assert any(' QRT' in label for _, label in events)
    assert status == (0 if confirmed else 3)
    assert events[-1][1] == 'ID W9SSJ'
    assert _decode(clock.sent[-1], onair.cwid.WPM) == 'W9SSJ'
    assert clock.pos-requested[0] <= 30 * onair.FS
    log = capsys.readouterr().out
    verdict = 'closed cleanly' if confirmed else 'QRT not confirmed in 30 s; stopped locally'
    assert log.count(verdict) == 1


stop_handler = local.stop_handler


@pytest.mark.parametrize('mode', ['key', 'wedged', 'outer', 'exit'])
def test_child_inherits_tty_and_watchdog_restores_even_a_wedged_driver(tmp_path, mode):
    import pty
    import termios
    script = tmp_path / 'flight.py'
    script.write_text('''import contextlib, signal, sys, time
from types import SimpleNamespace
from hfmodem.shrike.operator_qrt import flight_interrupt, flight_lifetime, OperatorQrt
tx = SimpleNamespace(settle=0., live=SimpleNamespace(pos=0, sample_now=lambda: 0))
OperatorQrt.seconds, OperatorQrt.cleanup_s = .5, .1
if sys.argv[1] == 'outer':
    @flight_lifetime
    def flight(args):
        qrt = args._operator_qrt_state = args._operator_interrupts.enter_context(flight_interrupt(tx, 'W9SSJ'))
        qrt.protocol_s = .1
        qrt.request()
        qrt.phase = 'cleanup'
        print('READY', flush=True)
        try:
            return 0
        finally:
            time.sleep(2)
    sys.exit(flight(SimpleNamespace()))
with flight_interrupt(tx, 'W9SSJ'):
    qrt = tx._operator_qrt
    qrt.protocol_s = .1
    print('READY', flush=True)
    if sys.argv[1] == 'wedged':
        qrt.request()
        while True:
            try:
                time.sleep(.02)
            except BaseException:
                pass
    elif sys.argv[1] == 'exit':
        import threading
        qrt.request()
        qrt.phase = 'cleanup'
        reader = next(t for t in threading.enumerate() if t.name == 'operator-qrt-input')
        reader.join = lambda *args: time.sleep(2)
    else:
        while not qrt.requested:
            time.sleep(.005)
''')
    master, slave = pty.openpty()
    before = termios.tcgetattr(slave)
    process = subprocess.Popen([sys.executable, str(script), mode], stdin=slave,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        assert process.stdout.readline().strip() == 'Ctrl-G: close the link cleanly (0.5 s max). Ctrl-C: unkey and stop now'
        assert process.stdout.readline().strip() == 'READY'
        start = time.monotonic()
        if mode == 'key':
            os.write(master, b'\x07')
        stdout, stderr = process.communicate(timeout=3)
        assert process.returncode in ((0,) if mode == 'key' else (1, goodbye.STUCK)), stderr
        assert time.monotonic()-start < 1.5
        restored = termios.tcgetattr(slave)
        restored[3] &= ~getattr(termios, 'PENDIN', 0)
        before[3] &= ~getattr(termios, 'PENDIN', 0)
        assert restored == before
        if mode != 'key':
            assert time.monotonic()-start <= .5
            assert stdout.count('QRT not confirmed in 30 s; stopped locally') == 1
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        os.close(master)
        os.close(slave)
