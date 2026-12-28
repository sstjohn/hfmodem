# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import os
import queue
import subprocess
import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest

from hfmodem.core import claim, native, x6100_pc as pc
from hfmodem.core.cat import RigError
from hfmodem.tests.fake_x6100 import Relay


@pytest.fixture(autouse=True)
def receipts_only(monkeypatch):
    """Receipt accounting on any platform; test_windows_key_window owns the Windows key window."""
    monkeypatch.setattr(pc, 'posix', NS(
        require_key_window=lambda: None, submit_native_key=lambda submit, *args: submit(*args)))


class Clock:
    def __init__(self):
        self.now = 0.
    def __call__(self):
        return self.now
    def at(self, when):
        self.now = when


@pytest.fixture
def harness():
    clock, events, writes = Clock(), [], []
    scheduler = pc.Scheduler(events.append, clock=clock)
    def send(payload):
        writes.append(payload)
        return len(payload)
    return NS(clock=clock, events=events, writes=writes, scheduler=scheduler,
              write=lambda: scheduler.write(send))


def key(h, on, generation=1, **kw):
    h.scheduler.request(dict(op='key', on=on, generation=generation, **kw))


def outcome(h, generation=1, on=True):
    return h.scheduler.known[(generation, on, 0)]


def reply(h, on=True, code=0):
    h.scheduler.feed(f'set_ptt: {int(on)}\nRPRT {code}\n'.encode())


def test_receipt_wait_and_callbacks_are_terminal_and_reentrant():
    r = pc.Receipt(12, False)
    seen = []
    r.add_done_callback(lambda item: seen.append((item.state, item.wait(0))))
    assert not r.done and not r.wait(0)
    r.update('written', raw='daemon socket')
    assert seen == [] and not r.done
    r.update('negative', 'negative outcome', 'RPRT -1', 'unknown cause')
    r.update('accepted')
    r.add_done_callback(lambda item: seen.append((item.state, item.done)))
    assert seen == [('negative', True), ('negative', True)]
    assert r.raw == 'RPRT -1' and r.provenance == 'unknown cause'


def test_framing_fragments_partial_writes_and_daemon_evidence(harness):
    h = harness
    key(h, True)
    h.scheduler.write(lambda data: 2)
    assert outcome(h)['state'] == 'pending'
    h.write()
    assert b''.join(h.writes) == b' 1\n'
    assert outcome(h)['state'] == 'written'
    for part in (b'set_ptt: 1\r\n', b'RPR', b'T 0\r', b'\n'):
        h.scheduler.feed(part)
    assert outcome(h)['state'] == 'accepted'
    assert 'RF unknown' in outcome(h)['detail']
    assert h.scheduler.active is None


def test_one_ordinary_slot_and_key_order_no_backlog(harness):
    h = harness
    h.scheduler.request(dict(op='command', id=1, line='f'))
    h.write()
    h.scheduler.request(dict(op='command', id=2, line='m'))
    assert h.events[-1]['state'] == 'transport_error'
    key(h, True)
    assert h.events[-1] == dict(op='result', id=1, state='transport_error',
                                detail='ordinary CAT preempted by a key; reply discarded', raw='')
    key(h, False)
    key(h, True, 2)
    h.write()
    assert h.writes == [b'+f\n']
    assert outcome(h)['state'] == 'unknown'
    # The transport closes the read's socket; its reply never reaches this stream.
    assert h.scheduler.discard
    h.scheduler.discard = False
    h.write()
    assert h.writes[-1] == b'+T 0\n'
    reply(h, False)
    h.write()
    assert h.writes[-1] == b'+T 1\n'


def test_cancel_and_duplicate_never_send_on_or_repeated_off(harness):
    h = harness
    key(h, True)
    key(h, False)
    key(h, False)
    key(h, True)
    h.write()
    reply(h, False)
    h.write()
    assert h.writes == [b'+T 0\n']
    assert outcome(h)['state'] == 'unknown'


def test_unwritten_on_expires_from_submission_including_ipc_delay(harness):
    h = harness
    h.clock.at(1.24)
    key(h, True, submitted=0.)
    h.clock.at(1.25)
    h.write()
    assert h.writes == []
    assert outcome(h)['state'] == 'expired'


def test_partial_on_is_not_retried_and_off_follows_finished_frame(harness):
    h = harness
    key(h, True)
    h.scheduler.write(lambda data: 3)
    key(h, False)
    h.write()
    assert h.writes == [b'1\n']
    reply(h, True, -1)
    assert outcome(h)['provenance'] == 'cancellation-consistent; unknown cause'
    h.write()
    assert h.writes[-1] == b'+T 0\n'


@pytest.mark.parametrize('off_written', [False, True])
def test_off_pending_at_300ms_expires_at_three_seconds(harness, off_written):
    h = harness
    if not off_written:
        h.scheduler.request(dict(op='command', line='f', id=1))
        h.write()
    key(h, False)
    if off_written:
        h.write()
    h.clock.at(.3)
    h.scheduler.tick()
    assert outcome(h, on=False)['state'] == ('written' if off_written else 'pending')
    h.clock.at(2.999)
    h.scheduler.tick()
    assert outcome(h, on=False)['state'] in ('written', 'pending')
    h.clock.at(3.)
    h.scheduler.tick()
    assert outcome(h, on=False)['state'] == 'expired'
    key(h, False)
    h.clock.at(4.)
    h.scheduler.tick()
    assert h.writes.count(b'+T 0\n') == int(off_written)


@pytest.mark.parametrize('raw', [b'set_ptt: 1\nRPRT 0\nextra\n',
    b'get_freq:\nRPRT 0\n', b'RPRT 0\n', b'set_ptt: 0\nRPRT 0\n'])
def test_ambiguous_echo_old_or_combined_replies_are_unknown(harness, raw):
    h = harness
    key(h, True)
    h.write()
    h.scheduler.feed(raw)
    assert outcome(h)['state'] == 'unknown'
    assert h.scheduler.discard


def test_old_timed_out_connection_must_be_discarded_before_new_key(harness):
    h = harness
    key(h, True)
    h.write()
    h.clock.at(1.25)
    h.scheduler.tick()
    assert outcome(h)['state'] == 'unknown'
    key(h, False)
    key(h, True, 2)
    h.write()
    assert h.writes == [b'+T 1\n']
    h.scheduler.feed(b'set_ptt: 1\nRPRT 0\n')
    assert outcome(h, 2)['state'] == 'pending'
    # The transport closes the old socket; bytes on it cannot reach this stream.
    h.scheduler.discard = False
    h.write()
    reply(h, False)
    h.write()
    reply(h, True)
    assert outcome(h, 2)['state'] == 'accepted'
    assert h.writes == [b'+T 1\n', b'+T 0\n', b'+T 1\n']


def test_negative_is_unknown_cause_and_raw_daemon_evidence(harness):
    h = harness
    key(h, True)
    h.write()
    reply(h, True, -1)
    assert outcome(h)['state'] == 'negative'
    assert outcome(h)['provenance'] == 'unknown cause'
    assert outcome(h)['raw'] == 'set_ptt: 1\nRPRT -1\n'
    h.clock.at(.5)
    h.write()
    assert h.writes == [b'+T 1\n']


def test_next_generation_requires_old_off_and_rejects_stale_new_on(harness):
    h = harness
    key(h, True, 10)
    h.write()
    reply(h)
    key(h, True, 11)
    h.write()
    assert h.writes[-1] == b'+T 0\n'
    reply(h, False)
    h.write()
    reply(h)
    key(h, True, 9)
    h.write()
    assert h.events[-1]['generation'] == 9 and h.events[-1]['state'] == 'unknown'
    assert h.writes == [b'+T 1\n', b'+T 0\n', b'+T 1\n']


def test_independent_cap_and_eof_converge_on_one_off(harness):
    h = harness
    key(h, True, limit_s=2.)
    h.write()
    reply(h)
    h.clock.at(2.)
    h.scheduler.tick()
    h.scheduler.survive()
    h.scheduler.survive()
    h.write()
    reply(h, False)
    assert h.scheduler.finished
    assert h.writes == [b'+T 1\n', b'+T 0\n']
    assert [m['op'] for m in h.events].count('limit') == 1


def test_survivor_cancels_unwritten_on_and_keeps_retrying_missing_off(harness):
    h = harness
    key(h, True)
    h.scheduler.survive()
    h.write()
    assert h.writes == [b'+T 0\n']
    h.clock.at(3.)
    h.scheduler.tick()
    assert not h.scheduler.finished and outcome(h, on=False)['state'] == 'expired'
    for when in (3., 6., 9., 12.):
        h.scheduler.discard = False
        h.write()
        assert h.scheduler.active.submitted == when
        assert h.scheduler.active.message['attempt'] == int(when / 3.)
        h.clock.at(when + 3.)
        h.scheduler.tick()
        assert not h.scheduler.finished
        assert len(h.scheduler.known) <= 2
    h.scheduler.discard = False
    h.write()
    reply(h, False)
    assert h.scheduler.finished
    assert h.writes == [b'+T 0\n'] * 6


@pytest.mark.parametrize('line', ['T 1', 'T 0', 'f\nT 1', '\\unknown', '', ' ', 'F café', None])
def test_ordinary_channel_cannot_key_or_inject(harness, line):
    harness.scheduler.request(dict(op='command', id=1, line=line))
    assert harness.events[-1]['op'] == 'result'
    assert harness.events[-1]['id'] == 1 and harness.events[-1]['state'] == 'transport_error'
    assert not harness.scheduler.keys and harness.scheduler.ordinary is None
    assert not harness.scheduler.closing


@pytest.mark.parametrize('line,raw', [
    ('f', 'get_freq:\nFrequency: 7100000\n'),
    ('F 7100000', 'set_freq: 7100000\n'),
    ('m', 'get_mode:\nMode: PKTUSB\nPassband: 2800\n'),
    ('M PKTUSB 2800', 'set_mode: PKTUSB 2800\n'),
    ('l RFPOWER', 'get_level: RFPOWER\nLevel: 0.5\n'),
    ('L RFPOWER 0.5', 'set_level: RFPOWER 0.5\n'),
    ('u VOX', 'get_func: VOX\nStatus: 0\n'),
    ('U VOX 0', 'set_func: VOX 0\n'),
    ('\\dump_caps', 'dump_caps:\nModel name: Xiegu X6100\n'),
    ('\\get_conf ptt_type', 'get_conf: ptt_type\nptt_type=RIG\n')])
def test_full_ordinary_surface_without_status_polling(harness, line, raw):
    h = harness
    h.scheduler.request(dict(op='command', id=22, line=line))
    h.write()
    h.scheduler.feed((raw + 'RPRT 0\n').encode())
    assert h.events[-1]['state'] == 'accepted'
    assert h.events[-1]['id'] == 22
    assert h.writes == [('+' + line + '\n').encode()]


def test_relay_original_send_debt_and_permit_wait():
    clock = Clock()
    relay = Relay(clock)
    relay.gui()
    relay.submit(True)
    clock.at(.300)
    relay.tick()
    assert relay.pending is None and relay.late_owed == 2
    clock.at(.999)
    relay.tick()
    assert not relay.forwarded
    clock.at(1.000)
    relay.tick()
    assert relay.late_owed == 0 and not relay.forwarded
    clock.at(1.100)
    relay.tick()
    assert relay.forwarded == [(1.100, True)]


def test_late_frames_consume_debt_unrelated_addresses_do_not():
    clock = Clock()
    relay = Relay(clock)
    relay.gui()
    clock.at(.300)
    relay.tick()
    relay.frame(addressed=False)
    assert relay.late_owed == 2
    relay.frame()
    assert relay.late_owed == 1
    relay.frame()
    assert relay.late_owed == 0


@pytest.mark.parametrize('lease', [0, 2])
def test_off_lease_priority_has_delayed_ack_and_no_rf_inference(lease):
    clock = Clock()
    relay = Relay(clock, lease=lease)
    relay.tx = True
    relay.gui()
    relay.submit(False)
    assert relay.tx is (lease != 2)
    assert relay.replies == []
    clock.at(.3)
    relay.tick()
    assert relay.replies == []
    clock.at(1.)
    relay.tick()
    assert relay.forwarded == [(1., False)]
    assert relay.tx is False
    relay.frame()
    assert relay.replies == []  # echo alone does not accept
    relay.frame()
    assert relay.replies == [(False, 'FB')]


def test_no_lease_full_queue_off_has_no_reply_until_accounting_expires(harness):
    h = harness
    relay = Relay(h.clock, lease=0, capacity=1)
    relay.gui()
    relay.submit(True)
    relay.submit(False)
    key(h, False)
    h.write()
    for when in (.3, 1., 2.999):
        h.clock.at(when)
        relay.tick()
        h.scheduler.tick()
        assert not any(on is False for on, _ in relay.replies)
        assert outcome(h, on=False)['state'] == 'written'
    h.clock.at(3.)
    h.scheduler.tick()
    assert outcome(h, on=False)['state'] == 'expired'
    assert h.writes == [b'+T 0\n']


def test_relay_stop_refuses_without_inventing_a_cause():
    clock = Clock()
    relay = Relay(clock)
    relay.stopped = True
    relay.submit(True)
    assert relay.replies == [(True, 'FA')]
    assert relay.applied == []


def driver():
    cat = pc.X6100PcCat('/fake/cat3', warning=lambda msg: None)
    cat._helper = NS()
    return cat


def test_line_submission_returns_without_radio_wait_and_is_idempotent():
    cat = driver()
    line = cat.keying_line()
    r = line.submit(True, 7)
    assert r.state == 'pending'
    assert line.submit(True, 7) is r
    off = line.submit(False, 7)
    assert line.submit(False, 7) is off
    assert len(cat._outbox) == 2
    assert line.sense() is None and cat.ptt_state() is None
    assert cat.emergency_unkey() is None
    assert len(cat._outbox) == 2


def test_assert_only_raises_for_known_helper_loss():
    cat = driver()
    line = cat.keying_line()
    line.assert_(True)
    assert line.receipts[(1, True, 0)].state == 'pending'
    cat.failure = 'EOF'
    with pytest.raises(pc.PttError, match='EOF'):
        line.assert_(False)
    assert line.submit(False, 1).state == 'transport_error'


def test_old_receipts_never_change_current_cached_attribution():
    cat = driver()
    line = cat.keying_line()
    line.submit(True, 1)
    line.submit(False, 1)
    line.submit(True, 2)
    def accept(generation, on):
        cat._message(dict(op='receipt', generation=generation, on=on, state='accepted',
                          detail='daemon only', raw='RPRT 0', provenance='daemon evidence'))
    accept(1, True)
    accept(1, False)
    assert line.sense() is None
    accept(2, True)
    assert line.sense() is True
    line.submit(False, 2)
    accept(2, True)
    assert line.sense() is None
    accept(2, False)
    assert line.sense() is False


def test_release_waits_only_remaining_off_envelope(monkeypatch):
    cat = driver()
    line = cat.keying_line()
    line.submit(True, 3)
    off = line.submit(False, 3)
    line._off_at[3] = 10.
    monkeypatch.setattr(pc.time, 'monotonic', lambda: 12.5)
    waits = []
    def expire(done, deadline):
        waits.append(deadline - pc.time.monotonic())
        return False
    monkeypatch.setattr(pc, 'sleep_until', expire)
    line.release()
    assert waits == [.5, 3., 3.]
    assert off.state == 'expired'
    assert [line.receipts[3, False, i].state for i in range(3)] == ['expired'] * 3
    assert len(cat._outbox) == 4 and line.released_low is None


@pytest.mark.parametrize('alive,accepted', [(True, True), (True, False), (False, False)])
def test_survivor_recovery_daemon_or_exact_raw_off_after_verified_exit(monkeypatch, alive, accepted):
    calls = []
    daemon = NS(endpoint_port=1234)
    monkeypatch.setattr(native, 'owner_alive', lambda *a, **kw: alive)
    monkeypatch.setattr(pc, '_stop_child', lambda *a, **kw: calls.append('stop daemon') or True)
    monkeypatch.setattr(claim, 'settled_openers', lambda *a, **kw: calls.append('check port') or [])
    class Sock:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            calls.append('close socket')
    def connect(*args):
        calls.append('connect')
        if not accepted:
            raise OSError('unusable')
        return Sock()
    monkeypatch.setattr(pc.RigctldCat, '_wire', lambda self, sock, line, deadline: calls.append(line))
    ser = NS(close=lambda: calls.append('close serial'))
    def open_port(*args, **kw):
        calls.append(('serial', kw['rts'], kw['dtr']))
        return ser
    monkeypatch.setattr(pc.serialline, 'open_port', open_port)
    monkeypatch.setattr(pc.serialline, 'write', lambda ser, raw, deadline: calls.append(raw))
    pc.recover(daemon, '/fake/cat3', 19200, connect=connect, serial_factory=object())
    if accepted:
        assert calls == ['connect', 'T 0', 'close socket', 'stop daemon']
    else:
        checked = ['check port'] if os.name == 'posix' else []
        assert calls[-3 - len(checked):] == [*checked, ('serial', False, False), pc.RAW_OFF, 'close serial']
        assert calls.count(pc.RAW_OFF) == 1
        if alive:
            assert calls.index('stop daemon') < calls.index(('serial', False, False))
    assert pc.RAW_OFF == b'\xfe\xfe\xa4\xe0\x1c\x00\x00\xfd'


def test_recovery_never_reopens_beside_live_owner(monkeypatch):
    daemon = NS(endpoint_port=1234)
    monkeypatch.setattr(native, 'owner_alive', lambda *a, **kw: True)
    monkeypatch.setattr(pc, '_stop_child', lambda *a, **kw: False)
    monkeypatch.setattr(pc.serialline, 'open_port', lambda *a, **kw: pytest.fail('competitive open'))
    def broken(*args):
        raise OSError('unusable')
    with pytest.raises(RigError, match='exit unresolved'):
        pc.recover(daemon, '/fake/cat3', 19200, connect=broken)


@pytest.mark.posix_only('lsof finds other holders of the port; Windows opens a port for one holder')
def test_recovery_rejects_unrelated_serial_holder(monkeypatch):
    monkeypatch.setattr(claim, 'settled_openers', lambda *a, **kw: [NS(pid=123)])
    monkeypatch.setattr(pc.serialline, 'open_port', lambda *a, **kw: pytest.fail('competitive open'))
    with pytest.raises(RigError, match='still owned'):
        pc.recover(None, '/fake/cat3', 19200, serial_factory=object())


@pytest.fixture
def slow_lsof(monkeypatch, tmp_path):
    """lsof that takes `delay` seconds of a fake clock, honouring the timeout it is
    given as subprocess.run would; lsof's delay does not depend on the path."""
    endpoint = tmp_path / 'cat3'
    endpoint.touch()
    clock = Clock()
    test = NS(endpoint=str(endpoint), clock=clock, delay=None, open_delay=0., timeouts=[], calls=[])
    def run(argv, *args, timeout=None, **kw):
        if argv[0] != 'lsof':
            pytest.fail(f'unexpected subprocess {argv}')
        test.timeouts.append(timeout)
        clock.now += min(test.delay, timeout)
        if test.delay > timeout:
            raise subprocess.TimeoutExpired(argv, timeout)
        return subprocess.CompletedProcess(argv, 1, '', '')
    monkeypatch.setattr(claim.subprocess, 'run', run)
    monkeypatch.setattr(claim, 'time', NS(monotonic=clock, sleep=lambda s: pytest.fail('discovery retried')))
    def open_port(*args, **kw):
        test.calls.append(('serial', kw['write_timeout']))
        clock.now += test.open_delay
        return NS(close=lambda: test.calls.append('close serial'))
    def write(ser, raw, deadline):
        test.calls.append((raw, deadline - clock()))
    monkeypatch.setattr(pc.serialline, 'open_port', open_port)
    monkeypatch.setattr(pc.serialline, 'write', write)
    test.recover = lambda deadline, daemon=None, **kw: pc.recover(
        daemon, test.endpoint, 19200, serial_factory=object(), clock=clock, deadline=deadline, **kw)
    return test


@pytest.mark.posix_only('lsof finds other holders of the port; Windows opens a port for one holder')
def test_recovery_discovery_spends_the_budget_not_a_half_second_cap(slow_lsof):
    slow_lsof.delay = .75
    assert slow_lsof.recover(4.0) == 'one raw recovery OFF written; acceptance and RF unknown'
    assert slow_lsof.timeouts == [4.0 - pc.SERIAL_OFF_RESERVE_S]
    assert slow_lsof.calls == [('serial', pc.RAW_OFF_WRITE_S), (pc.RAW_OFF, pc.RAW_OFF_WRITE_S),
                               'close serial']


@pytest.mark.posix_only('lsof finds other holders of the port; Windows opens a port for one holder')
def test_recovery_discovery_never_spends_the_off_write_reserve(slow_lsof):
    slow_lsof.delay = 5.
    with pytest.raises(RigError, match='ownership unresolved.*serial reopen forbidden') as refused:
        slow_lsof.recover(1.5)
    assert isinstance(refused.value.__cause__, claim.ClaimError)
    assert slow_lsof.timeouts == [1.5 - pc.SERIAL_OFF_RESERVE_S] and slow_lsof.calls == []
    assert 1.5 - slow_lsof.clock() == pc.SERIAL_OFF_RESERVE_S


def test_recovery_off_write_keeps_its_window_after_a_late_open(slow_lsof):
    slow_lsof.delay, slow_lsof.open_delay = 0., 4.0 - .125
    assert slow_lsof.recover(4.0) == 'one raw recovery OFF written; acceptance and RF unknown'
    assert slow_lsof.calls == [('serial', pc.RAW_OFF_WRITE_S), (pc.RAW_OFF, pc.RAW_OFF_WRITE_S),
                               'close serial']


@pytest.mark.posix_only('lsof finds other holders of the port; Windows opens a port for one holder')
def test_recovery_after_a_hung_daemon_still_leaves_discovery_and_the_off(monkeypatch, slow_lsof):
    clock, steps = slow_lsof.clock, []
    def hung(self, sock, line, deadline):
        steps.append(('wire', deadline))
        clock.at(deadline)
        raise RigError('no reply')
    def stop(child, budget):
        steps.append(('stop', budget))
        clock.now += budget
        return True
    monkeypatch.setattr(native, 'owner_alive', lambda *a, **kw: True)
    monkeypatch.setattr(pc.RigctldCat, '_wire', hung)
    monkeypatch.setattr(pc, '_stop_child', stop)
    slow_lsof.delay = pc.DISCOVERY_MIN_S - .125
    result = slow_lsof.recover(4.0, NS(endpoint_port=1234), connect=lambda *a: nullcontext(object()))
    assert result == 'one raw recovery OFF written; acceptance and RF unknown'
    wire_cap = 4.0 - pc.DAEMON_STOP_S - pc.DISCOVERY_MIN_S - pc.SERIAL_OFF_RESERVE_S
    assert steps == [('wire', wire_cap), ('stop', pc.DAEMON_STOP_S)]
    assert slow_lsof.timeouts == [pc.DISCOVERY_MIN_S]
    assert slow_lsof.calls == [('serial', pc.RAW_OFF_WRITE_S), (pc.RAW_OFF, pc.RAW_OFF_WRITE_S),
                               'close serial']


def test_recovery_without_room_for_discovery_and_off_refuses_before_lsof(slow_lsof):
    """Only a caller deadline with no room for discovery beside the OFF reserve
    refuses outright; any room at all gets a discovery attempt."""
    slow_lsof.delay = 0.
    with pytest.raises(RigError, match='recovery budget exhausted'):
        slow_lsof.recover(pc.SERIAL_OFF_RESERVE_S - .25)
    assert slow_lsof.timeouts == [] and slow_lsof.calls == []


@pytest.mark.parametrize('failure', [None, 'daemon exited'])
@pytest.mark.parametrize('cleanup', ['raises', 'returns'])
def test_open_failure_survives_its_cleanup(monkeypatch, tmp_path, failure, cleanup):
    cat = pc.X6100PcCat('/fake/cat3', warning=lambda msg: None, daemon_port=40123)
    pipe = open(tmp_path / 'helper', 'w+b')
    helper = NS(stdin=pipe, stdout=pipe, stderr=pipe, wait_gone=lambda timeout: False)
    monkeypatch.setattr(claim, 'inherited', lambda fd: None)
    monkeypatch.setattr(pc.executables, 'executable_path', lambda name: '/fake/rigctld')
    monkeypatch.setattr(native, 'spawn_control_helper', lambda *a, **kw: helper)
    monkeypatch.setattr(cat, '_pump', lambda: None)
    monkeypatch.setattr(cat, '_dispatch_messages', lambda messages: None)
    def ready(timeout):
        cat.failure = failure
        return failure is not None
    monkeypatch.setattr(cat._ready, 'wait', ready)
    lsof = claim.ClaimError('device discovery unavailable: lsof timed out')
    def fatal_cleanup():
        if cleanup == 'raises':
            raise lsof
        return 'one raw recovery OFF written; acceptance and RF unknown'
    monkeypatch.setattr(cat, 'fatal_cleanup', fatal_cleanup)
    try:
        with pytest.raises(RigError) as refused:
            cat.open()
    finally:
        pipe.close()
    message = str(refused.value)
    assert message.startswith(f'X6100 helper did not open: {failure or "deadline"}; recovery: ')
    if cleanup == 'raises':
        assert message.endswith(str(lsof)) and refused.value.__cause__ is lsof
    else:
        assert message.endswith('X6100 helper failed to close; one raw recovery OFF written; '
                                'acceptance and RF unknown')
        assert isinstance(refused.value.__cause__, RigError)


def test_wedged_helper_must_exit_before_recovery(monkeypatch):
    cat = driver()
    calls = []
    monkeypatch.setattr(pc, '_stop_child', lambda *a, **kw: calls.append('helper stop') or False)
    monkeypatch.setattr(pc, 'recover', lambda *a, **kw: pytest.fail('helper still owns'))
    with pytest.raises(RigError, match='helper exit unresolved'):
        cat.fatal_cleanup()
    assert calls == ['helper stop']


def test_a_second_caller_waits_for_the_recovery_off(monkeypatch):
    cat, sending, sent = driver(), threading.Event(), threading.Event()
    monkeypatch.setattr(pc, '_stop_child', lambda *a, **kw: True)
    def recover(deadline):
        with pytest.raises(RigError, match='already in progress'):
            cat.fatal_cleanup()
        sending.set()
        assert sent.wait(5)
        return 'daemon accepted recovery OFF; RF unknown'
    monkeypatch.setattr(cat, '_recover', recover)
    first = threading.Thread(target=cat.fatal_cleanup)
    first.start()
    assert sending.wait(5)
    threading.Timer(.2, sent.set).start()
    assert cat.fatal_cleanup() == 'daemon accepted recovery OFF; RF unknown'
    first.join(5)


@pytest.mark.parametrize('name,tail', [('x6100', 'No hardware cap'),
    ('x6100_stock', 'No hardware cap'), ('x6100_relay', 'Hardware cutoff at 60 s')])
def test_profile_warning_includes_alias_and_all_provisional_evidence(name, tail):
    cat = pc.X6100PcCat('/fake/cat3', profile=name, profile_name=name,
                         voice_max_key_s=60 if name == 'x6100_relay' else 180)
    text = pc.session_warning(cat)
    for phrase in (f'Selecting {name} selects CAT PTT on /fake/cat3',
            'Serial close does not unkey', '30 s starts cleanup; OFF may take longer',
            'tune 20 s', tail, 'provisional', 'TR includes D_off',
            'PC CAT keying observed with the R1CBU GUI', 'estimate for unknown firmware', 'factory firmware is unmeasured',
            'Lease unverified', 'slack', 'UNMEASURED', 'pairing unverified'):
        assert phrase in text


def test_external_daemon_warning_says_the_rig_timing_is_unverified():
    text = pc.session_warning(NS(profile={}, external_daemon=True, endpoint='127.0.0.1:4532'))
    assert 'rig timing unverified' in text
    assert 'serial close does not unkey' in text


@pytest.mark.posix_only('the console is known by its device name')
def test_console_and_real_device_are_refused_before_launch(monkeypatch, tmp_path):
    monkeypatch.setattr(native, 'spawn_control_helper', lambda *a, **kw: pytest.fail('spawn'))
    with pytest.raises(RigError, match='console'):
        pc.X6100PcCat('/fake/console1').open()
    target = str(tmp_path / '57f6de74-a91d-42cb-8d54-a6677159b223')
    def refuse(port):
        assert port == target
        raise SystemExit('resolved the device')
    monkeypatch.setattr(pc, 'refuse_device_in_test', refuse)
    with pytest.raises(SystemExit, match='resolved the device'):
        pc.X6100PcCat(target).open()


@pytest.mark.posix_only('the console is known by its device name')
def test_real_device_endpoint_classifier_refuses_without_an_opener(monkeypatch):
    monkeypatch.setenv('HFMODEM_COEXIST_HARNESS', '1')
    with pytest.raises(SystemExit, match='resolved the device'):
        pc._endpoint('/dev/cu.real-radio3')


def test_bare_negative_keeps_unknown_cause_and_raw_evidence(harness):
    h = harness
    key(h, True)
    h.write()
    h.scheduler.feed(b'RPRT -1\n')
    assert outcome(h)['state'] == 'negative'
    assert outcome(h)['provenance'] == 'unknown cause'
    assert outcome(h)['raw'] == 'RPRT -1\n'
    assert h.scheduler.discard


def test_deadline_checked_before_late_receipt_can_be_accepted(harness):
    h = harness
    key(h, False)
    h.write()
    h.clock.at(3.)
    reply(h, False)
    assert outcome(h, on=False)['state'] == 'expired'


@pytest.mark.parametrize('lease', [0, 2])
def test_daemon_receipt_tracks_relay_off_ack_after_old_gui_debt(harness, lease):
    h = harness
    relay = Relay(h.clock, lease=lease)
    relay.tx = True
    relay.gui()
    def daemon_write(payload):
        assert payload == b'+T 0\n'
        h.writes.append(payload)
        relay.submit(False)
        return len(payload)
    key(h, False)
    h.scheduler.write(daemon_write)
    assert relay.tx is (lease != 2)
    h.clock.at(.3)
    relay.tick()
    h.scheduler.tick()
    assert outcome(h, on=False)['state'] == 'written'
    h.clock.at(1.)
    relay.tick()
    relay.frame()  # forwarded echo
    assert relay.replies == []
    assert outcome(h, on=False)['state'] == 'written'
    relay.frame()  # addressed FB
    assert relay.replies == [(False, 'FB')]
    reply(h, False)
    assert outcome(h, on=False)['state'] == 'accepted'
    assert 'RF unknown' in outcome(h, on=False)['detail']


def test_expired_off_does_not_fence_next_explicit_generation(harness):
    h = harness
    key(h, True)
    h.write()
    reply(h)
    key(h, False)
    h.write()
    h.clock.at(3.)
    h.scheduler.tick()
    assert outcome(h, on=False)['state'] == 'expired'
    h.scheduler.discard = False  # fresh daemon connection, no old reply stream
    for attempt in (1, 2):
        h.write()
        reply(h, False, -1)
        assert next(m for m in reversed(h.events) if m.get('generation') == 1
                    and m.get('attempt') == attempt)['state'] == 'negative'
    h.clock.at(6.)
    key(h, True, 2)
    h.write()
    reply(h, False)
    h.write()
    reply(h)
    assert outcome(h, 2)['state'] == 'accepted'
    assert h.writes == [b'+T 1\n'] + [b'+T 0\n'] * 4 + [b'+T 1\n']


def test_fatal_recovery_is_one_attempt_even_if_teardown_reenters(monkeypatch):
    cat = driver()
    calls = []
    monkeypatch.setattr(pc, '_stop_child', lambda *a, **kw: calls.append('stop') or True)
    monkeypatch.setattr(pc, 'recover', lambda *a, **kw: calls.append('recover') or 'RF unknown')
    assert cat.fatal_cleanup() == 'RF unknown'
    assert cat.fatal_cleanup() == 'RF unknown'
    assert calls == ['stop', 'recover']


def test_unsolicited_reply_cannot_move_partial_on_to_new_connection(harness):
    h = harness
    key(h, True)
    h.scheduler.write(lambda data: 2)
    h.scheduler.feed(b'set_ptt: 1\nRPRT 0\n')
    assert outcome(h)['state'] == 'transport_error'
    assert h.scheduler.active is None and h.scheduler.discard
    h.scheduler.discard = False
    h.write()
    assert h.writes == []


@pytest.mark.parametrize('partial', [False, True])
def test_write_exception_does_not_retry_on_and_retains_off(harness, partial):
    h = harness
    key(h, True)
    if partial:
        h.scheduler.write(lambda data: 2)
    def failed(data):
        raise OSError('fake write failure')
    with pytest.raises(OSError) as raised:
        h.scheduler.write(failed)
    h.scheduler.transport_error(raised.value)
    assert outcome(h)['state'] == 'transport_error'
    key(h, False)
    h.scheduler.discard = False
    h.write()
    reply(h, False)
    h.write()
    assert h.writes == [b'+T 0\n']


@pytest.mark.parametrize('elapsed', [1., 3.])
def test_pump_drains_buffered_heartbeats_before_staleness_check(monkeypatch, elapsed):
    cat = driver()
    cat._helper = NS(stdin=NS(fileno=lambda: 101), stdout=NS(fileno=lambda: 102),
                     stderr=NS(fileno=lambda: 103))
    cat._ready.set()
    cat._last_helper = 0.
    losses = []
    cat.lost = losses.append
    monkeypatch.setattr(pc.time, 'monotonic', lambda: elapsed)
    chunks = iter([b'{"op":"heartbeat"}\n', b'{"op":"heartbeat"}\n'])
    reads = []
    def read(fd, size):
        reads.append(fd)
        if fd == 103:
            return b'RF state unknown; still sending OFF\n'
        try:
            return next(chunks)
        except StopIteration:
            raise BlockingIOError
    def select(readers, writers, errors, timeout):
        if not reads:
            return readers, writers, []
        cat._closed.set()
        return [], [], []
    monkeypatch.setattr(pc.os, 'read', read)
    monkeypatch.setattr(pc.os, 'write', lambda fd, data: len(data))
    monkeypatch.setattr(pc.select, 'select', select)
    cat._pump()
    assert reads == [103, 102, 102, 102]
    assert cat._last_helper == elapsed and cat.failure is None and losses == []
    assert pc.LIVENESS_S == 2.0 and pc.HEARTBEAT_S == .1


def test_scheduler_thousands_of_terminal_generations_and_retired_duplicates(harness):
    h = harness
    for generation in range(1, 3001):
        key(h, True, generation)
        h.write()
        reply(h)
        key(h, False, generation)
        h.write()
        reply(h, False)
        assert len(h.scheduler.known) <= 2
        assert not h.scheduler.caps
    writes = len(h.writes)
    for generation in (1, 2999, 3000):
        key(h, False, generation)
        key(h, True, generation)
        h.write()
    h.scheduler.survive()
    h.write()
    assert len(h.writes) == writes
    assert len(h.scheduler.known) == 2


def test_scheduler_keeps_live_duplicate_receipts_until_off_terminal(harness):
    h = harness
    key(h, True, 1)
    h.write()
    reply(h)
    key(h, True, 2)
    assert outcome(h, 1, False)['state'] == 'pending'
    key(h, False, 1)
    assert len(h.scheduler.keys) == 2
    h.write()
    reply(h, False)
    assert (1, True, 0) not in h.scheduler.known and (1, False, 0) not in h.scheduler.known
    h.write()
    reply(h)
    assert outcome(h, 2)['state'] == 'accepted'


def test_line_thousands_of_generations_prunes_after_accounting_and_ignores_late_receipts():
    cat = driver()
    line = cat.keying_line()
    for generation in range(1, 3001):
        for on in (True, False):
            receipt = line.submit(on, generation)
            cat._message(dict(op='receipt', generation=generation, on=on, state='accepted',
                              detail='', raw='', provenance='daemon evidence'))
            assert receipt.done
        cat._outbox.clear()
        assert len(line.receipts) <= 4 and len(line._off_at) <= 2
    assert set(line._off_at) == {2999, 3000}
    before = dict(line.receipts)
    for on in (True, False):
        cat._message(dict(op='receipt', generation=1, on=on, state='negative',
                          detail='late', raw='FA', provenance='unknown cause'))
        assert line.submit(on, 1).state == 'unknown'
    assert line.receipts == before and not cat._outbox and line.sense() is False


@pytest.mark.parametrize('line', ['T 0', 'unknown', 'f\nT 1', ' ', 'F café', None])
def test_main_rejects_bad_ordinary_commands_before_post(monkeypatch, line):
    cat = driver()
    monkeypatch.setattr(cat, '_post', lambda msg: pytest.fail('invalid command posted'))
    with pytest.raises(RigError):
        cat.command(line)
    assert cat.ordinary_at is None


@pytest.mark.parametrize('limit', [0, -1, float('nan'), '1'])
def test_invalid_limit_does_not_replace_live_generation_before_survival(harness, limit):
    h = harness
    key(h, True, 1)
    h.write()
    reply(h)
    with pytest.raises(ValueError, match='key limit'):
        key(h, True, 2, limit_s=limit)
    h.scheduler.survive()
    h.write()
    reply(h, False)
    assert h.writes == [b'+T 1\n', b'+T 0\n']
    assert h.scheduler.latest == 1 and h.scheduler.finished


def test_recovery_reports_accepted_off_separately_from_unverified_exit(monkeypatch):
    cat = NS(endpoint_port=1234)
    monkeypatch.setattr(native, 'owner_alive', lambda *a, **kw: True)
    monkeypatch.setattr(pc.RigctldCat, '_wire', lambda *a: None)
    monkeypatch.setattr(pc, '_stop_child', lambda *a: False)
    monkeypatch.setattr(pc.serialline, 'open_port', lambda *a, **kw: pytest.fail('competitive open'))
    result = pc.recover(cat, '/fake/cat3', 19200, connect=lambda *a: nullcontext(object()))
    assert result == 'daemon accepted recovery OFF; RF unknown; daemon exit unverified; serial reopen forbidden'


@pytest.mark.parametrize('error', [claim.ClaimError('identity unavailable'),
                                  pc.subprocess.TimeoutExpired('identity', .25)])
@pytest.mark.parametrize('accepted', [False, True])
def test_recovery_attempts_daemon_off_after_identity_probe_error(monkeypatch, error, accepted):
    calls = []
    def probe(*a, **kw):
        raise error
    def wire(*a):
        calls.append('T 0')
        if not accepted:
            raise RigError('no reply')
    monkeypatch.setattr(native, 'owner_alive', probe)
    monkeypatch.setattr(pc.RigctldCat, '_wire', wire)
    monkeypatch.setattr(pc, '_stop_child', lambda *a: calls.append('stop') or False)
    monkeypatch.setattr(pc.serialline, 'open_port', lambda *a, **kw: pytest.fail('competitive open'))
    if accepted:
        result = pc.recover(NS(endpoint_port=1234), '/fake/cat3', 19200,
                            connect=lambda *a: nullcontext(object()))
        assert 'accepted recovery OFF' in result and 'daemon exit unverified; serial reopen forbidden' in result
    else:
        with pytest.raises(RigError, match='serial reopen forbidden'):
            pc.recover(NS(endpoint_port=1234), '/fake/cat3', 19200,
                       connect=lambda *a: nullcontext(object()))
    assert calls == ['T 0', 'stop']


def test_normal_close_allows_point_eight_second_helper_exit_without_recovery(monkeypatch):
    cat = driver()
    waits = []
    cat._helper = NS(stdin=None, stdout=None, stderr=None, exit_code=0,
                     wait_gone=lambda timeout: waits.append(timeout) or timeout >= .8)
    cat._reader = NS(join=lambda timeout: None, is_alive=lambda: False)
    monkeypatch.setattr(cat, 'fatal_cleanup', lambda: pytest.fail('normal close attempted recovery OFF'))
    cat.close()
    assert waits == [pc.CLOSE_S] and cat._helper is None and cat.failure is None


def test_line_keeps_terminal_off_until_its_callbacks_finish_accounting():
    cat = driver()
    line = cat.keying_line()
    line.submit(True, 1)
    off = line.submit(False, 1)
    for generation in (2, 3):
        line.submit(True, generation)
        line.submit(False, generation).update('accepted')
    seen = []
    def accounting(receipt):
        line.submit(True, 4)
        seen.append((line.receipts.get((1, False, 0)) is receipt, 1 in line._off_at))
    off.add_done_callback(accounting)
    cat._message(dict(op='receipt', generation=1, on=False, state='accepted',
                      detail='', raw='', provenance='daemon evidence'))
    assert seen == [(True, True)]
    assert (1, False, 0) not in line.receipts and 1 not in line._off_at


@pytest.mark.parametrize('prior', ['pending', 'negative', 'unknown', 'transport_error'])
def test_survive_retries_unaccepted_off_but_never_an_accepted_off(harness, prior):
    h = harness
    key(h, True)
    h.write()
    reply(h)
    key(h, False)
    h.write()
    if prior == 'negative':
        reply(h, False, -1)
    elif prior == 'unknown':
        h.scheduler.feed(b'wrong_header:\nRPRT 0\n')
    elif prior == 'transport_error':
        h.scheduler.transport_error('injected transport loss')
    h.scheduler.survive()
    if prior == 'pending':
        h.clock.at(2.999)
        h.write()
        assert h.writes.count(b'+T 0\n') == 1 and not h.scheduler.finished
        h.clock.at(3.)
        h.scheduler.tick()
    h.scheduler.discard = False
    h.write()
    assert h.writes == [b'+T 1\n', b'+T 0\n', b'+T 0\n']
    for attempt in (1, 2, 3, 4):
        assert h.scheduler.active.message['attempt'] == attempt
        h.clock.at(h.scheduler.active.deadline)
        h.scheduler.tick()
        assert not h.scheduler.finished and len(h.scheduler.known) <= 2
        h.scheduler.discard = False
        h.write()
    reply(h, False)
    assert h.scheduler.finished
    for _ in range(3):
        h.scheduler.survive()
        key(h, False)
        h.write()
    assert h.writes.count(b'+T 0\n') == 6
    assert any(m.get('attempt') == 5 and m['state'] == 'accepted' for m in h.events)
    accepted = pc.Scheduler(lambda msg: None, clock=h.clock)
    accepted.request(dict(op='key', generation=1, on=False))
    writes = []
    accepted.write(lambda data: writes.append(data) or len(data))
    accepted.feed(b'set_ptt: 0\nRPRT 0\n')
    accepted.survive()
    accepted.write(lambda data: writes.append(data) or len(data))
    assert writes == [b'+T 0\n'] and accepted.finished


@pytest.mark.parametrize('failure', ['negative', 'unknown', 'transport_error', 'expired'])
def test_helper_off_retries_precede_new_on_and_keep_generation_until_acceptance(harness, failure):
    h = harness
    key(h, True)
    h.write()
    reply(h)
    key(h, False)
    h.write()
    if failure == 'expired':
        h.clock.at(3.)
        h.scheduler.tick()
    elif failure == 'negative':
        reply(h, False, -1)
    elif failure == 'unknown':
        h.scheduler.feed(b'wrong_header:\nRPRT 0\n')
    else:
        h.scheduler.transport_error('injected transport loss')
    key(h, True, 2)
    for attempt in range(1, 6):
        if attempt >= 3:
            h.clock.at(h.scheduler._off(1)['submitted_ns'] / 1e9 + pc.OFF_S)
        h.scheduler.discard = False
        h.write()
        assert h.writes[-1] == b'+T 0\n'
        assert (1, True, 0) in h.scheduler.known and 1 in h.scheduler.caps
        assert h.scheduler.active.message['generation'] == 1
        assert h.scheduler.active.message['attempt'] == attempt
        assert h.scheduler.active.deadline == h.clock() + 3.
        if attempt == 1:
            h.clock.at(h.clock() + pc.ON_S)
            h.scheduler.tick()
            assert outcome(h, 2)['state'] == 'expired'
        if attempt < 5:
            reply(h, False, -1)
    reply(h, False)
    assert not any(g == 1 for g, on, attempt in h.scheduler.known)
    assert 1 not in h.scheduler.caps
    h.write()
    assert outcome(h, 2)['state'] == 'expired'
    for attempt in range(6):
        key(h, False, 1, attempt=attempt)
        h.write()
    assert h.writes == [b'+T 1\n'] + [b'+T 0\n'] * 6


def test_line_and_helper_share_attempt_ids_without_duplicate_off_writes(harness):
    import json
    h = harness
    cat = driver()
    line = cat.keying_line()
    line.submit(True, 1)
    def requests():
        while cat._outbox:
            h.scheduler.request(json.loads(cat._outbox.popleft()))
    def receipts():
        while h.events:
            cat._message(h.events.pop(0))
    requests()
    h.write()
    reply(h)
    receipts()
    line.submit(False, 1)
    requests()
    for index in range(5):
        if index >= 3:
            h.clock.at(h.clock() + pc.OFF_S)
        h.write()
        reply(h, False, -1)
        h.scheduler.tick()
        receipts()
        requests()
        assert h.writes.count(b'+T 0\n') == index + 1
    line.release()
    requests()
    h.clock.at(h.clock() + pc.OFF_S)
    h.scheduler.survive()
    h.write()
    assert not h.scheduler.finished
    assert h.scheduler.active.message['attempt'] == 5
    reply(h, False)
    receipts()
    assert h.scheduler.finished
    assert h.writes == [b'+T 1\n'] + [b'+T 0\n'] * 6
    assert [line.receipts[1, False, i].state for i in range(3)] == ['negative'] * 3
    assert len(line.receipts) == 4 and not cat._outbox


@pytest.mark.parametrize('failure', ['negative', 'unknown', 'transport_error', 'expired'])
def test_helper_off_continues_after_five_failures_with_bounded_state(harness, capfd, failure):
    h = harness
    retained, sizes = [], []
    key(h, True, limit_s=2.)
    h.write()
    reply(h)
    key(h, False, attempt=0)
    for attempt in range(6):
        if attempt >= 3 and failure != 'expired':
            h.clock.at(h.clock() + pc.OFF_S)
        h.scheduler.discard = False
        h.write()
        assert h.writes == [b'+T 1\n'] + [b'+T 0\n'] * (attempt + 1)
        tx = h.scheduler.active
        assert tx.message['attempt'] == attempt and tx.line == 'T 0'
        assert tx.submitted == h.clock() and tx.deadline == h.clock() + pc.OFF_S
        sizes.append((len(h.scheduler.known), len(h.scheduler.keys)))
        retained.append(1 in h.scheduler.caps)
        for stale in range(attempt + 1):
            key(h, False, attempt=stale)
        h.write()
        assert h.scheduler.active is tx
        assert len(h.writes) == attempt + 2
        if attempt == 5:
            reply(h, False)
            break
        if failure == 'expired':
            h.clock.at(tx.deadline - .001)
            h.write()
            assert h.scheduler.active is tx and len(h.writes) == attempt + 2
            h.clock.at(tx.deadline)
            h.scheduler.tick()
        elif failure == 'negative':
            reply(h, False, -1)
        elif failure == 'unknown':
            h.scheduler.feed(b'wrong_header:\nRPRT 0\n')
        else:
            h.scheduler.transport_error('injected transport loss')
        assert any(m.get('generation') == 1 and not m.get('on', True)
                   and m.get('attempt', 0) == attempt and m.get('state') == failure for m in h.events)
        retained.append(1 in h.scheduler.caps)
        assert not h.scheduler.finished
    assert all(retained) and all(known <= 2 and queued == 0 for known, queued in sizes)
    assert 1 not in h.scheduler.caps
    h.scheduler.survive()
    for stale in range(7):
        key(h, False, attempt=stale)
        h.clock.at(h.clock() + 30.)
        h.write()
    assert h.scheduler.finished
    assert h.writes == [b'+T 1\n'] + [b'+T 0\n'] * 6
    warnings = capfd.readouterr().err.splitlines()
    assert len(warnings) == 5
    for attempt, warning in enumerate(warnings):
        assert f'generation 1, OFF attempt {attempt + 1} (id {attempt}): {failure}' in warning
        assert 'RF state unknown; still sending OFF' in warning
        assert any(m.get('warning') == warning for m in h.events)


def test_helper_spaces_instant_off_failures_from_fourth_attempt(harness, capfd):
    h = harness
    h.clock.at(.25)
    key(h, True, limit_s=2.)
    h.write()
    reply(h)
    key(h, False)
    starts = []
    for attempt in range(3):
        h.scheduler.discard = False
        h.write()
        assert h.writes == [b'+T 1\n'] + [b'+T 0\n'] * (attempt + 1)
        tx = h.scheduler.active
        assert tx.message.get('attempt', 0) == attempt
        starts.append(tx.submitted)
        h.scheduler.transport_error('port gone immediately')
        assert h.clock() == .25
        if attempt < 2:
            key(h, False, attempt=attempt + 1)
    assert starts == [.25] * 3
    key(h, True, 2)
    for attempt in (3, 4, 5):
        previous = starts[-1]
        for elapsed in (0., .01, 1., pc.OFF_S - .000001):
            h.clock.at(previous + elapsed)
            for _ in range(5):
                h.scheduler.discard = False
                h.scheduler.tick()
                h.scheduler.dispatch()
                h.write()
                assert h.writes == [b'+T 1\n'] + [b'+T 0\n'] * attempt
                assert 1 in h.scheduler.caps
                assert len([k for k in h.scheduler.known if k[0] == 1]) <= 2
                # The deferred OFF waits in the queue; it is never duplicated.
                assert len([k for k in h.scheduler.keys
                            if k.message['generation'] == 1 and not k.message['on']]) <= 1
        h.clock.at(previous + pc.OFF_S)
        h.scheduler.tick()
        h.write()
        assert h.writes == [b'+T 1\n'] + [b'+T 0\n'] * (attempt + 1)
        tx = h.scheduler.active
        assert tx.message['generation'] == 1 and tx.message['attempt'] == attempt
        assert tx.submitted == h.clock() and tx.deadline == h.clock() + pc.OFF_S
        starts.append(tx.submitted)
        assert starts[-1] - starts[-2] >= pc.OFF_S - 1e-9
        if attempt < 5:
            h.scheduler.transport_error('port gone immediately')
            assert h.clock() == tx.submitted
        else:
            reply(h, False)
    assert outcome(h, 2)['state'] == 'expired'
    assert 1 not in h.scheduler.caps
    for elapsed in (0., pc.OFF_S, 100.):
        h.clock.at(starts[-1] + elapsed)
        for _ in range(5):
            h.scheduler.tick()
            h.scheduler.dispatch()
            h.write()
    assert h.writes == [b'+T 1\n'] + [b'+T 0\n'] * 6
    warnings = capfd.readouterr().err.splitlines()
    failures = [m for m in h.events if m.get('generation') == 1
                and not m.get('on', True) and m.get('state') == 'transport_error']
    assert len(warnings) == len(failures) == 5
    assert [m['attempt'] for m in failures] == list(range(5))
    for attempt, (warning, failure) in enumerate(zip(warnings, failures)):
        assert f'OFF attempt {attempt + 1} (id {attempt}): transport_error' in warning
        assert 'RF state unknown; still sending OFF' in warning
        assert failure['warning'] == warning


def test_line_pending_retry_is_not_pruned_by_new_generations():
    cat = driver()
    line = cat.keying_line()
    line.submit(True, 1)
    first = line.submit(False, 1)
    first.update('negative')
    retry = line.submit(False, 1)
    assert retry is not first
    for generation in (2, 3, 4):
        line.submit(True, generation)
        line.submit(False, generation).update('accepted')
    assert (1, True, 0) in line.receipts and line.latest(1) is retry
    assert 1 in line._off_at and not retry.done
    retry.update('accepted')
    line._prune()
    assert not any(g == 1 for g, on, attempt in line.receipts)
    assert 1 not in line._off_at
    writes = len(cat._outbox)
    retired = line.submit(False, 1)
    assert retired.state == 'unknown' and 'no further OFF writes' in retired.detail
    assert len(cat._outbox) == writes


@pytest.mark.parametrize('stage', ['pending', 'partial', 'written'])
@pytest.mark.parametrize('attempt', [1, 7])
def test_main_off_ahead_of_helper_tick_supersedes_without_survival(harness, stage, attempt):
    h = harness
    key(h, True)
    h.write()
    reply(h)
    key(h, False)
    if stage == 'partial':
        h.scheduler.write(lambda data: h.writes.append(data[:2]) or 2)
    elif stage == 'written':
        h.write()
    h.clock.at(3.)
    key(h, False, attempt=attempt, submitted=h.clock())
    assert not h.scheduler.closing
    assert 1 in h.scheduler.caps
    assert len(h.scheduler.keys) == 1 and h.scheduler.active is None
    assert any(m.get('attempt') == 0 and not m.get('on', True)
               and m['state'] == 'expired' for m in h.events)
    if stage != 'pending':
        before = list(h.writes)
        h.write()
        assert h.writes == before and h.scheduler.discard
        reply(h, False)
        assert not any(m.get('state') == 'accepted' and not m.get('on', True) for m in h.events)
    h.scheduler.discard = False
    h.write()
    tx = h.scheduler.active
    assert tx.message['attempt'] == attempt and tx.retry == 1
    for duplicate in (0, attempt, attempt):
        key(h, False, attempt=duplicate)
        h.write()
        assert h.scheduler.active is tx
    reply(h, False)
    assert h.scheduler._off(1)['attempt'] == attempt
    assert h.scheduler._off(1)['state'] == 'accepted'
    assert not h.scheduler.caps and not h.scheduler.closing
    assert len(h.scheduler.known) == 2
    assert h.writes.count(b'+T 0\n') == (2 if stage == 'written' else 1)
    assert [m['attempt'] for m in h.events
            if not m.get('on', True) and m.get('state') == 'accepted'] == [attempt]


def test_main_off_id_jump_counts_as_one_retry_and_keeps_fourth_attempt_pacing(harness):
    h = harness
    key(h, False)
    h.write()
    key(h, False, attempt=20)
    h.scheduler.discard = False
    h.write()
    assert h.scheduler.active.retry == 1
    reply(h, False, -1)
    h.write()
    assert h.scheduler.active.message['attempt'] == 21
    assert h.scheduler.active.retry == 2
    reply(h, False, -1)
    key(h, False, attempt=40)
    for when in (0., 2.999):
        h.clock.at(when)
        h.write()
        assert len(h.writes) == 3 and h.scheduler.active is None
    h.clock.at(3.)
    h.write()
    assert h.scheduler.active.message['attempt'] == 40
    assert h.scheduler.active.retry == 3
    reply(h, False)
    assert h.scheduler._off(1)['attempt'] == 40
    assert len(h.scheduler.known) == 1 and len(h.writes) == 4


def test_first_main_off_can_start_ahead_of_helpers_initial_id(harness):
    h = harness
    key(h, False, attempt=9)
    h.write()
    assert h.scheduler.active.message['attempt'] == 9
    assert h.scheduler.active.retry == 0
    reply(h, False)
    key(h, False, attempt=9)
    h.write()
    assert h.writes == [b'+T 0\n']
    assert h.scheduler._off(1)['state'] == 'accepted'


@pytest.mark.parametrize('attempt', [True, 1., '1', None, -1])
def test_main_off_ahead_still_rejects_malformed_attempt(harness, attempt):
    key(harness, False)
    harness.write()
    with pytest.raises(ValueError, match='invalid key attempt'):
        key(harness, False, attempt=attempt)
    assert harness.scheduler._off(1)['state'] == 'written'
    assert not harness.scheduler.discard and not harness.scheduler.closing


def test_off_waits_for_written_on_reply_only_until_on_deadline(harness):
    h = harness
    key(h, True)
    h.write()
    key(h, False)
    h.clock.at(pc.ON_S - .001)
    h.write()
    assert h.writes == [b'+T 1\n']
    h.clock.at(pc.ON_S)
    h.write()
    assert h.scheduler.discard and outcome(h)['state'] == 'unknown'
    h.scheduler.discard = False
    h.write()
    reply(h, False)
    assert h.writes == [b'+T 1\n', b'+T 0\n']


@pytest.mark.skipif(os.name == 'nt', reason='the helper is POSIX only')
def test_a_helper_slow_to_read_its_pipe_is_not_lost(monkeypatch):
    cat = pc.X6100PcCat('/fake/cat3', warning=lambda msg: None)
    lost = []
    cat.lost = lost.append
    pipes = [os.pipe() for _ in range(3)]
    stdin, stdout, stderr = pipes
    ends = [os.fdopen(stdin[1], 'wb', 0), os.fdopen(stdout[0], 'rb', 0), os.fdopen(stderr[0], 'rb', 0)]
    for end in ends:
        os.set_blocking(end.fileno(), False)
    held = 0
    with pytest.raises(BlockingIOError):
        while True:
            held += os.write(stdin[1], b'\n' * 64)
    real = pc.select.select

    def ready(readers, writers, errors, timeout):
        return real(readers, [], [], 0 if writers else timeout)[0], writers, []
    monkeypatch.setattr(pc.select, 'select', ready)
    cat._helper = NS(stdin=ends[0], stdout=ends[1], stderr=ends[2])
    cat._messages = queue.Queue()
    reader = threading.Thread(target=cat._pump, daemon=True)
    reader.start()
    try:
        time.sleep(.3)
        assert cat.failure is None and reader.is_alive() and not lost
        while held:
            held -= len(os.read(stdin[0], held))
        assert os.read(stdin[0], 4096).startswith(b'{"op":"heartbeat"}\n')
    finally:
        cat._closed.set()
        reader.join(5)
        for end in ends:
            end.close()
        for fd in (stdin[0], stdout[1], stderr[1]):
            os.close(fd)
