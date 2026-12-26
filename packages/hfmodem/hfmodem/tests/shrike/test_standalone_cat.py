# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Standalone CAT ownership, attempt isolation and timing with fakes only."""
from types import SimpleNamespace
from unittest.mock import Mock
import time

import numpy as np
import pytest

from hfmodem.core import rig as core_rig
from hfmodem.core.regulatory import Control, NotPermitted
from hfmodem.core.rigs import RIGS
from hfmodem.core.rig import RigError
from hfmodem.shrike import onair, ota, standalone_cat as cat
from hfmodem.tests.core.test_cat_keying_policy import Cat, Clock, Line, Timer
from hfmodem.tests.shrike.tx_latency_support import _Stream


class Driver(Cat):
    def __init__(self, clock, line, profile='x6100_relay'):
        super().__init__(clock)
        self.profile = RIGS[profile]
        self.line = line
        self.commands = []
        self.opens = 0

    def open(self):
        self.opens += 1

    def keying_line(self):
        return self.line

    def command(self, text, **kwargs):
        self._check(time.monotonic() + 1.25, False)
        self.commands.append(text)
        return '.5'

    def set_mode(self, mode, width):
        self.commands.append(('mode', mode, width))
        return True

    def set_power(self, watts):
        self._check(time.monotonic() + 1.25, False)
        self.commands.append(('power', watts))


#: The X6100 helper this drives is refused on Windows, where a key also waits for the OFF before it.
pending_off_gates = pytest.mark.posix_only('Windows has no CAT key-up to follow a pending OFF')


@pytest.fixture
def owner(monkeypatch, capsys):
    monkeypatch.delenv('HFMODEM_STATION', raising=False)
    monkeypatch.delenv('HFMODEM_RIG', raising=False)
    monkeypatch.setattr(core_rig, 'Timer', Timer)
    args = onair.build_parser().parse_args(['--rig', 'x6100_relay', '--transmit',
                                          '--serial', 'fake', '--mycall', 'W9SSJ'])
    clock, line = Clock(), Line()
    driver = Driver(clock, line)
    rig = cat.CatRig(args, descriptor=99, dial=7100000, driver=driver)
    rig.core.clock = clock
    rig.arm()
    yield rig, driver, line, clock
    for receipt in list(line.receipts.values()):
        receipt.update('accepted')
    rig.stop()


def forbid(*args, **kwargs):
    pytest.fail('private rigctl, duplicate line owner or hardware access')


def test_composes_one_owner_without_line_or_private_rigctl(owner, monkeypatch, capsys):
    rig, driver, line, clock = owner
    for name in ('ptt_device', 'find_rigctl', 'LineKeyer'):
        monkeypatch.setattr(ota, name, forbid)
    for name in ('_argv', '_open', '_once'):
        monkeypatch.setattr(ota.Rig, name, forbid)
    rig.set_power(.4)
    key = rig.prepare(duration_s=.12, settle_s=.05)
    assert key.token is None and line.edges == []
    assert key(True) and rig.core.keyed
    assert key.failed() is None and rig.key_failure() is None
    key(False)
    assert key.failed() is None and rig.key_failure() is None
    key.cancel()
    assert line.edges == [(1, True), (1, False)]
    assert driver.commands[-1] == ('power', 4)
    assert rig.core.max_key_s == 40
    assert rig.core.voice_max_key_s == 60 and rig.core.tune_max_key_s == 20
    assert rig.core.control == Control.LOCAL and rig.core.transmit
    assert driver.opens >= 1 and rig.core.cat is driver and rig.core.ptt is line
    assert rig.core._dial_pins == 1
    assert 'emission limits are unchecked' in capsys.readouterr().out


def test_prepared_cancel_never_submits_on_or_unkeys_the_next_generation(owner):
    rig, driver, line, clock = owner
    abandoned = rig.prepare(duration_s=.12, settle_s=.05)
    abandoned.cancel()
    assert abandoned(True) is False and line.edges == []
    next_key = rig.prepare(duration_s=.12, settle_s=.05)
    assert next_key(True)
    abandoned(False)
    assert rig.core.keyed and line.edges == [(1, True)]
    next_key(False)
    assert line.edges == [(1, True), (1, False)]


@pending_off_gates
@pytest.mark.parametrize('state', ['negative', 'expired', 'transport_error', 'unknown'])
def test_failed_on_receipt_stops_only_its_audio_and_next_key_works(owner, state):
    rig, driver, line, clock = owner
    stopped = []
    key = rig.prepare(duration_s=.12, settle_s=.05, stop_audio=lambda: stopped.append(1))
    assert key(True)
    line.receipts[1, True].update(state, 'unknown cause', 'RPRT -1')
    assert stopped == [1] and key.failed() and not rig.core.retired
    assert line.edges == [(1, True), (1, False)]
    assert rig.prepare(duration_s=.12, settle_s=.05)(True)
    key.cancel()
    assert rig.core.keyed and line.edges == [(1, True), (1, False), (2, True)]


def test_watchdog_uses_the_prepared_token_and_old_timer_cannot_stop_next_key(owner):
    rig, driver, line, clock = owner
    stops = []
    first = rig.prepare(duration_s=70, settle_s=.05, stop_audio=lambda: stops.append('first'))
    assert first(True)
    timer = rig.core._timer
    assert first.token.deadline == 40
    assert driver.key_limit_s() == 40
    timer.fire()
    assert stops == ['first'] and 'truncated' in first.failed()
    second = rig.prepare(duration_s=.12, settle_s=.05)
    assert second(True)
    timer.fire()
    first.cancel()
    assert rig.core.keyed and line.edges == [(1, True), (1, False), (2, True)]


@pending_off_gates
def test_off_is_pending_for_three_seconds_and_late_failure_fences_accounting(owner):
    rig, driver, line, clock = owner
    key = rig.prepare(duration_s=.12, settle_s=.05)
    assert key(True)
    line.receipts[1, True].update('accepted')
    key(False)
    fence = Mock()
    rig.account(fence)
    attempt = rig.core.attempts[1]
    assert attempt.off.state == 'pending'
    assert attempt.cleanup_timer.interval == pytest.approx(3)
    assert not fence.called
    attempt.cleanup_timer.fire()
    assert attempt.off.state == 'expired' and fence.call_count == 1
    assert rig.key_failure() and not rig.core.retired
    assert rig.prepare(duration_s=.12, settle_s=.05)(True)


@pending_off_gates
def test_negative_submission_is_nonfatal_and_has_one_off(owner):
    rig, driver, line, clock = owner
    line.on_outcome = 'negative'
    first = rig.prepare(duration_s=.12, settle_s=.05)
    assert first(True) is False
    first.cancel()
    assert line.edges == [(1, True), (1, False)]
    line.on_outcome = None
    assert rig.prepare(duration_s=.12, settle_s=.05)(True)


@pending_off_gates
def test_write_failure_cleans_up_and_next_key_works(owner):
    rig, driver, line, clock = owner
    line.fail_on = True
    first = rig.prepare(duration_s=.12, settle_s=.05)
    assert first(True) is False
    assert first.failed() and line.edges == [(1, True), (1, False)]
    line.fail_on = False
    assert rig.prepare(duration_s=.12, settle_s=.05)(True)


def test_helper_loss_is_fatal_and_stops_prepared_audio(owner, monkeypatch):
    rig, driver, line, clock = owner
    stopped, recovered = [], []
    rig.prepare(duration_s=.12, settle_s=.05, stop_audio=lambda: stopped.append(1))
    monkeypatch.setattr(driver, '_unowned_loss', lambda why: recovered.append(why))
    driver.failure = 'helper EOF'
    driver.lost('helper EOF')
    assert stopped == [1] and recovered == ['helper EOF']
    with pytest.raises(ota.PttError, match='helper lost'):
        rig.prepare(duration_s=.12, settle_s=.05)


class RefusingProfile:
    name = 'fake-limits'

    def check(self, emission, **kwargs):
        raise NotPermitted('test emission limit')


def test_supplied_profile_is_advisory_and_control_is_preserved(monkeypatch, capsys):
    monkeypatch.delenv('HFMODEM_RIG', raising=False)
    monkeypatch.setattr(core_rig, 'Timer', Timer)
    cfg = SimpleNamespace(resolved_profile=RIGS['x6100'], control=Control.AUTOMATIC,
        profile=RefusingProfile(), full_scale_w=10, rig=SimpleNamespace(max_key_s=30,
            power_clamp_w=None, tune_power_w=5,
            voice_max_key_s=180, tune_max_key_s=20),
        audio=SimpleNamespace(tx_latency_ms=None, p4_answer_residual_ms=0))
    args = onair.build_parser().parse_args(['--rig', 'x6100', '--serial', 'fake', '--transmit'])
    driver = Driver(Clock(), Line(), 'x6100')
    rig = cat.CatRig(args, descriptor=99, dial=7100000, cfg=cfg, driver=driver)
    rig.arm()
    key = rig.prepare(duration_s=.12, settle_s=.145)
    assert key(True)
    assert rig.core.control == Control.AUTOMATIC
    assert 'test emission limit' in capsys.readouterr().out
    key(False)
    for receipt in driver.line.receipts.values():
        receipt.update('accepted')
    rig.stop()


@pytest.mark.parametrize('requested,expected', [(40, 40), (80, 60), (10, 10)])
def test_standalone_finite_limit_wins_over_station_and_clamps(requested, expected, capsys):
    args = SimpleNamespace(rig='x6100_relay', max_key=requested)
    cfg = SimpleNamespace(resolved_profile=RIGS['x6100_relay'],
        rig=SimpleNamespace(max_key_s=30), audio=SimpleNamespace(tx_latency_ms=None))
    cat.resolve_run(args, cfg)
    assert args.max_key == expected
    assert 'ignores station [rig] max_key_s 30' in capsys.readouterr().out


@pytest.mark.parametrize('name,settle,tr,latest', [
    ('x6100_relay', .050, .065, .097), ('x6100_stock', .145, .110, .002)])
def test_run_timing_ignores_environment_and_reaches_p1_search(name, settle, tr, latest, monkeypatch, capsys):
    monkeypatch.delenv('HFMODEM_STATION', raising=False)
    monkeypatch.setenv('HFMODEM_RIG', 'ft891')
    args = SimpleNamespace(rig=name, max_key=40)
    cat.resolve_run(args)
    assert args._tr_switch_s == tr and args._cat_profile['settle'] == settle
    fits, message = onair._budget(1.25, .185, settle, tr_switch_s=args._tr_switch_s)
    assert fits == (name == 'x6100_relay')
    if fits:
        assert 'holds an answer whole for d 65-120 ms, of which 65-97 can be read' in message
    else:
        assert ('the acquisition band is EMPTY -- this settle leaves no d at '
                'which an answer fits between T/R and our next key-down') in message
        assert 'SHORT OF THE MEDIAN ANSWER' in message
    hi = onair._d_max_n(1.25, settle) / onair.FS - (onair.ACQUIRE_TAIL_S - onair.spec.P1_CS_S) - onair.TX_ADMIT_RESERVE_S
    assert hi == pytest.approx(latest)
    lo, span = onair._acquisition_window(round((1.25 - .96 - settle - .002)*onair.FS),
        0, onair._d_max_n(1.25, settle), tr_switch_s=tr)
    assert lo == pytest.approx(tr)
    assert lo + span == pytest.approx(latest if fits else tr)
    assert 'disagree' in capsys.readouterr().out


def test_cat_txdelay_is_advisory_and_line_txdelay_stays_unchanged(tmp_path, capsys):
    tx = onair.RadioTx(transmit=False, outdir=tmp_path, settle=.145, cat_profile=True,
                       tr_switch_s=.110)
    tx.set_host_control('TXDELAY', 1)
    assert tx.settle == .145
    tx._host_csdelay = 18
    assert tx.validate_host_answer() == .09
    assert 'CAT timing advisory' in capsys.readouterr().out
    ordinary = onair.RadioTx(transmit=False, outdir=tmp_path, settle=.04)
    ordinary.set_host_control('TXDELAY', 1)
    assert ordinary.settle == .005


def test_guard_prepares_before_duplex_queue_and_preserves_sample_deadline(owner, tmp_path, monkeypatch):
    rig, driver, line, clock = owner
    # No real watchdog thread: the core timer below is explicitly fired by the test.
    monkeypatch.setattr(onair.threading, 'Thread', lambda *a, **kw: SimpleNamespace(start=lambda: None))
    stream = _Stream()
    tx = onair.RadioTx(rig, transmit=True, outdir=tmp_path, settle=.05, max_key=40)
    at = stream.samples + 2 * onair.FS
    b = stream._queue(np.ones(5760), at=at, settle=.05,
        key=tx._p3_key_guard(rig.ptt), max_key=40)
    assert len(rig.prepared) == 1 and line.edges == []
    key = rig.prepared[-1]
    assert key.duration_s == .12 and key.settle_s == .05
    assert key.deadline_index == at - round(.05 * onair.FS)
    assert driver.clock() == clock() * onair.FS
    assert driver._intervals[key.protection][0] == (int(driver.clock()) +
        key.deadline_index - int(stream.sample_now()))
    assert stream._tx_at == b.start and b.first == at
    stream._key(b)
    assert b.played and line.edges == [(1, True), (1, False)]
    assert stream.slept[0] == pytest.approx(stream._dac_time(b.start) - .05)
    assert rig.core.attempts[1].on.state == 'pending'


@pending_off_gates
@pytest.mark.parametrize('prepare_before_queue', [False, True])
def test_prearmed_cancel_does_not_submit_and_refused_burst_keeps_stream(
        owner, tmp_path, monkeypatch, prepare_before_queue):
    rig, driver, line, clock = owner
    monkeypatch.setattr(onair.threading, 'Thread', lambda *a, **kw: SimpleNamespace(start=lambda: None))
    stream = _Stream()
    tx = onair.RadioTx(rig, transmit=True, outdir=tmp_path, settle=.05)
    b = stream._queue(np.ones(5760), at=stream.samples + 96000, settle=.05,
        key=tx._p3_key_guard(rig.ptt), max_key=40)
    prepared = rig.prepared[-1]
    b.stop.set()
    stream._key(b, ahead=True)
    assert line.edges == [] and prepared.cancelled.is_set() and not rig.prepared
    line.on_outcome = 'negative'
    tx.live = stream
    at = stream.samples + 96000
    key = (tx._p3_key_guard(rig.ptt, audio=np.ones(5760), at=at)
           if prepare_before_queue else tx._p3_key_guard(rig.ptt))
    assert key is not b.key
    first, end = stream.transmit(np.ones(5760), at=at, settle=.05,
                    key=key, max_key=40)
    assert first == end
    assert line.edges == [(1, True), (1, False)]
    assert not rig.core.retired and not rig.closed
    line.on_outcome = None
    assert stream.transmit(np.ones(5760), at=at, settle=.05,
                    key=tx._p3_key_guard(rig.ptt), max_key=40) == (at, at + 5760)
    assert line.edges[-2:] == [(2, True), (2, False)]
    assert rig.key_failure() is None and stream._armed is None


@pytest.mark.parametrize('cap,seconds', [(30, 68.267), (40, 131.755)])
def test_long_playback_truncates_once_without_rekey(owner, monkeypatch, capsys, cap, seconds):
    rig, driver, line, clock = owner
    rig.core.max_key_s = cap
    lengths = []
    monkeypatch.setattr(ota, '_warm_output', lambda device: None)
    monkeypatch.setattr(ota, 'sleep_until', lambda stopped, deadline: False)
    monkeypatch.setattr(ota, 'play_drained', lambda audio, *a, **kw: lengths.append(len(audio)))
    ota._play(np.ones(round(seconds * ota.FS)), 'fake', cap, rig, settle=.05)
    assert lengths == [int((cap - .05) * ota.FS)]
    assert line.edges == [(1, True), (1, False)]
    assert driver.key_limit_s() == cap and 'truncated' in rig.key_failure()
    assert 'without rekey' in capsys.readouterr().out


def test_cat_attended_tune_uses_tune_cap_and_physical_settle(owner, monkeypatch):
    rig, driver, line, clock = owner
    lengths = []
    monkeypatch.setattr(ota, '_warm_output', lambda device: None)
    monkeypatch.setattr(ota, 'sleep_until', lambda stopped, deadline: False)
    monkeypatch.setattr(ota, 'play_drained', lambda audio, *a, **kw: lengths.append(len(audio)))
    ota._play(np.ones(25 * ota.FS), 'fake', 40, rig, settle=.05,
              attended_limit_s=20, attended_kind='tune')
    assert lengths == [int(19.95 * ota.FS)]
    assert rig.last.token.deadline == 20 and driver.key_limit_s() == 20
    assert line.edges == [(1, True), (1, False)]


@pytest.mark.parametrize('name,settle,tr', [
    ('x6100_relay', .05, .065), ('x6100_stock', .145, .110), ('x6100', .145, .110)])
@pytest.mark.parametrize('assessed', [False, True])
def test_cat_startup_reaches_audio_without_timing_refusal_or_private_owner(
        tmp_path, monkeypatch, capsys, name, settle, tr, assessed):
    from hfmodem.tests import fakeclaim
    from hfmodem.tests.shrike.test_armdefaults import _parsed
    monkeypatch.delenv('HFMODEM_STATION', raising=False)
    monkeypatch.setenv('HFMODEM_RIG', 'ft891')
    args = _parsed('--rig', name, '--transmit', '--serial', 'fake', '--dial', '7100000',
                   '--outdir', str(tmp_path / 'capture'), '--pactor1-only')
    driver = Driver(Clock(), Line(), name)
    if assessed:
        from hfmodem.core import rxreadiness
        args.rx_assessment = 'fake-assessment'
        driver.no_read = True
        monkeypatch.setattr(driver, 'set_freq', forbid)
        monkeypatch.setattr(driver, 'set_mode', forbid)
        monkeypatch.setattr(rxreadiness, 'read_assessment', lambda *a, **kw: {})
        monkeypatch.setattr(rxreadiness, 'verify_assessed_receiver_startup', forbid)
    monkeypatch.setattr(cat, 'X6100PcCat', lambda *a, **kw: driver)
    monkeypatch.setattr(core_rig, 'Timer', Timer)
    for field in ('ptt_device', 'find_rigctl', 'LineKeyer'):
        monkeypatch.setattr(ota, field, forbid)
    for field in ('_argv', '_open', '_once'):
        monkeypatch.setattr(ota.Rig, field, forbid)
    fakeclaim.install(monkeypatch, spawner=forbid)
    class AtAudio(Exception):
        pass
    def audio(*args, **kwargs):
        raise AtAudio
    monkeypatch.setattr(onair, 'find_device', audio)
    with pytest.raises(AtAudio):
        onair.run(args)
    assert args._cat_owner.closed and driver.closed
    assert args._cat_owner.core.max_key_s == 40
    assert args.transmit and args._cat_owner.core.transmit
    assert args._cat_owner.core.asynchronous
    assert args._cat_profile['settle'] == settle and args._tr_switch_s == tr
    if assessed:
        assert args._cat_owner.core._dial_at is None
        assert args._cat_owner.core._dial_hz == 7100000
    assert driver.line.edges == []
    output = capsys.readouterr().out
    assert 'disagree' in output
    if name in ('x6100_stock', 'x6100'):
        assert 'no nominal readable band' in output and 'requested mode retained' in output


@pytest.mark.parametrize('tr', [.065, .110])
@pytest.mark.parametrize('cycle_s,path', [(1.25, onair.pactor2.PATHS[0]),
                                       (3.75, onair.pactor2.PATHS_LONG[0])])
def test_run_local_tr_reaches_p2_control_receive_window(tr, cycle_s, path):
    from hfmodem.shrike import arq, spec
    rx = object.__new__(onair._SessionRx)
    rx.cs_seen, rx._p2_answer_excess = False, None
    rx.host = SimpleNamespace(protocol=spec.Protocol.PACTOR2,
        peer=SimpleNamespace(tr_switch_s=tr), arq=SimpleNamespace(
            state=arq.State.CONNECTED, _link_generation=1, p2_entry_pending=False,
            _qrt_pending=False))
    rx._entry_p1_reply_extent = lambda raster: None
    rx._entry_repeat_eligible = lambda raster, start: False
    rx._p3_reply_bracket = lambda *a: None
    calls = []
    rx.control_signal = lambda seg, start, at, **kw: calls.append((start, at, len(seg))) or 'read'
    # An early synthetic emission end isolates the receive floor from onset evidence.
    phase, emitted = 0, round(.1 * onair.FS)
    cycle_n = round(cycle_s * onair.FS)
    raster = SimpleNamespace(_p2_keyed_reply=onair._P2KeyedReply(1, phase, emitted, cycle_n, False),
        keyed_slot=1, sending=True, rx_due_in=lambda *a: None)
    at = round(onair.pactor2.cs_slot(path) * onair.FS)
    assert rx.control_signal_in(np.zeros(cycle_n), 0, raster) == ('read', at)
    # The read takes the audio from our carrier's end; the mute bounds where
    # the answer's reference may stand, as PACTOR-3's reply bracket does.
    assert calls == [(emitted, at, cycle_n - emitted)]
    assert emitted + round(tr * onair.FS) <= at and at + onair.P2_CS_N <= cycle_n


@pytest.mark.parametrize('tr', [.065, .110])
def test_run_local_tr_reaches_p3_control_receive_window(tr):
    from hfmodem.shrike import spec
    rx = object.__new__(onair._SessionRx)
    rx.host = SimpleNamespace(protocol=spec.Protocol.PACTOR3,
        peer=SimpleNamespace(tr_switch_s=tr), arq=SimpleNamespace(
            unconfirmed_breakin=False, entry_pending=True, _p3_data_inflight=False,
            _qrt_pending=False))
    rx._p3_answer_at = rx._p3_turn_delay = None
    emitted = round(.810 * onair.FS)
    raster = SimpleNamespace(_p3_keyed_reply=(1, 0, emitted, round(1.25 * onair.FS)),
        keyed_slot=1, sending=True, rx_due=lambda slot: round(.890 * onair.FS))
    lo, hi, at = rx._p3_reply_bracket(raster, 0, onair.FS * 2)
    assert lo == emitted + round(tr * onair.FS)
    assert hi == round(1.25 * onair.FS)
    assert at >= lo


def test_station_timing_and_key_limit_are_inherited_without_another_owner(tmp_path, monkeypatch):
    import threading
    from hfmodem.shrike import station_runtime
    station = SimpleNamespace(
        rig=SimpleNamespace(asynchronous=True, max_key_s=30, retired=False),
        arbiter=SimpleNamespace(drive=.4, settle_s=.145,
            transmit_history=lambda: SimpleNamespace(capture_floor=0)),
        audio=SimpleNamespace(samples=0),
        cfg=SimpleNamespace(resolved_profile=RIGS['x6100_stock'], station=SimpleNamespace(mycall='W9SSJ'),
                            audio=SimpleNamespace()))
    runtime = object.__new__(station_runtime.StationPtcRuntime)
    runtime.link = SimpleNamespace(station=station)
    runtime.host = None
    runtime._port_lock = threading.Lock()
    runtime._retire_port = lambda: None
    runtime.drive_reference_mv = 3000
    runtime.answers_alone, runtime.mylevel = True, 3
    runtime._cipher_modes = 'none'
    monkeypatch.setattr(station_runtime, 'StationInput', lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(onair.RadioTx, 'prepare_p1_setup', lambda self: None)
    monkeypatch.setattr(onair, '_SessionRx', lambda host: SimpleNamespace())
    from hfmodem.shrike import telemetry
    monkeypatch.setattr(telemetry, 'bind', lambda *a: None)
    runtime._new_transport(tmp_path)
    tx = runtime.tx
    runtime._validate_setting('TXDELAY', '31')
    tx.set_host_control('TXDELAY', 31)
    assert tx.max_key == 30 and tx.settle == .145 and tx.tr_switch_s == .110
    with pytest.raises(RuntimeError, match='cannot operate station PTT'):
        tx.rig.ptt(True)


def test_station_file_timing_overrides_are_ignored_in_standalone(tmp_path, monkeypatch, capsys):
    path = tmp_path / 'station.toml'
    path.write_text('''schema = 1
[station]
control = "local"
regulatory = "unregulated"
because = "offline test"
[rig]
model = "x6100_relay"
max_key_s = 30
[rig.profiles.x6100_relay]
settle = 0.001
tr_switch_s = 0.002
[audio]
tx_latency_ms = 30
''')
    monkeypatch.setenv('HFMODEM_STATION', str(path))
    args = SimpleNamespace(rig='x6100_relay', max_key=40, tx_latency_ms=20)
    profile = cat.resolve_run(args)
    assert profile['settle'] == .05 and profile['tr_switch_s'] == .065
    assert profile['tx_latency_ms'] == 0
    assert args.max_key == 40
    text = capsys.readouterr().out
    assert 'ignores transmit latency overrides' in text


@pending_off_gates
def test_old_failed_receipt_during_new_submission_cannot_cancel_new_audio(owner):
    rig, driver, line, clock = owner
    first = rig.prepare(duration_s=.12, settle_s=.05)
    assert first(True)
    first(False)
    second_stops = []
    second = rig.prepare(duration_s=.12, settle_s=.05,
                         stop_audio=lambda: second_stops.append(1))
    original = rig.core.key
    def key(emission, **kwargs):
        line.receipts[1, True].update('negative', 'late old outcome')
        return original(emission, **kwargs)
    rig.core.key = key
    assert second(True)
    assert not second.cancelled.is_set() and second_stops == []
    assert rig.core.keyed and line.edges == [(1, True), (1, False), (2, True)]


@pending_off_gates
@pytest.mark.parametrize('phase', ['admit', 'warm', 'play'])
def test_playback_exception_cancels_its_prepared_key_without_retiring_owner(owner, monkeypatch, phase):
    rig, driver, line, clock = owner
    audio = np.ones(1000)
    key = rig.prepare_playback(audio, .05)
    def fail(*a, **kw):
        raise RuntimeError('fake playback failure')
    monkeypatch.setattr(ota, '_warm_output', fail if phase == 'warm' else lambda *a: None)
    monkeypatch.setattr(ota, 'sleep_until', lambda *a: False)
    monkeypatch.setattr(ota, 'play_drained', fail)
    with pytest.raises(RuntimeError, match='fake playback failure'):
        ota._play(audio, 'fake', 40, rig, settle=.05, prepared_key=key,
                  admit=fail if phase == 'admit' else None)
    assert key.cancelled.is_set() and not rig.closed and not rig.core.retired
    assert line.edges == ([(1, True), (1, False)] if phase == 'play' else [])
    assert rig.prepare(duration_s=.12, settle_s=.05)(True)


def test_guard_prepares_before_arm_and_reuses_the_armed_generation(owner, tmp_path, monkeypatch):
    rig, driver, line, clock = owner
    monkeypatch.setattr(onair.threading, 'Thread', lambda *a, **kw: SimpleNamespace(start=lambda: None))
    stream = _Stream()
    tx = onair.RadioTx(rig, transmit=True, outdir=tmp_path, settle=.05)
    tx.live = stream
    at, audio = stream.samples + 96000, np.ones(5760)
    callback = tx._p3_key_guard(rig.ptt, audio=audio, at=at)
    assert len(rig.prepared) == 1 and line.edges == []
    prepared = rig.prepared[0]
    stream.arm(audio, at=at, settle=.05, key=callback, max_key=40)
    replacement = tx._p3_key_guard(rig.ptt, audio=audio, at=at)
    assert replacement is stream._armed.key and len(rig.prepared) == 1
    stream._armed.stop.set()
    stream._key(stream._armed, ahead=True)
    assert prepared.cancelled.is_set() and line.edges == [] and not rig.prepared


@pytest.mark.parametrize('settle,short,long', [(.050, .014, .04625), (.145, -.081, -.04875)])
def test_p3_receive_budget_charges_configured_settle_with_the_requested_raster(settle, short, long):
    live = SimpleNamespace(key_notice=0, cat_profile=True)
    for target, packet, expected in [(onair.P3_ANSWER_S, .810, short),
                                     (onair.P3_LONG_ANSWER_S, 3.290, long)]:
        deadline = onair._p3_decode_deadline(live, round(target * onair.FS), round(settle * onair.FS))
        assert deadline / onair.FS - packet - onair.P3_PTT_CLEAR_S == pytest.approx(expected)
    line = SimpleNamespace(key_notice=0)
    assert onair._p3_decode_deadline(line, 48000, round(settle * onair.FS)) == 48000 - round(.006 * onair.FS)


def test_refused_permit_cleans_preparation_and_preserves_the_next_key(owner, monkeypatch):
    rig, driver, line, clock = owner
    permit = rig.core.permit
    def refuse(*a, **kw):
        raise RigError('fake key admission failure')
    monkeypatch.setattr(rig.core, 'permit', refuse)
    # The exchange pin must survive an attempt's permit refusal.
    pinned = dict(driver._intervals)
    key = rig.prepare(duration_s=.12, settle_s=.05)
    assert key.protection in driver._intervals and len(driver._intervals) == len(pinned) + 1
    assert key(True) is False
    assert key.cancelled.is_set() and key.failed() == 'fake key admission failure'
    assert line.edges == [] and not rig.core.retired and rig.core._seq == 0
    assert key.protection not in driver._intervals and driver._intervals == pinned
    assert rig.core._dial_pins == 1
    rig.finish_exchange()
    assert not driver._intervals and rig.core._dial_pins == 0
    monkeypatch.setattr(rig.core, 'permit', permit)
    assert rig.prepare(duration_s=.12, settle_s=.05)(True)
    assert line.edges == [(1, True)]


def test_cancelled_preparation_does_not_report_the_previous_attempt_as_success(owner):
    rig, driver, line, clock = owner
    previous = rig.prepare(duration_s=.12, settle_s=.05)
    assert previous(True)
    previous(False)
    assert not rig.key_failure()
    cancelled = rig.prepare(duration_s=.12, settle_s=.05)
    cancelled.cancel()
    assert rig.key_failure() == 'key not submitted'
    assert rig.last is cancelled and line.edges == [(1, True), (1, False)]


def test_repeated_on_callback_never_submits_a_second_generation(owner):
    rig, driver, line, clock = owner
    key = rig.prepare(duration_s=.12, settle_s=.05)
    assert key(True) and key(True)
    assert line.edges == [(1, True)] and rig.core._seq == 1
    key(False)
    assert key(True) is False and line.edges == [(1, True), (1, False)]


def test_old_playback_watchdog_cannot_clear_the_next_burst(owner, monkeypatch, tmp_path):
    rig, driver, line, clock = owner
    watchdogs = []
    monkeypatch.setattr(onair.threading, 'Thread', lambda *, target, **kw:
                        SimpleNamespace(start=lambda: watchdogs.append(target)))
    monkeypatch.setattr(onair.waits, 'sleep_until', lambda *a: False)
    stream = _Stream()
    tx = onair.RadioTx(rig, transmit=True, outdir=tmp_path, settle=.05)
    first = stream._queue(np.ones(5760), at=stream.samples + 96000, settle=.05,
        key=tx._p3_key_guard(rig.ptt), max_key=40)
    stream._key(first)
    stream._close_burst(first)
    second = stream._queue(np.ones(6000), at=stream.samples + 96000, settle=.05,
        key=tx._p3_key_guard(rig.ptt), max_key=40)
    audio = stream._tx
    watchdogs[0]()
    assert stream._tx is audio and stream._armed is second
    assert not second.stop.is_set() and stream._watchdog_at is None
    assert line.edges == [(1, True), (1, False)]
    second.key.cancel()


@pytest.mark.parametrize('keyed', [False, True])
def test_prearmed_commit_truncates_without_rekey_and_keeps_failure(owner, monkeypatch, tmp_path, keyed):
    rig, driver, line, clock = owner
    rig.core.max_key_s = .2
    monkeypatch.setattr(onair.threading, 'Thread', lambda **kw: SimpleNamespace(start=lambda: None))
    stream = _Stream()
    tx = onair.RadioTx(rig, transmit=True, outdir=tmp_path, settle=.05)
    at = stream.samples + 96000
    b = stream._queue(np.ones(4800), at=at, settle=.05,
        key=tx._p3_key_guard(rig.ptt), max_key=.2)
    if keyed:
        assert b.key(True)
    stream._propose(b, np.ones(onair.FS), at + 100)
    assert b.size == int((.2 - .05) * onair.FS)
    assert len(stream._tx) == b.size
    if not keyed:
        assert rig.last.deadline_index == at + 100 - round(.05 * onair.FS)
        assert b.key(True)
    assert 'truncated' in b.key.failed()
    b.key(False)
    assert line.edges == [(1, True), (1, False)]


def test_fixed_grid_audio_submits_without_receipt_wait_or_line_readback(owner, monkeypatch, tmp_path):
    from hfmodem.core.x6100_pc import Receipt
    rig, driver, line, clock = owner
    senses = line.senses
    monkeypatch.setattr(onair.threading, 'Thread', lambda **kw: SimpleNamespace(start=lambda: None))
    stream = _Stream()
    tx = onair.RadioTx(rig, transmit=True, outdir=tmp_path, settle=.05)
    tx.live = stream
    at = stream.samples + 96000
    with monkeypatch.context() as patch:
        patch.setattr(Receipt, 'wait', lambda *a: pytest.fail('audio waited for a CAT receipt'))
        first, end = stream.transmit(np.ones(5760), at=at, settle=.05,
            key=tx._p3_key_guard(rig.ptt, audio=np.ones(5760), at=at), max_key=40)
    assert (first, end) == (at, at + 5760)
    assert line.senses == senses and rig.core.attempts[1].on.state == 'pending'
    assert stream.slept[0] == pytest.approx(stream._dac_time(stream._tx_at) - .05)


@pending_off_gates
def test_failed_and_successful_bursts_share_one_radio_session(owner, monkeypatch, tmp_path):
    rig, driver, line, clock = owner
    monkeypatch.setattr(onair.threading, 'Thread', lambda **kw: SimpleNamespace(start=lambda: None))
    tx = onair.RadioTx(rig, transmit=True, outdir=tmp_path, settle=.05)
    tx.live = _Stream()
    line.on_outcome = 'negative'
    tx._tx(np.ones(5760), 'fake first attempt')
    assert tx.refused and tx.refusal_cause == 'cat-key' and tx.keyed == []
    line.on_outcome = None
    tx._tx(np.ones(5760), 'fake next attempt')
    assert not tx.refused and len(tx.keyed) == 1
    assert rig.last.failed() is None and rig.key_failure() is None
    assert line.edges == [(1, True), (1, False), (2, True), (2, False)]
    assert rig.core._armed and not rig.closed and not rig.core.retired
    tx._tx(onair.cwid.audio('W9SSJ'), 'closing CW ID', identification=True)
    assert line.edges[-2:] == [(3, True), (3, False)]
    assert rig.last.emission.dial_hz == 7100000 and len(tx.keyed) == 2


def test_failed_mode_read_is_advisory_but_helper_loss_is_fatal(owner, monkeypatch, capsys):
    rig, driver, line, clock = owner
    def missing():
        raise RigError('fake missing mode reply')
    monkeypatch.setattr(driver, 'mode', missing)
    assert rig.get_mode() is None
    assert 'calibration provisional' in capsys.readouterr().out
    driver.failure = 'fake EOF'
    with pytest.raises(ota.PttError, match='helper lost'):
        rig.get_mode()
    driver.failure = None


@pytest.mark.parametrize('name,settle,clear_short,clear_long,answer', [
    ('x6100_relay', .05, .400, .420, .032),
    ('x6100_stock', .145, .305, .325, -.063)])
def test_p2_geometry_and_p1_answer_reproduce_design_budgets(name, settle, clear_short, clear_long, answer):
    profile = RIGS[name]
    assert profile['settle'] == settle
    for packet_n, cycle, expected in [(onair.P2_PACKET_N, 1.25, clear_short),
                                       (onair.P2_LONG_PACKET_N, 3.75, clear_long)]:
        clear = cycle - packet_n / onair.FS - settle
        assert clear == pytest.approx(expected)
        assert clear - onair.P2_CS_N / onair.FS == pytest.approx(expected - .210)
    assert onair.pactor2.cs_slot(onair.pactor2.PATHS[0]) - .810 - settle == pytest.approx(answer)
    assert onair.ANSWER_D_S - settle - .010 == pytest.approx(.030 if name == 'x6100_relay' else -.065)


def test_ota_launch_claim_precedes_helper_and_resolved_limits_reach_every_owner(tmp_path, monkeypatch, capsys):
    from hfmodem.core.x6100_pc import session_warning
    from hfmodem.tests import fakeclaim
    monkeypatch.delenv('HFMODEM_STATION', raising=False)
    monkeypatch.delenv('HFMODEM_RIG', raising=False)
    monkeypatch.setattr(core_rig, 'Timer', Timer)
    admissions = fakeclaim.install(monkeypatch, spawner=forbid)
    line = Line()
    line.on_outcome = line.off_outcome = 'accepted'
    driver, settings, played = Driver(Clock(), line), [], []
    def helper(endpoint, **kw):
        assert admissions == ['inherited']
        settings.append(kw)
        driver.limits = (kw['max_key_s'], kw['voice_max_key_s'], kw['tune_max_key_s'])
        driver.profile_name = kw['profile_name']
        def opened():
            if not driver.opens:
                kw['warning'](session_warning(driver))
            driver.opens += 1
        driver.open = opened
        return driver
    monkeypatch.setattr(cat, 'X6100PcCat', helper)
    for field in ('ptt_device', 'find_rigctl', 'LineKeyer'):
        monkeypatch.setattr(ota, field, forbid)
    for field in ('_argv', '_open', '_once'):
        monkeypatch.setattr(ota.Rig, field, forbid)
    monkeypatch.setattr(ota, 'find_device', lambda *a, **kw: 'fake-audio')
    monkeypatch.setattr(ota.session, 'build_session', lambda *a, **kw: np.ones(5760))
    monkeypatch.setattr(ota.session, 'write_wav', lambda *a: None)
    monkeypatch.setattr(ota, '_record', lambda *a, **kw: None)
    monkeypatch.setattr(ota, '_decode', lambda *a: None)
    monkeypatch.setattr(ota.time, 'sleep', lambda *a: None)
    def play(audio, device, max_key, rig, **kw):
        assert rig.last is kw['prepared_key'] and rig.last.token is None
        assert rig.core.max_key_s == max_key == 60
        assert kw['settle'] == .05
        assert kw['prepared_key'](True)
        kw['prepared_key'](False)
        played.append(rig.last.token.seq)
    monkeypatch.setattr(ota, '_play', play)
    args = SimpleNamespace(rig='x6100_relay', serial='fake', baud=0, mycall='W9SSJ',
        dxcall='N0DX', max_key=80., dry_run=False, dial=7100000, outdir=str(tmp_path),
        data=False, message='', audio_in='fake-in', audio_out='fake-out',
        attempts=2, listen=.1, gap=0., sl=2, band='40m')
    ota.run(args)
    assert settings[0]['max_key_s'] == 60
    assert settings[0]['voice_max_key_s'] == 60 and settings[0]['tune_max_key_s'] == 20
    assert played == [1, 2] and driver.closed
    assert admissions == ['inherited', 'opened', 'failed']
    text = capsys.readouterr().out
    assert text.count('Serial close does not unkey') == 1
    assert text.count('Gridded lead loses scheduler holdback') == 1
    assert 'Finite/unattended limit 60 s' in text and 'standalone --max-key' in text


def test_tune_prepares_physical_settle_and_restores_power_after_cleanup(owner, monkeypatch):
    rig, driver, line, clock = owner
    line.on_outcome = line.off_outcome = 'accepted'
    audio_lengths = []
    monkeypatch.setattr(ota, '_warm_output', lambda *a: None)
    monkeypatch.setattr(ota, 'sleep_until', lambda *a: False)
    monkeypatch.setattr(ota, 'play_drained', lambda audio, *a, **kw: audio_lengths.append(len(audio)))
    onair.tune_carrier(rig, 'fake', 25., .1, max_key_s=20., rig_name='x6100_relay')
    assert audio_lengths == [int((20 - .05) * ota.FS)]
    assert rig.last.settle_s == .05 and rig.last.token.deadline == 20
    assert driver.key_limit_s() == 20 and line.edges == [(1, True), (1, False)]
    assert not driver._intervals and rig.pin is None
    assert driver.commands[-1] == ('power', 5.)


@pytest.mark.parametrize('name,import_tr', [('ft891', .055), ('ftdx10', .070)])
def test_line_profiles_retain_import_time_tr_and_exact_budget_output(name, import_tr, monkeypatch, capsys):
    monkeypatch.setenv('HFMODEM_RIG', 'x6100_relay')
    monkeypatch.setattr(onair, 'TR_SWITCH_S', import_tr)
    args = SimpleNamespace(rig=name, max_key=40.)
    assert cat.resolve_run(args) is None
    assert vars(args) == dict(rig=name, max_key=40.)
    assert capsys.readouterr().out == ''
    assert onair._budget(1.25, .185, RIGS[name]['settle']) == (True,
        'cycle budget: settle 0.040 + packet 0.960 = 1.000 keyed of 1.250 s, '
        f'leaving 250 ms clear; holds an answer whole for d {import_tr*1000:.0f}-130 ms, '
        f'of which {import_tr*1000:.0f}-107 can be read, '
        'against a measured peer at 87-134 (median 96); '
        'TX offset 0.185 assumes d 105 ms')


@pytest.mark.parametrize('settle,onset,lost', [(.050, .158, .122), (.145, .132, .001)])
def test_grid_keeps_audio_fixed_when_fake_rf_onset_loses_the_head(owner, tmp_path, monkeypatch, settle, onset, lost):
    rig, driver, line, clock = owner
    monkeypatch.setattr(onair.threading, 'Thread', lambda **kw: SimpleNamespace(start=lambda: None))
    stream = _Stream()
    tx = onair.RadioTx(rig, transmit=True, outdir=tmp_path, settle=settle)
    tx.live = stream
    at = 96000
    holdback, dispatch = .013, .001
    stream.samples = at - round((settle - holdback - dispatch) * onair.FS)
    first, end = stream.transmit(np.ones(5760), at=at, settle=settle,
        key=tx._p3_key_guard(rig.ptt, audio=np.ones(5760), at=at), max_key=40)
    lead = (first - stream.keyed_at) / onair.FS
    assert (first, end) == (at, at + 5760)
    assert lead == pytest.approx(settle - holdback - dispatch)
    assert max(0, onset - lead) == pytest.approx(lost)
    assert rig.core.attempts[1].on.state == 'pending'


def test_prearm_pin_keeps_cat_clock_domain_through_first_prepare(owner):
    rig, driver, line, clock = owner
    line.on_outcome = line.off_outcome = 'accepted'
    original_clock = driver.clock
    pin = rig.core._dial_protection
    pin_start = driver._intervals[pin][0]
    card_now = lambda: 1200
    key = rig.prepare(duration_s=.12, settle_s=.05, sample_now=card_now,
                      deadline_index=6000)
    assert driver.clock is original_clock
    assert driver._intervals[pin][0] == pin_start
    assert driver._intervals[key.protection][0] == int(driver.clock()) + 4800
    with pytest.raises(RigError, match='quiet'):
        driver.command('f')
    assert key(True) and rig.core.owns_key(key.token)
    key(False)
    assert driver._intervals == {pin: (pin_start, None)}
    with pytest.raises(RigError, match='quiet'):
        driver.command('f')


def test_thousands_of_finished_prepared_keys_leave_only_live_preparations(owner):
    rig, driver, line, clock = owner
    line.on_outcome = line.off_outcome = 'accepted'
    first = None
    for generation in range(1, 3001):
        key = rig.prepare(duration_s=.12, settle_s=.05)
        first = first or key
        assert key(True) and key.token.seq == generation
        key(False)
        assert rig.prepared == [] and len(rig.core.attempts) <= 2
    current = rig.prepare(duration_s=.12, settle_s=.05)
    assert current(True)
    first.cancel()
    assert rig.core.owns_key(current.token) and rig.prepared == [current]
    rig.last = first
    rig.account(lambda: pytest.fail('pruned successful generation fenced current exchange'))
    rig.last = current
    rig.finish_exchange()
    assert not rig.prepared and not driver._intervals
