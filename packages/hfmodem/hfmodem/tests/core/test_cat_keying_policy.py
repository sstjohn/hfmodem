# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Asynchronous policy with no device, daemon, audio stream or real timer."""
from contextlib import contextmanager
import json
import signal
import threading
from types import SimpleNamespace as NS
import time

import numpy as np
import pytest

from hfmodem.core import rig as module, x6100_pc as pc
from hfmodem.core.audio import ReplayAudio
from hfmodem.core.operations import ResourceClosed
from hfmodem.core.ptt import PttError
from hfmodem.core.regulatory import Control, Unregulated, centred
from hfmodem.core.rig import Rig, RigError, unkey_on_signal
from hfmodem.core.x6100_pc import Receipt, X6100PcCat
from hfmodem.station.arbiter import LIVE, TxArbiter, TxRequest, Refused
from hfmodem.tests.core.fakerig import FakePtt


class Clock:
    def __init__(self):
        self.now = 1000.

    def __call__(self):
        return self.now


class Timer:
    def __init__(self, seconds, function, args=()):
        self.interval, self.function, self.args = seconds, function, args
        self.cancelled = False

    def start(self):
        pass

    def cancel(self):
        self.cancelled = True

    def fire(self):
        self.function(*self.args)


class Cat(X6100PcCat):
    def __init__(self, clock):
        super().__init__('fake', profile='x6100')
        self.clock = lambda: clock() * 48000
        self.frequency = 7100000
        self.queries = self.holds = 0
        self.closed = False
        self.no_read = False

    def open(self):
        pass

    def close(self):
        self.closed = True

    def identify(self):
        return 'X6100'

    def sole_ptt_owner(self, notes):
        notes.append('fake exclusive CAT owner')
        return True

    def freq(self):
        self.queries += 1
        self._check(time.monotonic() + 1.25, False)
        if self.no_read:
            raise RigError('missing dial reply')
        return self.frequency

    def set_freq(self, hz):
        self.frequency = hz

    @contextmanager
    def hold(self, deadline_index=None):
        self.holds += 1
        with super().hold(deadline_index) as held:
            yield held

    @contextmanager
    def try_hold(self, deadline_index=None):
        self.holds += 1
        with super().try_hold(deadline_index) as held:
            yield held


class Line:
    asynchronous = True
    port = 'fake'
    released_low = None

    def __init__(self):
        self.receipts, self.edges = {}, []
        self.state = None
        self.senses = 0
        self.on_outcome = self.off_outcome = None
        self.fail_on = self.fail_off = False
        self.released = False

    def submit(self, on, generation):
        if (generation, on) in self.receipts:
            return self.receipts[generation, on]
        self.edges.append((generation, on))
        if (self.fail_on if on else self.fail_off):
            raise PttError('failed write')
        receipt = self.receipts[generation, on] = Receipt(generation, on)
        state = self.on_outcome if on else self.off_outcome
        if state:
            receipt.update(state, 'fake outcome', 'RPRT -1' if state == 'negative' else '')
        return receipt

    def sense(self):
        self.senses += 1
        return self.state

    def release(self):
        self.released = True


no_windows_cat = pytest.mark.posix_only('Windows refuses a CAT key-up that no native deadman gates')
pending_off_gates = pytest.mark.posix_only(
    'on Windows a key waits for the OFF before it: test_windows_key_lease')


@pytest.fixture
def radio(monkeypatch):
    monkeypatch.setattr(module, 'Timer', Timer)
    clock, line = Clock(), Line()
    cat = Cat(clock)
    rig = Rig(model='generic', identity='', cat=cat, ptt=line,
              profile=Unregulated(because='offline test'), control=Control.LOCAL,
              transmit=True, configured_dial_hz=7100000, clock=clock)
    rig.arm()
    rig.panic_unkey = lambda why: pytest.fail(f'line panic: {why}')
    yield rig, cat, line, clock
    for receipt in list(line.receipts.values()):
        receipt.update('accepted')
    rig.close()


def key(rig, **kwargs):
    return rig.key(centred(rig._dial_hz or 7100000, 500), why='test', duration_s=.96, **kwargs)


@pending_off_gates
@pytest.mark.parametrize('sense', [None, True])
def test_pending_receipts_and_cached_sense_do_not_gate_next_key(radio, sense):
    rig, cat, line, clock = radio
    line.state = sense
    token = key(rig)
    assert token.generation == token.seq == 1 and rig.keyed
    watchdog = rig._timer
    rig.unkey(token)
    rig.unkey(token)
    assert not rig.keyed and watchdog.cancelled
    assert line.edges == [(1, True), (1, False)] and line.senses == 1
    assert rig.attempts[1].off.state == 'pending'
    assert cat._intervals
    clock.now += .29
    with pytest.raises(RigError, match='quiet'):
        cat._check(time.monotonic() + 1.25, False)
    next_token = key(rig)
    assert next_token.seq == 2 and rig.keyed and not rig.retired
    rig.unkey(token)
    watchdog.fire()
    assert rig.keyed and line.edges == [(1, True), (1, False), (2, True)]
    rig.unkey(next_token)


@pending_off_gates
@pytest.mark.parametrize('outcome', ['negative', 'transport_error', 'expired', 'unknown'])
def test_failed_on_is_attempt_local_and_never_panics(radio, outcome):
    rig, cat, line, clock = radio
    first = key(rig)
    line.receipts[1, True].update(outcome, 'unknown cause', 'FA')
    assert not rig.keyed and not rig.retired
    assert outcome in rig.attempt_failed(first)
    assert line.edges == [(1, True), (1, False)]
    second = key(rig)
    line.receipts[1, False].update('negative', 'old OFF')
    assert rig.keyed and not rig.retired
    assert rig.attempt_failed(second) == ''
    rig.unkey(second)


@pytest.mark.parametrize('outcome', ['accepted', 'negative', 'transport_error', 'expired'])
def test_off_accounting_keeps_cleanup_protection_until_terminal(radio, outcome):
    rig, cat, line, clock = radio
    token = key(rig)
    rig.unkey(token)
    timer = rig.attempts[1].cleanup_timer
    assert timer.interval == 3 and cat._intervals
    line.receipts[1, False].update(outcome, 'test evidence')
    assert timer.cancelled and not cat._intervals
    state = outcome if outcome in ('accepted', 'expired') else 'failed'
    report = rig.advisories[-1]
    assert report.startswith(f'Transmission 1: OFF {state}, RF state unknown.')
    assert ('success accounting fenced' in report) == (outcome != 'accepted')
    rig.unkey(token)
    assert line.edges == [(1, True), (1, False)]


@pending_off_gates
def test_missing_off_expires_only_at_three_second_timer_and_next_key_works(radio):
    rig, cat, line, clock = radio
    first = key(rig)
    rig.unkey(first)
    clock.now += .3
    assert line.receipts[1, False].state == 'pending'
    timer = rig.attempts[1].cleanup_timer
    clock.now += 2.7
    timer.fire()
    assert line.receipts[1, False].state == 'expired' and not cat._intervals
    assert not rig.retired
    second = key(rig)
    rig.unkey(second)


def test_watchdog_truncates_only_its_generation_and_posts_single_off(radio):
    rig, cat, line, clock = radio
    stopped = []
    rig.stop_audio = stopped.append
    first = key(rig, settle_s=.145)
    watchdog = rig._timer
    assert first.deadline == pytest.approx(3.105)
    watchdog.fire()
    assert stopped == [first] and not rig.keyed and not rig.retired
    assert 'truncated' in rig.attempt_failed(first)
    rig.unkey(first)
    second = key(rig)
    watchdog.fire()
    assert rig.keyed and stopped == [first]
    rig.unkey(second)
    assert line.edges == [(1, True), (1, False), (2, True), (2, False)]


@pytest.mark.parametrize('kind,cap', [('voice', 7), ('tune', 4)])
def test_attended_caps_run_from_submission_without_watchdog_slack(radio, kind, cap):
    rig, cat, line, clock = radio
    setattr(rig, f'{kind}_max_key_s', cap)
    token = rig.key(centred(7100000, 500), why='operator', attended=True, open=True, key_kind=kind)
    assert token.deadline == cap and cat.key_limit_s() == cap
    rig.unkey(token)


@pending_off_gates
def test_failed_write_cleans_attempt_without_retirement(radio):
    rig, cat, line, clock = radio
    line.fail_on = True
    with pytest.raises(RigError, match='failed write'):
        key(rig)
    assert not rig.keyed and not rig.retired
    line.fail_on = False
    token = key(rig)
    rig.unkey(token)


def test_no_read_configured_frequency_through_arm_tune_pin_emission_and_key(radio):
    rig, cat, line, clock = radio
    cat.no_read = True
    rig._dial_hz, rig._dial_at = 0, None
    report = rig.arm()
    assert report.dial_hz == 7100000 and not report.ptt_proof_run
    assert rig.dial_provenance == 'configured' and rig._dial_at is None
    rig.tune(14286500)
    assert rig._dial_hz == 14285000 and rig._dial_at is None
    with rig.pin_dial():
        queries, holds = cat.queries, cat.holds
        clock.now += 45
        emission = centred(rig.dial(), 500)
        assert emission.dial_hz == 14285000
        assert (cat.queries, cat.holds) == (queries, holds)
        token = key(rig)
        rig.unkey(token)
    assert rig._dial_pins == 0


def test_absent_frequency_asks_operator_instead_of_using_zero(radio):
    rig, cat, line, clock = radio
    rig._dial_hz = 0
    rig._dial_at = rig.configured_dial_hz = None
    cat.no_read = True
    with pytest.raises(RigError, match='operator must supply the frequency'):
        rig.arm()
    assert not line.edges


def test_pin_bypasses_hold_query_and_age_gate_and_unpins_on_error(radio):
    rig, cat, line, clock = radio
    with pytest.raises(ValueError):
        with rig.pin_dial():
            initial = cat.queries, cat.holds
            clock.now += 61
            assert rig.dial() == 7100000
            assert (cat.queries, cat.holds) == initial
            token = key(rig)
            rig.unkey(token)
            line.receipts[1, False].update('accepted')
            with pytest.raises(RigError, match='quiet'):
                cat._check(time.monotonic() + 1.25, False)
            raise ValueError('cancel exchange')
    assert rig._dial_pins == 0 and not cat._intervals
    cat.frequency = 14285000
    rig.refresh_idle_dial()
    assert rig._dial_hz == 14285000 and rig.dial_provenance == 'read'
    rig.tune(7101500)
    assert rig.dial() == 7100000


def test_quiet_window_begins_1400ms_before_submission(radio):
    rig, cat, line, clock = radio
    scheduled = cat.clock() + 2 * 48000
    protection = cat.protect(scheduled, None)
    cat._check(time.monotonic() + 1.25, False)
    clock.now += .60
    with pytest.raises(RigError, match='quiet'):
        cat._check(time.monotonic() + 1.25, False)
    cat.unprotect(protection)
    cat._check(time.monotonic() + 1.25, False)


@pytest.mark.parametrize('seam', ['arbiter', 'rig'])
def test_active_1250ms_ordinary_request_does_not_move_scheduled_audio(radio, monkeypatch, seam):
    rig, cat, line, clock = radio
    audio = ReplayAudio(np.zeros(48000 * 4, np.int16))
    arb = TxArbiter(audio, rig)
    holds = cat.try_hold
    calls = []
    @contextmanager
    def busy(deadline_index=None):
        calls.append(True)
        if seam == 'rig' and len(calls) == 1:
            yield True
            return
        if seam == 'arbiter' or len(calls) == 2:
            cat._active_deadline = clock() + 1.25
        with holds(deadline_index) as held:
            yield held
    monkeypatch.setattr(cat, 'try_hold', busy)
    line.on_outcome = line.off_outcome = 'accepted'
    req = TxRequest(LIVE, 1, 'test', np.zeros(4800), emission=centred(7100000, 500),
                    at=12000, settle_s=.145)
    try:
        end = arb.submit(req)
        assert end == 16800 and arb.dropped_late == 0 and arb.sent == 1
        assert line.edges == [(1, True), (1, False)]
        assert any('queue delay possible' in text for text in rig.advisories)
        assert audio.transmitted
    finally:
        cat._active_deadline = None
        arb.close()


@pytest.mark.parametrize("on_outcome", [None, "accepted"])
def test_arbiter_pending_off_never_panics_and_late_failure_fences_accounting(radio, on_outcome):
    rig, cat, line, clock = radio
    audio = ReplayAudio(np.zeros(48000 * 4, np.int16))
    arb = TxArbiter(audio, rig)
    line.on_outcome = on_outcome
    req = TxRequest(LIVE, 1, 'test', np.zeros(4800), emission=centred(7100000, 500), at=12000)
    try:
        assert arb.submit(req) == 16800
        assert arb.sent == 0 and not rig.retired
        rig.attempts[1].cleanup_timer.fire()
        assert arb.sent == 0
        records = []
        while not arb.records.empty():
            records.append(arb.records.get_nowait())
        assert any(r['outcome'] == 'accounting failed' for r in records)
    finally:
        arb.close()


@pytest.mark.parametrize('path', ['close', 'panic', 'abandon', 'signal'])
def test_indirect_cleanup_paths_use_single_bounded_off(radio, monkeypatch, path):
    rig, cat, line, clock = radio
    line.off_outcome = 'accepted'
    token = key(rig)
    assert rig.owns_key(token)
    if path == 'close':
        rig.close()
    elif path == 'abandon':
        rig._abandon_key('cancelled')
    elif path == 'panic':
        module.Rig.panic_unkey(rig, 'fatal caller')
    else:
        class Exit(Exception): pass
        monkeypatch.setattr(module, 'arm_deadman', lambda seconds: None)
        monkeypatch.setattr(module.os, '_exit', lambda status: (_ for _ in ()).throw(Exit(status)))
        with unkey_on_signal(lambda: rig):
            with pytest.raises(Exit):
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
    assert line.edges == [(1, True), (1, False)] and rig.released_low is None
    assert not rig.keyed


def test_line_backend_keeps_unknown_low_gate_and_stale_dial_gate(radio):
    rig, cat, async_line, clock = radio
    line = FakePtt()
    rig.ptt = line
    rig.line_state = 'unconfirmed'
    with pytest.raises(RigError, match='unconfirmed'):
        key(rig)
    rig.line_state = 'low'
    clock.now += 31
    with pytest.raises(RigError, match='stale'):
        key(rig)
    rig.ptt = async_line


def test_line_backend_still_panics_on_high_after_unkey(radio, monkeypatch):
    rig, cat, async_line, clock = radio
    line = FakePtt()
    rig.ptt = line
    monkeypatch.setattr(line, 'sense', lambda: True)
    panics = []
    monkeypatch.setattr(rig, 'panic_unkey', panics.append)
    rig.unkey()
    assert panics == ['the keying line reads high after deassert']
    rig.ptt = async_line


@pending_off_gates
def test_unkey_overtaking_submit_never_rearms_watchdog_or_clears_new_key(radio, monkeypatch):
    rig, cat, line, clock = radio
    submit = line.submit
    def overtaken(on, generation):
        if on:
            rig.unkey()
        return submit(on, generation)
    monkeypatch.setattr(line, 'submit', overtaken)
    first = key(rig)
    assert not rig.keyed and rig._timer is None
    assert 'overtook' in rig.attempt_failed(first)
    monkeypatch.setattr(line, 'submit', submit)
    second = key(rig)
    rig.unkey(first)
    assert rig.keyed
    rig.unkey(second)
    assert line.edges.count((1, False)) == 1


@pending_off_gates
def test_negative_on_returned_at_submission_is_failed_attempt_not_retirement(radio):
    rig, cat, line, clock = radio
    line.on_outcome = 'negative'
    first = key(rig)
    assert not rig.keyed and rig._timer is None and not rig.retired
    assert 'ON negative' in rig.attempt_failed(first)
    line.on_outcome = None
    second = key(rig)
    rig.unkey(second)


@pending_off_gates
def test_off_write_failure_fences_only_the_attempt(radio):
    rig, cat, line, clock = radio
    first = key(rig)
    line.fail_off = True
    rig.unkey(first)
    rig.unkey(first)
    assert not rig.keyed and not rig.retired and not cat._intervals
    assert 'OFF submission failed' in rig.attempt_failed(first)
    assert line.edges.count((1, False)) == 3
    rig._drain_cat()
    assert line.edges.count((1, False)) == 3
    assert 'no further OFF writes' in rig.advisories[-1]
    line.fail_off = False
    second = key(rig)
    rig.unkey(second)


def test_audio_device_arm_failure_is_preserved_and_never_submits_on(radio, monkeypatch):
    rig, cat, line, clock = radio
    audio = ReplayAudio(np.zeros(48000, np.int16))
    arb = TxArbiter(audio, rig)
    def failed(*args, **kwargs):
        raise RuntimeError('audio device lost')
    monkeypatch.setattr(audio, 'arm_burst', failed)
    req = TxRequest(LIVE, 1, 'test', np.zeros(4800), emission=centred(7100000, 500), at=12000)
    with pytest.raises(RuntimeError, match='audio device lost'):
        arb.submit(req)
    assert not line.edges and not cat._intervals
    arb.close()


def test_long_cat_burst_is_truncated_once_and_next_request_remains_available(radio):
    rig, cat, line, clock = radio
    rig.max_key_s = 1.
    line.on_outcome = line.off_outcome = 'accepted'
    audio = ReplayAudio(np.zeros(48000 * 8, np.int16))
    arb = TxArbiter(audio, rig)
    req = TxRequest(LIVE, 1, 'test', np.zeros(48000 * 2), emission=centred(7100000, 500),
                    at=12000, settle_s=.145)
    with pytest.raises(Refused, match='transmission truncated'):
        arb.submit(req)
    assert len(audio.transmitted) == 1
    assert len(audio.transmitted[0][1]) == int((1 - .145) * 48000)
    assert line.edges == [(1, True), (1, False)] and not rig.retired
    following = TxRequest(LIVE, 2, 'test', np.zeros(4800), emission=centred(7100000, 500))
    arb.submit(following)
    assert line.edges == [(1, True), (1, False), (2, True), (2, False)]
    arb.close()


def test_missed_hold_deadline_still_submits_without_waiting(radio):
    rig, cat, line, clock = radio
    token = key(rig, deadline_index=cat.clock())
    assert rig.keyed and line.edges == [(1, True)]
    assert any('deadline missed' in text for text in rig.advisories)
    rig.unkey(token)


@pytest.mark.parametrize('path', ['close', 'panic'])
def test_shutdown_drain_uses_remaining_off_budget_and_retains_receipt(radio, monkeypatch, path):
    rig, cat, line, clock = radio
    token = key(rig)
    rig.unkey(token)
    receipt = rig.attempts[1].off
    clock.now += 1.25
    budgets = []
    def expire(done, deadline):
        budgets.append(deadline - time.monotonic())
        return False
    monkeypatch.setattr(module, 'sleep_until', expire)
    monkeypatch.setattr(module.time, 'monotonic', clock)
    if path == 'close':
        rig.close()
    else:
        module.Rig.panic_unkey(rig, 'indirect fatal')
    assert budgets == [1.75] and receipt.state == 'expired'
    assert line.edges == [(1, True), (1, False)]
    assert rig.attempts[1].off is receipt and not cat._intervals


@pytest.mark.parametrize('operation', ['dial', 'tune'])
def test_inflight_read_does_not_hold_rig_lock_or_overwrite_exchange_pin(radio, monkeypatch, operation):
    import threading
    rig, cat, line, clock = radio
    entered, release = threading.Event(), threading.Event()
    errors = []
    def read():
        entered.set()
        release.wait()
        return 14285000
    monkeypatch.setattr(cat, 'freq', read)
    writes = []
    monkeypatch.setattr(cat, 'set_freq', writes.append)
    def ordinary():
        try:
            rig.dial() if operation == 'dial' else rig.tune(7101500)
        except BaseException as exc:
            errors.append(exc)
    worker = threading.Thread(target=ordinary)
    worker.start()
    try:
        assert entered.wait(20)
        acquired = rig._lock.acquire(blocking=False)
        if acquired:
            rig._lock.release()
        assert acquired, 'ordinary CAT retained the key admission lock'
        with rig.pin_dial():
            token = key(rig)
            assert rig.keyed and not release.is_set()
            rig.unkey(token)
            release.set()
            worker.join(20)
            assert not worker.is_alive()
            assert rig.dial() == 7100000
    finally:
        release.set()
        worker.join(20)
    assert not errors
    assert not writes


def test_only_a_live_cat_read_can_skip_the_dial_write(radio, monkeypatch):
    rig, cat, line, clock = radio
    writes = []
    monkeypatch.setattr(cat, 'set_freq', writes.append)
    assert rig.tune(7101500) == 7100000
    assert not writes
    cat.no_read = True
    assert rig.tune(7101500) == 7100000
    assert writes == [7100000] and rig.dial_provenance == 'pinned'


def test_key_during_dial_read_cancels_the_move(radio, monkeypatch):
    rig, cat, line, clock = radio
    def read():
        rig.unkey(key(rig))
        return 7100000
    monkeypatch.setattr(cat, 'freq', read)
    with pytest.raises(module.RigBusy, match='interrupted'):
        rig.tune(14286500)
    assert cat.frequency == rig._dial_hz == 7100000


def test_missing_tune_read_preserves_last_successful_dial_before_configured_fallback(radio):
    rig, cat, line, clock = radio
    read_at = rig._dial_at
    cat.no_read = True
    rig.tune(14286500)
    assert rig._dial_hz == 7100000 and rig._dial_at == read_at
    assert rig.dial_provenance == 'pinned'
    assert rig.configured_dial_hz == 14285000
    assert any('using pinned 7100000' in text for text in rig.advisories)
    token = key(rig)
    rig.unkey(token)


def test_unkey_before_token_handoff_is_a_failed_attempt(radio, monkeypatch):
    rig, cat, line, clock = radio
    submit = line.submit
    def raced(on, generation):
        receipt = submit(on, generation)
        if on:
            register = receipt.add_done_callback
            def callback(function):
                rig.unkey()
                return register(function)
            receipt.add_done_callback = callback
        return receipt
    monkeypatch.setattr(line, 'submit', raced)
    token = key(rig)
    assert not rig.owns_key(token) and 'overtook' in rig.attempt_failed(token)
    assert line.edges == [(1, True), (1, False)]


def test_thousands_of_cat_attempts_prune_after_off_accounting_and_ignore_late_handlers(radio):
    rig, cat, line, clock = radio
    line.on_outcome = line.off_outcome = 'accepted'
    first = key(rig)
    old_attempt = rig.attempts[first.seq]
    rig.unkey(first)
    for generation in range(2, 3001):
        token = key(rig)
        assert token.seq == generation
        rig.unkey(token)
        assert len(rig.attempts) <= 2
        rig.advisories.clear()
    assert set(rig.attempts) == {2999, 3000} and not cat._intervals
    current = key(rig)
    stopped = []
    rig.stop_audio = stopped.append
    late = Receipt(first.seq, True)
    late.update('negative', 'late outcome')
    rig._cat_on_done(first, late)
    rig.record_truncation(first, 'late truncation')
    rig._cat_off_done(old_attempt, old_attempt.off)
    rig.unkey(first)
    arb = object.__new__(TxArbiter)
    arb.rig = rig
    arb._account_cat(None, first, 0)
    assert rig.owns_key(current) and not stopped and rig.attempt_failed(current) == ''
    assert first.seq not in rig.attempts


@pending_off_gates
def test_old_cat_attempt_stays_until_its_off_accounting_finishes(radio):
    rig, cat, line, clock = radio
    first = key(rig)
    rig.unkey(first)
    for _ in range(3):
        token = key(rig)
        rig.unkey(token)
        line.receipts[token.seq, False].update('accepted')
    assert first.seq in rig.attempts
    protection = rig.attempts[first.seq].protection
    assert protection in cat._intervals
    line.receipts[first.seq, False].update('accepted')
    assert first.seq not in rig.attempts and protection not in cat._intervals


def make_real_radio(monkeypatch):
    monkeypatch.setattr(module, 'Timer', Timer)
    clock = Clock()
    monkeypatch.setattr(pc.time, 'monotonic', clock)
    cat = Cat(clock)
    cat._helper = NS()
    warnings = []
    cat.warning = warnings.append
    line = cat.keying_line()
    rig = Rig(model='generic', identity='', cat=cat, ptt=line,
              profile=Unregulated(because='offline test'), control=Control.LOCAL,
              transmit=True, configured_dial_hz=7100000, clock=clock)
    rig.arm()
    return rig, cat, line, clock, warnings


@pytest.fixture
def real_radio(monkeypatch):
    radio = make_real_radio(monkeypatch)
    rig, cat, line, clock, warnings = radio
    yield radio
    try:
        rig.unkey()
    except ResourceClosed:
        return    # the test closed the rig itself
    for receipt in list(line.receipts.values()):
        receipt.update('accepted')
    rig.close()


def posted_keys(cat):
    return [message for data in cat._outbox
            if (message := json.loads(data))['op'] == 'key']


def daemon_outcome(cat, receipt, state):
    cat._message(dict(op='receipt', generation=receipt.generation, on=receipt.on,
                      attempt=getattr(receipt, 'attempt', 0), state=state,
                      detail='injected daemon outcome', raw='RPRT -1' if state == 'negative' else '',
                      provenance='daemon evidence only; RF unknown'))


@no_windows_cat
@pytest.mark.parametrize('outcome', ['negative', 'unknown', 'transport_error', 'expired'])
def test_real_line_off_retries_are_bounded_and_report_exhaustion(real_radio, outcome):
    rig, cat, line, clock, warnings = real_radio
    token = key(rig)
    rig.unkey(token)
    attempt = rig.attempts[token.seq]
    receipts = []
    for index in range(3):
        receipt, timer = attempt.off, attempt.cleanup_timer
        receipts.append(receipt)
        assert timer.interval == 3.
        if outcome == 'expired':
            clock.now += 3.
            timer.fire()
        else:
            daemon_outcome(cat, receipt, outcome)
        assert receipt.state == outcome and timer.cancelled
        offs = [m for m in posted_keys(cat) if not m['on']]
        assert len(offs) == min(index + 2, 3)
        assert bool(cat._intervals) == (index < 2)
        assert attempt.accounted == (index == 2)
        assert rig.attempt_failed(token)
        assert not rig.keyed and not rig.retired
    assert len({id(r) for r in receipts}) == 3
    assert [m['attempt'] for m in offs] == [0, 1, 2]
    assert all(r.state == outcome for r in receipts)
    assert 'OFF failed' in rig.advisories[-1] and 'no further OFF writes' in rig.advisories[-1]
    rig.unkey(token)
    rig._drain_cat()
    line.release()
    rig.close()
    assert len([m for m in posted_keys(cat) if not m['on']]) == 3
    assert len([m for m in posted_keys(cat) if m['on']]) == 1
    assert any('no further OFF writes' in text for text in warnings)


@no_windows_cat
def test_real_line_accepted_retry_preserves_failed_transmission_accounting(real_radio):
    rig, cat, line, clock, warnings = real_radio
    token = key(rig)
    daemon_outcome(cat, rig.attempts[token.seq].on, 'accepted')
    rig.unkey(token)
    attempt = rig.attempts[token.seq]
    audio = ReplayAudio(np.zeros(48000, np.int16))
    arb = TxArbiter(audio, rig)
    req = TxRequest(LIVE, 1, 'test', np.zeros(4800), emission=centred(7100000, 500))
    arb._account_cat(req, token, 4800)
    first = attempt.off
    daemon_outcome(cat, first, 'negative')
    assert len([m for m in posted_keys(cat) if not m['on']]) == 2
    second = attempt.off
    assert second is not first and cat._intervals
    daemon_outcome(cat, second, 'accepted')
    assert attempt.accounted and not cat._intervals
    assert rig.attempt_failed(token) and first.state == 'negative'
    assert attempt.off.state == 'accepted' and arb.sent == 0
    records = []
    while not arb.records.empty():
        records.append(arb.records.get_nowait())
    assert [r['outcome'] for r in records] == ['accounting pending', 'accounting failed']
    assert rig.advisories[-1].startswith('Transmission 1: OFF accepted, RF state unknown.')
    rig.unkey(token)
    assert len([m for m in posted_keys(cat) if not m['on']]) == 2
    arb.close()


@no_windows_cat
def test_real_line_helper_attempts_beyond_main_cap_are_evidence_only(real_radio):
    rig, cat, line, clock, warnings = real_radio
    token = key(rig)
    rig.unkey(token)
    attempt = rig.attempts[token.seq]
    for _ in range(3):
        daemon_outcome(cat, attempt.off, 'negative')
    assert attempt.off_count == 3 and attempt.accounted
    before = dict(line.receipts)
    posts = list(posted_keys(cat))
    timer = attempt.cleanup_timer
    for index in range(3, 103):
        state = 'accepted' if index == 102 else 'negative'
        evidence = f'helper generation 1, OFF attempt {index + 1}: {state}; RF state unknown'
        if state != 'accepted':
            evidence += '; still sending OFF'
        cat._message(dict(op='receipt', generation=1, on=False, attempt=index,
                          state=state, detail='', raw='', provenance='daemon evidence', warning=evidence))
        assert warnings[-1] == evidence
        assert line.receipts == before and posted_keys(cat) == posts
        assert attempt.off_count == 3 and attempt.off.state == 'negative' and attempt.accounted
        assert attempt.cleanup_timer is timer and not cat._intervals
    line.release()
    rig._drain_cat()
    assert posted_keys(cat) == posts
    assert [m['attempt'] for m in posts if not m['on']] == [0, 1, 2]


@no_windows_cat
@pytest.mark.parametrize('error', [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize('seam', ['submit', 'handoff'])
def test_real_line_unexpected_key_exception_cleans_up_and_next_key_succeeds(real_radio, monkeypatch, error, seam):
    rig, cat, line, clock, warnings = real_radio
    submit = line.submit
    keyed = type(rig).keyed
    armed = False
    def interrupted(on, generation):
        nonlocal armed
        if on and seam == 'submit':
            raise error('injected key interruption')
        receipt = submit(on, generation)
        if on:
            armed = True
        return receipt
    def state(self):
        nonlocal armed
        if self is rig and armed:
            armed = False
            raise error('injected key interruption')
        return keyed.fget(self)
    with monkeypatch.context() as patch:
        patch.setattr(line, 'submit', interrupted)
        if seam == 'handoff':
            patch.setattr(type(rig), 'keyed', property(state))
        with pytest.raises(error, match='injected key interruption'):
            key(rig)
    assert not rig.keyed and rig._timer is None
    assert rig.attempts[1].off is not None
    assert [m['on'] for m in posted_keys(cat)].count(False) == 1
    second = key(rig)
    assert second.seq == 2 and rig.keyed and rig._timer is not None
    rig.unkey(second)


@pytest.mark.parametrize('seam', ['set_key_limit', '_prune_cat_attempts'])
def test_key_setup_interrupt_releases_protection_and_next_key_works(radio, monkeypatch, seam):
    rig, cat, line, clock = radio
    line.off_outcome = 'accepted'
    def interrupted(*args):
        raise KeyboardInterrupt('injected setup interruption')
    with monkeypatch.context() as patch:
        patch.setattr(cat if seam == 'set_key_limit' else rig, seam, interrupted)
        with pytest.raises(KeyboardInterrupt, match='injected setup interruption'):
            key(rig)
    assert not cat._intervals and not rig.keyed and rig._timer is None
    assert line.edges == [(1, False)]
    assert rig.attempts[1].accounted
    second = key(rig)
    assert second.seq == 2 and rig.keyed
    rig.unkey(second)
    assert not cat._intervals


@no_windows_cat
def test_main_cleanup_timer_precedes_helper_tick_through_real_line(real_radio):
    rig, cat, line, clock, warnings = real_radio
    events, writes = [], []
    scheduler = pc.Scheduler(events.append, clock=clock)
    def requests():
        while cat._outbox:
            scheduler.request(json.loads(cat._outbox.popleft()))
    def receipts():
        while events:
            cat._message(events.pop(0))
    def write():
        scheduler.write(lambda data: writes.append(data) or len(data))
    token = key(rig)
    requests()
    write()
    scheduler.feed(b'set_ptt: 1\nRPRT 0\n')
    receipts()
    rig.unkey(token)
    requests()
    write()
    receipts()
    attempt = rig.attempts[token.seq]
    first = attempt.off
    clock.now += pc.OFF_S
    attempt.cleanup_timer.fire()
    assert first.state == 'expired' and attempt.off.attempt == 1
    assert scheduler._off(token.seq)['state'] == 'written'
    requests()
    assert not scheduler.closing and scheduler.discard
    receipts()
    scheduler.discard = False
    write()
    write()
    scheduler.feed(b'set_ptt: 0\nRPRT 0\n')
    receipts()
    requests()
    assert writes == [b'+T 1\n', b'+T 0\n', b'+T 0\n']
    assert first.state == 'expired' and attempt.off.state == 'accepted'
    assert attempt.off.attempt == 1 and attempt.accounted and rig.attempt_failed(token)
    assert not cat._intervals and cat.ptt_state() is False
    assert not scheduler.closing and cat.failure is None


@no_windows_cat
@pytest.mark.parametrize('accepted_attempt', [0, 2, 3, 102])
def test_late_off_acceptance_updates_cache_without_success_credit(real_radio, accepted_attempt):
    rig, cat, line, clock, warnings = real_radio
    token = key(rig)
    rig.unkey(token)
    attempt = rig.attempts[token.seq]
    for _ in range(3):
        clock.now += pc.OFF_S
        attempt.cleanup_timer.fire()
    assert attempt.accounted and cat.ptt_state() is None
    failed = rig.attempt_failed(token)
    before = dict(line.receipts)
    posts = list(posted_keys(cat))
    callbacks = []
    for receipt in before.values():
        if not receipt.on:
            receipt.add_done_callback(lambda item: callbacks.append(item.attempt))
    assert callbacks == [0, 1, 2]
    callbacks.clear()
    cat._message(dict(op='receipt', generation=token.seq, on=False, attempt=accepted_attempt,
                      state='accepted', detail='late daemon acceptance', raw='RPRT 0',
                      provenance='daemon evidence only; RF unknown'))
    assert cat.ptt_state() is False and line.sense() is False
    assert f'Transmission 1: OFF accepted late (attempt {accepted_attempt}), RF state unknown' in warnings
    assert line.receipts == before and not callbacks
    assert all(line.receipts[1, False, i].state == 'expired' for i in range(3))
    assert attempt.accounted and rig.attempt_failed(token) == failed and failed
    daemon_outcome(cat, attempt.off, 'expired')
    assert cat.ptt_state() is False
    line.release()
    rig._drain_cat()
    assert posted_keys(cat) == posts


@no_windows_cat
@pytest.mark.parametrize('accepted_attempt', [0, 3])
def test_late_old_off_acceptance_cannot_change_new_generation(real_radio, accepted_attempt):
    rig, cat, line, clock, warnings = real_radio
    first = key(rig)
    rig.unkey(first)
    old = rig.attempts[first.seq]
    for _ in range(3):
        clock.now += pc.OFF_S
        old.cleanup_timer.fire()
    second = key(rig)
    daemon_outcome(cat, rig.attempts[second.seq].on, 'accepted')
    assert cat.ptt_state() is True
    cat._message(dict(op='receipt', generation=first.seq, on=False, attempt=accepted_attempt,
                      state='accepted', detail='', raw='', provenance='daemon evidence'))
    assert cat.ptt_state() is True
    assert old.off.state == 'expired' and old.accounted
    rig.unkey(second)


@no_windows_cat
def test_late_off_evidence_prunes_after_failed_receipts_finish_accounting(real_radio):
    rig, cat, line, clock, warnings = real_radio
    first = key(rig)
    rig.unkey(first)
    attempt = rig.attempts[first.seq]
    clock.now += pc.OFF_S
    attempt.cleanup_timer.fire()
    expired = line.receipts[first.seq, False, 0]
    daemon_outcome(cat, expired, 'accepted')
    assert cat.ptt_state() is False and expired.state == 'expired'
    clock.now += pc.OFF_S
    attempt.cleanup_timer.fire()
    assert attempt.accounted and attempt.off.state == 'expired'
    assert [m['attempt'] for m in posted_keys(cat) if not m['on']] == [0, 1]
    for _ in range(4):
        token = key(rig)
        rig.unkey(token)
        daemon_outcome(cat, rig.attempts[token.seq].off, 'accepted')
    assert first.seq not in line._off_at
    assert not any(g == first.seq for g, on, index in line.receipts)
    assert len(line.receipts) <= 4
    assert len(line._late_off) <= 2


@no_windows_cat
def test_off_timer_expiring_during_acceptance_dispatch_keeps_late_evidence(real_radio, monkeypatch):
    rig, cat, line, clock, warnings = real_radio
    token = key(rig)
    rig.unkey(token)
    attempt = rig.attempts[token.seq]
    first, timer = attempt.off, attempt.cleanup_timer
    update = first.update
    def timer_first(state, *args):
        if state == 'accepted':
            clock.now += pc.OFF_S
            timer.fire()
        update(state, *args)
    with monkeypatch.context() as patch:
        patch.setattr(first, 'update', timer_first)
        daemon_outcome(cat, first, 'accepted')
    assert first.state == 'expired' and attempt.off.attempt == 1
    assert cat.ptt_state() is False and rig.attempt_failed(token)
    assert 'Transmission 1: OFF accepted late (attempt 0), RF state unknown' in warnings


@no_windows_cat
@pytest.mark.parametrize('held', ['outbox', 'receipt', 'keyed_event', 'receipt_event', 'accounted_event', 'watchdog_event'])
def test_real_line_drain_reenters_interrupted_thread_locks(monkeypatch, held):
    rig, cat, line, clock, warnings = make_real_radio(monkeypatch)
    if held == 'watchdog_event':
        from hfhost.waits import Timer as MonotonicTimer
        class DormantTimer(MonotonicTimer):
            def start(self):
                pass
        monkeypatch.setattr(module, 'Timer', DormantTimer)
    token = key(rig)
    if held in ('receipt', 'receipt_event', 'accounted_event'):
        rig.unkey(token)
        receipt = rig.attempts[token.seq].off
        lock = {'receipt': receipt._lock, 'receipt_event': receipt._event._cond,
                'accounted_event': receipt._accounted._cond}[held]
    elif held == 'watchdog_event':
        lock = rig._timer.finished._cond
    else:
        lock = cat._outbox_lock if held == 'outbox' else rig._keyed._cond
    monkeypatch.setattr(module, 'sleep_until', lambda done, deadline: False)
    monkeypatch.setattr(pc, 'sleep_until', lambda done, deadline: False)
    errors = []
    def interrupted_thread():
        try:
            with lock:
                rig._drain_cat(stop_audio=True)
        except BaseException as exc:
            errors.append(exc)
    worker = threading.Thread(target=interrupted_thread, daemon=True)
    worker.start()
    worker.join(10)
    assert not worker.is_alive(), f'drain deadlocked while re-entering {held}'
    assert not errors and not rig.keyed
    assert len([m for m in posted_keys(cat) if not m['on']]) == 3
    rig.close()



@no_windows_cat
def test_real_line_retry_keeps_helpers_original_accounting_deadline(real_radio):
    rig, cat, line, clock, warnings = real_radio
    token = key(rig)
    rig.unkey(token)
    attempt = rig.attempts[token.seq]
    first = attempt.off
    cat._message(dict(op='receipt', generation=1, on=False, attempt=1, state='pending',
                      submitted_ns=int((clock() - 2.) * 1e9), detail='', raw='', provenance='daemon evidence'))
    first.update('negative', 'injected first OFF failure')
    assert attempt.off is not first
    assert attempt.cleanup_timer.interval == 1.
    daemon_outcome(cat, attempt.off, 'accepted')
    assert attempt.accounted and rig.attempt_failed(token) and not cat._intervals



@no_windows_cat
def test_real_line_old_off_retry_does_not_unkey_new_generation(real_radio):
    rig, cat, line, clock, warnings = real_radio
    first = key(rig)
    rig.unkey(first)
    daemon_outcome(cat, rig.attempts[first.seq].off, 'negative')
    assert len([m for m in posted_keys(cat) if not m['on']]) == 2
    second = key(rig)
    watchdog = rig._timer
    daemon_outcome(cat, rig.attempts[second.seq].on, 'accepted')
    assert line.sense() is True
    daemon_outcome(cat, rig.attempts[first.seq].off, 'transport_error')
    assert rig.owns_key(second) and rig._timer is watchdog and not watchdog.cancelled
    assert line.sense() is True and not rig.attempt_failed(second)
    assert posted_keys(cat)[-1]['generation'] == first.seq
    daemon_outcome(cat, rig.attempts[first.seq].off, 'accepted')
    assert rig.owns_key(second) and line.sense() is True
    assert rig.attempt_failed(first) and rig.attempts[first.seq].accounted
    rig.unkey(second)
