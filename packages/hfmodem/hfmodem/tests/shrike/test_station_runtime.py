# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Actual worker + independent serial client + native sample-clock producer."""
from collections import deque
import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hfhost import ptc
from hfhost.config import ConfigError
from hfmodem.core.audio import Block, StreamLane, BurstInvalidated
from hfmodem.core.config import ChainAudio
from hfmodem.shrike.arq import State
from hfmodem.shrike.station_runtime import StationPtcRuntime
from hfmodem.station.arbiter import LIVE, Identity, TransmitHistory, TxArbiter, TxRequest
from hfmodem.station.bursts import Bursts
from hfmodem.station.link import ShrikeLink
from hfmodem.station import hosts
from hfmodem.tests.shrike.test_station_io import Capture, Keyer

PTY = pytest.mark.posix_only(
    "the PTC serial endpoint is a pty; Windows has none and refuses a PTC station without a virtual COM bridge")


def eventually(predicate, timeout=50):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(.005)
    raise AssertionError('condition did not become true')


def confirmation_sample_budget(original, capacity):
    """A fixture bound, allowing one missed keyable boundary per DATA attempt.

    The native scheduler postpones a late key instead of shortening its listen
    floor (_keyable_slot). This integration test admits one such postponement
    per attempt, not arbitrary missed slots. Acquisition has already completed.
    """
    import math
    from hfmodem.shrike import compress, spec
    cycle = spec.CYCLE_SHORT_S
    # Announcement and host writes can occupy separate partly filled packets.
    packets = math.ceil(len(b'1n0call\r') / capacity)
    packets += math.ceil(len(compress.transparent(original)) / capacity)
    attempts = packets + 1  # exactly one deliberately lost DATA acknowledgement
    slots = attempts * 2 + 2  # each attempt plus postponement; final ACK/poll drain
    return round(slots * cycle * 48000)


def retirement_sample_budget(cw_seconds, *, forced=False):
    import math
    from hfmodem.shrike import arq, onair, spec
    cw_slots = math.ceil((cw_seconds + .04) / spec.CYCLE_SHORT_S)
    if forced:
        # DD owes no QRT exchange. Finish the current cycle and the bounded
        # regrid attempts; age the peer projection before CW, then drain.
        slots = (1 + onair.REGRID_TRIES) + (onair.ISS_GUARD_CYCLES + 1) + cw_slots + 1
    else:
        # Bound first placement by ARQ's independent terminal-placement clock.
        # h > goodbye + QRT_CYCLES permits initial and terminal opportunities.
        # Admit one postponed boundary per attempt, then final drain and CW.
        slots = arq.GOODBYE_PLACE_TICKS + 2 * (onair.QRT_CYCLES + 2) + 2
        slots += cw_slots + 2
    return round(slots * spec.CYCLE_SHORT_S * 48000)


def await_confirmation(poll, progress, samples, budget, *, stall_seconds=15,
                       clock=time.monotonic, sleep=time.sleep, start_samples=None):
    """Separate bounded protocol time from wall-clock harness liveness.

    Transfer progress is decoded peer bytes or confirmed host echo. Retirement
    progress is the terminal notification or a completed CW identification.
    Repeated packets, callback activity and advancing capture alone do not.
    """
    start = samples() if start_samples is None else start_samples
    last_progress, changed = progress(), clock()
    began = changed
    while True:
        done = poll()
        assert samples() - start <= budget, 'confirmation exceeded sample-clock budget'
        current, now = progress(), clock()
        if current != last_progress:
            assert all(a >= b for a, b in zip(current, last_progress))
            last_progress, changed = current, now
        if done:
            return samples() - start, now - began
        assert now - changed < stall_seconds, 'confirmation made no byte progress'
        sleep(.005)


def test_confirmation_budget_counts_wire_packets_loss_and_cw():
    from hfmodem.core import cwid
    original = bytes(range(256)) + b'the quick brown fox jumps over the lazy dog\r' * 3
    # 391 transparent bytes + separate announcement: 21 packets, one retry.
    assert confirmation_sample_budget(original, 20) == 46 * 60000
    assert confirmation_sample_budget(original, 20) + retirement_sample_budget(cwid.duration('N0CALL', 14)) == 80 * 60000
    assert retirement_sample_budget(cwid.duration('N0CALL', 14)) == 34 * 60000
    assert retirement_sample_budget(cwid.duration('K1ABC'), forced=True) == 13 * 60000


@pytest.mark.parametrize('failure', ['stall', 'sample-budget'])
def test_confirmation_watchdogs_reject_activity_without_byte_progress(failure):
    state = {'wall': 0., 'samples': 0}
    def tick(seconds):
        state['wall'] += 1
        state['samples'] += 100
    with pytest.raises(AssertionError, match=('no byte progress' if failure == 'stall'
                                             else 'sample-clock budget')):
        await_confirmation(lambda: False, lambda: (0, 0), lambda: state['samples'],
                           1000 if failure == 'stall' else 150,
                           stall_seconds=3, clock=lambda: state['wall'], sleep=tick)


def test_confirmation_progress_renews_liveness_without_extending_sample_budget():
    state = {'wall': 0., 'samples': 0, 'bytes': 0}
    def tick(seconds):
        state['wall'] += 2
        state['samples'] += 100
        state['bytes'] += 1
    await_confirmation(lambda: state['bytes'] == 4, lambda: (state['bytes'], 0),
                       lambda: state['samples'], 400, stall_seconds=3,
                       clock=lambda: state['wall'], sleep=tick)
    state.update(wall=0., samples=0, bytes=0)
    with pytest.raises(AssertionError, match='sample-clock budget'):
        await_confirmation(lambda: state['bytes'] == 4, lambda: (state['bytes'], 0),
                           lambda: state['samples'], 300, stall_seconds=3,
                           clock=lambda: state['wall'], sleep=tick)


@pytest.mark.parametrize('outcome', ['slow-wall', 'stalled-bytes', 'sample-overrun'])
def test_incoming_script_uses_radio_budget_and_byte_progress(outcome):
    state = {'wall': 0., 'samples': 0, 'bytes': 0}
    def tick(seconds):
        state['wall'] += 10
        state['samples'] += 100
        if outcome != 'stalled-bytes':
            state['bytes'] += 1
    def receive():
        return await_confirmation(lambda: state['bytes'] == 7,
            lambda: (state['bytes'],), lambda: state['samples'],
            699 if outcome == 'sample-overrun' else 700,
            clock=lambda: state['wall'], sleep=tick)
    if outcome == 'slow-wall':
        # CPU scheduling can stretch a finite virtual waveform past the former
        # 60-second total wall deadline without a missing byte or radio overrun.
        assert receive() == (700, 70.)
    else:
        reason = 'no byte progress' if outcome == 'stalled-bytes' else 'sample-clock budget'
        with pytest.raises(AssertionError, match=reason):
            receive()
        if outcome == 'stalled-bytes':
            assert state['samples'] < 700 and state['wall'] == 20
        else:
            assert state['bytes'] == 7 and state['samples'] == 700


def test_retirement_watchdog_allows_terminal_silence_but_rejects_a_stall():
    from hfmodem.core import cwid
    budget = retirement_sample_budget(cwid.duration('N0CALL', 14))
    watchdog = budget / 48000
    state = {'wall': 0.}
    def tick(seconds):
        state['wall'] += 1
    # No byte progress is possible during placement/CW. A completed terminal
    # milestone can arrive after the old 15-second transfer watchdog.
    await_confirmation(lambda: state['wall'] == 20,
                       lambda: (int(state['wall'] >= 20),), lambda: 0, budget,
                       stall_seconds=watchdog, clock=lambda: state['wall'], sleep=tick)
    state['wall'] = 0.
    with pytest.raises(AssertionError, match='no byte progress'):
        await_confirmation(lambda: False, lambda: (0,), lambda: 0, budget,
                           stall_seconds=watchdog, clock=lambda: state['wall'], sleep=tick)


@pytest.mark.parametrize('failure', ['stall', 'sample-budget'])
def test_forced_retirement_rejects_stall_and_sample_overrun(failure):
    from hfmodem.core import cwid
    budget = retirement_sample_budget(cwid.duration('K1ABC'), forced=True)
    state = {'wall': 0., 'samples': 0}
    def tick(seconds):
        state['wall'] += budget / 48000 + 1 if failure == 'stall' else 1
        state['samples'] += budget + 1 if failure == 'sample-budget' else 0
    with pytest.raises(AssertionError, match=('no byte progress' if failure == 'stall'
                                             else 'sample-clock budget')):
        await_confirmation(lambda: False, lambda: (0, 0), lambda: state['samples'],
                           budget, stall_seconds=budget / 48000,
                           clock=lambda: state['wall'], sleep=tick)


@pytest.mark.parametrize('overrun', [-128, 0, 128])
def test_retirement_completion_latch_ignores_late_poll_but_not_late_completion(overrun):
    from hfmodem.core import cwid
    budget = retirement_sample_budget(cwid.duration('K1ABC'), forced=True)
    completed_at = budget + overrun
    # The feeder observed completion, then idle capture advanced before polling.
    current = completed_at + 1000000
    assert current > budget
    def wait():
        return await_confirmation(lambda: True, lambda: (1, 1), lambda: completed_at,
                                  budget, start_samples=0, clock=lambda: 20.)
    if overrun > 0:
        with pytest.raises(AssertionError, match='sample-clock budget'):
            wait()
    else:
        assert wait()[0] == completed_at


def test_retirement_milestones_cannot_renew_the_wall_watchdog_forever():
    state = {'wall': 0.}
    def tick(seconds):
        state['wall'] += 2
    with pytest.raises(AssertionError, match='no byte progress'):
        await_confirmation(lambda: False, lambda: (min(int(state['wall'] / 2), 2),),
                           lambda: 0, 780000, stall_seconds=3,
                           clock=lambda: state['wall'], sleep=tick)
    assert state['wall'] <= 3 * 3  # two finite milestones plus one stalled phase


class Card(Capture):
    """Independent waveform feeder with bounded virtual capture lookahead.

    Decoder CPU time is not simulated radio time. Keep at most one block ahead
    of the native reader, except for an explicit settle/DAC wait. The feeder
    remains the only clock producer; neither path invents samples or replies.
    """
    def __init__(self):
        super().__init__()
        self.condition = threading.Condition()
        self.halt = threading.Event()
        self.failure = None
        self.source = lambda at, count: np.zeros(count, np.float32)
        self._wait_targets = {}

    def wait_until(self, index, **options):
        def check():
            if options.get('cancelled') is not None and options['cancelled']():
                raise BurstInvalidated('cancelled')
            if options.get('deadline') is not None and time.monotonic() >= options['deadline']:
                raise BurstInvalidated('deadline')
        if self.samples < index:
            check()
        token = object()
        with self.condition:
            self._wait_targets[token] = index
        try:
            while self.samples < index:
                check()
                with self.condition:
                    self.condition.wait(.002)
        finally:
            with self.condition:
                del self._wait_targets[token]

    def advance(self, link, runtime):
        with self.condition:
            port = runtime._port
            if port is not None and not port.closed:
                limit = max([port.pos + 128, *self._wait_targets.values()])
                if self.samples >= limit:
                    return False
            at = self.samples
            block = self.source(at, 128)
            self.samples += 128
            link.lane.push(Block(0., at, block))
            self.condition.notify_all()
        runtime.pump()
        return True

    def run(self, link, runtime):
        try:
            while not self.halt.wait(.002):
                self.advance(link, runtime)
        except BaseException as exc:
            self.failure = exc


def pace_to_wall_clock(card):
    origin = []
    def advance(link, owner):
        # A real card does not wait for its reader, and one that falls behind
        # delivers what it holds in larger blocks.
        with card.condition:
            if not origin:
                origin.append(time.monotonic() - card.samples / 48000)
            behind = (time.monotonic() - origin[0]) * 48000 - card.samples
            if behind <= 0:
                return False
            count = 128 * min(8, max(1, int(behind) // 128))
            at = card.samples
            card.samples += count
            link.lane.push(Block(0., at, card.source(at, count)))
            card.condition.notify_all()
        owner.pump()
        return True
    card.advance = advance


def id_producer(station, stop):
    from hfmodem.core.tx_events import TxEvents
    from hfmodem.station.process import Station
    main = SimpleNamespace(_stop=stop, arbiter=station.arbiter, audio=station.audio, details=None,
        rig=station.rig, cfg=station.cfg, _ident_seq=0, _ident_events=TxEvents('ident'),
        _held_dial=(None, None), _report_advisories=lambda: None, transmissions=deque())
    main._ident_emission = lambda dial: Station._ident_emission(main, dial)
    main._ident_sent = lambda: Station._ident_sent(main)
    return lambda: Station._identify_if_due(main)


def produce_ids(station, stop):
    """The station main thread's ID producer, on its 50 ms tick."""
    tick = id_producer(station, stop)
    while not stop.wait(.05):
        tick()
    if station.arbiter._errand is not None:
        station.arbiter._errand.join(30)


def keyed_protocols(arbiter):
    return [fields['protocol'] for kind, _, fields in arbiter.bursts.take() if kind == 'key']


def test_virtual_card_pauses_at_one_queued_block_until_reader_advances():
    card = Card()
    port = SimpleNamespace(pos=0, closed=False)
    frames = []
    runtime = SimpleNamespace(_port=port, pump=lambda: None)
    link = SimpleNamespace(lane=SimpleNamespace(push=frames.append))
    assert card.advance(link, runtime)
    for _ in range(10):
        assert not card.advance(link, runtime)
    assert card.samples == 128 and len(frames) == 1
    port.pos = 128
    assert card.advance(link, runtime)
    assert card.samples == 256 and len(frames) == 2
    assert [frame.n0 for frame in frames] == [0, 128]


def test_virtual_card_stalled_owner_still_expires_wall_watchdog():
    card = Card()
    runtime = SimpleNamespace(_port=SimpleNamespace(pos=0, closed=False), pump=lambda: None)
    link = SimpleNamespace(lane=SimpleNamespace(push=lambda block: None))
    assert card.advance(link, runtime)
    wall = [0.]
    def tick(seconds):
        wall[0] += 5
        assert not card.advance(link, runtime)
    with pytest.raises(AssertionError, match='no byte progress'):
        await_confirmation(lambda: False, lambda: (0, 0), lambda: card.samples,
                           54 * 60000, clock=lambda: wall[0], sleep=tick)
    assert wall[0] == 15 and card.samples == 128


@pytest.mark.parametrize('failure', [None, 'cancelled', 'deadline'])
def test_virtual_card_explicit_wait_and_stalled_owner(failure):
    card = Card()
    port = SimpleNamespace(pos=0, closed=False)
    frames = []
    runtime = SimpleNamespace(_port=port, pump=lambda: None)
    link = SimpleNamespace(lane=SimpleNamespace(push=frames.append))
    # Exercise the real independent feeder, including its bounded stopped-owner
    # behavior. A wait requests capture; it never advances the clock itself.
    feeder = threading.Thread(target=card.run, args=(link, runtime), daemon=True)
    feeder.start()
    try:
        eventually(lambda: card.samples == 128)
        if failure is None:
            card.wait_until(384, deadline=time.monotonic() + 1)
            assert card.samples == 384
        else:
            options = ({'cancelled': lambda: True} if failure == 'cancelled'
                       else {'deadline': time.monotonic() - 1})
            with pytest.raises(BurstInvalidated, match=failure):
                card.wait_until(384, **options)
            assert card.samples == 128
        assert not card._wait_targets
        assert not card.advance(link, runtime)
        assert len(frames) * 128 == card.samples and card.failure is None
    finally:
        card.halt.set()
        feeder.join(10)
        assert not feeder.is_alive()


class Client:
    def __init__(self, endpoint):
        self.fd = os.open(endpoint, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        self.decoder, self.counter = ptc.Deframer(), 0
        self.read()
        os.write(self.fd, b'PTC 31\rJHOST4\r')
        time.sleep(.05)
        self.read()

    def read(self):
        data = bytearray()
        while True:
            try:
                part = os.read(self.fd, 4096)
                if not part:
                    break
                data += part
            except BlockingIOError:
                break
        return bytes(data)

    def command(self, text, channel=31):
        return self.exchange(text.encode(), command=True, channel=channel)

    def exchange(self, data, *, command=False, channel=31):
        self.counter ^= 1
        os.write(self.fd, ptc.Packet(channel, command, data, counter=self.counter).encode())
        replies = []
        def receive():
            replies.extend(self.decoder.feed(self.read()))
            return replies
        return eventually(receive)[0]

    def close(self):
        os.close(self.fd)


def ptc_station(card, rig, config, identity, settle_s=.04):
    station = SimpleNamespace(audio=card, rig=rig, lanes={}, transmissions=deque(maxlen=256),
        cfg=SimpleNamespace(station=SimpleNamespace(mycall='N0CALL'),
                            rig=SimpleNamespace(power_w=10), protocols={'pactor': config},
                            declared_power_w=10, selected_rig='ft891', audio_chain='virtual',
                            audio=ChainAudio(tx_latency_ms=0.)))
    station.arbiter = TxArbiter(card, rig, drive=.6, settle_s=settle_s, identity=identity)
    link = ShrikeLink(station)
    assert isinstance(link.lane, StreamLane)
    station.lanes['pactor'] = link
    station.arbiter.active_protocols = lambda: tuple(
        name for name, lane in station.lanes.items() if lane.active)
    return station, link


@pytest.fixture
def running(tmp_path, monkeypatch, request):
    from hfmodem.shrike import telemetry
    bind = telemetry.bind
    # Force wraparound during actual binary contacts instead of waiting hours.
    monkeypatch.setattr(telemetry, 'bind', lambda tx, rx: bind(tx, rx, capacity=4))
    card, rig = Card(), Keyer()
    config = SimpleNamespace(enabled=True, host='ptc', options={}, answers_alone=True, pty=str(tmp_path / 'ptc'))
    param = getattr(request, 'param', None)
    managed = param == 'managed'
    if param == 'level 4':
        config.options = {'mylevel': 4}
    if managed:
        token = tmp_path/'token'
        token.write_text(bytes(range(32)).hex())
        config.host, config.pty = 'ptc-managed', ''
        config.auth_token_file, config.port = str(token), 0
    identity = Identity('K1ABC', mode=param) if param in ('cw', 'none') else Identity('K1ABC')
    station, link = ptc_station(card, rig, config, identity, .10 if param == 'slow' else .04)
    runtime = link.runtime
    if param == 'producer':
        pace_to_wall_clock(card)
    feeder = threading.Thread(target=card.run, args=(link, runtime), daemon=True)
    feeder.start()
    link.start()
    served = hosts._build_one('pactor', config, station)
    assert served.keys
    assert len(served.ports) == (1 if managed else 0)
    server = served.server
    server.start()
    assert served.endpoints == ((str(server.port),) if managed else (config.pty,))
    stop = threading.Event()
    producer = threading.Thread(target=produce_ids, args=(station, stop), daemon=True)
    if param == 'producer':
        producer.start()
    try:
        yield runtime, station, server
    finally:
        stop.set()
        if producer.ident is not None:
            producer.join(20)
            assert not producer.is_alive()
        server.stop()
        link.stop()
        card.halt.set()
        feeder.join(20)
        assert not feeder.is_alive()
        assert not runtime._thread.is_alive()
        assert not runtime.recovery_root.exists() or any(runtime.recovery_root.iterdir())
        assert not rig.keyed and not card.closed and not rig.closed


@pytest.mark.parametrize('side, prior_debt', [
    ('called', False), ('calling', False), ('never keyed', False), ('never keyed', True)])
def test_pactor_keeps_the_link_past_the_station_id_interval(tmp_path, monkeypatch, side, prior_debt):
    from hfmodem.shrike import onair
    card, rig = Capture(), Keyer()
    config = SimpleNamespace(enabled=True, host='ptc', options={}, answers_alone=True)
    identity = Identity('K1ABC', interval_s=80, clock=lambda: card.samples / 48000)
    station, link = ptc_station(card, rig, config, identity)
    runtime, arbiter = link.runtime, station.arbiter
    arbiter.bursts = Bursts(card)
    runtime.recovery_root = tmp_path
    runtime._endpoint = SimpleNamespace(service=lambda: True)
    produce = id_producer(station, runtime._stop)

    def tick():
        produce()
        if arbiter._errand is not None:
            arbiter._errand.join(5)
            assert not arbiter._errand.is_alive()

    def drive(args, *, live, tx, **kwargs):
        assert bool(args.answer) == (side == 'called')
        assert identity._in_communication
        if side == 'never keyed':
            card.samples += 40 * 48000
            return
        for turn in range(4):
            if turn:
                card.samples += 40 * 48000
                tick()
                assert 'ident' not in arbiter.last_sent, "station keyed an ID in the peer's turn"
            live.transmit(np.full(4800, .1, np.float32))
        assert arbiter.sent == 4 and identity.owed
        tx.raster = onair._MasterGrid(card.samples, 60000, 0, packet_n=46080, cs_n=5760, d_max_n=6240)
        tx.slot = 0

    def closing_tick(timeout):
        assert arbiter.contact_protocol == 'pactor' and identity.due
        card.samples, at = identity.hold.place()
        tick()
        assert not identity.due and card.sent[-1][0] == at

    monkeypatch.setattr(onair, '_drive_session', drive)
    monkeypatch.setattr(runtime._stop, 'wait', closing_tick)
    try:
        runtime._new_transport(tmp_path)
        if prior_debt:
            identity.note_transmitted()
        called = (None, SimpleNamespace(callsign='N0CALL')) if side == 'called' else None
        runtime._contact(called)
        assert arbiter.contact_protocol is None and not identity._in_communication
        assert identity.owed is prior_debt and not identity.due
        tick()
        assert keyed_protocols(arbiter) == ([] if side == 'never keyed' else ['pactor'] * 4 + ['ident'])
        if prior_debt:
            card.samples = 79 * 48000
            assert not identity.due
            card.samples = 80 * 48000
            assert identity.station_owes
    finally:
        runtime._retire_port()
        arbiter.close()


@PTY
@pytest.mark.realtime
@pytest.mark.parametrize('running', ['slow'], indirect=True)
def test_slow_ptt_warns_once_at_startup(capsys, running):
    from hfmodem.shrike import p1rx
    runtime, station, server = running
    assert runtime.served == 1
    warning = ("!! Yaesu FT-891 takes 100 ms to switch to transmit; PACTOR allows 80 ms. "
               "Our answers start late, and some callers will miss the start. "
               "Use the radio's shortest transmit delay. "
               "If it switches faster, write its time in [rig.profiles.ft891] settle.")
    client = Client(server.endpoint)
    try:
        start = station.audio.samples
        assert client.command('C CALL').code == ptc.OK
        eventually(lambda: station.audio.sent, timeout=20)
        first, audio = station.audio.sent[0]
        assert 0 <= first - start < 10 * 48000
        assert p1rx.search_calls(np.pad(audio, (12000, 12000)), 'CALL')
        assert client.command('DD').code == ptc.OK
        eventually(lambda: not runtime.active, timeout=30)
    finally:
        client.close()
    assert capsys.readouterr().out.splitlines().count(warning) == 1


@PTY
@pytest.mark.realtime
def test_received_packets_go_to_the_console_beside_the_transmissions(running):
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        assert client.command('L').code == ptc.MSG
        assert runtime.host.arq.rx_listener == station.transmissions.append
    finally:
        client.close()


@PTY
@pytest.mark.realtime
def test_worker_serves_real_serial_and_reopens_a_fresh_attachment(running):
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        assert client.command('#MODE 0').code == ptc.OK
        # Class B (c642d6662): a PACTOR-4 modem takes MYLevel 1..4, so
        # the out-of-range refusal is 5.
        assert client.command('#MYL 5').code == ptc.FAIL
        assert runtime.host.arq.state == State.LISTENING
        assert not station.rig.edges and runtime.host.settings['MYLEVEL'] == '3'
        old_owner, old_ep, old_port = runtime.host._owner, runtime._endpoint, runtime._port
    finally:
        client.close()
    eventually(lambda: runtime._endpoint is not old_ep and not runtime._endpoint.closed)
    assert old_owner.retired and old_port.closed and old_ep.hangup
    assert runtime.host.settings['MODE'] == '0'
    again = Client(server.endpoint)
    try:
        assert again.command('L').code == ptc.MSG
        assert runtime.host._owner is not old_owner
        assert runtime.failure is None and station.audio.failure is None
    finally:
        again.close()


@PTY
@pytest.mark.realtime
@pytest.mark.parametrize('running', ['level 4'], indirect=True)
def test_the_ptc_starts_at_the_stations_own_level(running):
    runtime, station, _ = running
    assert runtime.mylevel == 4 and runtime.host.settings['MYLEVEL'] == '4'
    assert not station.rig.edges


def test_a_pactor_level_is_one_to_four():
    for level in (1, 2, 3, 4):
        ShrikeLink.validate_options({'mylevel': level})
    for options in ({'mylevel': 0}, {'mylevel': 5}, {'mylevel': '3'}, {'mylevel': True}, {'mylevels': 3}, None):
        with pytest.raises(ConfigError):
            ShrikeLink.validate_options(options)


def test_a_runtime_that_kept_nothing_leaves_no_directory(tmp_path):
    runtime = StationPtcRuntime.__new__(StationPtcRuntime)
    for kept in (False, True):
        runtime.recovery_root = tmp_path / str(kept)
        runtime.recovery_root.mkdir()
        if kept:
            (runtime.recovery_root / 'contact-1').mkdir()
        runtime._leave_no_empty_directory()
        assert runtime.recovery_root.exists() == kept
    runtime.recovery_root = None
    runtime._leave_no_empty_directory()


@PTY
@pytest.mark.realtime
def test_the_ptc_is_lent_to_the_stations_own_host_and_comes_back_as_it_was(running):
    from hfmodem.station.ptc_link import PactorLink
    runtime, station, server = running
    before, over = dict(runtime.host.settings), threading.Event()
    assert server.lend()
    link = PactorLink(runtime)
    try:
        link.start(SimpleNamespace(modem_disconnected=over.set, modem_warning=print))
        assert not os.path.lexists(server.endpoint) and not server.lend()
        link.set_mycall(['N0CALL-5', 'N0CALL'])
        link.set_bandwidth('500')
        assert runtime.host.settings['MYLEVEL'] == '2' and runtime.host.answer_calls == ('N0CALL-5', 'N0CALL')
        link.connect('N0CALL-5', 'N0DX')
        eventually(lambda: station.rig.edges)
        assert runtime.active
        link.abort()
        assert over.wait(20)
    finally:
        link.stop()
        server.take_back()
    eventually(lambda: runtime.served == 2)
    assert runtime.host.settings == before and runtime.failure is None
    client = Client(server.endpoint)
    try:
        assert client.command('L').code == ptc.MSG
    finally:
        client.close()


@pytest.mark.parametrize('running', ['managed'], indirect=True)
@pytest.mark.realtime
def test_managed_stream_runs_on_the_native_owner_and_retires_before_reopen(running):
    from hfmodem.tests.core.test_managed_host import Client as BrokerClient, read
    runtime, station, broker = running
    client = BrokerClient(broker)
    try:
        for attempt in range(2):
            control, lease = client.register()
            stream = client.stream(3, lease)
            banner = bytearray()
            while b'cmd:' not in banner:
                banner += stream.recv(4096)
            stream.sendall(b'PTC 31\rJHOST4\r')
            time.sleep(.02)
            stream.setblocking(False)
            while True:
                try:
                    if not stream.recv(4096):
                        break
                except BlockingIOError:
                    break
            stream.settimeout(2)
            stream.sendall(ptc.Packet(31, True, b'L', counter=1).encode())
            decoder = ptc.Deframer()
            replies = []
            while not replies:
                replies.extend(decoder.feed(stream.recv(4096)))
            assert replies[0].code == ptc.MSG
            owner, endpoint, port = runtime.host._owner, runtime._endpoint, runtime._port
            if attempt == 0:
                stream.sendall(ptc.Packet(31, True, b'C N0DX', counter=0).encode())
                eventually(lambda: station.rig.keyed)
            control.close()
            eventually(lambda: broker._lease is None)
            read(stream, 4096)       # Drain the preceding C reply through EOF.
            assert stream.recv(1) == b''
            assert endpoint.closed and owner.retired
            assert port is None or port.closed
            assert not runtime.active and not station.rig.keyed
            assert runtime._port is None
            assert runtime.failure is None and not broker.failure
    finally:
        client.close()


@PTY
@pytest.mark.realtime
def test_serial_disconnect_during_native_carrier_retires_after_station_cw(running):
    from hfmodem.shrike import p1rx
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        assert client.command('C N0DX').code == ptc.OK
        eventually(lambda: station.rig.keyed)
        assert runtime.active and runtime.host._owner.contact_active
        assert client.command('D').code == ptc.OK
        eventually(lambda: len(station.audio.sent) == 2 and not runtime.active, timeout=10)
        assert runtime.host.arq.state == State.LISTENING
        assert runtime.host.arq._host_sync_packets == 1
        calls = p1rx.search_calls(np.pad(station.audio.sent[0][1], (12000, 12000)), 'N0DX')
        assert calls and calls[0][1].variant == 'Normal'
        assert station.arbiter.last_sent['ident'] == station.arbiter.transmit_history().end
        assert station.rig.edges == [True, False, True, False]
        assert not station.arbiter.identity.due
        assert runtime.failure is None and station.audio.failure is None
    finally:
        client.close()


@PTY
@pytest.mark.realtime
@pytest.mark.parametrize('prefix, variant, cycle_s', [('%', 'Robust', 1.25), ('!', 'Longpath', 1.4)])
def test_a_robust_or_longpath_call_keys_its_own_frame_on_its_own_cycle(running, prefix, variant, cycle_s):
    """12-12: `/answer` on the PACTOR chat calling dial sent `C %NC3Z`, and the
    station PTC refused every call but a normal one."""
    from hfmodem.shrike import p1rx
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        assert client.command(f'C {prefix}N0DX').code == ptc.OK
        eventually(lambda: len(station.audio.sent) >= 2, timeout=20)
        assert runtime.host.arq.connect_variant == variant.lower()
        (first, audio), (second, _) = station.audio.sent[:2]
        calls = p1rx.search_calls(np.pad(audio, (12000, 12000)), 'N0DX')
        assert calls and calls[0][1].variant == variant
        assert abs(second - first - round(cycle_s * 48000)) <= 128
        assert client.command('DD').code == ptc.OK
        eventually(lambda: not runtime.active, timeout=30)
        assert runtime.host.arq.state == State.LISTENING and runtime.failure is None
    finally:
        client.close()


@PTY
@pytest.mark.realtime
def test_a_robust_call_answered_as_kb5lzk_did_opens_the_p2_bridge(running):
    """KB5LZK's entry-0 answer, 48 ms past our robust call (onair-0923-1413):
    the station brings the link up and keys the P2 bridge, as the console's
    `--robust` arm does, rather than holding a silent link."""
    from hfmodem.shrike import p2rx, session
    from hfmodem.tests.shrike.test_robust_answer_0923 import FIXTURE
    runtime, station, server = running
    answer = session.load_wav(str(FIXTURE), 48000)[:round(.30 * 48000)].astype(np.float32)
    def source(first, count):
        block = np.zeros(count, np.float32)
        for at, samples in station.audio.sent[:1]:
            start = at + len(samples)
            lo, hi = max(first, start), min(first + count, start + len(answer))
            if hi > lo:
                block[lo-first:hi-first] += answer[lo-start:hi-start]
        return block
    station.audio.source = source
    client = Client(server.endpoint)
    try:
        assert client.command('C %N0DX').code == ptc.OK
        eventually(lambda: runtime.host.robust_bridge_active, timeout=20)
        assert runtime.host.arq.robust_answer == 0
        assert runtime.host.protocol.value == 'PACTOR-2'
        eventually(lambda: len(station.audio.sent) >= 2, timeout=20)
        _, opening = station.audio.sent[1]
        markers = p2rx.find_markers(np.r_[np.zeros(4800), opening, np.zeros(9600)], 48000, .8)
        assert [k for _, _, k, *_ in markers][:10] == list(range(9, -1, -1))
        assert client.command('DD').code == ptc.OK
        eventually(lambda: not runtime.active, timeout=30)
        assert runtime.host.arq.state == State.LISTENING and runtime.failure is None
        assert runtime._retained == 0
    finally:
        client.close()


@PTY
@pytest.mark.realtime
@pytest.mark.parametrize('remote', ['%N0DX', ''])
def test_a_robust_call_is_refused_below_pactor2_redial_included(running, remote):
    """`/call X p1 robust` sends `#MYL 1` then `C %X`: no P2 bridge could follow the answer."""
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        if not remote:
            runtime.host.arq.last_connect = ('N0DX', 'robust')
        assert client.command('#MYL 1').code == ptc.OK
        reply = client.command(f'C {remote}'.strip())
        assert reply.code == ptc.FAIL and b'ROBUST CONNECT NEEDS PACTOR-2' in reply.data
        assert client.command('L').code == ptc.MSG
        assert not runtime.active and not station.rig.edges
    finally:
        client.close()


@PTY
@pytest.mark.realtime
def test_a_connect_the_profile_refuses_leaves_the_owner_serving(running, capsys):
    from hfmodem.tests.shrike.test_ptc_unproto import part97_permit
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        station.rig.permit = part97_permit(3_610_000)
        assert client.command('C N0DX').code == ptc.OK
        eventually(lambda: not runtime.active, timeout=20)
        assert runtime.failure is None and not station.rig.edges
        assert not station.arbiter.identity.station_owes
        assert 'PTC call not sent (refused by part97' in capsys.readouterr().out
        assert client.command('G').text == '(31) LINK FAILURE with N0DX'
        assert client.command('L').code == ptc.MSG
        assert runtime.host.arq.state == State.LISTENING
        station.rig.permit = part97_permit(7_120_000)
        assert client.command('C N0DX').code == ptc.OK
        eventually(lambda: station.rig.keyed)
        assert client.command('DD').code == ptc.OK
        eventually(lambda: not runtime.active, timeout=30)
        assert runtime.failure is None
    finally:
        client.close()


@PTY
@pytest.mark.parametrize('running', ['producer'], indirect=True)
@pytest.mark.parametrize('payload, cw', [(b'<1|K1ABC|0A|FN42|M>', False), (b'<1|K1ABC|0A|FN42AB|h>', False),
                                         (b'<2|K1ABC/P|||)>', False),
                                         (b'<2|N0CALL|||)>', True), (b'QST de nobody', True)])
@pytest.mark.realtime
def test_serial_unproto_keys_the_job_once_and_cw_only_where_it_names_no_station(running, payload, cw):
    # A PACTOR chat envelope names its sender, so a beacon, CQ or broadcast
    # identifies the station in PACTOR. So does
    # the RUP beacon keyed ahead of a beacon envelope.
    from hfmodem.shrike import rup, unproto
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        assert client.command('U 1').code == ptc.OK
        assert runtime.active and not station.rig.keyed
        assert client.exchange(payload).code == ptc.OK
        assert client.command('D').code == ptc.OK
        eventually(lambda: len(station.audio.sent) == 1 + cw and not runtime.active, timeout=40)
        collector = unproto.Collector()
        audio = np.r_[station.audio.sent[0][1], np.zeros(4 * 48000, np.float32)]
        ahead = rup.observe(audio[:15 * 48000], 48000)
        assert [o.call for o in ahead] == (['K1ABC'] if rup.beacon_frame(payload) else [])
        assert b''.join(e.data for e in collector.push(audio, 0) + collector.flush()
                        if e.kind == 'text') == payload
        assert (station.arbiter.last_sent.get('ident') == station.arbiter.transmit_history().end) == cw
        assert station.rig.edges == [True, False] * (1 + cw)
        assert not station.arbiter.identity.due
        # Eleven idle minutes on: identified output starts no ten-minute ID.
        station.arbiter.identity._last -= 11 * 60
        time.sleep(.5)
        assert not station.arbiter.identity.due
        assert station.rig.edges == [True, False] * (1 + cw)
        assert runtime.host.unproto_job is None and runtime.host.arq.state == State.LISTENING
        assert runtime.failure is None and station.audio.failure is None
    finally:
        client.close()


@pytest.mark.parametrize('data, named', [(b'<1|K1ABC|0A|FN42|M>', True), (b'k1abc/p de', True),
                                         (b'<1|K1ABCD|0A|FN42|M>', False), (b'XK1ABC', False),
                                         (b'QST', False)])
def test_only_the_whole_call_names_the_station(data, named):
    from hfmodem.shrike.station_runtime import names_station
    assert names_station('K1ABC', data) is named


@PTY
@pytest.mark.realtime
@pytest.mark.parametrize('prior_debt', [False, True])
def test_a_refused_unproto_job_is_reported_and_the_owner_serves_on(running, monkeypatch, prior_debt):
    from hfmodem.shrike import onair
    from hfmodem.station.arbiter import Refused
    def refused(self, data, baud, copies, *, robust=True):
        raise Refused('complete keyed interval exceeds max_key_s')
    monkeypatch.setattr(onair.RadioTx, 'send_unproto', refused)
    runtime, station, server = running
    arbiter = station.arbiter
    identity = arbiter.identity
    client = Client(server.endpoint)
    try:
        if prior_debt:
            arbiter.answer_before_id = True
            identity.end()
            assert identity.station_owes
        assert client.command('U 1').code == ptc.OK
        assert identity._in_communication and not identity.due
        assert identity.carried is prior_debt
        assert client.exchange(b'<2|N0CALL|||)>').code == ptc.OK
        assert client.command('D').code == ptc.OK
        eventually(lambda: runtime.host.unproto_job is None and not runtime.active, timeout=20)
        assert client.command('G').text.startswith('(31) UNPROTO NOT SENT: complete keyed')
        assert client.command('L').code == ptc.MSG
        assert runtime.failure is None and not station.rig.edges
        assert arbiter.contact_protocol is None and not identity._in_communication
        assert not identity.carried and identity.owed is prior_debt
        assert identity.station_owes is prior_debt
    finally:
        client.close()


@PTY
@pytest.mark.parametrize('running', ['producer'], indirect=True)
@pytest.mark.realtime
def test_a_beacon_the_profile_refuses_leaves_the_owner_serving_and_the_next_beacon_keys(running):
    from hfmodem.shrike import pchat_unproto, unproto
    from hfmodem.tests.shrike.test_ptc_unproto import BEACON, part97_permit
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        station.rig.permit = part97_permit(3_610_000)
        broadcast = pchat_unproto.envelope(3, 'K1ABC', 'ALL', 'UVNU')
        assert unproto.lead(broadcast).name == 'robust lead'
        for payload in (BEACON, BEACON, broadcast):
            assert client.command('U 1').code == ptc.OK
            assert client.exchange(payload).code == ptc.OK
            assert client.command('D').code == ptc.OK
            eventually(lambda: runtime.host.unproto_job is None and not runtime.active, timeout=20)
            assert client.command('G').text.startswith(
                '(31) UNPROTO NOT SENT: refused by part97: part97 placement: 3.6')
            assert runtime.failure is None and not station.rig.edges
        station.rig.permit = part97_permit(7_120_000)
        assert client.command('U 1').code == ptc.OK
        assert client.exchange(BEACON).code == ptc.OK
        assert client.command('D').code == ptc.OK
        eventually(lambda: len(station.audio.sent) == 2 and not runtime.active, timeout=60)
        assert runtime.host.unproto_job is None and runtime.failure is None
        assert station.rig.edges == [True, False] * 2       # the beacon, then the CW ID it owes
    finally:
        client.close()


@PTY
@pytest.mark.realtime
def test_listen_mode_hands_heard_unproto_to_the_ptc_channel(running):
    from hfmodem.shrike import unproto
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        assert client.command('%L 1').code == ptc.OK
        signal = unproto.signal(b'<1|K1ABC|0A|FN42|M>')
        at = station.audio.samples + 24000
        def source(first, count):
            block = np.zeros(count, np.float32)
            lo, hi = max(first, at), min(first + count, at + len(signal))
            if hi > lo:
                block[lo-first:hi-first] = signal[lo-at:hi-at]
            return block
        station.audio.source = source
        heard = bytearray()
        def read():
            reply = client.command('G')
            if reply.code == ptc.DATA:
                heard.extend(reply.data)
            return heard == b'<1|K1ABC|0A|FN42|M>'
        eventually(read, timeout=40)
        assert not station.rig.edges and runtime.failure is None
    finally:
        client.close()


@PTY
@pytest.mark.realtime
def test_scanner_hold_retires_capture_until_explicit_release(running):
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        old = runtime._port
        assert client.command('%W0').text == '1'
        assert station.arbiter.scan_held and old.capture_retired
        time.sleep(.05)
        assert runtime._port is old and not old.closed
        assert client.command('C N0DX').code == ptc.FAIL
        assert not station.rig.edges
        assert client.command('%W1').code == ptc.MSG
        eventually(lambda: runtime._port is not None and runtime._port is not old)
        assert not station.arbiter.scan_held and old.closed
        assert runtime.failure is None and station.audio.failure is None
    finally:
        client.close()


@PTY
@pytest.mark.realtime
@pytest.mark.parametrize('csdelay', [13, 18])
def test_native_incoming_call_is_answered_with_monitoring_disabled(running, csdelay):
    from hfmodem.shrike import pactor1, p1rx
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        # The switching/path budget defaults to 65 ms. Also exercise the
        # historical 90 ms phase as an explicit host setting, at the same
        # sample tolerance; neither phase may borrow the rig's settle time.
        assert runtime.host.settings['CSDELAY'] == '13'
        assert client.command(f'#CSD {csdelay}').code == ptc.OK
        assert client.command('%L0').code == ptc.OK
        signal = pactor1.connect_signal('N0CALL', invert=True, lead_s=0, tail_s=0)
        at = station.audio.samples + 24000
        def source(first, count):
            block = np.zeros(count, np.float32)
            lo, hi = max(first, at), min(first + count, at + len(signal))
            if hi > lo:
                block[lo-first:hi-first] = signal[lo-at:hi-at]
            return block
        station.audio.source = source
        eventually(lambda: station.rig.keyed, timeout=10)
        assert runtime.active and runtime.host.arq.answering
        assert runtime.host._owner.contact_active and not runtime.host.listening
        assert client.command('DD').code == ptc.OK
        from hfmodem.core import cwid
        budget = retirement_sample_budget(cwid.duration('K1ABC'), forced=True)
        def retired():
            assert runtime.failure is None and station.audio.failure is None
            return len(station.audio.sent) >= 2 and not runtime.active
        used, elapsed = await_confirmation(
            retired, lambda: (int(runtime.host.arq.state == State.LISTENING),
                              min(len(station.audio.sent), 2)),
            lambda: station.audio.samples, budget, stall_seconds=budget / 48000)
        print(f'forced retirement: samples={used}/{budget}, wall={elapsed:.3f}s')
        assert not station.rig.keyed
        emitted_at, samples = station.audio.sent[0]
        assert abs(emitted_at - (at + len(signal) + csdelay * 240)) <= 128
        assert len(samples) < p1rx.CALL_N  # actual native CS answer, not a call
        decoded = p1rx.decode_control_signal(np.pad(samples, (4800, 4800)),
                                            .1, len(samples) / 48000)
        assert decoded is not None and decoded.errors == 0
        assert decoded.index == pactor1.CS_ACK_A
        assert runtime.host.arq.state == State.LISTENING
        assert runtime.failure is None and station.audio.failure is None
    finally:
        client.close()


def repeated_call(station):
    """A caller's setup packet on every cycle from half a second ahead."""
    from hfmodem.shrike import pactor1
    signal = pactor1.connect_signal('N0CALL', invert=True, lead_s=0, tail_s=0)
    at = station.audio.samples + 24000

    def source(first, count):
        n = np.arange(first, first + count) - at
        phase = n % 60000
        audible = (n >= 0) & (phase < len(signal))
        return np.where(audible, signal[np.where(audible, phase, 0)], 0).astype(np.float32)
    station.audio.source = source


@PTY
@pytest.mark.realtime
def test_pactor_rests_through_another_modes_contact_and_answers_the_next_repeat(running):
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        listening_again(runtime)
        token = station.arbiter.claim_contact('vara')
        eventually(lambda: runtime._port is None)
        repeated_call(station)
        until = station.audio.samples + 4 * 48000
        eventually(lambda: station.audio.samples >= until)
        assert runtime._port is None and not station.audio.sent
        station.arbiter.release_contact('vara', token)
        eventually(lambda: station.rig.keyed, timeout=10)
        assert station.arbiter.contact_protocol == 'pactor' and runtime.host.arq.answering
    finally:
        client.close()


@PTY
@pytest.mark.realtime
@pytest.mark.parametrize('before', [False, True])
def test_a_call_ahead_of_the_closing_id_is_answered_only_where_the_station_says_so(running, before):
    runtime, station, server = running
    station.arbiter.answer_before_id = before
    client = Client(server.endpoint)
    try:
        station.arbiter.identity.end()
        repeated_call(station)
        until = station.audio.samples + 4 * 48000
        eventually(lambda: station.audio.samples >= until or station.rig.keyed)
        assert station.rig.keyed is before
        assert station.arbiter.identity.due is not before
        assert station.arbiter.identity.carried is before
    finally:
        client.close()


@PTY
@pytest.mark.realtime
@pytest.mark.parametrize('contype, variant, level', [
    (2, 'normal', 3), (2, 'longpath', 3), (1, 'robust', 3),
    # A robust caller is granted PACTOR-3 with entry 6; a station held below it
    # has no grant to answer with.
    (3, 'robust', 2),
])
def test_contype_rejection_does_not_enter_a_native_contact_or_send_cw(running, contype,
                                                                      variant, level):
    from hfmodem.shrike import pactor1
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        assert client.command(f'#CONT {contype}').code == ptc.OK
        assert client.command(f'#MYL {level}').code == ptc.OK
        signal = pactor1.connect_signal('N0CALL', variant=variant, lead_s=0, tail_s=0)
        at = station.audio.samples + 12000
        def source(first, count):
            block = np.zeros(count, np.float32)
            lo, hi = max(first, at), min(first + count, at + len(signal))
            if hi > lo:
                block[lo-first:hi-first] = signal[lo-at:hi-at]
            return block
        station.audio.source = source
        eventually(lambda: station.audio.samples > at + len(signal) + 24000)
        assert not station.rig.edges and not runtime.active
        assert runtime.host.arq.state == State.LISTENING
        assert client.command('L').code == ptc.MSG
        assert runtime.failure is None and station.audio.failure is None
    finally:
        client.close()


@PTY
@pytest.mark.realtime
def test_a_longpath_call_is_answered_and_linked_on_the_longpath_cycle(running, monkeypatch):
    """The 0.8.3 station heard a Longpath Call to W9SSJ 31 times and never keyed."""
    from hfmodem.shrike import compress, onair, pactor1, spec
    runtime, station, server = running
    grids = []
    called_grid = onair._called_grid
    def capture(*args, **kwargs):
        grids.append(called_grid(*args, **kwargs))
        return grids[-1]
    monkeypatch.setattr(onair, '_called_grid', capture)
    client = Client(server.endpoint)
    try:
        assert client.command('#MYL 1').code == ptc.OK
        assert client.command('#MODE 0').code == ptc.OK
        cycle = round(spec.CYCLE_SHORT_LONGPATH_S * 48000)
        original = b'longpath answered\r'
        wire = b'1n0dx\r' + compress.transparent(original)
        capacity = pactor1.DATA_FIELD[100]
        fields = [wire[n:n+capacity] for n in range(0, len(wire), capacity)]
        signal = pactor1.connect_signal('N0CALL', variant='longpath', invert=True,
                                        lead_s=0, tail_s=0)
        bursts, slot = [(0, signal)], 1
        for number, field in enumerate(fields, 1):
            for _ in range(2):
                bursts.append((slot * cycle, pactor1.packet_signal(field, 100,
                    packet_count=number % 4, invert=not slot % 2, lead_s=0, tail_s=0)))
                slot += 1
        at = station.audio.samples + 24000
        def source(first, count):
            block = np.zeros(count, np.float32)
            for offset, samples in bursts:
                start = at + offset
                lo, hi = max(first, start), min(first + count, start + len(samples))
                if hi > lo:
                    block[lo-first:hi-first] += samples[lo-start:hi-start]
            return block
        station.audio.source = source
        received, links = bytearray(), []
        def poll():
            reply = client.command('G')
            if reply.code == ptc.DATA:
                received.extend(reply.data)
            elif reply.code == ptc.LINK:
                links.append(reply.text)
            assert runtime.failure is None and station.audio.failure is None
            return len(received) >= len(original)
        await_confirmation(poll, lambda: (len(received),), lambda: station.audio.samples,
                           slot * cycle + 24000)
        assert bytes(received) == original
        assert links == ['(31) CONNECTED to N0DX']
        assert runtime.host.arq.connect_variant == 'longpath'
        grid, = grids
        assert grid.slot_n == round(1.4 * 48000)
        keyed = [emitted_at for emitted_at, _ in station.audio.sent]
        assert len(keyed) >= 3
        assert abs(keyed[0] - (at + len(signal) + 13 * 240)) <= 128
        # Every answer sits on the caller's 1.4 s comb: no slot keyed on 1.25 s.
        assert all(abs((k - keyed[0] + cycle // 2) % cycle - cycle // 2) <= 128 for k in keyed)
        assert client.command('DD').code == ptc.OK
        eventually(lambda: not runtime.active)
        assert runtime.host.arq.state == State.LISTENING and not station.rig.keyed
        assert runtime.failure is None
    finally:
        client.close()


def a_caller_links(station, client):
    """N0DX calls and sends one line in P1, then falls quiet with the link up."""
    from hfmodem.shrike import compress, pactor1, spec
    assert client.command('#MYL 1').code == ptc.OK
    assert client.command('#MODE 0').code == ptc.OK
    cycle = round(spec.CYCLE_SHORT_S * 48000)
    wire = b'1n0dx\r' + compress.transparent(b'linked\r')
    capacity = pactor1.DATA_FIELD[100]
    bursts, slot = [(0, pactor1.connect_signal('N0CALL', invert=True, lead_s=0, tail_s=0))], 1
    for number, field in enumerate((wire[n:n+capacity] for n in range(0, len(wire), capacity)), 1):
        for _ in range(2):
            bursts.append((slot * cycle, pactor1.packet_signal(field, 100,
                packet_count=number % 4, invert=not slot % 2, lead_s=0, tail_s=0)))
            slot += 1
    at = station.audio.samples + 24000
    def source(first, count):
        block = np.zeros(count, np.float32)
        for offset, samples in bursts:
            start = at + offset
            lo, hi = max(first, start), min(first + count, start + len(samples))
            if hi > lo:
                block[lo-first:hi-first] += samples[lo-start:hi-start]
        return block
    station.audio.source = source
    links = []
    def poll():
        reply = client.command('G')
        if reply.code == ptc.LINK:
            links.append(reply.text)
        return links
    eventually(poll, timeout=30)
    assert links == ['(31) CONNECTED to N0DX']
    return poll, links


def listening_again(runtime):
    eventually(lambda: not runtime.active and runtime._port is not None
               and not runtime._port.capture_broken, timeout=30)
    assert runtime.failure is None and runtime._thread.is_alive()
    assert runtime.host.arq.state == State.LISTENING


@PTY
@pytest.mark.parametrize('running', ['producer'], indirect=True)
@pytest.mark.realtime
def test_a_capture_resync_mid_link_preserves_contact_until_operator_close(running, monkeypatch,
                                                                               capsys):
    """12-11 1756Z: an input overflow under NC3Z's P1 link stopped the PTC owner and the console."""
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        poll, links = a_caller_links(station, client)
        lane = station.lanes['pactor'].lane
        down, disconnected = [], runtime.host.disconnected
        def link_down():
            down.append(station.audio.samples)
            disconnected()
        monkeypatch.setattr(runtime.host, 'disconnected', link_down)
        fault_at = station.audio.samples
        lane.fault(fault_at, 'resync')
        port = runtime._port
        eventually(lambda: port.xruns > 0, timeout=10)
        assert runtime.active and not port.capture_broken and not port.closed
        assert not down and len(poll()) == 1
        assert client.command('DD').code == ptc.OK
        eventually(lambda: '(31) DISCONNECTED fm N0DX' in poll(), timeout=20)
        assert client.command('L').text.split()[-1] == '0' and len(down) == 1
        ident, _ = station_id(station, timeout=30)
        assert ident > down[0]
        listening_again(runtime)
    finally:
        client.close()
    out = capsys.readouterr().out
    assert 'ended by a capture fault' not in out
    assert 'SESSION FAILED' not in out
    assert 'PTC idle capture fault' not in out


@PTY
@pytest.mark.parametrize('running', ['producer'], indirect=True)
@pytest.mark.realtime
def test_a_retune_under_a_link_ends_the_contact_not_the_owner(running, capsys):
    """12-19 1607Z: a retune under NC3Z's P1 link retired its capture, and the
    ConnectionAbortedError stopped the PTC owner and PACTOR with it."""
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        poll, links = a_caller_links(station, client)
        station.arbiter._retire_receive()
        eventually(lambda: len(poll()) > 1, timeout=30)
        assert links[1].startswith('(31) ') and links[1].endswith(' N0DX')
        station_id(station, timeout=30)
        listening_again(runtime)
        assert client.command('L').code != ptc.FAIL
    finally:
        client.close()
    out = capsys.readouterr().out
    assert ('PTC link with N0DX ended by a capture fault '
            '(PACTOR capture retired by a retune or scanner hold); listening again') in out


@PTY
@pytest.mark.parametrize('running', ['producer'], indirect=True)
@pytest.mark.realtime
def test_air_lost_under_a_link_keeps_the_link_and_its_flushes(running, capsys):
    """12-19 2217Z: an input overflow lost 128 samples of air under NC3Z's P1
    link, the grid moved back over it, and the next burst's capture flush failed
    the session; that failure stopped the PTC owner, and VARA with the station."""
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        poll, links = a_caller_links(station, client)
        port, card = runtime._port, station.audio
        keyed = len(card.sent)
        card.air_at = [(card.samples, 128)]
        eventually(lambda: port.air_lost == 128 and len(card.sent) >= keyed + 3, timeout=30)
        assert runtime.active and not port.closed and len(poll()) == 1
        assert client.command('DD').code == ptc.OK
        eventually(lambda: '(31) DISCONNECTED fm N0DX' in poll(), timeout=20)
        station_id(station, timeout=30)
        listening_again(runtime)
    finally:
        client.close()
    out = capsys.readouterr().out
    assert 'GRID MOVED BACK 128 samples' in out
    assert 'SESSION FAILED' not in out and 'ended by a capture fault' not in out


@PTY
@pytest.mark.parametrize('running', ['producer'], indirect=True)
@pytest.mark.realtime
def test_a_refused_capture_flush_ends_the_contact_not_the_owner(running, monkeypatch, capsys):
    """12-19 2217Z: the refused flush failed the session, then the PTC owner, then
    VARA with the station; and the console said NC3Z had disconnected."""
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        poll, links = a_caller_links(station, client)
        port = runtime._port
        flush = port.flush_to
        # A floor a whole burst past our carrier: no transmission of ours ends there.
        monkeypatch.setattr(port, 'flush_to', lambda index: flush(index + 48000))
        eventually(lambda: len(poll()) > 1, timeout=30)
        assert links[1] == ('(31) DISCONNECTED fm N0DX: capture fault: '
                            'PACTOR capture flush requires its completed transmission')
        station_id(station, timeout=30)
        listening_again(runtime)
        assert client.command('L').code != ptc.FAIL
    finally:
        client.close()
    out = capsys.readouterr().out
    assert ('PTC link with N0DX ended by a capture fault (PACTOR capture flush '
            'requires its completed transmission); listening again') in out


@PTY
@pytest.mark.parametrize('running', ['producer'], indirect=True)
@pytest.mark.realtime
def test_a_link_does_not_end_on_the_capture_fault_of_an_idle_modem(running, capsys):
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        port = runtime._port
        station.lanes['pactor'].lane.flush_to(station.audio.samples)
        eventually(lambda: runtime._port is not port and not runtime.active, timeout=30)
        listening_again(runtime)
        poll, links = a_caller_links(station, client)
        assert client.command('DD').code == ptc.OK
        eventually(lambda: len(poll()) > 1, timeout=30)
        assert links[1] == '(31) DISCONNECTED fm N0DX'
        station_id(station, timeout=30)
    finally:
        client.close()
    assert 'PTC idle capture fault (station capture flush' in capsys.readouterr().out


@PTY
def test_a_failed_owner_costs_pactor_alone_and_restarts_behind_a_fresh_endpoint(running, monkeypatch, capsys):
    runtime, station, server = running
    link = station.lanes['pactor']
    card = station.audio
    advance = card.advance

    class Current:
        """The card feeds whichever owner the lane has, through the station's lane poll."""
        def __getattr__(self, name):
            return getattr(link.runtime, name)

        def pump(self):
            return link.poll()
    monkeypatch.setattr(card, 'advance', lambda lane, owner: advance(lane, Current()))

    def broken():
        raise OSError('the owner broke')
    first = Client(server.endpoint)
    try:
        assert first.command('#MYL 1').code == ptc.OK
        monkeypatch.setattr(runtime, '_service', broken)
        eventually(lambda: runtime.failure is not None and not runtime._thread.is_alive(), timeout=20)
    finally:
        first.close()
    eventually(lambda: 'PTC station owner failed: the owner broke' in capsys.readouterr().err, timeout=10)
    assert link.poll() == [] and not link.active and card.failure is None
    station.hosts = {'pactor': hosts.Served('pactor', server, (), keys=True, endpoint_attrs=('endpoint',))}
    served = hosts.restart(station, 'pactor')
    assert link.runtime is not runtime and link.runtime.failure is None
    assert station.hosts['pactor'] is served and served.endpoints == (str(station.cfg.protocols['pactor'].pty),)
    client = Client(served.server.endpoint)
    try:
        assert client.command('#MYL 1').code == ptc.OK
        assert client.command('L').code != ptc.FAIL
    finally:
        client.close()
    assert link.runtime.failure is None and link.runtime._thread.is_alive()


@PTY
@pytest.mark.parametrize('running', ['producer'], indirect=True)
@pytest.mark.realtime
def test_a_link_that_fails_its_transmit_field_keeps_the_endpoint_for_the_console(running, monkeypatch):
    """12-11 2047Z: KA3ZAI's link failed on a cut transmit field, the owner closed
    the PTC endpoint, and the console's next G3 read EOF and ended the session."""
    from hfmodem.shrike import compress, spec
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        poll, links = a_caller_links(station, client)
        host, send_cs, cut = runtime.host, runtime.host.send_cs, []
        def cut_once(index):
            if not cut:
                # A data packet whose renderer carried less than its coded field.
                field = compress.encode_field(b'73 de N0CALL', 5, mode=2, protocol=spec.Protocol.PACTOR1)
                cut.append(host._packet_rendered(len(field.data) - 1, field.data, field))
            return send_cs(index)
        monkeypatch.setattr(host, 'send_cs', cut_once)
        eventually(lambda: cut, timeout=30)
        # Class B / standing rule (27e2193dd), N5TW 12-16 21:17Z: a cut field
        # is no link end short of the 70-cycle MAXErr; the operator's DD is one.
        assert host.arq.state == State.CONNECTED
        assert client.command('DD').code == ptc.OK
        eventually(lambda: len(poll()) > 1, timeout=30)
        assert links[1].startswith('(31) ') and links[1].endswith(' N0DX')
        assert client.command('L').text.split()[-1] == '0'
        status = client.command('G3', channel=254)
        assert status.channel == 254 and status.code != ptc.FAIL
        listening_again(runtime)
        assert client.command('G3', channel=254).channel == 254
    finally:
        client.close()
    assert cut == [-1]


@PTY
@pytest.mark.parametrize('running', ['producer'], indirect=True)
@pytest.mark.realtime
def test_a_capture_fault_after_the_link_ends_inside_the_hold_loop_is_an_idle_fault(running, monkeypatch,
                                                                                   capsys):
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        poll, _ = a_caller_links(station, client)
        eventually(lambda: runtime.tx.sessrx.tag == 'HOLD RX', timeout=20)
        lane, disconnected, faults = station.lanes['pactor'].lane, runtime.host.disconnected, []
        def link_down():
            disconnected()
            # The hold loop sees the link down only at its next cycle; the
            # capture it reads before then is faulted.
            faults.append(station.audio.samples)
            lane.fault(faults[0], 'resync')
        monkeypatch.setattr(runtime.host, 'disconnected', link_down)
        assert client.command('DD').code == ptc.OK
        # A PTC takes no call while the last contact's output is unread.
        eventually(lambda: '(31) DISCONNECTED fm N0DX' in poll(), timeout=20)
        listening_again(runtime)
    finally:
        client.close()
    out = capsys.readouterr().out
    assert len(faults) == 1
    assert 'PTC idle capture fault' not in out
    assert 'SESSION FAILED' not in out and 'ended by a capture fault' not in out


@PTY
@pytest.mark.parametrize('running', ['producer'], indirect=True)
@pytest.mark.realtime
def test_a_closing_id_lost_to_a_capture_fault_is_keyed_by_the_station_not_left_to_the_operator(
        running, monkeypatch, capsys):
    from hfmodem.shrike import onair
    runtime, station, server = running
    lane, identify, faults = station.lanes['pactor'].lane, onair.RadioTx.identify, []
    def faulted(tx, call, **kw):
        faults.append(station.audio.samples)
        lane.fault(faults[0], 'resync')
        return identify(tx, call, **kw)
    monkeypatch.setattr(onair.RadioTx, 'identify', faulted)
    client = Client(server.endpoint)
    try:
        poll, _ = a_caller_links(station, client)
        assert client.command('DD').code == ptc.OK
        eventually(lambda: '(31) DISCONNECTED fm N0DX' in poll(), timeout=20)
        station_id(station, timeout=30)
        listening_again(runtime)
    finally:
        client.close()
    out = capsys.readouterr().out
    assert len(faults) == 1
    assert 'SESSION FAILED' not in out
    assert 'ended by a capture fault' not in out
    assert 'IDENTIFICATION NOT CONFIRMED' not in out


@PTY
@pytest.mark.parametrize('running', ['producer'], indirect=True)
@pytest.mark.realtime
def test_a_capture_resync_while_answering_a_robust_call_preserves_the_answer(running, capsys):
    """12-11 1809Z: an overflow under ROBUST ANSWER entry 0, the caller's bridge never heard."""
    from hfmodem.shrike import pactor1
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        call = pactor1.connect_signal('N0CALL', variant='robust', invert=True, lead_s=0, tail_s=0)
        cycle, at = round(1.25 * 48000), station.audio.samples + 24000
        def source(first, count):
            block = np.zeros(count, np.float32)
            for start in (at, at + cycle):
                lo, hi = max(first, start), min(first + count, start + len(call))
                if hi > lo:
                    block[lo-first:hi-first] += call[lo-start:hi-start]
            return block
        station.audio.source = source
        eventually(lambda: runtime.active and len(station.audio.sent) >= 3, timeout=30)
        fault_at = station.audio.samples
        station.lanes['pactor'].lane.fault(fault_at, 'resync')
        port = runtime._port
        sent = len(station.audio.sent)
        eventually(lambda: port.xruns > 0 and len(station.audio.sent) > sent, timeout=10)
        assert runtime.active and not port.closed and not port.capture_broken
        assert client.command('DD').code == ptc.OK
        # Retire the terminal host event before expecting a fresh listen port.
        # A never-established robust answer reports LINK FAILURE, not CONNECTED.
        eventually(lambda: client.command('G').code == ptc.LINK, timeout=20)

        listening_again(runtime)
        station_id(station, timeout=30)
    finally:
        client.close()
    out = capsys.readouterr().out
    assert 'ROBUST ANSWER' in out
    assert 'SESSION FAILED' not in out and 'ended by a capture fault' not in out


@PTY
@pytest.mark.parametrize('running', ['producer'], indirect=True)
@pytest.mark.realtime
@pytest.mark.parametrize('residual_ms', [0., 30.])
def test_the_station_residual_keys_the_robust_answer_that_much_earlier(running, residual_ms):
    """KA3ZAI 12-11: the station path keyed the answer 64 ms past the call
    frame whatever `p4_answer_residual_ms` said, where the standalone arm
    keys it that much earlier so the RF lands at 64 ms."""
    from hfmodem.shrike import onair, pactor1
    runtime, station, server = running
    station.cfg.audio = ChainAudio(tx_latency_ms=0., p4_answer_residual_ms=residual_ms,
                                   p4_answer_residual_evidence='bench')
    client = Client(server.endpoint)
    try:
        call = pactor1.connect_signal('N0CALL', variant='robust', invert=True, lead_s=0, tail_s=0)
        cycle, at = round(1.25 * 48000), station.audio.samples + 24000
        def source(first, count):
            block = np.zeros(count, np.float32)
            for start in (at, at + cycle):
                lo, hi = max(first, start), min(first + count, start + len(call))
                if hi > lo:
                    block[lo-first:hi-first] += call[lo-start:hi-start]
            return block
        station.audio.source = source
        eventually(lambda: runtime.active and station.audio.sent, timeout=30)
        emitted_at, _ = station.audio.sent[0]
        answered = round((emitted_at - at - len(call)) / cycle)
        due = (at + answered * cycle + len(call) + round(onair.ROBUST_ANSWER_S * 48000)
               - round(residual_ms * 48))
        assert abs(emitted_at - due) <= 128
        assert client.command('DD').code == ptc.OK
        eventually(lambda: client.command('G').code == ptc.LINK, timeout=40)
        listening_again(runtime)
        station_id(station, timeout=30)
    finally:
        client.close()


@PTY
@pytest.mark.realtime
def test_a_robust_call_is_answered_bridged_and_linked_in_pactor3(running):
    """The called side of Robust Connect against a scripted stock caller: the
    call, the k9 opening, the level-2 callsign packet and the PACTOR-3 entry,
    each on the call's comb as K4MCK keyed them (Kiwi 0925)."""
    from hfmodem.shrike import onair, p1rx, pactor1, pactor2, placement, robust, spec
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        cycle = round(spec.CYCLE_SHORT_S * 48000)
        # The caller's P2 references stand 20 ms past its call's comb, as
        # KJ5XF's and K4MCK's did (18.7-21.2 ms).
        ref_n = round(.020 * 48000)
        p2 = ref_n - pactor2.pulse_lead()
        call = pactor1.connect_signal('N0CALL', variant='robust', invert=True,
                                      lead_s=0, tail_s=0)
        bridge = robust.Bridge('N0DX', 0)
        bridge.prepare()
        original = b'r-ok\r'
        entry = onair._trim_silence(
            placement.link_packet(1, b'', 0x1a, flush=placement.ENTRY_FLUSH))
        field = placement.SPEED_PATHS[1].crc_bytes - 3
        data = onair._trim_silence(
            placement.link_packet(1, original, spec.status_byte(3), swapped=True))
        assert len(original) <= field
        # The call repeats until it is answered: our search can read the first
        # frame too late for its own slot, and then answers the second.
        bursts = [(0, call), (cycle, call), (2 * cycle + p2, pactor2.k9_opening(swapped=False)),
                  (3 * cycle + p2, bridge.packets[True][0])]
        for slot in range(4, 6):
            bursts.append((slot * cycle + onair.RadioTx.entry_delay_n, entry))
        for slot in range(6, 8):
            bursts.append((slot * cycle + onair.RadioTx.entry_delay_n, data))
        at = station.audio.samples + 24000
        def source(first, count):
            block = np.zeros(count, np.float32)
            for offset, samples in bursts:
                start = at + offset
                lo, hi = max(first, start), min(first + count, start + len(samples))
                if hi > lo:
                    block[lo-first:hi-first] += samples[lo-start:hi-start]
            return block
        station.audio.source = source
        received, links = bytearray(), []
        def poll():
            reply = client.command('G')
            if reply.code == ptc.DATA:
                received.extend(reply.data)
            elif reply.code == ptc.LINK:
                links.append(reply.text)
            assert runtime.failure is None and station.audio.failure is None
            return len(received) >= len(original)
        await_confirmation(poll, lambda: (len(received),), lambda: station.audio.samples,
                           9 * cycle + 24000)
        assert bytes(received) == original
        assert links == ['(31) CONNECTED to N0DX']
        air = np.zeros(at + 9 * cycle, np.float32)
        for emitted_at, samples in station.audio.sent:
            air[emitted_at:emitted_at + len(samples)] += samples[:max(0, len(air) - emitted_at)]
        # Entry 0 in FSK, the CSDELAY turnaround past the 0.88 s frame it
        # answers, on that call's shift; the first slot that holds one.
        emitted_at, _ = station.audio.sent[0]
        answered = round((emitted_at - at - len(call) - 13 * 240) / cycle)
        assert answered in (0, 1)
        assert abs(emitted_at - (at + answered * cycle + len(call) + 13 * 240)) <= 128
        answer = p1rx.read_held_answer(air, emitted_at, sense=1 ^ answered,
                                       words={0: p1rx.ROBUST_CS_WORDS[0]})
        assert answer is not None and answer.errors == 0 and answer.bits == 20
        # P2 CS1 to the opening, then entry 6 to the callsign, each where a
        # stock callee keys them behind the same turnaround, and in the
        # arrangement of the burst it answers.
        # NC3Z and AI4Y keyed theirs 0.841-0.846 s past the caller's reference,
        # less their own FSK turnaround; ours is CSDELAY 13, 65 ms.
        for slot, word, swapped in ((2, 0, False), (3, 6, True)):
            lo, hi = (at + slot * cycle + ref_n + 13 * 240 + round(t * 48000)
                      for t in (.840, .847))
            got = robust.acquire(air, (lo + hi) // 2, radius=480, preferred_swap=swapped)
            assert got is not None and (got.entry, got.swapped) == (word, swapped), (slot, got)
            assert lo <= got.at <= hi, (slot, got.at - lo)
        # The entry is answered in PACTOR-3 in its own slot.
        emitted_at, samples = station.audio.sent[3]
        assert at + 4 * cycle < emitted_at < at + 5 * cycle
        assert runtime.host.protocol.value == 'PACTOR-3'
        assert runtime.host.arq.connect_variant == 'robust'
        assert client.command('DD').code == ptc.OK
        eventually(lambda: not runtime.active)
        assert runtime.failure is None
    finally:
        client.close()


@pytest.mark.parametrize('modes,looked', [('all', 1), ('none', 0)])
def test_an_allowed_payload_cipher_is_loaded_before_the_station_listens(monkeypatch, modes, looked):
    from hfmodem.shrike import cipher
    loads = []
    monkeypatch.setattr(cipher, 'provider', lambda: loads.append(1))
    card, rig = Card(), Keyer()
    station = SimpleNamespace(audio=card, rig=rig, cfg=SimpleNamespace(
        protocols={'pactor': SimpleNamespace(answer_cipher_modes=modes)}))
    station.arbiter = TxArbiter(card, rig, identity=Identity('K1ABC'))
    StationPtcRuntime(SimpleNamespace(station=station))
    assert len(loads) == looked


def test_stop_wakes_a_worker_waiting_before_host_publication(tmp_path):
    from hfmodem.core import gil
    card, rig = Card(), Keyer()
    station = SimpleNamespace(audio=card, rig=rig)
    station.arbiter = TxArbiter(card, rig, identity=Identity('K1ABC'))
    runtime = StationPtcRuntime(SimpleNamespace(station=station))
    runtime.start()
    eventually(lambda: runtime._thread.ident in gil._due)
    runtime.stop()
    runtime.stop()
    assert not runtime._thread.is_alive() and runtime.host is None
    assert not rig.edges
    assert runtime._thread.ident not in gil._due


def test_ptc_worker_releases_capture_yield_on_startup_failure(monkeypatch):
    from hfmodem.core import gil
    card, rig = Card(), Keyer()
    station = SimpleNamespace(audio=card, rig=rig)
    station.arbiter = TxArbiter(card, rig, identity=Identity('K1ABC'))
    runtime = StationPtcRuntime(SimpleNamespace(station=station))
    observed = []
    def fail_transport(root):
        observed.append((threading.get_ident() in gil._due, gil._tool is not None))
        raise RuntimeError('transport test failure')
    monkeypatch.setattr(runtime, '_new_transport', fail_transport)
    with gil.breathing():
        runtime._serve.set()
        runtime.start()
        try:
            eventually(lambda: not runtime._thread.is_alive())
            assert observed == [(True, True)]
            assert str(runtime.failure) == 'transport test failure'
        finally:
            runtime.stop()
        assert runtime._thread.ident not in gil._due
    assert not rig.edges


def test_pending_connect_waits_for_host_drain_without_spinning():
    card, rig = Card(), Keyer()
    station = SimpleNamespace(audio=card, rig=rig)
    station.arbiter = TxArbiter(card, rig, identity=Identity('K1ABC'))
    runtime = StationPtcRuntime(SimpleNamespace(station=station))
    drained = time.monotonic() + .2
    passes, contacts = [], []
    runtime.host = SimpleNamespace(
        arq=SimpleNamespace(scan_held=False, state=State.DISCONNECTED),
        contact_ready=lambda: True, _owner=SimpleNamespace(connect_pending=True),
        unproto_job=None, unproto_due=False)
    runtime._port = SimpleNamespace(closed=False, capture_retired=False)
    runtime._endpoint = SimpleNamespace()
    runtime._other_active = lambda: False
    runtime._answer_timing_ready = lambda: True
    def pending():
        runtime._endpoint.pending_bytes = 1 if time.monotonic() < drained else 0
    def contact():
        contacts.append(None)
        runtime._stop.set()
    runtime._service = lambda: (passes.append(None), pending())
    runtime._contact = contact
    runtime._idle()
    assert contacts == [None]
    assert len(passes) < 40


@PTY
@pytest.mark.parametrize('retirement', ['hangup', 'stop'])
@pytest.mark.realtime
def test_attachment_or_station_loss_during_key_unkeys_without_another_carrier(running, retirement):
    runtime, station, server = running
    arbiter = station.arbiter
    identity = arbiter.identity
    arbiter.bursts = Bursts(station.audio)
    client = Client(server.endpoint)
    assert client.command('C N0DX').code == ptc.OK
    eventually(lambda: station.rig.keyed)
    assert arbiter.contact_protocol == 'pactor' and identity._in_communication
    old_endpoint = runtime._endpoint
    old_port = runtime._port
    if retirement == 'hangup':
        client.close()
        eventually(lambda: runtime._endpoint is not old_endpoint
                   and not runtime._endpoint.closed)
        assert old_endpoint.hangup and runtime.failure is None
        # The station main thread has not discharged the owed ID in this bench.
        # A fresh attachment may configure/query, but cannot start another call.
        again = Client(server.endpoint)
        try:
            response = again.command('C N0NEXT')
            assert response.code == ptc.FAIL and 'IDENTIFICATION PENDING' in response.text
            assert again.command('%W0').text == '0'
        finally:
            again.close()
    else:
        runtime.stop()
        client.close()
        assert not runtime._thread.is_alive()
    assert old_port.closed and station.rig.edges == [True, False]
    assert not station.rig.keyed and station.arbiter.identity.due
    assert not station.audio.closed and not station.rig.closed
    assert arbiter.contact_protocol is None and not identity._in_communication
    assert identity.station_owes
    last = arbiter.transmit_history().end

    # Stopping the PTC worker leaves the station's ID producer running.
    tick = id_producer(station, threading.Event())
    def identified():
        tick()
        return 'ident' in arbiter.last_sent
    eventually(identified, timeout=20)
    arbiter._errand.join(5)
    assert not arbiter._errand.is_alive()
    assert arbiter.transmit_history().emission_start - SETTLE_N >= last
    assert not identity.owed
    tick()
    assert station.rig.edges == [True, False] * 2
    assert keyed_protocols(arbiter) == ['pactor', 'ident']


@PTY
def test_factory_preserves_an_existing_operator_endpoint(tmp_path):
    card, rig = Card(), Keyer()
    path = tmp_path / 'operator'
    path.write_text('keep me')
    station = SimpleNamespace(audio=card, rig=rig, lanes={},
        cfg=SimpleNamespace(station=SimpleNamespace(mycall='N0CALL')))
    station.arbiter = TxArbiter(card, rig, identity=Identity('K1ABC'), settle_s=.04)
    link = SimpleNamespace(station=station, waveform=SimpleNamespace(rate=48000))
    runtime = StationPtcRuntime(link)
    with pytest.raises(RuntimeError, match='endpoint failed'):
        runtime.start_host(path)
    assert path.read_text() == 'keep me'
    assert not runtime._thread.is_alive() and runtime._port is None
    assert runtime._endpoint is None and not rig.edges


@PTY
@pytest.mark.parametrize('running', ['cw'], indirect=True)
@pytest.mark.realtime
def test_all_byte_values_cross_native_incoming_packets_and_real_pty_once(running):
    from hfmodem.shrike import compress, pactor1
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        assert client.command('#MYL 1').code == ptc.OK
        assert client.command('#MODE 0').code == ptc.OK
        original = bytes(range(256))
        wire = b'1n0dx\r' + compress.transparent(original)
        capacity = pactor1.DATA_FIELD[200]
        fields = [wire[n:n+capacity] for n in range(0, len(wire), capacity)]
        # A waveform-only peer: the first frame identifies the called station;
        # data identifies the caller. Repeated packets model a missed ACK.
        # No modem event, logical connection or delivery callback is injected.
        bursts = [(0, pactor1.connect_signal('N0CALL', invert=True, lead_s=0, tail_s=0))]
        slot = 1
        for number, field in enumerate(fields, 1):
            for _ in range(2):
                bursts.append((slot * 60000, pactor1.packet_signal(field, 200,
                    packet_count=number % 4, invert=not slot % 2,
                    lead_s=0, tail_s=0)))
                slot += 1
        receive_start = station.audio.samples
        at = receive_start + 24000
        script_end = at + slot * 60000
        retirement = {'armed': False, 'at': None}
        def source(first, count):
            if retirement['armed'] and retirement['at'] is None and not runtime.active:
                # The independent feeder latches completion; a delayed test
                # poll must not charge later idle capture to this contact.
                retirement['at'] = first + count
            block = np.zeros(count, np.float32)
            for offset, samples in bursts:
                start = at + offset
                lo, hi = max(first, start), min(first + count, start + len(samples))
                if hi > lo:
                    block[lo-first:hi-first] += samples[lo-start:hi-start]
            return block
        station.audio.source = source
        received, links = bytearray(), []
        def poll():
            reply = client.command('G')
            if reply.code == ptc.DATA:
                received.extend(reply.data)
            elif reply.code == ptc.LINK:
                links.append(reply.text)
            assert runtime.failure is None and station.audio.failure is None
            return len(received) >= len(original)
        # The demand-paced waveform has finite radio time, independent of CI
        # CPU scheduling. Include its final duplicate's complete raster slot;
        # only new decoded bytes renew the existing wall-liveness watchdog.
        used, elapsed = await_confirmation(
            poll, lambda: (len(received),), lambda: station.audio.samples,
            script_end - receive_start, start_samples=receive_start)
        print(f'incoming delivery: samples={used}/{script_end - receive_start}, '
              f'wall={elapsed:.3f}s; wall no-byte-progress watchdog=15s')
        assert bytes(received) == original
        assert links == ['(31) CONNECTED to N0DX']
        assert runtime.host.arq.dxcall == 'N0DX' and runtime.host._link_up
        # Let the final duplicate reach the native decoder before final poll.
        eventually(lambda: station.audio.samples >= at + slot * 60000, timeout=50)
        assert client.command('G').code == ptc.OK
        start_samples = station.audio.samples
        retirement['armed'] = True
        assert client.command('DD').code == ptc.OK
        from hfmodem.core import cwid
        budget = retirement_sample_budget(cwid.duration('K1ABC'), forced=True)
        def retired():
            assert runtime.failure is None and station.audio.failure is None
            return retirement['at'] is not None and not runtime.active
        used, elapsed = await_confirmation(
            retired, lambda: (int(runtime.host.arq.state == State.LISTENING),
                              int(retirement['at'] is not None)),
            lambda: station.audio.samples if retirement['at'] is None else retirement['at'],
            budget, start_samples=start_samples, stall_seconds=budget / 48000)
        print(f'incoming forced retirement: samples={used}/{budget}, wall={elapsed:.3f}s')
        assert runtime.host.arq.state == State.LISTENING
        assert not runtime.host.arq.transfer_unconfirmed
        assert runtime.failure is None and not station.rig.keyed
    finally:
        client.close()


@PTY
@pytest.mark.parametrize('running', ['cw'], indirect=True)
@pytest.mark.parametrize('mode', [0, 2, 'retire', 'graceful', 'cwid'])
@pytest.mark.realtime
def test_binary_outgoing_peer_confirmation_and_echo_over_native_audio(running, mode):
    from hfmodem.shrike import compress, pactor1, p1rx, spec
    runtime, station, server = running
    client = Client(server.endpoint)
    received, packets, answers, cw_bursts = bytearray(), [], [], []
    decoder, supervisor = compress.Decoder(), compress.Supervisor()
    previous = None
    dropped = False
    finish = station.audio.finish_burst
    def emitted():
        nonlocal previous, dropped
        end = finish()
        at, samples = station.audio.sent[-1]
        audio = np.pad(samples, (4800, 4800))
        decoded = p1rx.decode_p1_packets(audio)
        if decoded:
            packet = decoded[0]
            packets.append(packet)
            key = packet.packet_count
            new = key != previous
            text = b''
            if new and not packet.status & spec.STATUS_QRT:
                text = supervisor.feed(decoder.feed(packet.payload, packet.data_type,
                                                    protocol='PACTOR-1'))
                received.extend(text)
                previous = key
            if packet.status & spec.STATUS_QRT:
                assert pactor1.qrt_address(packet.payload) == 'N0DX'
            # The peer received this packet but its first ACK is lost. Only
            # its repeated, decoded packet gets the answer; no logical event
            # reaches the replacement outside captured audio.
            if new and b'\x00' in text and not dropped:
                dropped = True
                return end
            word, inverted = key & 1, packet.inverted
        else:
            call = p1rx.decode_connect(audio)
            if call is None:
                if mode == 'cwid':
                    cw_bursts.append(samples.copy())
                return end             # closing CW gets no fabricated answer
            assert call.callsign == 'N0DX' and call.variant == 'Normal'
            word, inverted = pactor1.CS_ACK_A, call.inverted
        answer = np.trim_zeros(pactor1.control_signal(word, invert=inverted))
        nonzero = np.flatnonzero(samples)
        first = at + (int(nonzero[-1]) + 1 if nonzero.size else len(samples)) + 5040
        answers.append((first, answer))
        return end
    station.audio.finish_burst = emitted
    def source(first, count):
        block = np.zeros(count, np.float32)
        for at, samples in tuple(answers):
            lo, hi = max(first, at), min(first + count, at + len(samples))
            if hi > lo:
                block[lo-first:hi-first] += samples[lo-at:hi-at]
        return block
    station.audio.source = source
    original = bytes(range(256)) + b'the quick brown fox jumps over the lazy dog\r' * 3
    try:
        if mode == 'cwid':
            station.arbiter.identity.mycall = 'N0CALL'
            assert client.command('#CWS 70').code == ptc.OK
            assert client.command('#FSKA 750').code == ptc.OK
            assert client.command('#CWID 4 2').code == ptc.OK
        assert client.command('#MYL 1').code == ptc.OK
        assert client.command(f'#MODE {mode if isinstance(mode, int) else 0}').code == ptc.OK
        assert client.command('%M1').code == ptc.OK
        assert client.command('C N0DX').code == ptc.OK
        links = []
        def connected():
            reply = client.command('G')
            if reply.code == ptc.LINK:
                links.append(reply.text)
            assert runtime.failure is None and station.audio.failure is None
            return bool(links)
        eventually(connected, timeout=15)
        assert links == ['(31) CONNECTED to N0DX']
        if mode == 'cwid':
            cw_tx = runtime.tx
            station.arbiter.identity._last -= 1800
        for offset in range(0, len(original), 128):
            assert client.exchange(original[offset:offset+128]).code == ptc.OK
        if mode == 'retire':
            import hashlib
            import json
            eventually(lambda: dropped, timeout=15)
            assert client.command('%T').text == '0'
            old_endpoint = runtime._endpoint
            client.close()
            client = None
            eventually(lambda: runtime._endpoint is not old_endpoint
                       and not runtime._endpoint.closed)
            reports = list(runtime.recovery_root.glob('contact-*/p3-transfer-unconfirmed.json'))
            assert len(reports) == 1
            report = json.loads(reports[0].read_text())
            originals = report['host_originals']
            assert (reports[0].parent / originals['file']).read_bytes() == original
            assert originals['sha256'] == hashlib.sha256(original).hexdigest()
            assert originals['host_accepted'] == len(original)
            assert originals['host_confirmed'] == 0
            assert runtime.host.arq.unconfirmed_transfers[-1]['host_unconfirmed'] == original
            assert runtime.host.sent_total == 0 and runtime.host.settings['%M'] == '0'
            assert not station.rig.keyed and runtime.failure is None
            return
        echoes = bytearray()
        def confirmed():
            reply = client.command('G')
            if reply.code == ptc.SENT_ECHO:
                echoes.extend(reply.data)
            assert runtime.failure is None and station.audio.failure is None
            return len(echoes) >= len(original)
        from hfmodem.core import cwid
        budget = confirmation_sample_budget(original, runtime.host.arq._payload_bytes())
        used, elapsed = await_confirmation(
            confirmed, lambda: (len(received), len(echoes)),
            lambda: station.audio.samples, budget)
        print(f'confirmation mode={mode}: samples={used}/{budget}, wall={elapsed:.3f}s; '
              'wall no-byte-progress watchdog=15s')
        assert bytes(echoes) == original
        assert not cw_bursts
        assert bytes(received) == b'1n0call\r' + original
        assert dropped and any(a.packet_count == b.packet_count
                               for a, b in zip(packets, packets[1:]))
        assert client.command('%T').text == str(len(original))
        assert client.command('G').code == ptc.OK
        assert any(packet.data_type != spec.DataType.ASCII_8BIT for packet in packets) == (mode == 2)
        graceful = mode in ('graceful', 'cwid')
        assert client.command('D' if graceful else 'DD').code == ptc.OK
        if graceful:
            terminal = []
            def disconnected():
                reply = client.command('G')
                if reply.code == ptc.LINK:
                    terminal.append(reply.text)
                return bool(terminal)
            if mode == 'cwid':
                # Account for the closing waveform before requiring worker retirement.
                def retired():
                    if not terminal:
                        disconnected()
                    assert runtime.failure is None and station.audio.failure is None
                    return bool(terminal) and not runtime.active
                close_budget = retirement_sample_budget(cwid.duration('N0CALL', 14))
                # A terminal phase may legitimately be silent for its entire
                # placement/retry/CW allowance. Its nominal duration is also a
                # wall liveness watchdog, not a measured scheduling/latency bound.
                close_watchdog = close_budget / 48000
                used, elapsed = await_confirmation(
                    retired, lambda: (len(terminal), len(cw_bursts)),
                    lambda: station.audio.samples, close_budget,
                    stall_seconds=close_watchdog)
                print(f'retirement mode={mode}: samples={used}/{close_budget}, '
                      f'wall={elapsed:.3f}s; wall milestone watchdog={close_watchdog}s')
            else:
                eventually(disconnected, timeout=15)
            assert terminal == ['(31) DISCONNECTED fm N0DX']
            assert any(packet.status & spec.STATUS_QRT for packet in packets)
        eventually(lambda: not runtime.active, timeout=10)
        if mode == 'graceful':
            # This station selects CW for connected contacts.
            assert station.arbiter.last_sent['ident'] == station.arbiter.transmit_history().end
        assert bytes(received) == b'1n0call\r' + original
        assert not runtime.host.arq.transfer_unconfirmed and runtime.failure is None
        if mode == 'cwid':
            from hfmodem.core import cwid, levels
            from hfmodem.shrike import onair
            expected = onair._trim_silence(levels.at_drive(
                cwid.audio('N0CALL', wpm=14, tone_hz=1400),
                cw_tx._fsk_drive * 10**(-3/20)))
            assert len(cw_bursts) == 1
            for audio in cw_bursts:
                np.testing.assert_allclose(audio, expected, atol=2e-8, rtol=1e-6)
            assert not station.arbiter.identity._in_communication
    finally:
        if client is not None:
            client.close()


@PTY
@pytest.mark.realtime
@pytest.mark.parametrize('call', ['C N0DX', 'C !N0DX'], ids=['normal', 'longpath'])
def test_a_level_4_call_asks_for_pactor_4_and_says_when_nobody_acknowledges_it(running, capsys, call):
    from hfmodem.shrike import p1rx, pactor1
    runtime, station, server = running
    card, statuses, answers = station.audio, [], []
    finish = card.finish_burst
    def emitted():
        end = finish()
        at, samples = card.sent[-1]
        audio = np.pad(samples, (4800, 4800))
        if packets := p1rx.decode_p1_packets(audio):
            statuses.append(packets[0].status)
        elif (call := p1rx.decode_connect(audio)) is not None:
            answer = np.trim_zeros(pactor1.control_signal(pactor1.CS_ACK_A, invert=call.inverted))
            answers.append((at + int(np.flatnonzero(samples)[-1]) + 5041, answer))
        return end
    card.finish_burst = emitted
    def source(first, count):
        block = np.zeros(count, np.float32)
        for at, samples in tuple(answers):
            lo, hi = max(first, at), min(first + count, at + len(samples))
            if hi > lo:
                block[lo-first:hi-first] += samples[lo-at:hi-at]
        return block
    card.source = source
    client = Client(server.endpoint)
    try:
        assert client.command('#MYL 4').code == ptc.OK
        assert client.command(call).code == ptc.OK
        eventually(lambda: len(statuses) > 1, timeout=30)
        assert set(statuses) == {0x21}
        assert client.command('DD').code == ptc.OK
        eventually(lambda: not runtime.active, timeout=30)
        assert runtime.failure is None and runtime._thread.is_alive()
        assert 'never acknowledged our PACTOR-4 request' in capsys.readouterr().out
    finally:
        client.close()


@PTY
@pytest.mark.realtime
def test_unanswered_host_call_keeps_its_cycle_behind_a_slow_cat_read(running):
    # Capture a40d02 (2026-11-22 2254Z, 0.6.1, rigctld CAT): ten host-driven
    # Normal calls to four gateways each keyed one 0.97 s connect burst and
    # then CW, where stock repeats the call every 1.25 s. A dial read on the
    # path from a placed slot to its key made every retry late, and the late
    # submission ended the contact.
    from hfmodem.shrike import p1rx
    runtime, station, server = running
    card = station.audio
    pace_to_wall_clock(card)
    dial = station.rig.dial
    def slow_dial():
        time.sleep(.15)
        return dial()
    station.rig.dial = slow_dial
    calls = []
    finish = card.finish_burst
    def emitted():
        end = finish()
        at, samples = card.sent[-1]
        if p1rx.decode_connect(np.pad(samples, (4800, 4800))) is not None:
            calls.append(at)
        return end
    card.finish_burst = emitted
    client = Client(server.endpoint)
    try:
        assert client.command('C N0DX').code == ptc.OK
        def calling():
            assert runtime.failure is None and station.audio.failure is None
            assert runtime.host.arq.state == State.CONNECTING, calls
            return len(calls) >= 4
        eventually(calling, timeout=10)
        assert set(np.diff(calls)) == {60000}
    finally:
        client.close()


SETTLE_N = 1920


def evidence(raster):
    return SimpleNamespace(cs=raster.peer_cs, onset=raster.peer_onset, p3=raster._p3_peer)


def watch_submissions(monkeypatch, runtime, station, fail_after=None):
    """Record what the contact leaves behind; optionally fail a later pactor
    submission the way a late one ended the contacts of capture a40d02."""
    seen = SimpleNamespace(pactor=0, end=None, ident=None, port=None)
    submit = station.arbiter.submit
    def watched(request):
        if request.protocol == 'pactor':
            if fail_after is not None and seen.pactor >= fail_after():
                tx = runtime.tx
                seen.end = SimpleNamespace(raster=tx.raster, slot=tx.slot,
                                           evidence=evidence(tx.raster))
                raise RuntimeError('pactor: submission failed')
            seen.pactor += 1
            seen.port = runtime._port
        elif request.protocol == 'ident':
            seen.ident = SimpleNamespace(at=request.at, port_closed=seen.port.closed,
                                         contact_busy=runtime._busy,
                                         station_owes=station.arbiter.identity.station_owes)
        return submit(request)
    monkeypatch.setattr(station.arbiter, 'submit', watched)
    return seen


def station_id(station, timeout=20):
    arbiter, card = station.arbiter, station.audio
    eventually(lambda: 'ident' in arbiter.last_sent and not arbiter.identity.due, timeout)
    end = arbiter.last_sent['ident']
    assert end == arbiter.transmit_history().end
    ident = next(at for at, samples in card.sent if at + len(samples) == end)
    last = max(at + len(samples) for at, samples in card.sent if at + len(samples) < end)
    return ident, last


def assert_held_past_our_answer_windows(ident, last):
    from hfmodem.shrike.onair import ISS_GUARD_CYCLES
    assert ident - SETTLE_N >= last + 2 * 60000
    assert ident - last <= (2 + ISS_GUARD_CYCLES + 3) * 60000


@PTY
@pytest.mark.parametrize('running', ['producer'], indirect=True)
@pytest.mark.parametrize('failure', ['submission', 'hangup', 'hangup-at-the-call',
                                     'hangup-in-call-wait', 'hangup-at-call-wait-end',
                                     'closing-id', 'placement'])
@pytest.mark.realtime
def test_station_id_after_a_failed_call_waits_out_our_answer_windows_on_the_call_comb(
        running, failure, monkeypatch):
    # Capture a40d02 (2026-11-22 2254Z): after a host call failed, the station
    # producer keyed its CW at once, about 1.1 s into the gateway's answer
    # window, twice. The call burst opens that window whatever the link state.
    from hfmodem.shrike import onair, station_runtime
    runtime, station, server = running
    if failure == 'closing-id':
        def refused(tx, *args, **options):
            raise ValueError('transmit guard refused identification')
        monkeypatch.setattr(onair.RadioTx, 'identify', refused)
    if failure == 'placement':
        def unplaceable(*args):
            raise RuntimeError('placement failed')
        monkeypatch.setattr(station_runtime._IdHold, 'on_raster', unplaceable)
    seen = watch_submissions(monkeypatch, runtime, station,
                             (lambda: 1) if failure == 'submission' else None)
    client = Client(server.endpoint)
    if failure == 'hangup-at-the-call':
        # The application hangs up as the first call's carrier drops, before
        # the driver has built the comb that call anchors.
        hung, caller = [], client
        watched = station.arbiter.submit
        def hangup(request):
            end = watched(request)
            if request.protocol == 'pactor' and not hung:
                hung.append(caller)
                caller.close()
            return end
        monkeypatch.setattr(station.arbiter, 'submit', hangup)
    if failure in ('hangup-in-call-wait', 'hangup-at-call-wait-end'):
        hung, caller = [], client
        card = station.audio
        wait = card.wait_until_dac
        def hangup_in_wait(frame, **options):
            if station.rig.keyed and not hung:
                at, samples = card.pending
                assert frame + card.loop_lat == at + len(samples)
                target = (at + len(samples) // 2 if failure == 'hangup-in-call-wait'
                          else at + len(samples))
                card.wait_until(target, deadline=options['deadline'])
                emitted = min(len(samples), card.samples - at)
                assert 0 < emitted <= len(samples)
                assert (emitted == len(samples)) == (failure == 'hangup-at-call-wait-end')
                card.sent.append((at, samples[:emitted].copy()))
                caller.close()
                try:
                    options['cancelled']()
                except station_runtime._AttachmentEnded:
                    assert runtime.tx.tx_end is None
                    assert not runtime._port.capture_broken
                    hung.append(at)
                    raise
                raise AssertionError('owner poll did not detect the application hangup')
            return wait(frame, **options)
        monkeypatch.setattr(card, 'wait_until_dac', hangup_in_wait)
    try:
        assert client.command('C N0DX').code == ptc.OK
        if failure in ('hangup-in-call-wait', 'hangup-at-call-wait-end'):
            eventually(lambda: hung and station.arbiter.transmit_history().sequence, timeout=10)
            assert 'pactor' not in station.arbiter.last_sent
        else:
            eventually(lambda: 'pactor' in station.arbiter.last_sent, timeout=10)
        if failure in ('hangup-at-the-call', 'hangup-in-call-wait', 'hangup-at-call-wait-end'):
            client = None
        if failure in ('hangup', 'placement'):
            client.close()
            client = None
        elif failure == 'closing-id':
            assert client.command('D').code == ptc.OK
        ident, last = station_id(station)
        first_call = station.audio.sent[0][0]
        assert_held_past_our_answer_windows(ident, last)
        if failure == 'placement':
            assert seen.ident.at is None
        else:
            assert seen.ident.at == ident
            assert (ident - first_call) % 60000 == 0
        if failure in ('hangup', 'hangup-at-the-call', 'hangup-in-call-wait',
                       'hangup-at-call-wait-end', 'placement'):
            assert seen.ident.port_closed and not seen.ident.contact_busy
            assert runtime.failure is None
        else:
            eventually(lambda: runtime.failure is not None)
            assert isinstance(runtime.failure, RuntimeError if failure == 'submission'
                              else ValueError)
        assert not station.rig.keyed
    finally:
        if client is not None:
            client.close()


@PTY
@pytest.mark.parametrize('running', ['producer'], indirect=True)
@pytest.mark.parametrize('quiet', [False, True])
@pytest.mark.realtime
def test_station_id_after_a_failed_link_keys_on_its_raster_once_the_peer_ages_out(
        running, monkeypatch, quiet):
    from hfmodem.shrike import pactor1, p1rx, onair
    runtime, station, server = running
    if quiet:
        # Ten idle minutes since the last ID: the link's first burst starts the
        # interval rather than making an ID due mid-handshake.
        station.arbiter.identity._last -= 600
    card = station.audio
    station.arbiter.bursts = Bursts(card)
    answers = []
    finish = card.finish_burst
    def emitted():
        # A waveform-only peer: it acknowledges each burst it decodes in its
        # answer window, as the binary outgoing test's peer does.
        end = finish()
        at, samples = card.sent[-1]
        audio = np.pad(samples, (4800, 4800))
        decoded = p1rx.decode_p1_packets(audio)
        if decoded:
            word, inverted = decoded[0].packet_count & 1, decoded[0].inverted
        else:
            call = p1rx.decode_connect(audio)
            if call is None:
                return end
            word, inverted = pactor1.CS_ACK_A, call.inverted
        answer = np.trim_zeros(pactor1.control_signal(word, invert=inverted))
        nonzero = np.flatnonzero(samples)
        answers.append((at + int(nonzero[-1]) + 1 + 5040, answer))
        return end
    card.finish_burst = emitted
    def source(first, count):
        block = np.zeros(count, np.float32)
        for at, samples in tuple(answers):
            lo, hi = max(first, at), min(first + count, at + len(samples))
            if hi > lo:
                block[lo-first:hi-first] += samples[lo-at:hi-at]
        return block
    card.source = source
    # The link carries three acknowledged packets; the next submission fails.
    linked = []
    def fail_after():
        if not runtime.host._link_up:
            return float('inf')
        if not linked:
            linked.append(seen.pactor)
        return linked[0] + 3
    seen = watch_submissions(monkeypatch, runtime, station, fail_after)
    client = Client(server.endpoint)
    try:
        assert client.command('#MYL 1').code == ptc.OK
        assert client.command('#MODE 0').code == ptc.OK
        assert client.command('C N0DX').code == ptc.OK
        ident, last = station_id(station, timeout=30)
        end = seen.end
        assert end is not None and end.evidence.cs is not None
        assert_held_past_our_answer_windows(ident, last)
        assert seen.ident.at == ident
        raster, slot = end.raster, end.slot
        while raster.boundary(slot) < ident:
            slot = raster.next_slot(slot)
        assert raster.boundary(slot) == ident
        carrier, cs = ident - SETTLE_N, end.evidence.cs
        # The decoded control signal is what holds the ID here, not our own
        # answer windows: it lives three cycles past its onset.
        expiry = cs.at + onair.ISS_GUARD_CYCLES * raster.cycle_n + raster._peer_codeword_width(cs)
        assert expiry > last + 2 * 60000
        assert carrier >= expiry
        raster.peer_cs, raster.peer_onset, raster._p3_peer = cs, end.evidence.onset, end.evidence.p3
        raster.forget_stale(carrier)
        air_n = SETTLE_N + len(station.arbiter.identity.burst())
        assert raster.key_refusal(carrier, air_n) is None
        eventually(lambda: isinstance(runtime.failure, RuntimeError) and not runtime._thread.is_alive())
        assert seen.ident.station_owes
        assert keyed_protocols(station.arbiter) == ['pactor'] * seen.pactor + ['ident']
        assert station.arbiter.contact_protocol is None
        assert not station.arbiter.identity._in_communication and not station.arbiter.identity.owed
    finally:
        client.close()


@PTY
@pytest.mark.parametrize('running', ['producer'], indirect=True)
@pytest.mark.realtime
def test_an_attended_transmission_during_a_held_station_id_keys_without_waiting(
        running, monkeypatch):
    from hfmodem.core import cwid
    from hfmodem.core.regulatory import centred
    runtime, station, server = running
    arbiter = station.arbiter
    arbiter._attended = lambda session: session == 'human'
    seen = watch_submissions(monkeypatch, runtime, station)
    client = Client(server.endpoint)
    assert client.command('C N0DX').code == ptc.OK
    eventually(lambda: 'pactor' in arbiter.last_sent, timeout=10)
    client.close()
    eventually(lambda: arbiter.identity.due and not runtime._busy)
    tone = .3 * np.sin(2 * np.pi * 1500 * np.arange(4800) / 48000).astype(np.float32)
    asked = station.audio.samples
    end = arbiter.submit(TxRequest(LIVE, 0, protocol='voice', audio=tone,
        emission=centred(7100000, cwid.BANDWIDTH_HZ, centre_hz=1500, power_w=10),
        authority=('human', 0), settle_s=.04))
    assert end - len(tone) - asked <= SETTLE_N + 4800
    ident, _ = station_id(station)
    assert end <= ident - SETTLE_N and seen.ident.at == ident
    assert runtime.failure is None and not station.rig.keyed


def held_after_a_call(card):
    from hfmodem.shrike import onair
    from hfmodem.shrike.station_runtime import _IdHold
    from hfmodem.tests.shrike.test_station_io import Keyer
    arbiter = TxArbiter(card, Keyer(), settle_s=.04, identity=Identity('K1ABC'))
    raster = onair._MasterGrid(0, 60000, 0, packet_n=46080, cs_n=5760, d_max_n=6240)
    clock = SimpleNamespace(pos=0, channel_epoch=0, key_notice=1536, capture_broken=False,
                            capture_retired=False,
                            clamp_late=lambda at: max(0, card.samples + 1536 - at))
    tx = SimpleNamespace(raster=raster, slot=10, tx_end=10 * 60000 + 46080)
    card.samples = tx.tx_end
    history = TransmitHistory(1, tx.tx_end)
    return _IdHold.on_raster(clock, tx, arbiter, history), arbiter, raster, clock, history


def test_a_held_station_id_rolls_to_the_next_slot_it_can_still_key():
    from hfmodem.core import cwid
    from hfmodem.core.regulatory import centred
    from hfmodem.shrike.station_runtime import ID_SUBMIT_MARGIN_S
    from hfmodem.tests.shrike.test_station_io import Capture
    card = Capture()
    hold, arbiter, raster, _, _ = held_after_a_call(card)
    submit_from, at = hold.place()
    assert at == raster.boundary(13)
    assert submit_from == at - SETTLE_N - round(ID_SUBMIT_MARGIN_S * 48000) - 1536
    card.samples = at - SETTLE_N - 1536 + 1
    submit_from, at = hold.place()
    assert at == raster.boundary(14) and submit_from > card.samples
    card.samples = submit_from
    end = arbiter.identify(centred(7100000, cwid.BANDWIDTH_HZ, centre_hz=1500, power_w=10),
                           at=at)
    assert card.sent[-1][0] == at and end == at + len(card.sent[-1][1])
    assert arbiter.dropped_late == 0


def test_a_held_station_id_late_on_every_slot_goes_out_unplaced_within_the_native_bound():
    from hfmodem.shrike.onair import ISS_GUARD_CYCLES
    from hfmodem.tests.shrike.test_station_io import Capture
    card = Capture()
    hold, _, raster, _, history = held_after_a_call(card)
    placed = []
    # Its own slot, then as many rolls as the native ID's late-slot bound.
    for _ in range(ISS_GUARD_CYCLES + 3):
        _, at = hold.place()
        placed.append(at)
        card.samples = at - SETTLE_N - 1536 + 1
    assert placed == [raster.boundary(13 + n) for n in range(ISS_GUARD_CYCLES + 3)]
    assert hold.place() == (history.end + 120000, None)


def test_a_placed_station_id_that_misses_its_index_goes_out_unplaced():
    from hfmodem.tests.shrike.test_station_io import Capture
    hold, _, _, _, history = held_after_a_call(Capture())
    assert hold.place()[1] is not None
    hold.missed('output cannot meet card index')
    assert hold.place() == (history.end + 120000, None)


@pytest.mark.parametrize('lost', ['capture_broken', 'capture_retired', 'epoch'])
def test_a_held_station_id_leaves_a_raster_the_card_no_longer_continues(lost):
    from hfmodem.tests.shrike.test_station_io import Capture
    hold, arbiter, _, clock, history = held_after_a_call(Capture())
    assert hold.place()[1] is not None
    if lost == 'epoch':
        arbiter._retire_receive()
    else:
        setattr(clock, lost, True)
    assert hold.place() == (history.end + 120000, None)


@PTY
@pytest.mark.parametrize('running', ['producer'], indirect=True)
@pytest.mark.realtime
def test_a_slow_dial_read_does_not_make_the_placed_station_id_late(running, monkeypatch):
    # A synchronous rig answers the ID's dial read over CAT once the contact
    # has unpinned it; one slower than the submit margin made every slot late.
    runtime, station, server = running
    dial = station.rig.dial
    def slow_dial():
        time.sleep(.4)
        return dial()
    station.rig.dial = slow_dial
    seen = watch_submissions(monkeypatch, runtime, station, lambda: 1)
    client = Client(server.endpoint)
    try:
        assert client.command('C N0DX').code == ptc.OK
        ident, last = station_id(station)
        assert_held_past_our_answer_windows(ident, last)
        assert seen.ident.at == ident
        assert (ident - station.audio.sent[0][0]) % 60000 == 0
    finally:
        client.close()




@PTY
@pytest.mark.parametrize('running', ['none'], indirect=True)
@pytest.mark.realtime
def test_station_retires_without_an_id_when_disabled(running):
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        poll, _ = a_caller_links(station, client)
        assert client.command('DD').code == ptc.OK
        eventually(lambda: '(31) DISCONNECTED fm N0DX' in poll(), timeout=20)
        listening_again(runtime)
        assert 'ident' not in station.arbiter.last_sent
        assert not station.arbiter.identity.owed and station.arbiter.identity.hold is None
        assert not station.arbiter.identity._in_communication
    finally:
        client.close()


@PTY
@pytest.mark.realtime
def test_station_credits_the_closing_unproto_once(running, monkeypatch):
    from hfmodem.tests.shrike.test_ptc_unproto import decoded
    runtime, station, server = running
    ids, submit = [], station.arbiter.submit

    def record(request):
        end = submit(request)
        if request.protocol == 'ident':
            ids.append(request)
        return end

    monkeypatch.setattr(station.arbiter, 'submit', record)
    client = Client(server.endpoint)
    try:
        poll, _ = a_caller_links(station, client)
        assert client.command('DD').code == ptc.OK
        eventually(lambda: '(31) DISCONNECTED fm N0DX' in poll(), timeout=20)
        station_id(station, timeout=30)
        listening_again(runtime)
        [request] = ids
        assert decoded(request.audio) == b'de K1ABC\r'
        assert request.emission == runtime.link.waveform.emission(7100000, power_w=10)
        assert station.arbiter.last_sent['ident'] == station.arbiter.transmit_history().end
        assert not station.arbiter.identity.owed and station.arbiter.identity.hold is None
    finally:
        client.close()


@PTY
@pytest.mark.parametrize('running', ['producer'], indirect=True)
@pytest.mark.parametrize('console', ['pactor chat', 'roam'])
@pytest.mark.parametrize('closing', ['keyed', 'lost'])
@pytest.mark.realtime
def test_a_pactor_link_in_a_console_chat_identifies_once_and_listens_again(
        running, monkeypatch, capsys, console, closing):
    """A roam console's attended chat holds the rig and keys only its VARA's ID:
    the PACTOR contact's is the station's, keyed by the contact or, lost there,
    by the producer. Standing the producer down left the contact waiting on it
    until 'PTC contact identification not retired' stopped the PTC owner."""
    from hfmodem.shrike import onair
    runtime, station, server = running
    if console == 'roam':
        station.arbiter._attended = lambda session: session is None
    if closing == 'lost':
        tx = onair.RadioTx._tx
        def unkeyed(self, *args, identification=False, **kw):
            if identification:
                raise ConnectionAbortedError('station capture resync')
            return tx(self, *args, identification=identification, **kw)
        monkeypatch.setattr(onair.RadioTx, '_tx', unkeyed)
    keyed, submit = [], station.arbiter.submit
    def counted(request):
        end = submit(request)
        if request.protocol == 'ident':
            keyed.append(end)
        return end
    monkeypatch.setattr(station.arbiter, 'submit', counted)
    client = Client(server.endpoint)
    try:
        poll, _ = a_caller_links(station, client)
        assert client.command('DD').code == ptc.OK
        eventually(lambda: '(31) DISCONNECTED fm N0DX' in poll(), timeout=20)
        station_id(station, timeout=30)
        listening_again(runtime)
    finally:
        client.close()
    assert len(keyed) == 1 and not station.arbiter.identity.due
    if closing == 'lost':
        expected = onair.levels.at_drive(station.arbiter.identity.burst(), station.arbiter.drive)
        np.testing.assert_array_equal(station.audio.sent[-1][1], expected)
    assert ('ID K1ABC not keyed in the contact' in capsys.readouterr().out) == (closing == 'lost')


@PTY
@pytest.mark.realtime
def test_chat_redial_keeps_the_station_until_one_closing_id(running):
    from hfmodem.contact.pchat import PtcLink
    from hfmodem.core.ptystream import PtyStream
    from hfmodem.shrike import pactor1, p1rx, spec

    runtime, station, server = running
    card = station.audio
    client = ptc.PtcClient(PtyStream(server.endpoint), channel=31)
    link = PtcLink(client, 'N0CALL')
    link.station = runtime
    link.redial = lambda place: place()
    words = [pactor1.CS_ACK_A] * 3 + [pactor1.CS_59A] * 13
    answers = [np.trim_zeros(pactor1.control_signal(word, invert=bool(n % 2)))
               for n, word in enumerate(words)]

    start = None

    def source(first, count):
        nonlocal start
        block = np.zeros(count, np.float32)
        if card.sent:
            if start is None:
                at, call = card.sent[0]
                start = at + int(np.flatnonzero(call)[-1]) + 5041
            for n, answer in enumerate(answers):
                when = start + 60000 * n
                lo, hi = max(first, when), min(first + count, when + len(answer))
                if hi > lo:
                    block[lo-first:hi-first] = answer[lo-when:hi-when]
        return block

    card.source = source
    try:
        link.open(idle=True)
        link.call('N0DX')

        def again():
            link.poll()
            assert runtime.failure is None
            return len(card.sent) >= 18

        eventually(again, timeout=60)
        qrt, = p1rx.decode_p1_packets(np.pad(card.sent[16][1], (4800, 4800)))
        assert qrt.status & spec.STATUS_QRT
        assert p1rx.decode_connect(np.pad(card.sent[17][1], (4800, 4800))).callsign == 'N0DX'
        assert runtime.host.pactor2_only and 'ident' not in station.arbiter.last_sent
        link.abort()
        eventually(lambda: not runtime.active, timeout=30)
        assert station.arbiter.last_sent['ident'] == station.arbiter.transmit_history().end
    finally:
        client.close()
