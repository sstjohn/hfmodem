# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Actual worker + independent serial client + native sample-clock producer."""
import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hfhost import ptc
from hfmodem.core.audio import Block, StreamLane, BurstInvalidated
from hfmodem.shrike.arq import State
from hfmodem.shrike.station_runtime import StationPtcRuntime
from hfmodem.station.arbiter import LIVE, Identity, TransmitHistory, TxArbiter, TxRequest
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


def confirmation_sample_budget(original, capacity, *, cw_seconds=0., settle_seconds=.04):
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
    if cw_seconds:
        # CW consumes complete raster slots; allow a boundary on either side.
        slots += math.ceil((cw_seconds + settle_seconds) / cycle) + 2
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
    assert confirmation_sample_budget(original, 20, cw_seconds=cwid.duration('N0CALL', 14)) == 54 * 60000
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
        # A real card does not wait for its reader.
        with card.condition:
            if not origin:
                origin.append(time.monotonic() - card.samples / 48000)
            if card.samples >= (time.monotonic() - origin[0]) * 48000:
                return False
            at = card.samples
            card.samples += 128
            link.lane.push(Block(0., at, card.source(at, 128)))
            card.condition.notify_all()
        owner.pump()
        return True
    card.advance = advance


def produce_ids(station, stop):
    """The station main thread's ID producer, on its 50 ms tick."""
    from hfmodem.core.tx_events import TxEvents
    from hfmodem.station.process import Station
    main = SimpleNamespace(_stop=stop, arbiter=station.arbiter, audio=station.audio,
        rig=station.rig, cfg=station.cfg, _ident_seq=0, _ident_events=TxEvents('ident'),
        _held_dial=(None, None), _report_advisories=lambda: None)
    main.identify = lambda **options: Station.identify(main, **options)
    while not stop.wait(.05):
        Station._identify_if_due(main)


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

    def command(self, text):
        return self.exchange(text.encode(), command=True)

    def exchange(self, data, *, command=False):
        self.counter ^= 1
        os.write(self.fd, ptc.Packet(31, command, data, counter=self.counter).encode())
        replies = []
        def receive():
            replies.extend(self.decoder.feed(self.read()))
            return replies
        return eventually(receive)[0]

    def close(self):
        os.close(self.fd)


@pytest.fixture
def running(tmp_path, monkeypatch, request):
    from hfmodem.shrike import telemetry
    bind = telemetry.bind
    # Force wraparound during actual binary contacts instead of waiting hours.
    monkeypatch.setattr(telemetry, 'bind', lambda tx, rx: bind(tx, rx, capacity=4))
    card, rig = Card(), Keyer()
    config = SimpleNamespace(enabled=True, host='ptc', options={}, pty=str(tmp_path / 'ptc'))
    param = getattr(request, 'param', None)
    managed = param == 'managed'
    if managed:
        token = tmp_path/'token'
        token.write_text(bytes(range(32)).hex())
        config.host, config.pty = 'ptc-managed', ''
        config.auth_token_file, config.port = str(token), 0
    station = SimpleNamespace(audio=card, rig=rig, lanes={},
        cfg=SimpleNamespace(station=SimpleNamespace(mycall='N0CALL'),
                            rig=SimpleNamespace(power_w=10), protocols={'pactor': config},
                            declared_power_w=10))
    station.arbiter = TxArbiter(card, rig, drive=.6, settle_s=.04,
                               identity=Identity('K1ABC'))
    link = ShrikeLink(station)
    runtime = link.runtime
    assert isinstance(link.lane, StreamLane)
    station.lanes['pactor'] = link
    station.arbiter.active_protocols = lambda: tuple(
        name for name, lane in station.lanes.items() if lane.active)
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
        assert not rig.keyed and not card.closed and not rig.closed


@PTY
@pytest.mark.realtime
def test_worker_serves_real_serial_and_reopens_a_fresh_attachment(running):
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        assert client.command('#MODE 0').code == ptc.OK
        assert client.command('#MYL 4').code == ptc.FAIL
        assert client.command('C %N0DX').code == ptc.FAIL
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


@PTY
@pytest.mark.realtime
def test_contype_rejection_does_not_enter_a_native_contact_or_send_cw(running):
    from hfmodem.shrike import pactor1
    runtime, station, server = running
    client = Client(server.endpoint)
    try:
        assert client.command('#CONT 2').code == ptc.OK
        signal = pactor1.connect_signal('N0CALL', lead_s=0, tail_s=0)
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
        contact_ready=lambda: True, _owner=SimpleNamespace(connect_pending=True))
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
    client = Client(server.endpoint)
    assert client.command('C N0DX').code == ptc.OK
    eventually(lambda: station.rig.keyed)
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
            schedule, cw_tx = runtime.host._cw_schedule, runtime.tx
            # Inject expiry on the actual indexed clock. The schedule unit
            # test checks 420 s; this case exercises interruption/retry through
            # the real serial owner, native waveform and audio-only peer.
            schedule.deadline = station.audio.samples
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
        budget = confirmation_sample_budget(
            original, runtime.host.arq._payload_bytes(),
            cw_seconds=cwid.duration('N0CALL', 14) if mode == 'cwid' else 0.)
        used, elapsed = await_confirmation(
            confirmed, lambda: (len(received), len(echoes)),
            lambda: station.audio.samples, budget)
        print(f'confirmation mode={mode}: samples={used}/{budget}, wall={elapsed:.3f}s; '
              'wall no-byte-progress watchdog=15s')
        assert bytes(echoes) == original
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
                    retired, lambda: (len(terminal), schedule.completed),
                    lambda: station.audio.samples, close_budget,
                    stall_seconds=close_watchdog)
                print(f'retirement mode={mode}: samples={used}/{close_budget}, '
                      f'wall={elapsed:.3f}s; wall milestone watchdog={close_watchdog}s')
            else:
                eventually(disconnected, timeout=15)
            assert terminal == ['(31) DISCONNECTED fm N0DX']
            assert any(packet.status & spec.STATUS_QRT for packet in packets)
        eventually(lambda: not runtime.active, timeout=10)
        assert bytes(received) == b'1n0call\r' + original
        assert not runtime.host.arq.transfer_unconfirmed and runtime.failure is None
        if mode == 'cwid':
            from hfmodem.core import cwid, levels
            from hfmodem.shrike import onair
            expected = onair._trim_silence(levels.at_drive(
                cwid.audio('N0CALL', wpm=14, tone_hz=1400),
                cw_tx._fsk_drive * 10**(-3/20)))
            assert len(cw_bursts) == schedule.completed == 2
            for audio in cw_bursts:
                np.testing.assert_allclose(audio, expected, atol=2e-8, rtol=1e-6)
            assert runtime.host._cw_schedule is None and cw_tx._host_cw_schedule is None
    finally:
        if client is not None:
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
                                         contact_busy=runtime._busy)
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
@pytest.mark.realtime
def test_station_id_after_a_failed_link_keys_on_its_raster_once_the_peer_ages_out(
        running, monkeypatch):
    from hfmodem.shrike import pactor1, p1rx, onair
    runtime, station, server = running
    card = station.audio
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
        eventually(lambda: isinstance(runtime.failure, RuntimeError))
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
