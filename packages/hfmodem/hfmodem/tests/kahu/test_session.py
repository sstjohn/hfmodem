# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Ion link sessions joined by a burst-level simulated channel."""
import random

import numpy as np

from hfmodem.kahu import link, transmit, words
from hfmodem.kahu.receiver import Heard
from hfmodem.kahu.session import TURNAROUND_S, Session, choose_level
from hfmodem.kahu.staged_pipe import PipeOwner
from hfmodem.kahu.transmit import _place_slice


def report(burst, start, *, snr=20., frames=None):
    end = start + transmit.seconds(burst)
    source = (burst.control,) if burst.control is not None else burst.frames
    return Heard(start, end, burst.level, burst.user, burst.extra,
                 source if frames is None else tuple(frames), snr,
                 frames is not None and any(frame is None for frame in frames),
                 0., 0., 0.)


def test_level_choice_respects_channel_class():
    assert choose_level(20, 0, 16) == 14
    assert choose_level(20, 1, 16) == 8
    assert choose_level(20, 2, 16) == 4


def test_call_tries_are_even_and_span_two_minutes():
    station = Session(rng=random.Random(4))
    station.call('N0ABC', 'W1AW')
    levels = []
    now = 0.
    starts = []
    for _ in range(8):
        turn = station.due(now)
        starts.append(turn.at)
        levels.append(turn.burst.level)
        end = turn.at + transmit.seconds(turn.burst)
        station.sent(turn.at, end)
        assert station.due(end + 2) is None
        now = station._next
    assert levels == [0, 0, 1, 0, 0, 0, 0, 0]
    assert len({round(b - a, 6) for a, b in zip(starts, starts[1:])}) == 1
    assert starts[-1] - starts[0] >= 120
    assert station.due(now) is None
    assert not station.active


def test_worked_contact_to_data_frame():
    caller = Session(highest=6, rng=random.Random(1))
    callee = Session(calls=('W1AW',), listening=True, highest=6)
    body = b'ION independent interoperation vector'
    caller.call('N0ABC', 'W1AW')
    caller.write(body)

    call = caller.due(0)
    assert call.at == 0 and call.burst.level == 0
    assert link.read_call(call.burst.frames[0]) == ('N0ABC', 'W1AW', 6)
    caller.sent(0, 7.981)
    callee.heard(report(call.burst, 0))

    answer = callee.due(8.281)
    assert answer.burst.extra == link.answer(link.Answer(20))
    callee.sent(answer.at, answer.at + transmit.seconds(answer.burst))
    caller.heard(report(answer.burst, answer.at))

    data = caller.due(answer.at + transmit.seconds(answer.burst) + .3)
    assert data.burst.level == 6
    frame = link.read(data.burst.frames[0])
    assert frame.field == 0 and frame.payload == body


class Channel:
    def __init__(self, seed, *, lossy=True):
        self.rng = random.Random(seed)
        self.lossy = lossy
        self.ends = [
            Session(highest=16, rng=random.Random(1)),
            Session(calls=('W1AW',), listening=True, highest=16, rng=random.Random(2)),
        ]
        self.now = 0.
        self.received = [bytearray(), bytearray()]

    def events(self):
        for number, end in enumerate(self.ends):
            while end.events:
                kind, *values = end.events.popleft()
                if kind == 'data':
                    self.received[number] += values[0]

    def step(self):
        turns = [(number, end.due(self.now)) for number, end in enumerate(self.ends)]
        turns = [(number, turn) for number, turn in turns if turn is not None]
        if not turns:
            self.now += .05
            self.events()
            return
        number, turn = min(turns, key=lambda item: item[1].at)
        self.now = max(self.now, turn.at)
        end = self.now + transmit.seconds(turn.burst)
        for other, _ in turns:
            if other != number:
                self.ends[other].missed(end)
        self.ends[number].sent(self.now, end)
        peer = self.ends[1 - number]
        user = link.read_user(turn.burst.user)
        ack = user.tiny in link.ACK_REPORTS or (
            turn.burst.control is not None)
        drop = self.lossy and self.rng.random() < (.14 if ack else .035)
        if not drop:
            frames = list((turn.burst.control,) if turn.burst.control is not None
                          else turn.burst.frames)
            if self.lossy and turn.burst.extra is None:
                frames = [None if self.rng.random() < .06 else frame for frame in frames]
            peer.heard(report(turn.burst, self.now, frames=frames))
        self.now = end
        self.events()

    def run(self, done, limit=4000):
        stop = self.now + limit
        while not done():
            assert self.now < stop, [(end.state, end.queued, end._awaiting) for end in self.ends]
            self.step()


class VariableChannel(Channel):
    def __init__(self, seed):
        super().__init__(seed, lossy=False)
        self.levels = []
        self.snrs = []
        self.losses = set()
        self._next_level = 0

    def step(self):
        for end in self.ends:
            if (end.connected and end._owns and end.queued
                    and end._awaiting is None and end._sending is None):
                end.level = self._next_level
        turns = [(number, end.due(self.now)) for number, end in enumerate(self.ends)]
        turns = [(number, turn) for number, turn in turns if turn is not None]
        if not turns:
            self.now += .05
            self.events()
            return
        number, turn = min(turns, key=lambda item: item[1].at)
        self.now = max(self.now, turn.at)
        end = self.now + transmit.seconds(turn.burst)
        for other, _ in turns:
            if other != number:
                self.ends[other].missed(end)
        self.ends[number].sent(self.now, end)
        peer = self.ends[1 - number]
        user = link.read_user(turn.burst.user)
        data = user.tiny is None and turn.burst.control is None and turn.burst.frames
        ack = user.tiny in link.ACK_REPORTS or turn.burst.control is not None
        giving = user.tiny == link.TURN
        if data:
            self.levels.append(turn.burst.level)
            self._next_level = (self._next_level + 1) % 17
        snr = -10 + 35 * (len(self.levels) % 17) / 16
        self.snrs.append(snr)
        drop = False
        if data and 'burst' not in self.losses:
            self.losses.add('burst')
            drop = True
        elif ack and 'ack' not in self.losses:
            self.losses.add('ack')
            drop = True
        elif giving and 'turn' not in self.losses:
            self.losses.add('turn')
            drop = True
        if not drop:
            frames = list((turn.burst.control,) if turn.burst.control is not None
                          else turn.burst.frames)
            if data and len(frames) > 1 and 'frame' not in self.losses:
                frames[len(frames) // 2] = None
                self.losses.add('frame')
            peer.heard(report(turn.burst, self.now, snr=snr, frames=frames))
        self.now = end
        self.events()


def test_selective_ack_counts_bytes_beyond_a_gap_separately():
    channel = Channel(3, lossy=False)
    caller, peer = channel.ends
    caller.call('N0ABC', 'W1AW')
    caller.write(bytes(400))
    channel.run(lambda: caller.connected)
    data = caller.due(channel.now + 1)
    first, middle, last = data.burst.frames
    heard = report(data.burst, data.at, frames=(first, None, last))
    caller.sent(data.at, heard.end_s)
    peer.heard(heard)
    channel.now = heard.end_s
    channel.run(lambda: caller.ahead)
    assert (caller.confirmed, caller.ahead, caller.queued) == (170, 60, 170)
    channel.run(lambda: not caller.queued)
    assert (caller.confirmed, caller.ahead) == (400, 0)
    caller.disconnect()
    channel.run(lambda: not caller.active and not peer.active)
    assert caller.confirmed == 400
    caller.call('N0ABC', 'W1AW')
    channel.run(lambda: caller.connected)
    assert (caller.confirmed, caller.ahead) == (0, 0)


def test_random_losses_move_20kb_both_ways_and_close():
    channel = Channel(8675309)
    caller, callee = channel.ends
    one = bytes(range(251)) * 80
    two = bytes(range(249, -1, -1)) * 80
    caller.call('N0ABC', 'W1AW')
    caller.write(one)
    channel.run(lambda: callee.state == callee.ANSWERING)
    callee.write(two)
    channel.run(lambda: channel.received == [bytearray(two), bytearray(one)]
                and not caller.queued and not callee.queued)
    caller.disconnect()
    channel.run(lambda: not caller.active and not callee.active, 500)
    assert channel.received == [bytearray(two), bytearray(one)]
    assert {caller.peer_closed, callee.peer_closed} == {False, True}
    assert caller.ended == ('W1AW', True) and callee.ended == ('N0ABC', False)


def test_variable_channel_moves_20kb_each_way_at_every_level():
    channel = VariableChannel(20261226)
    caller, callee = channel.ends
    one = bytes(range(251)) * 80
    two = bytes(range(249, -1, -1)) * 80
    caller.call('N0ABC', 'W1AW')
    caller.write(one)
    channel.run(lambda: callee.state == callee.ANSWERING)
    callee.write(two)
    channel.run(lambda: channel.received == [bytearray(two), bytearray(one)]
                and not caller.queued and not callee.queued, 8000)
    assert set(channel.levels) == set(range(17))
    assert min(channel.snrs) == -10 and max(channel.snrs) == 25
    assert channel.losses == {'frame', 'burst', 'ack', 'turn'}


def test_slow_bidirectional_chat_stays_connected_for_fifteen_minutes():
    channel = Channel(15, lossy=False)
    caller, callee = channel.ends
    caller.call('N0ABC', 'W1AW')
    channel.run(lambda: caller.connected and callee.connected)
    expected = [bytearray(), bytearray()]
    for number in range(10):
        deadline = 90 * (number + 1)
        channel.run(lambda deadline=deadline: channel.now >= deadline, 100)
        to_caller = f'callee {number}\n'.encode()
        to_callee = f'caller {number}\n'.encode()
        caller.write(to_callee)
        callee.write(to_caller)
        expected[0] += to_caller
        expected[1] += to_callee
        channel.run(lambda: channel.received == expected, 200)
        assert caller.connected and callee.connected
    assert channel.now >= 15 * 60


def test_simultaneous_close_and_timeout():
    channel = Channel(3, lossy=False)
    caller, callee = channel.ends
    caller.call('N0ABC', 'W1AW')
    caller.write(b'x')
    channel.run(lambda: caller.connected and callee.connected and not caller.queued)
    caller.disconnect()
    callee.disconnect()
    channel.run(lambda: not caller.active and not callee.active, 200)
    assert {caller.peer_closed, callee.peer_closed} == {False, True}

    lost = Session()
    lost.call('N0ABC', 'W1AW')
    lost._connected(0)
    lost.due(120.1)
    assert not lost.active


def test_called_station_closes_after_idle_handoff():
    channel = Channel(9, lossy=False)
    caller, callee = channel.ends
    caller.call('N0ABC', 'W1AW')
    caller.write(b'greeting')
    channel.run(lambda: callee.connected and callee._owns and not caller.queued)
    callee.disconnect()
    channel.run(lambda: not caller.active and not callee.active, 200)
    assert caller.peer_closed is True and callee.peer_closed is False


def test_burst_obeys_host_limit_and_harq_check():
    station = Session(longest_s=2., highest=16)
    station.call('N0ABC', 'W1AW')
    station._connected(0)
    station.level = 16
    station.write(bytes(range(200)) * 20)
    turn = station.due(0)
    assert transmit.seconds(turn.burst) <= 2.
    assert len(turn.burst.frames) > 1
    station._outstanding[0].sent_bits = 1728
    station._awaiting = None
    repeat = station._compose_data()
    assert link.read_user(repeat.user).harq == 2


def connected_station(*, level=16, highest=16):
    station = Session(highest=highest)
    station.call('N0ABC', 'W1AW')
    station._connected(0)
    station.level = level
    return station


def test_harq_increment_span_and_retained_flag():
    station = connected_station()
    station.write(bytes(range(170)))
    first = station._compose_data()
    station._awaiting = 'ack'
    station._ack_heard(link.Ack(
        link.read_user(first.user).burst, 0, 25, retained=True, delivered=0), 1)
    repeat = station._compose_data()
    assert repeat.spans == ((1728, 192),)
    assert link.read_user(repeat.user).harq == 2

    station._awaiting = 'ack'
    station._ack_heard(link.Ack(
        link.read_user(repeat.user).burst, 0, 25, retained=False, delivered=0), 2)
    assert station._compose_data().spans == ()


def test_level_change_recuts_unacknowledged_bytes():
    station = connected_station(level=4)
    station.write(bytes(range(66)))
    sent = station._compose_data()
    station._awaiting = 'ack'
    station._ack_heard(link.Ack(
        link.read_user(sent.user).burst, 1, 20, delivered=22), 1)
    assert station.level == 10
    station._compose_data()
    assert [(one.offset, one.body, len(one.frame)) for one in station._outstanding] == [
        (22, bytes(range(22, 66)), 180)]


def test_normal_burst_caps_time_and_symbol_count():
    station = connected_station()
    station.write(bytes(range(200)) * 100)
    burst = station._compose_data()
    assert transmit.seconds(burst) <= 8
    assert transmit._ofdm_data_symbols(burst) <= 1023


def test_full_ack_uses_control_on_data_waveform():
    station = connected_station()
    frames = tuple(link.data_frame(i * 170, bytes((i,)) * 170) for i in range(7))
    heard = Heard(0, 1, 16, link.user_word(
        16, station.peer.session, burst=2), None,
        frames[:3] + (None,) + frames[4:], 20, True, 0, 0, 0)
    station.heard(heard)
    answer = station.due(1.3)
    assert answer.burst.level == 16
    assert answer.burst.control is not None and not answer.burst.frames
    assert words.sent(answer.burst).startswith('full ACK')


def test_header_only_data_detection_gets_an_ack():
    station = connected_station()
    heard = Heard(0, 1, 16, link.user_word(
        16, station.peer.session, burst=2), None, (), 4, True, 0, 0, 0)
    station.heard(heard)
    answer = station.due(1.3)
    assert link.read_user(answer.burst.user).tiny in link.ACK_REPORTS


def test_ack_trims_overlap_and_skips_last_acknowledged_burst():
    station = connected_station()
    station.write(bytes(range(170)))
    sent = station._compose_data()
    station._awaiting = 'ack'
    station._ack_heard(link.Ack(
        link.read_user(sent.user).burst, 0, 25, delivered=10), 1)
    assert station._outstanding[0].offset == 10
    assert station._outstanding[0].body == bytes(range(10, 170))
    station._burst = (station._last_acked_burst - 1) & 3
    assert link.read_user(station._compose_data().user).burst != station._last_acked_burst


def test_measured_snr_drives_turn_and_unsolicited_ack():
    station = connected_station()
    heard = Heard(0, 1, 16, link.user_word(
        16, station.peer.session, burst=0), None, (), -7, True, 0, 0, 0)
    station.heard(heard)
    assert station._turn_extra() == 0x51
    ack = station._current_ack()
    report = link.read_tiny_ack(link.read_user(ack.user).tiny, ack.extra)
    assert report.snr_db == -7


def test_turn_request_age_and_turnaround_are_not_restarted():
    station = connected_station()
    station._ack_heard(link.Ack(0, 0, 0, turn=True), 10)
    station._ack_heard(link.Ack(0, 0, 0, turn=True), 19)
    assert station._turn_asked == 10

    station = connected_station()
    station._owns = False
    station.write(b'x')
    turn = Heard(20, 21, 0, link.user_word(
        0, station.peer.session, tiny=link.TURN), station._turn_extra(), (), 8,
        False, 0, 0, 0)
    station.heard(turn)
    assert station.due(21.299) is None
    assert station.due(21.3).burst.frames


def test_ack_allows_next_data_after_turnaround():
    station = connected_station()
    station.write(bytes(range(200)))
    sent = station._compose_data()
    station._sending = 'data'
    station.sent(0, 1)
    ack = link.Ack(link.read_user(sent.user).burst, 1, 25)
    kind, extra = link.tiny_ack(ack)
    station.heard(Heard(
        2, 3, 16, link.user_word(16, station.peer.session, tiny=kind),
        extra, (), 25, False, 0, 0, 0))
    assert station.due(3.299) is None
    assert station.due(3.3).burst.frames


def test_idle_check_is_answered_and_keeps_link_up():
    station = connected_station()
    check = station.due(10)
    assert link.read_user(check.burst.user).tiny == link.IDLE
    station.sent(check.at, check.at + transmit.seconds(check.burst))
    end = check.at + transmit.seconds(check.burst) + 1
    kind, extra = link.tiny_ack(link.Ack(0, 0, 3))
    station.heard(Heard(
        end - 1, end, check.burst.level,
        link.user_word(check.burst.level, station.peer.session, tiny=kind),
        extra, (), 3, False, 0, 0, 0))
    assert station.active and station._awaiting is None
    assert station.due(end + 119) is not None

    responder = connected_station()
    responder._owns = False
    responder.heard(Heard(
        0, 1, 0, link.user_word(0, responder.peer.session, tiny=link.IDLE),
        0, (), 3, False, 0, 0, 0))
    response = responder.due(1.3)
    assert link.read_user(response.burst.user).tiny in link.ACK_REPORTS


def test_call_control_code_and_peer_highest_after_turn():
    station = Session(highest=16)
    station.call('N0ABC', 'W1AW')
    assert link.read_user(station.due(0).burst.user).code == 15

    station = connected_station()
    station.peer.highest = 4
    station._owns = False
    extra = (25 + 24) | 0x40
    station.heard(Heard(
        0, 1, 0, link.user_word(0, station.peer.session, tiny=link.TURN),
        extra, (), 25, False, 0, 0, 0))
    assert station.level <= 4


def test_requested_slice_places_slice_waveform():
    when = np.arange(4800)
    tone = np.cos(2 * np.pi * 1500 * when / 48000).astype(np.float32)
    bins = np.fft.rfftfreq(len(tone), 1 / 48000)
    assert bins[np.argmax(abs(np.fft.rfft(_place_slice(tone, 1))))] == 700
    assert bins[np.argmax(abs(np.fft.rfft(_place_slice(tone, 2))))] == 2300


def test_listener_routes_request_by_phy_session():
    caller = connected_station(level=0)
    raw = bytearray(link.call_frame('N0ABC', 'W1AW', 4, caller.peer.session))
    raw[2:5] = (caller.peer.session + 1).to_bytes(3, 'little')
    raw[-4:] = link.crc32(raw[:-4]).to_bytes(4, 'little')
    listener = Session(calls=('W1AW',), listening=True)
    listener.heard(Heard(
        0, 1, 0, link.control_user(caller.peer.session), None, (bytes(raw),),
        3, False, 0, 0, 0))
    assert listener.peer.session == caller.peer.session


def tiny(station, kind, extra, end, *, level=16):
    return Heard(end - .3, end, level, link.user_word(level, station.peer.session, tiny=kind),
                 extra, (), 20, False, 0, 0, 0)


def data_heard(station, end, frames, *, burst=0, partial=False, level=16):
    return Heard(end - 1, end, level, link.user_word(level, station.peer.session, burst=burst),
                 None, frames, 20, False, 0, 0, 0, partial)


def answer_of(station, now):
    turn = station.due(now)
    station.sent(turn.at, turn.at + transmit.seconds(turn.burst))
    return link.read_tiny_ack(link.read_user(turn.burst.user).tiny, turn.burst.extra)


def test_an_answer_is_asked_for_in_time_to_key_it():
    station = connected_station()
    station._owns, station.lead_s = False, .35
    station.heard(data_heard(station, 1, (link.data_frame(0, bytes(170)),)))
    assert station.due(1.).at >= 1.35


def test_a_burst_is_acknowledged_at_its_end_not_its_header():
    station = connected_station()
    station._owns = False
    station.heard(data_heard(station, 5, (), partial=True))
    assert station.due(4.) is None and station._last_ack is None
    station.heard(data_heard(station, 5, (link.data_frame(0, bytes(170)),)))
    assert answer_of(station, 5.3).bitmap == 1


def test_receiver_times_count_from_its_origin():
    station = connected_station()
    station._owns = False
    station.heard(data_heard(station, 1, (link.data_frame(0, bytes(170)),)), 100.)
    assert station.due(101.2) is None
    assert station.due(101.3).at == 101.3


def test_a_burst_with_every_frame_lost_is_answered():
    station = connected_station()
    station._owns = False
    station.heard(data_heard(station, 1, (None, None)))
    ack = answer_of(station, 1.3)
    assert ack.bitmap == 0 and ack.retained


def test_a_whole_burst_of_more_than_six_frames_leaves_nothing_to_repeat():
    station = connected_station()
    station.write(bytes(1700))
    sent = station.due(0)
    station.sent(0, 1)
    assert len(sent.burst.frames) > 6
    kind, extra = link.tiny_ack(link.Ack(link.read_user(sent.burst.user).burst, 0x3f, 25))
    station.heard(tiny(station, kind, extra, 2))
    assert not station.queued


def test_overlapping_frames_are_joined_once():
    station = connected_station()
    station._owns = False
    text = bytes(range(200))
    station.heard(data_heard(station, 1, (None, link.data_frame(100, text[100:]))))
    station.due(1.3), station.sent(1.3, 1.6)
    station.heard(data_heard(station, 3, (link.data_frame(0, text[:150]),), burst=1))
    assert b''.join(what[1] for what in station.events if what[0] == 'data') == text
    assert not station._held


def test_every_frame_the_peer_keeps_is_incremented_or_none_is():
    station = connected_station()
    station.write(bytes(170 * 40))
    sent = station.due(0)
    station.sent(0, 1)
    count = len(sent.burst.frames)
    assert count > 6
    station._ack_heard(link.Ack(link.read_user(sent.burst.user).burst, 0, 25, retained=True,
                                delivered=0), 2)
    station.level = 16
    again = station._compose_data()
    assert len(again.spans) == len(again.frames) >= count
    assert link.read_user(again.user).harq == 1 + count % 3


def test_the_same_station_calling_again_is_answered():
    caller, called = Session(rng=random.Random(1)), Session(calls=('W1AW',), listening=True)
    caller.call('N0ABC', 'W1AW')
    called.heard(report(caller.due(0).burst, 0))
    called._connected(9)
    caller.abort()
    caller.call('N0ABC', 'W1AW')
    called.heard(report(caller.due(20).burst, 20))
    assert ('disconnected', 'N0ABC called again') in called.events
    assert called.state == Session.ANSWERING and called.peer.session == caller.peer.session


def test_a_peer_that_wants_to_close_gets_the_turn_before_our_queue_is_sent():
    station = connected_station()
    station.write(bytes(5000))
    sent = station.due(0)
    station.sent(0, 1)
    ack = link.Ack(link.read_user(sent.burst.user).burst, 0, 25, turn=True, disconnect=True)
    station.heard(tiny(station, *link.tiny_ack(ack), 2))
    assert link.read_user(station.due(3).burst.user).tiny == link.TURN


def test_tone_reports_do_not_promise_the_same_ofdm_level():
    assert choose_level(12, measured_on=0) < choose_level(12, measured_on=9)


def test_unheard_bursts_lower_the_level_and_clean_ones_raise_it():
    station = connected_station()
    station._report = 20, 0, 9
    station._choose()
    first = station.level
    station._back_off()
    station._choose()
    assert station.level < first


def test_a_turn_the_peer_did_not_take_is_given_again_when_it_asks():
    station = connected_station()
    station._connected(1)
    levels, now = [], 1.
    for _ in range(3):
        turn = station.due(now)
        assert link.read_user(turn.burst.user).tiny == link.TURN
        levels.append(turn.burst.level)
        end = turn.at + transmit.seconds(turn.burst)
        station.sent(turn.at, end)
        assert station.due(end + 2) is None
        station.heard(tiny(station, *link.tiny_ack(link.Ack(0, 0, 15, turn=True)), end + 4, level=0))
        assert station.due(end + 4) is None
        now = end + 4 + TURNAROUND_S
    assert levels == [16, 7, 0]


def test_an_unanswered_turn_is_repeated_by_the_staged_pipe():
    pipe = PipeOwner('2450', 'N0ABC', 'W1AW', False, 'OFF')
    pipe.connect()
    station = pipe.session
    station._connected(1)
    turn = station.due(1)
    station.sent(turn.at, turn.at + transmit.seconds(turn.burst))
    assert station._awaiting == 'turn'
    assert pipe.deadline() / 48000 - station._next < 1e-4


def test_a_poll_is_answered_on_its_own_waveform_even_before_any_data():
    station = connected_station()
    station._owns = False
    station.heard(tiny(station, link.POLL, 0, 1, level=0))
    turn = station.due(1.3)
    assert turn.burst.level == 0
    assert link.read_user(turn.burst.user).tiny in link.ACK_REPORTS
    station.sent(1.3, 3.1)

    station.heard(data_heard(station, 5, tuple(
        link.data_frame(170 * i, bytes(170)) if i else None for i in range(7))))
    station.due(5.3), station.sent(5.3, 5.6)
    station.heard(tiny(station, link.POLL, 0, 8, level=0))
    turn = station.due(8.3)
    assert turn.burst.level == 0
    assert transmit.seconds(turn.burst) > 0
    assert link.read_full_ack(turn.burst.frames[0]).bitmap == 0b1111110


def test_bytes_written_after_an_idle_check_ask_for_the_turn_in_its_answer():
    station = connected_station()
    station._owns = False
    station.heard(tiny(station, link.IDLE, 0, 1))
    station.write(b'x')
    assert answer_of(station, 1.3).turn


def closing(station, end, *, level=9):
    station.heard(tiny(station, link.DISCONNECT, 0, end, level=level))
    turn = station.due(end + TURNAROUND_S)
    station.sent(turn.at, turn.at + transmit.seconds(turn.burst))
    return turn


def test_a_repeated_close_is_confirmed_again_a_fixed_number_of_times():
    station = connected_station()
    station._owns = False
    peer = station.peer
    first = closing(station, 10)
    why, until = station.events[-1][1:]
    assert not station.active and why == 'disconnected' and 14 < until < 20
    again = Heard(14, 14.3, 7, link.user_word(7, peer.session, tiny=link.DISCONNECT), 0, (), 20, False, 0, 0, 0)
    for number in range(4):
        end = 14.3 + 5 * number
        station.heard(again._replace(start_s=end - .3, end_s=end))
        turn = station.due(end + TURNAROUND_S)
        if number >= 2:
            assert turn is None
            continue
        assert turn.burst == first.burst._replace(level=7) and turn.at == end + TURNAROUND_S
        station.sent(turn.at, turn.at + .3)
        assert station.events[-1] == ('lingering', station._closed.until) and station._closed.until > end + 4
    assert not station.active


def test_a_repeated_close_too_late_from_another_link_or_during_a_call_is_not_ours():
    for session, end, call in ((0, 60, False), (1, 14, False), (0, 14, True)):
        station = connected_station()
        number = station.peer.session + session & 255
        closing(station, 10)
        if call:
            station.call('N0ABC', 'W1AW')
        station.heard(Heard(end - .3, end, 9, link.user_word(9, number, tiny=link.DISCONNECT),
                            0, (), 20, False, 0, 0, 0))
        assert station._plan is None


def test_a_close_is_not_confirmed_again_over_a_burst_that_has_begun():
    station = connected_station()
    peer = station.peer
    closing(station, 10)
    station.heard(Heard(13.7, 14, 9, link.user_word(9, peer.session, tiny=link.DISCONNECT), 0, (), 20, False, 0, 0, 0))
    assert station.due(14.3, None, True) is None
    station.heard(Heard(14.2, 22, 9, link.user_word(9, peer.session), None, (), 20, False, 0, 0, 0, True))
    assert station.due(15) is None and station.due(22.4) is None


def test_both_ends_close_when_the_first_confirmations_are_lost():
    channel = Channel(5, lossy=False)
    caller, callee = channel.ends
    caller.call('N0ABC', 'W1AW')
    channel.run(lambda: caller.connected and callee.connected)
    lost, ended = [], []
    hear, over = caller.heard, caller._over
    caller._over = lambda why, **options: (ended.append(why), over(why, **options))

    def deaf(heard, *args):
        if link.read_user(heard.user).tiny == link.DISCONNECT_ACK and len(lost) < 2:
            lost.append(heard)
        else:
            hear(heard, *args)
    caller.heard = deaf
    caller.write(b'x')
    channel.run(lambda: channel.received[1] == b'x' and not caller.queued)
    caller.disconnect()
    channel.run(lambda: not caller.active and not callee.active, 60)
    assert len(lost) == 2 and ended == ['disconnected']
    assert callee.peer_closed is True and caller.peer_closed is False


def test_the_staged_pipe_wakes_to_confirm_a_repeated_close():
    pipe = PipeOwner('2450', 'N0ABC', 'W1AW', False, 'OFF')
    pipe.connect()
    station = pipe.session
    station._connected(1)
    number = station.peer.session
    closing(station, 10)
    assert pipe.deadline() == float('inf')
    station.heard(Heard(13.7, 14, 9, link.user_word(9, number, tiny=link.DISCONNECT), 0, (), 20, False, 0, 0, 0))
    pipe.sample = round(14.31 * 48000)
    assert pipe.deadline() <= pipe.sample
    assert len(pipe.due()) == round(transmit.seconds(pipe.turn.burst) * 48000)
