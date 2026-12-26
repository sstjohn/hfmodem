# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Text queued while an empty PACTOR-4 packet is on the air is sent, then credited."""
import pytest

from hfmodem.shrike.arq import State
from hfmodem.shrike.p4observation import Kind
from hfmodem.tests.shrike.test_p4_self_pair_1215 import FS, InteropP4Pair

TEXT = b'ABCDefghIJKLmnopQRSTuvwxYZ0123456789abcdEFGH'


def drop_whole_read(station):
    """The whole read of the word answering the opening body never comes."""
    enter = station._enter_p4

    def entered(*args, **kwargs):
        enter(*args, **kwargs)
        observe = station.p4.observe

        def partial_only(reg, **options):
            target = station.p4._emissions.get(reg.responds_to)
            if not (reg.observation.kind == Kind.WORD and not reg.observation.provisional
                    and target is not None and target.kind == Kind.BODY and target.stream_sample < 5*FS):
                observe(reg, **options)
        station.p4.observe = partial_only
    station._enter_p4 = entered


@pytest.mark.parametrize('queued_at,lost,confirmed', [
    (5.0, None, True), (6.0, None, True), (6.5, None, True), (7.5, None, True),
    (6.0, (5.93, 7.2), True), (6.0, (5.93, 12.), True), (6.5, (6.2, 8.5), True),
    (6.0, None, False), (6.0, (5.93, 7.2), False), (6.5, (6.2, 8.5), False),
])
def test_text_queued_behind_an_empty_packet_arrives_before_it_is_credited(queued_at, lost, confirmed):
    """The empty packet at 5.974 stands on an X27 that is read whole at 6.774."""
    pair = InteropP4Pair()
    called = pair.stations[1]
    queued = over = False
    pair.command(0, 'connect', called.ptc.mycall)
    if not confirmed:
        drop_whole_read(called)
    while TEXT not in bytes(pair.received[0]):
        at = pair.sample/FS
        assert at < 40, called.flow()
        pair.muted = {1} if lost and lost[0] < at < lost[1] else set()
        if not queued and at >= queued_at:
            queued = True
            called.ptc._admit_terminal(TEXT)
        if not over and at > 7 and pair.stations[0].ptc.arq.state == State.CONNECTED:
            over = True
            pair.command(0, 'over')
        pair.step()
        assert called.flow().confirmed_original <= len(pair.received[0])
    keys = [p.stream_sample/FS for p in called.p4._emissions.values() if p.stream_sample > 5*FS]
    assert all(b-a < 2.6 for a, b in zip(keys, keys[1:]))


def test_a_request_heard_behind_an_unread_word_keeps_the_next_slot_clear():
    """A fade over the X27's tail expires its read at 6.776; the request body
    at 6.949 then lies over our slot at 7.224."""
    pair = InteropP4Pair()
    called = pair.stations[1]
    pair.command(0, 'connect', called.ptc.mycall)
    queued = False
    while TEXT not in bytes(pair.received[0]):
        at = pair.sample/FS
        assert at < 25, called.flow()
        pair.muted = {0} if 5.88 < at < 6.18 else set()
        if not queued and at >= 6.:
            queued = True
            called.ptc._admit_terminal(TEXT)
        pair.step()
        assert called.flow().confirmed_original <= len(pair.received[0])
    requests = [p.stream_sample/FS for p in pair.stations[0].p4._emissions.values()
                if p.kind == Kind.BODY and p.status == 0x40 and p.stream_sample < 10*FS]
    keys = [p for p in called.p4._emissions.values() if p.stream_sample > 6.5*FS]
    assert len(requests) == 1
    assert (keys[0].kind, keys[0].word) == (Kind.WORD, 'V27')
    assert keys[0].stream_sample/FS == pytest.approx(requests[0] + .975, abs=.03)
