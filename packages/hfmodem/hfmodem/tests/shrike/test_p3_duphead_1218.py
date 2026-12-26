# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K4MSU-80 12-18 07:04Z: a late SL2 trial CRC must not hand `1751 ` up twice.

The proposal `FC EM HUTT7X0LATTE 11751 4323 0\\rF> BF\\r` arrived as SL1
seq 1-3, then the SL2 seq-0 trial decoded 55 ms after TX169's CS2 had
rejected it. K4MSU re-cut seq 0 to `TTE 1` at SL1 (decoded offline only),
our next held word took that unread re-cut, and seq 1 `1751 ` reached B2,
already waiting for SOH, a second time.
"""
from dataclasses import replace
from functools import cache
import subprocess

import numpy as np

from hfmodem.shrike import arq, p3acquire, p3frame, p3rx, rx, spec
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_v27_arq_emission_opportunity import linked
from hfmodem.winlink import session

CAPTURE = 'onair-20261218T065509134224Z-f1fcc146-2046-4897-a326-1e3d5ae6dc94'
PROPOSAL = b'FC EM HUTT7X0LATTE 11751 4323 0\rF> BF\r'
LO, HI = 24090000, 24460000
# Row zero, level, and the transcript's (or, for the re-cut, the offline) field.
ROWS = {
    'seq1': (24104066, 1, 0x41, b'FC EM'),
    'seq2': (24164186, 1, 0x02, b' HUTT'),
    'seq3': (24224066, 1, 0x03, b'7X0LA'),
    'trial': (24284066, 2, 0x00, b'TTE 11751 4323 0\rF> BF\r'),
    'recut': (24343946, 1, 0x00, b'TTE 1'),
    'next': (24404066, 1, 0x01, b'1751 '),
}
P3 = spec.Protocol.PACTOR3


@cache
def frames():
    capture = OPERATOR_DATA / 'captures' / CAPTURE
    flac = require_input(next(capture.glob('stream*.flac'), capture / 'stream.flac'))
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-i', str(flac),
                          '-af', f'atrim=start_sample={LO}:end_sample={HI}',
                          '-f', 'f64le', '-acodec', 'pcm_f64le', '-'],
                         capture_output=True, check=True).stdout
    y = p3acquire.compensate(np.frombuffer(raw, dtype='<f8'), -12.8)
    Z = {c: rx._baseband(y, c, 48000, rx._pulse(480)) for c in range(18)}
    result = {}
    for name, (row, sl, status, payload) in ROWS.items():
        for delta in (0, -30, -60, -90):
            at = row - LO + delta
            packet = None
            for swapped in (False, True):
                head = p3frame.PacketHeader(at - 4320, 2 if sl == 2 else 0, 0.,
                                            carrier_swapped=swapped)
                if sl == 2:
                    head = replace(head, rot=p3rx.field_rotation(
                        Z, at, p3rx.path_for(sl, head), 0.)[0])
                packet = p3rx.decode_at(y, at, sl, Z=Z, header=head) or packet
            if packet is not None:
                break
        assert packet is not None, name
        assert (packet.status, bytes(packet.payload)) == (status, payload), name
        result[name] = (sl, bytes(packet.payload), packet.status)
    return result


class Link:
    """Our side from TX166 on, one receive opportunity per 1.25 s slot."""

    def __init__(self):
        self.a, self.io = linked(repeat_gear=0)
        self.words = []

    def slot(self, phase, received=(), word=None):
        a, io = self.a, self.io
        token = a.begin_receive_opportunity()
        a._receive_opportunity.packet_phase = phase
        for name, at in received:
            sl, payload, status = frames()[name]
            a.on_rx_packet(sl, payload, status, True, protocol=P3, cycle_long=False,
                           packet_phase=at)
        if word is not None:
            io.pending = word
        elif io.pending is None:
            # The unread opportunity's held word, as the driver keys it.
            owed = a.p3_trial_response()
            io.pending = (PtcHost._counter_cs_for(io, a._p3_error_reply(count=False))
                          if owed is None else owed)
        self.words.append(io.pending)
        io.emit()
        a.finish_receive_opportunity(token)


def flight(*, recut, late=True):
    """TX166-TX169 as keyed; the trial late into slot 402 unless `late=False`."""
    link = Link()
    link.slot(1., [('seq1', 1.)], arq.CS_REQUEST)          # TX166 CS2
    link.slot(2., [('seq2', 2.)], arq.CS_ACK)              # TX167 CS1
    link.slot(3., [('seq3', 3.)], arq.CS_SPEED_UP)         # TX168 CS4
    if late:
        link.slot(4., (), arq.CS_REQUEST)                  # TX169 CS2 rejects
        link.slot(5., [('trial', 4.)] + ([('recut', 5.)] if recut else []))
    else:
        link.slot(4., [('trial', 4.)])
        # K4MSU's later packets answered the rejection, not this take.
        return link
    link.slot(6., [('next', 6.)])
    link.slot(7., [('next', 7.)])
    return link


def b2(delivered):
    s = session.B2FSession('W9SSJ', target='K4MSU')
    s._state = session._THEIR_TURN
    s.inbox_store.partials['HUTT7X0LATTE'] = (b'\0\0' + (11751).to_bytes(4, 'little')
                                              + b'\0' * (3760 - 6))
    return s, s.feed(delivered)


def test_recorded_arrivals_hand_the_proposal_up_once_and_refuse_the_unread_recut():
    link = flight(recut=False)
    a, io = link.a, link.io
    assert bytes(io.delivered) == PROPOSAL
    # Slot 402 keeps refusing seq 0: CS1 there took K4MSU's unread re-cut.
    assert link.words[4] == arq.CS_REQUEST
    assert a._rx_unplaced and a._rx_lent is None
    s, reply = b2(bytes(io.delivered))
    assert reply == b'FS !3760\r' and s.stage == 'receiving' and not s.failure


def test_recut_read_in_slot_402_places_the_lent_trial_like_a_timely_one():
    link = flight(recut=True)
    a, io = link.a, link.io
    assert bytes(io.delivered) == PROPOSAL
    assert link.words[4:] == [arq.CS_ACK, arq.CS_REQUEST, arq.CS_REQUEST]
    assert not a._rx_unplaced and a._rx_ahead == 13
    assert any('from 23 characters to 5 -> the host is 18' in line for line in io.logs)
    s, reply = b2(bytes(io.delivered))
    assert reply == b'FS !3760\r' and s.stage == 'receiving' and not s.failure


def test_timely_trial_is_taken_with_the_saved_word():
    link = flight(recut=False, late=False)
    assert link.words[3] == arq.CS_ACK
    assert bytes(link.io.delivered) == PROPOSAL
    assert link.a._rx_lent is None and not link.a._rx_unplaced


def test_late_trial_after_a_repeated_cs4_is_still_taken_late():
    # The base's first unread trial opportunity repeats CS4; the peer then
    # resends the trial whole, so a late CRC may take it.
    link = Link()
    link.slot(1., [('seq3', 1.)], arq.CS_SPEED_UP)
    link.slot(2., (), arq.CS_SPEED_UP)
    link.slot(3., [('trial', 2.)])
    assert bytes(link.io.delivered) == b'7X0LA' + ROWS['trial'][3]
    assert link.a._rx_lent is None and link.a.rx_seq == 0


def test_another_late_copy_of_the_refused_trial_delivers_nothing():
    link = Link()
    link.slot(1., [('seq3', 1.)], arq.CS_SPEED_UP)
    link.slot(2., (), arq.CS_REQUEST)
    link.slot(3., [('trial', 2.)])
    link.slot(4., [('trial', 3.)], arq.CS_REQUEST)
    link.slot(5., [('recut', 5.)])
    assert bytes(link.io.delivered) == b'7X0LA' + ROWS['trial'][3]
    assert link.words[2:] == [arq.CS_REQUEST, arq.CS_REQUEST, arq.CS_ACK]
    assert link.a._rx_ahead == 18


def test_a_trial_repeated_whole_after_its_reject_settles_the_lent_field():
    link = Link()
    link.slot(1., [('seq3', 1.)], arq.CS_SPEED_UP)
    link.slot(2., (), arq.CS_REQUEST)
    link.slot(3., [('trial', 2.)])
    link.slot(4., [('trial', 4.)])
    assert bytes(link.io.delivered) == b'7X0LA' + ROWS['trial'][3]
    assert link.a._rx_lent is None and link.a._rx_ahead == 0
    assert link.a.rx_seq == 0


def test_late_field_refused_by_cs5_is_placed_by_its_lower_recut():
    a, io = linked(repeat_gear=0)
    a.on_rx_packet(2, b'AAAAABBBBB', 3, True, protocol=P3)
    io.emit()
    token = a.begin_receive_opportunity()
    a._receive_opportunity.packet_phase = 1.
    a._p3_rx_errors = a.cfg.p3_max_down           # MAXDown reached unread
    io.pending = arq.CS_NAK
    io.emit()
    a.finish_receive_opportunity(token)
    assert a._p3_irs.down is not None and a._p3_irs.down.counter == 0
    token = a.begin_receive_opportunity()
    a._receive_opportunity.packet_phase = 2.
    a.on_rx_packet(2, b'CCCCCDDDDDEEEEE', 0, True, protocol=P3, packet_phase=1.)
    assert io.pending is None
    assert bytes(io.delivered) == b'AAAAABBBBBCCCCCDDDDDEEEEE'
    a.on_rx_packet(1, b'CCCCC', 0, True, protocol=P3, packet_phase=2.)
    a.finish_receive_opportunity(token)
    a.on_rx_packet(1, b'DDDDD', 1, True, protocol=P3)
    a.on_rx_packet(1, b'EEEEEF', 2, True, protocol=P3)
    assert bytes(io.delivered) == b'AAAAABBBBBCCCCCDDDDDEEEEEF'
    assert a._rx_ahead == 0


def test_late_opening_refused_by_cs1_is_placed_by_its_lower_recut():
    a, io = linked(repeat_gear=0)
    a.on_rx_packet(1, b'AAA', 0, True, breakin=True, protocol=P3)
    io._p3_answering_changeover = True
    io.pending = arq.CS_SPEED_UP
    io.emit()
    io._p3_answering_changeover = False
    for phase, word in ((1., arq.CS_SPEED_UP), (2., arq.CS_ACK)):     # both SL3 copies unread
        token = a.begin_receive_opportunity()
        a._receive_opportunity.packet_phase = phase
        assert a._p3_error_reply(count=True) == word
        io.pending = word
        io.emit()
        a.finish_receive_opportunity(token)
    token = a.begin_receive_opportunity()
    a._receive_opportunity.packet_phase = 3.
    a.on_rx_packet(3, b'BBBBBCCCCC', 1, True, protocol=P3, packet_phase=2.)
    assert io.pending is None
    a.on_rx_packet(2, b'BBBBB', 1, True, protocol=P3, packet_phase=3.)
    a.finish_receive_opportunity(token)
    a.on_rx_packet(2, b'CCCCCD', 2, True, protocol=P3)
    assert bytes(io.delivered) == b'AAABBBBBCCCCCD'
    assert a._rx_ahead == 0
