# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG-40 12-20 03:48Z: an unread up-trial is held once, then refused.

SL3 c3 was read at 56.015 and taken with X27, and SL3 c0 at 59.765 drew
T27 (row 39). Every later SL4 c1 trial failed CRC, and we keyed T27 to
each, so the gateway repeated the trial at SL4 for the rest of the link.
The stock IRS holds the first unread trial copy with T27 and refuses the
second with the plain word opposite the one before its T27; the sender
re-cuts the bytes lower (S2 V63.382 -> T67.134 -> T70.882 -> X74.632,
then X78.382 holds the SF8 re-cut and Z82.132 lowers it). Onsets,
coherences and fields are the flight's.
"""
from dataclasses import replace

import numpy as np
import pytest

from hfmodem.core import wav
from hfmodem.shrike import p4receiver
from hfmodem.shrike.p4frame import Frame, Status
from hfmodem.shrike.p4observation import Kind, Observation
from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_one_input
from hfmodem.tests.shrike.test_p4_downfix_1218 import irs, packet
from hfmodem.tests.shrike.test_p4_downfix_1218 import answer as answer_copy
from hfmodem.tests.shrike.test_p4_rx_ladder_1216 import receiver
from hfmodem.tests.shrike.test_p4_stayup_1218 import answer
from hfmodem.tests.shrike.test_p4turn import FS

CFO = 5.749426326821698
C3 = bytes.fromhex('0d7b534649203d203834206f6e20323032362d31322d32302030323a3030205554437d0d0a'
                   '2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a')
C0 = bytes.fromhex('2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a0d4b61776172746861205061636b6574'
                   '2047726f75700d48696177617468612c204f6e746172696f0d5379736f702069')
# Placed SF8 coherence of each SL4 slot, as our reader places it.
TRIAL = ((63.515, .406), (67.265, .386))


def n(seconds):
    return round(seconds*FS)


def sl3(at, status, data, coherence):
    return Observation(Kind.LONG, FS, 0, n(at), n(at), 3.28, CFO, coherence,
        frame=Frame(data, Status.from_byte(status), 0), placed=True, extent_s=3.28,
        form='robust-long/SL3', speedlevel='3')


def sl4(at, coherence):
    return Observation(Kind.LONG, FS, 0, n(at), n(at), 3.28, CFO, coherence,
        provisional=True, placed=True, extent_s=3.28, sf8=True,
        speedlevel='SL4-long', form='robust-long/SL4')


def climbed():
    turn = receiver(P4Turn)
    turn._open_receive_epoch(n(50))
    turn._next = Proposal(Kind.WORD, n(52.59), word='V27', state=State.IRS_ANSWER)
    turn.keyed()
    assert answer(turn, n(56.015), sl3(56.015, 0x63, C3, .399), 'timely').word == 'X27'
    assert answer(turn, n(59.765), sl3(59.765, 0x60, C0, .417), 'timely').word == 'T27'
    assert turn._irs_trial == (turn._receive_epoch, 1, 'X27')
    return turn


def test_ve3kpg_unread_sl4_trial_is_held_once_then_refused():
    turn = climbed()
    held, refused = (answer(turn, n(at), sl4(at, coherence), 'timely') for at, coherence in TRIAL)
    assert held.word == 'T27'
    assert refused.word == 'V27' and refused.purpose == 'refuse-form'
    assert refused.stream_sample == n(67.265+3.425)
    assert (refused.ack_identity, refused.current_slot_accepted) == (None, False)
    assert turn._irs_trial is None and turn._register == 'V27'


def test_the_re_cut_after_a_refused_trial_holds_once_then_draws_z27():
    turn = climbed()
    for at, coherence in TRIAL:
        answer(turn, n(at), sl4(at, coherence), 'timely')
    # S2 78.382 X holds the re-cut's first copy; 82.132 Z27 lowers it.
    re_cut = [answer(turn, n(at), replace(sl4(at, .3), sf8=False, speedlevel='3',
                                          form='robust-long/SL3'), 'timely').word
              for at in (71.015, 74.765, 78.515)]
    assert re_cut == ['V27', 'Z27', 'Z27']


def test_silence_after_t27_keeps_it():
    # Row 34 (k0078b V27 x30): a slot with nothing heard is no copy.
    turn = climbed()
    assert [answer(turn, n(at), None, 'timely').word for at in (63.515, 67.265, 71.015)] == ['T27']*3


@pytest.mark.parametrize('kind', [Kind.LONG, Kind.NORMAL])
def test_t27_without_a_trial_refuses_the_second_unread_copy_with_z27(kind):
    # Row 42 under a T27 that took no long, so no trial is armed.
    turn, _ = irs('T27')
    cycle = 3.75 if kind == Kind.LONG else 1.25
    words = [answer_copy(turn, packet(10.+cycle*i, kind=kind)).word for i in range(3)]
    assert words == ['T27', 'Z27', 'Z27']


def test_flight_trial_registers_a_placed_sl4_copy_and_reads_the_next():
    stream = require_one_input(OPERATOR_DATA/'captures', 'onair-20261220T034735*')/'stream.wav'
    rx = P4Receiver(FS, admitted=True, cfo_hz=CFO)
    rx.expected = True
    rx.enable_hold()
    rx._sf8_allowed = lambda: True

    def place(at):
        rx.clock = Clock(Expect.PACKET, n(at), .33, 3.75, CFO)
        return rx._sf8_long(wav.read(stream, FS, start=n(at)-n(.1), stop=n(at)+n(3.5)),
                            n(at)-n(.1))

    # The SL3 c0 field the trial followed places below the knee as SF8.
    assert place(59.765) is None
    for at, coherence in TRIAL:
        obs = place(at)
        assert obs.placed and obs.sf8 and (obs.frame is None) == (at == TRIAL[0][0])
        assert obs.coherence == pytest.approx(coherence, abs=.01)
    assert obs.frame.status.byte == 0x61


def test_white_noise_registers_no_sf8_copy():
    rng = np.random.default_rng(1220)
    rx = P4Receiver(FS, admitted=True, cfo_hz=0.)
    rx.expected = True
    rx.enable_hold()
    rx._sf8_allowed = lambda: True
    rx._advance_long = lambda entry: None
    for i in range(8):
        rx.clock = Clock(Expect.PACKET, n(10.+3.75*i), .33, 3.75, 0.)
        assert rx._sf8_long(rng.normal(0, .01, n(3.6)), n(10.+3.75*i)-n(.1)) is None
    placed = [e['coherence'] for e in rx.live_events if e['event'] == 'sf8-long']
    assert placed and max(placed) < p4receiver.SF8_PRESENCE_KNEE
