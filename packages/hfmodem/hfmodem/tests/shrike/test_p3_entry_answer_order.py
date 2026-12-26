# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Entry replies alternate from the first answer, including unheard cycles."""
import numpy as np
import pytest

from hfmodem.shrike import arq, p3acquire, placement, rxfront
from hfmodem.shrike.p3trial import CYCLE, FS
from hfmodem.tests.shrike.test_p3_entry_controls import entry_session
from hfmodem.tests.shrike.test_p3_entry_iss_phase import check_packet, entry_link


def first_packet(tmp_path, grid_parity, swapped, *, granted=True, reference='answered',
                 repeat=1, reply=1, candidate=False):
    session, tx, live, grid = entry_link(tmp_path, grid_parity=grid_parity)
    session.host.arq._entry_on_grant = granted
    tx.p3_entry_swap_reference = reference
    entry = tx.reply_clock.entry_phase
    rx = session.rx
    if candidate:
        rx.new_cycle()
        rx._p3_head_candidate = (rx._p3_acquisition_cycle, entry + 45000, 0., arq.CS_ACK)
    tx.aim(grid, repeat)
    live.now = live.pos = entry + repeat*CYCLE - 6000
    tx.send_entry_packet(1, b'', 0x1a)
    assert not tx.refused and session.host.arq.entry_pending

    phase = entry + reply*CYCLE + 45000
    raw = placement.control_burst(arq.CS_ACK, tail=True, swapped=swapped)
    audio = np.pad(raw, (4800 - placement.pulse_lead(raw), 0))
    live.now = live.pos = phase + 10080
    tx.aim(grid, reply + 1)
    rx.new_cycle()
    assert rx.control_signal(audio, phase - 4800, phase) == arq.CS_ACK
    assert not session.host.arq.entry_pending and not tx.refused
    packet, pulse = check_packet(tx, entry)
    assert pulse == entry + (reply + 1)*CYCLE
    return packet.carrier_swapped


@pytest.mark.parametrize('grid_parity', [False, True])
@pytest.mark.parametrize('swapped,expected', [(True, False), (False, True), (None, True)])
def test_only_second_answer_heard(tmp_path, grid_parity, swapped, expected):
    assert first_packet(tmp_path, grid_parity, swapped) == expected


@pytest.mark.parametrize('granted,reference', [(False, 'answered'), (True, 'last')])
def test_keep_last_key_without_grant_or_with_last(tmp_path, granted, reference):
    assert first_packet(tmp_path, False, True, granted=granted, reference=reference)


@pytest.mark.parametrize('reply,swapped,expected', [
    (1, True, False), (1, None, False), (2, False, True)])
def test_confirming_word_counts_back_to_candidate(tmp_path, reply, swapped, expected):
    assert first_packet(tmp_path, True, swapped, reply=reply, candidate=True) == expected


@pytest.mark.parametrize('read', ['sweep', 'aim', 'corroborate'])
def test_home_confirmation_one_cycle_after_swapped_candidate(read):
    session = entry_session()
    session.host.arq._entry_on_grant = True
    answers = []
    session.host.peer.p3_entry_answered = lambda head, swap: answers.append((head, swap))
    rx = session.rx
    raw = placement.control_burst(arq.CS_ACK, tail=True, swapped=False)
    audio = p3acquire.compensate(np.pad(raw, (12000, 2400)), 60.)
    at = 12000 + 900
    rx.new_cycle()
    rx._p3_head_candidate = (rx._p3_acquisition_cycle, at, -60., arq.CS_ACK)
    rx.new_cycle()
    if read == 'sweep':
        rx._acquire_answer(audio, CYCLE, at)
    elif read == 'aim':
        rx._p3_aims = (None, [(CYCLE + at, -60.)])
        rx._p3_aimed(audio, CYCLE)
    else:
        rx._p3_corroborate(audio, CYCLE, at)
    assert answers == [(at, True)]


def test_unread_cycles_count_even_without_an_entry_key(tmp_path):
    assert first_packet(tmp_path, True, False, repeat=2, reply=2)
    assert not first_packet(tmp_path, True, True, repeat=3, reply=3)
    assert first_packet(tmp_path, True, False, repeat=1, reply=2)


@pytest.mark.parametrize('cs', range(6))
@pytest.mark.parametrize('swapped', [False, True])
def test_order_from_noisy_word(cs, swapped):
    rng = np.random.default_rng(1217 + cs)
    raw = placement.control_burst(cs, tail=True, swapped=swapped)
    center = int(np.argmax(placement.protocol_config().pulse()))
    # -6 dB in 3 kHz, with white noise across the whole Nyquist band.
    rms = np.mean(raw[center:center + 21*p3acquire.SPS] ** 2) ** .5
    for hz in (-60., 60.):
        x = p3acquire.compensate(np.pad(raw, (1200, 1200)), -hz)
        x += rng.normal(0, rms * (FS / 6000) ** .5 * 10**.3, x.size)
        for error in (-288, 0, 288):
            assert p3acquire.control_swapped(x, 1200 + center + error, hz, cs) is swapped


@pytest.mark.parametrize('swapped,delay', [(True, 108), (False, 162)])
def test_clean_echo_narrows_stagger_to_two_steps(swapped, delay):
    raw = placement.control_burst(arq.CS_ACK, tail=True, swapped=swapped)
    direct = np.pad(raw, (1200, 1200))
    audio = direct + 10**(-3/20) * np.roll(direct, delay)
    ev = rxfront.SyncedRx().control_signal_tracked(audio, 2220, details=False)
    assert ev is not None and ev.cs == arq.CS_ACK
    assert p3acquire.control_swapped(audio, ev.start, 0., ev.cs) is swapped


def test_no_stagger_has_no_order():
    raw = placement.control_burst(arq.CS_ACK, tail=True, swapped=None)
    assert p3acquire.control_swapped(raw, 900, 0., arq.CS_ACK) is None
