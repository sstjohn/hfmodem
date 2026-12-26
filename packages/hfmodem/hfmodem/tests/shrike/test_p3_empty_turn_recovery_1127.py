# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG 060809447656Z: empty IRS grants after all 625 bytes were ACKed.

Replay starts at the 625/625 ACK boundary (L854--858), including the old ISS
turn and every accepted peer packet through the arming grant at L1215.
Peer ACKs/CS3 after our new transmission are counterfactual, not tape evidence.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.shrike import arq, p3rx, placement, spec
from hfmodem.shrike.p3progress import MailProgress
from hfmodem.tests.shrike.p3_arq_support import IO
from hfmodem.tests.shrike.p3_reply_support import duplex
from hfmodem.tests.shrike.test_p3_breakin_d5 import k4msu
from hfmodem.tests.shrike.test_p3_presence_progress_1003 import opportunity
from hfmodem.winlink.client import MailClient, summarize
from hfmodem.winlink.session import B2FSession, _THEIR_TURN

P3 = spec.Protocol.PACTOR3
# HOLD RX log lines; the [traffic] detail follows each on the next line.
TAPE_CONTROLS = ((857, arq.CS_ACK), (873, arq.CS_REQUEST),
                 (889, arq.CS_REQUEST), (905, arq.CS_NAK), (923, arq.CS_NAK))
TAPE_PACKETS = ((945, 0x00, True, 0), (969, 0x41, False, 1),
                (987, 0x02, False, 1), (1006, 0x03, False, 1),
                (1026, 0x40, False, 1), (1044, 0x01, False, 1),
                (1063, 0x02, False, 1), (1083, 0x43, False, 2),
                (1101, 0x00, False, 2), (1120, 0x01, False, 2),
                (1139, 0x42, False, 2), (1159, 0x03, False, 2),
                (1177, 0x00, False, 2), (1196, 0x01, False, 2),
                (1215, 0x42, False, 3))
# Short synthetic sequence for tests that do not replay the recorded boundary.
ARM = (0x42, 0x03, 0x00, 0x01, 0x42, 0x03, 0x00, 0x01, 0x42)
LAP = (0x42, 0x43, 0x00, 0x01)
WARNING = 'peer keeps handing us an empty turn'


def linked(*, mail=True, min_sl=1):
    io = IO(deferred=False)
    io.protocol = P3
    a = arq.PactorArq(io, arq.ArqConfig(long_cycle=False, speed_up='hold', repeat_gear=0,
                                        min_sl=min_sl))
    a.role = arq.IRS
    a._enter_connected()
    a.dxcall = 'VE3KPG-80'
    a.breakin_bytes_override = 3
    a.tx_queued_bytes = a.tx_acked_bytes = 625
    now = [0.]
    if mail:
        session = B2FSession('W9SSJ', target=a.dxcall)
        session._state = _THEIR_TURN
        io.app = MailClient(session, a.on_host_data)
        io.app.progress = MailProgress(io.app, a, now=lambda: now[0])
        io.app.progress.check()
        io.deliver = io.app.on_link_data
    else:
        io.app = SimpleNamespace(done=False)
    return a, io, now


def receive(a, status, payload=b'', *, good=True, breakin=False, tick=True):
    a.on_rx_packet(1, payload, status, good, breakin=breakin, protocol=P3)
    if tick:
        a.on_cycle()


def replay(a, frames=ARM):
    for status in frames:
        receive(a, status)


def warnings(io):
    return [line for line in io.logs if line.startswith(WARNING)]


def finish(a):
    assert a.role == arq.ISS and a.unconfirmed_breakin
    a.on_rx_cs(arq.CS_ACK)
    a.on_cycle()
    assert (a._inflight.seq, a._inflight.payload, a._inflight.breakin) == (1, b'', False)
    assert not a._inflight.status & spec.STATUS_CHANGEOVER
    a.on_rx_cs(arq.CS_ACK)
    assert (a._inflight.seq, a._inflight.payload) == (2, b'')
    assert a._inflight.status & spec.STATUS_CHANGEOVER
    assert a.role == arq.ISS
    a.on_rx_cs(arq.CS_ACK)
    assert a.role == arq.ISS
    receive(a, 0x18, breakin=True)
    assert a.role == arq.IRS


def test_tape_third_lap_replaces_ack_with_empty_cs3_and_returns_turn():
    a, io, now = linked(mail=True)
    # L854: the body/EOT watermark is drained and the real B2 owner waits
    # for FC...F> or FF. TX[41] is the empty SL3 long counter 2 at L842.
    assert io.app.session.stage == 'their turn' and io.app.empty_turn_recovery_ready
    assert a.tx_queued_bytes == a.tx_acked_bytes == 625
    deadline = io.app.progress.deadline
    a.role = arq.ISS
    a._sl = 3
    a.cycle_long = True
    a._next_seq = 2
    a._start_next_packet()
    assert io.packets == [(3, b'', 0x1a, False)]
    a.on_host_over()  # the attached application's ordinary drained-turn policy
    for line, control in TAPE_CONTROLS:
        now[0] = {857: 0., 873: 3.75, 889: 7.5, 905: 11.25, 923: 15.}[line]
        a.on_rx_cs(control)
        a.on_cycle()
        assert a.role == arq.ISS and a._empty_turn_laps == 0, line
        assert not warnings(io) and not any(p[3] for p in io.packets), line
    # P3-DESC-1217: retain the recorded controls; its second CS5 now asks
    # for another SL2 copy rather than reducing a second time immediately.
    assert [p[0] for p in io.packets] == [3, 3, 3, 3, 2, 2]
    assert all(p[1:] == (b'', 0x5b, False) for p in io.packets[1:])
    keyed = len(io.packets)
    # The peer's short train advances one 1.25-second slot per packet after
    # its opening at 120.99 s, relative to the 102.24 s ACK above.
    for slot, (line, status, breakin, laps) in enumerate(TAPE_PACKETS[:-1]):
        now[0] = 18.75 + slot * 1.25
        receive(a, status, breakin=breakin)
        assert a._empty_turn_laps == laps, line
        assert a.role == arq.IRS and len(io.packets) == keyed, line
        assert not a._empty_turn_pending and not a._empty_turn_spent, line
        assert not warnings(io), line
        assert io.app.progress.check().deadline == deadline, line
    assert io.controls == [arq.CS_ACK] * (len(TAPE_PACKETS) - 1)
    line, grant, breakin, laps = TAPE_PACKETS[-1]
    assert (line, grant, breakin, laps) == (1215, 0x42, False, 3)
    now[0] = 36.25
    receive(a, grant)
    assert len(io.controls) == len(TAPE_PACKETS) - 1
    assert len(io.packets) == keyed + 1 and a._empty_turn_laps == laps
    sl, payload, status, breakin = io.packets[-1]
    assert (sl, payload, status & spec.STATUS_SEQ, breakin) == (1, b'', 0, True)
    assert not status & (spec.STATUS_CHANGEOVER | spec.STATUS_QRT)
    wave = placement.changeover_packet(payload, status, swapped=False)
    padded = np.pad(wave, (4800, 4800))
    center = int(np.argmax(placement.protocol_config().pulse()))
    field, valid, _ = p3rx.decode_changeover_details(padded, 4800 + center)
    assert valid and field[:-3] == spec.TEMPLATE[:3]
    now[0] = 40.
    finish(a)
    assert a.tx_queued_bytes == a.tx_acked_bytes == 625
    assert io.app.progress.check().deadline == deadline
    assert warnings(io) == [WARNING + '; B2 exchange stalled waiting on the far end']
    assert len([line for line in io.logs if line.startswith('empty-turn recovery rung 1:')]) == 1


def test_one_attempt_across_role_reversals():
    a, io, _ = linked()
    replay(a)
    finish(a)
    packets = len(io.packets)
    replay(a, LAP * 6)
    assert len(io.packets) == packets and a.role == arq.IRS
    assert warnings(io) == [WARNING + '; B2 exchange stalled waiting on the far end']


@pytest.mark.parametrize('owner', ['opaque', 'advertised', 'no_progress', 'foreign_session'])
def test_unobservable_or_foreign_b2_owner_keeps_acknowledging(owner):
    a, io, _ = linked(mail=owner != 'opaque')
    if owner == 'advertised':
        io.app = SimpleNamespace(done=False, empty_turn_recovery_ready=True,
                                 empty_turn_recovery_stage='their turn',
                                 progress=io.app.progress)
    elif owner == 'no_progress':
        io.app.progress = None
    elif owner == 'foreign_session':
        io.app.session = SimpleNamespace(
            **vars(io.app.session), stage='their turn', done=False,
            empty_turn_recovery_ready=True, empty_turn=lambda: b'')
    replay(a, LAP * 6)
    assert a.role == arq.IRS and not io.packets and not warnings(io)
    assert io.controls == [arq.CS_ACK] * 24
    assert not a._empty_turn_spent and not a._empty_turn_pending


@pytest.mark.parametrize('owner', ['missing_attribute', 'non_b2_session'])
def test_app_without_recovery_readiness_never_arms(owner):
    a, io, now = linked()
    session = io.app.session
    if owner == 'missing_attribute':
        io.app = SimpleNamespace(session=session, done=False)
    else:
        session = SimpleNamespace(**vars(session), stage=session.stage, done=False,
                                  empty_turn_recovery_ready=True, empty_turn=lambda: b'')
        io.app = MailClient(session, a.on_host_data)
        assert not io.app.empty_turn_recovery_ready
    io.app.progress = MailProgress(io.app, a, now=lambda: now[0])
    assert io.app.progress.check().deadline is not None
    assert not a._empty_turn_ready()
    replay(a, LAP * 6)
    assert a.role == arq.IRS and not io.packets and not warnings(io)
    assert io.controls == [arq.CS_ACK] * 24
    assert a._empty_turn_laps == 0
    assert not a._empty_turn_pending and not a._empty_turn_spent


@pytest.mark.parametrize('ready', [True, False])
def test_non_mail_client_recovery_follows_readiness_flag(ready):
    a, io, now = linked()
    io.app = SimpleNamespace(session=io.app.session, done=False,
                             empty_turn_recovery_ready=ready)
    io.app.progress = MailProgress(io.app, a, now=lambda: now[0])
    assert io.app.progress.check().deadline is not None
    assert a._empty_turn_ready() is ready
    replay(a, LAP * 2)
    assert a._empty_turn_laps == (2 if ready else 0)
    assert a.role == arq.IRS and not io.packets and not warnings(io)
    assert io.controls == [arq.CS_ACK] * 8
    assert not a._empty_turn_pending and not a._empty_turn_spent
    replay(a, LAP[:1] if ready else LAP * 4)
    if ready:
        assert a._empty_turn_laps == 3 and a.role == arq.ISS
        assert io.packets == [(1, b'', 0x18, True)]
        assert io.controls == [arq.CS_ACK] * 8
        assert a._empty_turn_spent
        assert warnings(io) == [WARNING + '; B2 exchange stalled waiting on the far end']
    else:
        assert a._empty_turn_laps == 0 and a.role == arq.IRS
        assert not io.packets and not warnings(io)
        assert io.controls == [arq.CS_ACK] * 24
        assert not a._empty_turn_pending and not a._empty_turn_spent


def test_return_invitation_survives_acks_counter_wrap_and_retry_until_peer_cs3():
    a, io, _ = linked()
    replay(a)
    a.on_rx_cs(arq.CS_ACK)
    a.on_cycle()
    assert io.packets[-1] == (1, b'', 0x19, False)
    a.on_rx_cs(arq.CS_ACK)
    assert io.packets[-1] == (1, b'', 0x5a, False)
    a.on_rx_cs(arq.CS_REQUEST)
    assert io.packets[-1] == (1, b'', 0x5a, False)
    # ACKs and counter wrap do not withdraw the invitation. Only peer CS3
    # transfers the role; retries still carry the same bit-6 field.
    for status in (0x5b, 0x58, 0x59, 0x5a):
        a.on_rx_cs(arq.CS_ACK)
        assert io.packets[-1] == (1, b'', status, False)
        assert a.role == arq.ISS
    a.on_rx_cs(arq.CS_REQUEST)
    assert io.packets[-1] == (1, b'', 0x5a, False)
    receive(a, 0x18, breakin=True)
    assert a.role == arq.IRS


def test_third_lap_keys_full_cs3_on_the_existing_answer_clock(tmp_path):
    a, io, _ = linked()
    replay(a, ARM[:-1])
    grid, answer = k4msu(early_n=0)
    tx = duplex(grid, tmp_path, seconds=220.)
    tx.host.arq = a
    tx.aim(grid, 1)
    tx.live.now = tx.live.pos = answer - 4800
    io.send_packet = tx.send_packet
    receive(a, ARM[-1])
    assert a.role == arq.ISS and not tx.refused
    assert tx.slots_used == [1] and len(tx.live.emissions) == 1
    assert tx.tx_audio_start + min(tx.tx_pulse_offsets) == answer
    rate, wave = wavfile.read(next(tmp_path.glob('tx_*.wav')))
    assert rate == 48000
    field, valid, _ = p3rx.decode_changeover_details(
        np.pad(wave.astype(float) / 32768, (4800, 4800)),
        4800 + min(tx.tx_pulse_offsets))
    assert valid and field[:-3] == spec.TEMPLATE[:3]
    assert field[-3] & spec.STATUS_SEQ == 0


def test_repeats_crc_failures_idle_and_second_grant_in_same_lap_do_not_count():
    a, io, _ = linked()
    for _ in range(8):
        receive(a, 0x42, good=False)
    receive(a, 0x42)
    for _ in range(8):
        receive(a, 0x42)
    receive(a, 0x43)
    assert not io.packets
    replay(a, (0x00, 0x01, 0x02, 0x03, 0x00, 0x01))
    assert not io.packets
    receive(a, 0x42)
    assert not io.packets
    replay(a, (0x43, 0x00, 0x01, 0x42))
    assert len(io.packets) == 1


@pytest.mark.parametrize('first_seq', range(arq.SEQ_MOD))
def test_counted_grants_require_a_full_cycle_regardless_of_wrap(first_seq):
    a, io, _ = linked()
    # first_seq=3 reproduces 43,40,01,02,43,40: five advances, two laps.
    for advance in range(8):
        status = (first_seq + advance) % arq.SEQ_MOD
        if advance in (0, 1, 4, 5):
            status |= spec.STATUS_CHANGEOVER
        receive(a, status)
        assert a._empty_turn_laps == (1 if advance < 4 else 2)
        assert not io.packets and not warnings(io)
    receive(a, first_seq | spec.STATUS_CHANGEOVER)
    assert a._empty_turn_laps == 3 and len(io.packets) == 1
    assert a._empty_turn_spent and len(warnings(io)) == 1


def test_queued_data_takes_the_existing_grant_path_immediately():
    a, io, _ = linked()
    a.on_host_data(b'ABC')
    receive(a, 0x42)
    assert a.role == arq.ISS and io.packets[0][1] == b'ABC'
    assert not warnings(io)


@pytest.mark.parametrize('guard', ['partial', 'proposals', 'body', 'after_ff', 'unacked',
                                   'no_app', 'expired'])
def test_ineligible_wait_keeps_acknowledging(guard):
    a, io, now = linked(mail=True)
    session = io.app.session
    if guard == 'partial':
        session._buf.extend(b'FC EM')
    elif guard == 'proposals':
        session._in_props.append(object())
    elif guard == 'body':
        session._rxq.append(SimpleNamespace(mid='AAAAAAAAAAAA', csize=100))
    elif guard == 'after_ff':
        session._waiting_after_ff = True
    elif guard == 'unacked':
        a.tx_acked_bytes -= 1
    elif guard == 'no_app':
        io.app = None
        io.pduplex = True
    elif guard == 'expired':
        now[0] = 121.
    replay(a)
    assert not io.packets and not warnings(io)


def test_complete_b2_line_cancels_count_and_rearms_after_attempt():
    a, io, _ = linked()
    replay(a, LAP * 2)
    receive(a, 0x02, b'; peer processing\r')
    replay(a, (0x43, 0x00, 0x01))
    assert not io.packets
    replay(a, LAP)
    assert not io.packets
    replay(a, LAP)
    assert len(io.packets) == 3 and len(warnings(io)) == 1
    finish(a)
    first_attempt = io.packets[:]
    packets = len(io.packets)
    # Match the first episode's progress counter and subsequent peer frames:
    # its first counted grant is 0x43, not LAP's leading 0x42. Otherwise the
    # final replay leaves different numbers of ticks retrying the opening.
    receive(a, 0x01)
    receive(a, 0x02, b'; still processing\r')
    replay(a, (0x43, 0x00, 0x01))
    assert len(io.packets) == packets
    replay(a, LAP)
    assert len(io.packets) == packets
    replay(a, LAP)
    assert io.packets[packets:] == first_attempt[:3]
    finish(a)
    assert len(io.packets) == packets + len(first_attempt) and len(warnings(io)) == 2
    assert io.packets[packets:] == first_attempt


def test_new_work_between_arm_and_emission_cancels_empty_take():
    a, io, _ = linked()
    replay(a, ARM[:-1])
    receive(a, ARM[-1], tick=False)
    a.on_host_data(b'new work')
    a.on_cycle()
    assert io.packets[-1][1] == b'new work'[:3] and a.role == arq.ISS
    assert a._empty_turn_active is None


def test_complete_b2_line_between_arm_and_emission_cancels_empty_take():
    a, io, _ = linked()
    replay(a, ARM[:-1])
    receive(a, ARM[-1], tick=False)
    receive(a, 0x03, b'; answer\r')
    assert not io.packets and a.role == arq.IRS


def test_blank_line_between_arm_and_emission_preserves_empty_take():
    a, io, _ = linked()
    replay(a, ARM[:-1])
    receive(a, ARM[-1], tick=False)
    reason = a._empty_turn_stall_reason
    receive(a, 0x03, b'\r', tick=False)
    assert a._empty_turn_pending and a._empty_turn_stall_reason == reason
    a.on_cycle()
    assert len(io.packets) == 1 and a._empty_turn_spent


@pytest.mark.parametrize('operator_request', ['disconnect', 'breakin'])
@pytest.mark.parametrize('cancellation', ['peer_data', 'guard_recheck'])
def test_recovery_cancellation_preserves_operator_request(operator_request, cancellation):
    a, io, now = linked(mail=True)
    replay(a, ARM[:-1])
    receive(a, ARM[-1], tick=False)
    assert a._empty_turn_pending and a._breakin_armed
    getattr(a, f'on_host_{operator_request}')()
    if cancellation == 'peer_data':
        # Application data without bit 6 cancels recovery, while preserving
        # the operator's take in this valid packet's answer slot.
        receive(a, 0x03, b'; peer still processing\r')
    else:
        # The immediate pre-emission guard must respect the same ownership.
        now[0] = 121.
        a.on_cycle()
    assert a._empty_turn_active is None and not a._empty_turn_pending
    assert len(io.packets) == 1 and a.role == arq.ISS
    assert io.packets[0][3]  # full CS3-headed packet actually keyed
    assert bool(io.packets[0][2] & spec.STATUS_QRT) == (operator_request == 'disconnect')
    assert a._qrt_pending == (operator_request == 'disconnect')


@pytest.mark.parametrize('host_request', ['breakin', 'changeover'])
def test_host_breakin_before_arming_grant_keeps_ordinary_turn_policy(host_request):
    a, io, _ = linked()
    replay(a, ARM[:-1])
    assert a._empty_turn_laps == 2
    getattr(a, f'on_host_{host_request}')()
    receive(a, ARM[-1])
    assert a.role == arq.ISS and io.packets == [(1, b'', 0x18, True)]
    assert a._empty_turn_active is None and not a._empty_turn_spent
    assert not a._empty_turn_pending and not warnings(io)
    # An operator takes an ordinary turn. Its empty opening's ACK does not
    # invent an application-over or force the recovery hand-back at counter 2.
    a.on_rx_cs(arq.CS_ACK)
    a.on_cycle()
    assert io.packets[-1] == (1, b'', 0x19, False)
    a.on_rx_cs(arq.CS_ACK)
    a.on_cycle()
    assert io.packets[-1] == (1, b'', 0x1a, False)
    assert a.role == arq.ISS and not a._empty_turn_spent
    # Normal application-over still offers only its ordinary one-shot invite.
    a.on_host_over()
    a.on_rx_cs(arq.CS_ACK)
    assert io.packets[-1] == (1, b'', 0x5b, False)
    a.on_rx_cs(arq.CS_ACK)
    assert io.packets[-1] == (1, b'', 0x18, False)


def test_expiry_between_arm_and_emission_and_peer_qrt_have_precedence():
    a, io, now = linked(mail=True)
    replay(a, ARM[:-1])
    receive(a, ARM[-1], tick=False)
    now[0] = 121.
    a.on_cycle()
    assert not io.packets and a.role == arq.IRS
    a, io, _ = linked()
    replay(a, ARM[:-1])
    receive(a, ARM[-1], tick=False)
    receive(a, spec.STATUS_QRT | 3)
    assert not io.packets and a.state == arq.State.DISCONNECTED


def test_refused_placement_spends_no_attempt_and_retries_behind_fresh_grant():
    a, io, _ = linked()
    io.refuse_packet = True
    replay(a)
    assert a.role == arq.IRS and io.controls[-1] == arq.CS_ACK
    assert not a._empty_turn_spent
    assert len(warnings(io)) == 1
    receive(a, 0x42)  # another refusal must not repeat the rung result
    refused = 'empty-turn recovery rung 1: empty CS3 placement refused; ACKing grant'
    assert [line for line in io.logs if line.startswith('empty-turn recovery rung 1:')] == [
        refused]
    io.refuse_packet = False
    receive(a, 0x43)
    assert a.role == arq.ISS and a._empty_turn_spent
    assert len(warnings(io)) == 1
    finish(a)
    replay(a, LAP * 6)
    # Correct the old expectation: the unspent refusal must not suppress the
    # later successful rung result, which is emitted exactly once.
    assert [line for line in io.logs if line.startswith('empty-turn recovery rung 1:')] == [
        refused, 'empty-turn recovery rung 1: keyed empty CS3 SL1']


def test_original_progress_expiry_keeps_stall_reason_in_failure_and_summary():
    a, io, now = linked(mail=True)
    progress = io.app.progress
    deadline = progress.deadline
    assert deadline == 120.
    replay(a)
    now[0] = 30.
    finish(a)
    now[0] = deadline - .001
    replay(a, LAP * 6)
    assert progress.check().deadline == deadline and not progress.expired
    assert not io.app.session.failure
    now[0] = deadline
    assert progress.poll() and progress.close_requested and a._qrt_pending
    reason = (WARNING + '; B2 exchange stalled waiting on the far end; '
              'application progress timeout while their turn; transfer unconfirmed')
    assert progress.deadline == deadline and progress.failure_reason == reason
    assert io.app.session.failure == reason
    assert summarize(io.app.session).splitlines()[0] == f'mail: stage failed — {reason}'
    assert progress.poll()  # terminal polling cannot repeat the warning/failure
    progress.link_down()
    assert io.app.session.failure == reason
    assert sum(line.startswith('session failed:') for line in io.app.session.log_lines) == 1
    assert warnings(io) == [WARNING + '; B2 exchange stalled waiting on the far end']


def test_genuine_application_progress_clears_stall_reason_before_later_expiry():
    a, io, now = linked(mail=True)
    replay(a)
    finish(a)
    now[0] = 30.
    receive(a, 0x01, b'; peer still processing\r')
    assert io.app.progress.deadline == 150.
    now[0] = 150.
    assert io.app.progress.check().expired
    assert io.app.session.failure == (
        'application progress timeout while their turn; transfer unconfirmed')


@pytest.mark.parametrize('fragment', [b'\r', b'; partial line'])
def test_nonprogress_bytes_preserve_spent_episode_warning_reason_and_deadline(fragment):
    a, io, now = linked()
    replay(a)
    finish(a)
    progress = io.app.progress
    deadline, reason = progress.deadline, a._empty_turn_stall_reason
    packets = len(io.packets)
    now[0] = 30.
    receive(a, 0x01, fragment)
    assert a._empty_turn_spent and a._empty_turn_warned
    assert a._empty_turn_stall_reason == reason
    assert progress.check().deadline == deadline == 120.
    replay(a, LAP * 6)
    assert len(io.packets) == packets and len(warnings(io)) == 1
    now[0] = deadline
    assert progress.check().expired
    assert io.app.session.failure.startswith(reason + '; application progress timeout')


@pytest.mark.parametrize('ending', ['link_loss', 'peer_qrt', 'operator_stop', 'failure'])
def test_earlier_endings_keep_stall_reason_in_terminal_failure_and_summary(ending):
    a, io, now = linked()
    replay(a)
    finish(a)
    reason = a._empty_turn_stall_reason
    now[0] = 30.
    if ending == 'failure':
        detail = 'transport failed; transfer unconfirmed'
        io.app.progress.fail(detail)
    else:
        detail = 'P3 link ended; transfer unconfirmed'
        if ending == 'peer_qrt':
            receive(a, spec.STATUS_QRT | 1)
        else:
            if ending == 'operator_stop':
                a.on_host_disconnect()
            a._finish_disconnected()
        assert a.state == arq.State.DISCONNECTED
        io.app.progress.link_down()
    failure = reason + '; ' + detail
    assert io.app.session.failure == io.app.progress.failure_reason == failure
    assert summarize(io.app.session).splitlines()[0] == f'mail: stage failed — {failure}'
    io.app.progress.link_down()
    assert io.app.session.failure == failure
    assert sum(line.startswith('session failed:') for line in io.app.session.log_lines) == 1
    assert len(warnings(io)) == 1


def test_unread_opening_uses_bounded_fallback_without_another_attempt():
    a, io, _ = linked()
    replay(a)
    for _ in range(a.cfg.p3_breakin_tries):
        a.on_cycle()
    assert a.role == arq.IRS
    packets = len(io.packets)
    replay(a, LAP * 6)
    assert len(io.packets) == packets and not a._qrt_pending
    assert len(warnings(io)) == 1


def test_unread_opening_resumed_as_iss_keeps_return_invitation_until_peer_cs3():
    a, io, _ = linked()
    replay(a)
    # A real attached application offers a drained turn on every ISS cycle.
    # An occupied answer slot is enough for the existing fallback to retain
    # the opening and later resume ISS after checked peer silence.
    for i in range(a.cfg.p3_breakin_tries):
        a.on_host_over()
        if i == 0:
            a.note_unreadable_answer(answer=True)
        a.on_cycle()
    assert a.role == arq.IRS and a._handback_changeover is not None
    assert a._empty_turn_spent
    keyed = len(io.packets)
    for _ in range(a.cfg.p3_breakin_tries + 1):
        opportunity(a)
    assert a.role == arq.ISS and not a.unconfirmed_breakin
    assert len(io.packets) == keyed + 1
    assert io.packets[-1] == (1, b'', 0x19, False)
    a.on_host_over()
    a.on_rx_cs(arq.CS_ACK)
    assert io.packets[-1] == (1, b'', 0x5a, False)
    for status in (0x5b, 0x58, 0x59, 0x5a):
        a.on_host_over()
        a.on_rx_cs(arq.CS_ACK)
        assert io.packets[-1] == (1, b'', status, False)
        assert a.role == arq.ISS
    a.on_rx_cs(arq.CS_REQUEST)
    assert io.packets[-1] == (1, b'', 0x5a, False)
    receive(a, 0x18, breakin=True)
    assert a.role == arq.IRS and a._empty_turn_active is None
    replay(a, LAP * 6)
    assert a.role == arq.IRS and len(warnings(io)) == 1
    assert sum(p[3] for p in io.packets) == a.cfg.p3_breakin_tries


@pytest.mark.parametrize('packet_location', ['inflight', 'saved'])
def test_new_work_clears_recovery_mark_and_restores_ordinary_turn_policy(packet_location):
    a, io, _ = linked()
    replay(a)
    opening = a._inflight
    assert opening.empty_turn_recovery
    if packet_location == 'saved':
        for i in range(a.cfg.p3_breakin_tries):
            if i == 0:
                a.note_unreadable_answer(answer=True)
            a.on_cycle()
        assert a.role == arq.IRS and a._handback_changeover is opening
    a.on_host_data(b'ABC')
    assert not opening.empty_turn_recovery and a._empty_turn_active is None
    if packet_location == 'saved':
        for _ in range(a.cfg.p3_breakin_tries + 1):
            opportunity(a)
    else:
        a.on_rx_cs(arq.CS_ACK)
        a.on_cycle()
    assert a.role == arq.ISS and a._inflight.payload == b'ABC'
    assert a._empty_turn_active is None
    a.on_rx_cs(arq.CS_ACK)
    a.on_cycle()
    assert a.tx_acked_bytes == a.tx_queued_bytes == 628
    assert not a._inflight.status & spec.STATUS_CHANGEOVER
    a.on_host_over()
    a.on_rx_cs(arq.CS_ACK)
    assert a._inflight.status & spec.STATUS_CHANGEOVER
    a.on_rx_cs(arq.CS_ACK)
    assert not a._inflight.status & spec.STATUS_CHANGEOVER
    assert a._empty_turn_active is None and a._empty_turn_spent


def test_application_over_cannot_skip_the_ordinary_opening():
    a, io, _ = linked()
    a._sl = 4
    replay(a)
    assert io.packets[-1][0] == 1
    a.on_host_over()
    a.on_rx_cs(arq.CS_ACK)
    assert a._inflight.seq == 1 and not a._inflight.status & spec.STATUS_CHANGEOVER
    a.on_rx_cs(arq.CS_ACK)
    assert a._inflight.seq == 2 and a._inflight.status & spec.STATUS_CHANGEOVER


def test_operator_stop_outranks_an_armed_empty_take():
    a, io, _ = linked()
    replay(a, ARM[:-1])
    receive(a, ARM[-1], tick=False)
    a.on_host_disconnect()
    a.on_cycle()
    assert a._qrt_pending and not a._empty_turn_active
    assert io.packets[-1][2] & spec.STATUS_QRT


def test_new_link_generation_rearms_the_episode():
    a, io, _ = linked()
    replay(a)
    finish(a)
    a._finish_disconnected()
    a._enter_connected()
    a.role = arq.IRS
    a._reset_rx_seq()
    replay(a)
    assert a.role == arq.ISS and len(warnings(io)) == 2


def test_changeover_is_matched_semantically_with_template_coding():
    a, io, _ = linked()
    replay(a, tuple(status | 0x18 for status in ARM))
    assert a.role == arq.ISS and io.packets[-1][1] == b''


@pytest.mark.parametrize('writer', ['host', 'mail_client'])
def test_local_queued_and_acked_work_cannot_rearm_spent_wait_or_erase_stall(writer):
    a, io, now = linked()
    progress = io.app.progress
    deadline = progress.deadline
    replay(a)
    finish(a)
    reason = a._empty_turn_stall_reason
    now[0] = 30.
    (a.on_host_data if writer == 'host' else io.app._push)(b'ABC')
    assert a._empty_turn_spent and a._empty_turn_stall_reason == reason
    receive(a, 0x41)
    assert a._inflight.payload == b'ABC'
    a.on_rx_cs(arq.CS_ACK)
    assert a.tx_queued_bytes == a.tx_acked_bytes == 628
    receive(a, 0x18, breakin=True)
    assert a.role == arq.IRS and a._buffer_raw == 0
    packets = len(io.packets)
    replay(a, LAP * 6)
    assert len(io.packets) == packets and len(warnings(io)) == 1
    assert a._empty_turn_spent and a._empty_turn_stall_reason == reason
    assert progress.check().deadline == deadline == 120.
    now[0] = deadline
    assert progress.poll() and a._qrt_pending
    failure = (reason + '; application progress timeout while their turn; '
               'transfer unconfirmed')
    assert progress.failure_reason == io.app.session.failure == failure
    assert summarize(io.app.session).splitlines()[0] == f'mail: stage failed — {failure}'
    progress.link_down()
    assert io.app.session.failure == failure and len(warnings(io)) == 1


def test_configured_floor_keys_the_opening_at_its_own_level_and_says_so():
    a, io, _ = linked(min_sl=2)
    replay(a)
    assert io.packets[0][0] == 2
    assert 'empty-turn recovery rung 1: keyed empty CS3 SL2' in io.logs
