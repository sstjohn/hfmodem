# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Device-free, sample-admitted PACTOR core-session owner.

Only PCM enters RX. No background progress, simulated peer, or suspended stack.
P3 uses an explicit fixed-work bench policy, not a real-time throughput model.
"""
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
import math

import numpy as np

from . import onair, p1rx, rxfront, spec
from .arq import ISS, PactorArq, State, REFUSED, parse_connect_arg
from .completion import Completion, then
from .ptc import PtcHost

FS = spec.SAMPLE_RATE
CYCLE = round(spec.CYCLE_SHORT_S * FS)
PACKET = round(spec.P1_PACKET_S * FS)
CONTROL = round(spec.P1_CS_S * FS)
P3_RESERVE = round(.020 * FS)


@dataclass(frozen=True, eq=False)
class Token:
    sequence: int


@dataclass(frozen=True)
class Transmission:
    token: Token
    pcm: np.ndarray
    key_sample: int
    start_sample: int
    end_sample: int
    unkey_sample: int


@dataclass(frozen=True)
class _HeldReply:
    key_sample: int
    grid: object
    owner: tuple
    reply: onair._P3Armed


@dataclass(frozen=True, order=True)
class Event:
    sample: int
    event_id: str
    stage: str


@dataclass(frozen=True)
class Acknowledgement:
    sample: int
    stage: str
    transmissions: tuple
    observations: tuple
    delivery: bytes
    due: tuple


@dataclass(frozen=True)
class Flow:
    host_pending_original: int
    native_pending_original: int
    native_free_original: int
    queued_wire: int
    inflight_wire: int
    accepted_original: int
    confirmed_original: int


class _Arq(PactorArq):
    """Only the sample-driven owner pays for continuation dispatch.

    The shared ARQ calls synchronous post-emission hooks. This owner defers
    those hooks until its pending I/O completes; the on-air owner has no
    completion checks, callback closures, or context copies.
    """
    def _packet_reply_sent(self, emitted, answer, status, *, p1_goodbye=False, changeover=None):
        finish = super()._packet_reply_sent
        return then(emitted, lambda value: finish(value, answer, status,
                                                  changeover=changeover))

    def _start_next_packet(self, *args, **kwargs):
        if getattr(self.io.peer.owner, '_p4_requested', False):
            return
        return super()._start_next_packet(*args, **kwargs)

    def _qrt_placement_ready(self):
        owner = self.io.peer.owner
        spent = owner._p1_close_refused_at
        if spent is None or self.io.protocol != spec.Protocol.PACTOR1:
            return True
        packet, onset = spent
        at = getattr(owner.tx.raster, 'peer_at', None)
        return owner._last_packet > packet and at is not None and at > onset

    def _changeover_sent(self, rendered, *state):
        finish = super()._changeover_sent
        return then(rendered, lambda value: finish(value, *state))

    def _cycle_reply_sent(self, emitted, answer, answered):
        finish = super()._cycle_reply_sent
        return then(emitted, lambda value: finish(value, answer, answered))

    def _changeover_reply_sent(self, emitted, ack):
        finish = super()._changeover_reply_sent
        return then(emitted, lambda value: finish(value, ack))

    def _packet_sent(self, rendered, entry):
        finish = super()._packet_sent
        return then(rendered, lambda value: finish(value, entry))

    def _sent(self, rendered):
        return then(rendered, super()._sent)


class _Host(PtcHost):
    _arq_type = _Arq

    def _packet_rendered(self, result, coded, field):
        finish = super()._packet_rendered
        return then(result, lambda value: finish(value, coded, field))


class _Tx(onair.RadioTx):
    """Native renderers with an explicitly asynchronous emission boundary."""
    def __init__(self, owner):
        # No rig, device, reference recording or live input is constructed.
        super().__init__(transmit=False, outdir=Path('.'), settle=owner.settle / FS)
        self.owner = owner
        self.p1_status_bits45 = 0
        self._pending_pulse_offsets = None
        self._breakin_reply_boundary = None

    def _log_tx_event(self, event, **fields):
        # The acknowledgement already supplies the sample coordinate and the
        # station owns transmission identities. Never emit the live journal's
        # random session ID and monotonic timestamp into a staged trace.
        self.owner._observations.append(('tx-detail', event, self.n,
                                         tuple(sorted(fields.items()))))

    def send_p4_entry_packet(self, payload, status):
        self.owner._p4_requested = True

    def answered_refusal(self):
        if getattr(self.owner, 'p4', None) is not None:
            return None
        return super().answered_refusal()

    def _p3_armed_here(self, slot=None):
        held = self.owner._held
        if (held is not None and held.grid is self.raster
                and held.reply.slot == (self.slot if slot is None else slot)):
            return held.reply
        return None

    def arm_p3_reply(self):
        a, r, owner = self.host.arq, self.raster, self.owner
        if (owner._pending is not None or r is None
                or self.host.protocol != spec.Protocol.PACTOR3
                or a.role != onair.IRS or r.sending or a.entry_pending
                or self.listening or self.breakin_due or r.hush_left > 0
                or not a.p3_tx_allowed() or r._p3_peer is None
                or r.p3_reply_slot(self.slot) != self.slot):
            return
        cs, maxdown = self._p3_ordinary_reply()
        audio, swapped, lead, offsets = self._p3_cs_render(cs, self.invert)
        lead = 0 if getattr(self, 'p3_control_placement', 'audio-start') == 'audio-start' else lead
        key = self.boundary - lead - owner.settle
        if key < owner.sample:
            return
        pcm = np.frombuffer(self._keyed_audio(audio).astype(np.float64).tobytes(), dtype=np.float64)
        reply = onair._P3Armed(self.slot, cs, pcm,
            self._p3_control_label(cs, swapped, False), swapped, offsets,
            self._p3_acceptance(), maxdown)
        owner._held = _HeldReply(key, r, a.p3_tx_owner, reply)
        self._p3_armed = reply
        owner._observations.append(('armed', self.slot, cs, key))

    def withdraw_p3_reply(self):
        self.owner._cancel_held()
        return True

    def settle_p3_reply(self):
        # Unlike the live driver, no wall-clock worker can have keyed while
        # the decoder ran. COMPLETE alone commits the held word at its sample.
        pass

    def cancel_peer_transmissions(self):
        super().cancel_peer_transmissions()
        self.owner._cancel_held()

    def _advance_aim(self, **kwargs):
        self.owner._aim()

    def p3_reply_shift(self, slot, cs_index=None):
        r = self.raster
        phase = r.p3_reply_phase()
        if r.protocol != spec.Protocol.PACTOR3 or phase is None:
            return super().p3_reply_shift(slot, cs_index)
        # Use the native packet-relative pulse slot. The historical bare
        # comb's 910 ms AUDIO start adds the pulse skirt to the response
        # delay and loses a complete answer at the P1 path-delay boundary.
        cs = self._pending_p3_cs if cs_index is None else cs_index
        cs = onair.CS_ACK if cs is None else cs
        answer = self.p3_long_answer_n if r.cycle_long else self.p3_answer_n
        pulse = phase + answer
        yielded = self._p3_yield_target(r, cs, getattr(r, '_p3_peer_identity', None))
        if yielded is not None:
            own, _ = yielded
            pulse = own + round((pulse - own) / r.slot_n) * r.slot_n
        r._p3_reply_lead = self._p3_control_lead(cs)
        target = max(pulse - r._p3_reply_lead,
                     max(phase, r._p3_peer[0]) + r._p3_peer[1]
                     + self.owner.settle + round(onair.P3_PTT_CLEAR_S * FS))
        moved = r.p3_reply_shift(slot, target=target, own=yielded is not None)
        if moved is not None:
            return f'P3 reply pulse at {pulse}, audio at {target}, packet phase {phase}'
        return None

    def _breakin_reference(self, raster, slot):
        # The comb is a control's audio start, and CS3 stands on its pulse: put
        # on the audio start, it begins while the peer is still switching over.
        return (super()._breakin_reference(raster, slot)
                + (getattr(raster, '_p3_reply_lead', 0)
                   if raster.protocol == spec.Protocol.PACTOR3 else 0))

    def _p3_ordinary_pulse(self):
        # After seating the turn head, ordinary packets follow that same pulse.
        if self.reply_clock is None and hasattr(self.raster, '_p3_reply_lead'):
            return self._breakin_reference(self.raster, self.slot)
        return super()._p3_ordinary_pulse()

    def _place_breakin(self):
        self._breakin_reply_boundary = self.boundary
        return super()._place_breakin()

    def _unplaceable(self, end, raster, slot):
        # The first audible tail after our deaf interval can look like a
        # packet onset. A packet ending after this slot cannot place its retry.
        if (end.cycles < 0 and self.host.protocol == spec.Protocol.PACTOR1
                and self.host.arq.unconfirmed_breakin):
            return 'the observed packet would end after the retry slot'
        return super()._unplaceable(end, raster, slot)

    def _tx(self, audio, what, drive=None, lead_n=0, *, tail_n=0, **kwargs):
        placed, self.placed = self.placed, False
        self.unplaceable = None
        held = self.owner._held
        pcm = (held.reply.audio if self._p3_forcing and held is not None
               else self._keyed_audio(audio, drive, tail_n))
        self._pending_pulse_offsets = kwargs.get('pulse_offsets')
        if self.host.pactor2_only:
            self._pending_p2 = (getattr(self, '_p2_phase_lead', None),
                                getattr(self, '_p2_swap', None))
        if self._pending_pulse_offsets is None and 'pulse_offsets' in kwargs:
            self._pending_pulse_offsets = (onair.placement.pulse_lead(audio),)
        reply, self._breakin_reply_boundary = self._breakin_reply_boundary, None
        observation = None
        if (placed and reply is not None and self.host.protocol == spec.Protocol.PACTOR1
                and self.host.arq._qrt_pending
                and (at := getattr(self.raster, 'peer_at', None)) is not None):
            observation = self.owner._last_packet, at
        sent = self.owner._submit(pcm, what, lead_n, placed=placed)
        if not placed or reply is None:
            return sent

        def finish(value):
            if value == REFUSED:
                # The control signal displaced by CS3 is still owed on the comb.
                self.boundary = reply
                if observation is not None:
                    self.owner._p1_close_refused_at = observation
            return value

        return then(sent, finish)

    def _p1_packet_emitted(self, emission, *block):
        finish = super()._p1_packet_emitted
        return then(emission, lambda value: finish(value, *block))

    def _p1_breakin_emitted(self, emission, *block):
        finish = super()._p1_breakin_emitted
        return then(emission, lambda value: finish(value, *block))

    def _p3_entry_emitted(self, emission, *state):
        finish = super()._p3_entry_emitted
        return then(emission, lambda value: finish(value, *state))

    def _p3_packet_emitted(self, emission, *state):
        finish = super()._p3_packet_emitted
        return then(emission, lambda value: finish(value, *state))

    def _p3_long_emitted(self, emission, *state):
        finish = super()._p3_long_emitted
        return then(emission, lambda value: finish(value, *state))

    def _p3_breakin_emitted(self, emission, *state):
        finish = super()._p3_breakin_emitted
        return then(emission, lambda value: finish(value, *state))

    def _p3_control_emitted(self, emission, *state):
        finish = super()._p3_control_emitted
        return then(emission, lambda value: finish(value, *state))

    def _p3_control_sent(self, emission, *state):
        finish = super()._p3_control_sent
        return then(emission, lambda value: finish(value, *state))

    def _render_p3_control(self, *args, **kwargs):
        if self.raster is not None:
            self.raster.protocol = self.host.protocol
        return super()._render_p3_control(*args, **kwargs)

    def _emit_pending_cs(self):
        # The on-air loops tick before they key an owed word, so a break-in this
        # packet armed takes the slot. A word here would repeat the last packet's
        # and push the CS3 behind the next packet, which it then acknowledges.
        if self._pending_p3_cs is None and self.host.arq._breakin_armed:
            return
        return super()._emit_pending_cs()

    def _p3_pending_emitted(self, emission, *state):
        finish = super()._p3_pending_emitted
        return then(emission, lambda value: finish(value, *state))


class _Rx(onair._SessionRx):
    # Each allowance admits an existing bounded native search/decoder call.
    # This is an explicit bench policy, not a real-time throughput claim.
    budget_policy = 'p3-fixed-work-v1'
    acquisition_calls = 24
    projected_phases = 28

    def __init__(self, *args, **kwargs):
        self._work_left = 0
        self.work_used = 0
        super().__init__(*args, **kwargs)

    def new_cycle(self):
        self._work_left = self.acquisition_calls
        self.work_used = 0
        return super().new_cycle()

    def _p3_acquisition_fits(self, reserve_s):
        if not self._work_left:
            return False
        self._work_left -= 1
        self.work_used += 1
        return True

    def _deliver_frame(self, ev):
        # The live receiver does this before ARQ can render the next packet,
        # inside the reply-clock path. Staged transmitters have no reply clock.
        peer = self.host.peer
        if (peer.reply_clock is None and ev.protocol == spec.Protocol.PACTOR3
                and ev.kind == 'cs' and ev.cs != onair.CS_BREAKIN):
            peer.p3_short_answer(round(ev.t * FS))
        super()._deliver_frame(ev)

    def _p3_long_head_spent(self, started):
        return self.P3_LONG_HEAD_S

    def _note_p3_recovery_cost(self, stage, samples, started):
        pass

    def _p3_recovery_reserve(self, stage, floor):
        return floor

    def _p3_recovery_changeover(self, window, offsets, coarse_s, coarse_count):
        return super()._p3_recovery_changeover(window, offsets, 0., coarse_count)

    def _p3_combine_search(self, memory, path, deadline, *, prekey_pin, sum_reserve):
        return memory.search_work(path, phases=self.projected_phases,
                                  prekey_pin=prekey_pin)

    def _p3_acquisition_search(self, seg, seg_start, at):
        # A staged window is already the complete owned receive interval.
        # Centre cold acquisition within it; the previous P1 turnaround can
        # precede the end of our first CS3 and is not its answer's clock.
        if self.host.arq.unconfirmed_breakin and self._p3_answer_at is None:
            # Centre the search bracket, not the prospective word. Subtracting
            # a word here cropped the tail of a complete late answer.
            at = max(at, len(seg) // 2)
        return super()._p3_acquisition_search(seg, seg_start, at)


class StagedPactorRuntime:
    stages = ('COMPLETE', 'TX-COMPLETE', 'RX', 'HOST', 'TIMERS', 'BARRIER')
    native_capacity = 65536

    def __new__(cls, *, level=1, **kwargs):
        if cls is StagedPactorRuntime and level == 4:
            from .staged_p4 import StagedP4Runtime
            return object.__new__(StagedP4Runtime)
        return object.__new__(cls)

    def __init__(self, *, mycall, level=1, settle_samples=1920,
                 ptt_tail_samples=0, receive_guard_samples=2640, tx_residual_samples=0):
        if level not in (1, 3):
            raise ValueError('only normal P1/P3/P4 core sessions are admitted')
        if type(tx_residual_samples) is not int:
            raise ValueError('the transmit residual is an integer sample count')
        self.tx_residual = tx_residual_samples
        self.sample = 0
        self.settle = self._integer(settle_samples)
        self.tail = self._integer(ptt_tail_samples)
        self.guard = self._integer(receive_guard_samples)
        self._stage = 0
        self._sequence = self._host_sequence = 0
        self._transmissions, self._observations = [], []
        self._delivery = bytearray()
        self._host_queue = deque()
        self._pending = None
        self._held = None
        self._unkey = None
        self._deaf = deque()
        self._rx_end = 0
        self._buffer = np.zeros(0, np.float32)
        self._origin = 0
        self._upgrade_due = None
        self._rx_due = 4800
        self._tick_due = None
        self._tick_after_tx = False
        self._tick_ticks = 1
        self._slot = 0
        self.tx = _Tx(self)
        self.ptc = _Host(peer=self.tx, mycall=mycall, clock=self.clock,
                           calendar_clock=self.clock)
        self.tx.attach(self.ptc)
        self.ptc._command(f'MYLEVEL {level}')
        self.ptc._command('MODE 0')
        self.ptc.decode_pactor1_only = level == 1
        self.ptc.robust_callee = True
        # The frame start of a Robust Call being bridged (`onair._robust_callee_slot`),
        # and the last slot the bridge keys before giving the call up.
        self._robust_start = self._robust_until = None
        self.ptc.arq.on_host_listen(True)
        self.rx = _Rx(self.ptc, tag='STAGED')
        self.tx.sessrx = self.rx
        self._last_packet = self._last_word = -CYCLE
        self._turn_body = None
        self._probing = False
        self._last_p3_data_pulse = None
        self._p1_close_refused_at = None
        self._drain()
        self._observations.clear()
        self._delivery.clear()

    @staticmethod
    def _integer(value):
        if type(value) is not int or value < 0:
            raise ValueError('sample coordinates must be nonnegative integers')
        return value

    def clock(self):
        return self.sample / FS

    def _admit(self, sample, stage):
        self._integer(sample)
        rank = self.stages.index(stage)
        if sample != self.sample or rank < self._stage:
            raise ValueError('admit COMPLETE, TX-COMPLETE, RX, HOST, TIMERS, BARRIER in order')
        self._stage = rank

    def _drain(self):
        channel = self.ptc.channel(self.ptc.ptchn)
        self._delivery.extend(channel.rx)
        channel.rx.clear()
        while channel.link:
            self._observations.append(('link', str(channel.link.pop(0))))
        self.ptc.host_output_deadline = None

    def _ack(self, stage):
        self._drain()
        answer = Acknowledgement(self.sample, stage, tuple(self._transmissions),
            tuple(self._observations), bytes(self._delivery),
            tuple(event for event in self.events() if event.sample <= self.sample))
        self._transmissions.clear()
        self._observations.clear()
        self._delivery.clear()
        return answer

    def _grid(self, start):
        cycle = self.ptc.arq.slot_s
        return onair._MasterGrid(start, round(cycle * FS), 0, packet_n=PACKET,
            cs_n=CONTROL, d_max_n=onair._d_max_n(cycle, self.settle / FS))

    def _aim(self):
        grid = self.tx.raster
        if grid is None:
            return
        available = max(self.sample, self._unkey or 0)
        slot = max(self._slot, math.ceil((available + self.settle - grid.anchor) / grid.slot_n))
        if self.tx.slots_used and self._slot <= self.tx.slots_used[-1]:
            slot = max(slot, grid.next_slot(self.tx.slots_used[-1]))
        slot = grid.p3_reply_slot(slot)
        self._slot = slot
        self.tx.aim(grid, slot)

    def _sync_role(self):
        grid = self.tx.raster
        yielding = (grid is not None and grid.sending and grid.turn_accepted
                    and self.ptc.arq.role == onair.IRS
                    and self.ptc.protocol == spec.Protocol.PACTOR3)
        if grid is not None and onair._grid_reversal(grid, self.ptc) is not None:
            if yielding and self._last_p3_data_pulse is not None:
                # The answer to CS3 stays on our emitted packet's raster,
                # rotated by one short packet less a control word.
                grid._p3_yield_pulse = (self._last_p3_data_pulse
                                       + onair.P3_PACKET_N - grid.cs_n)
            self._aim()

    def _reset_grid(self):
        self._cancel_held()
        self._robust_start = None
        self.tx.raster = None
        self.tx.boundary = None
        self.tx.invert = None
        self.tx.shift_inverted = False
        self.tx.slots_used.clear()
        self.tx.slot = self._slot = 0
        self.rx.p1_memory.clear()
        self._last_p3_data_pulse = None
        self._p1_close_refused_at = None
        self._turn_body = None
        self._probing = False

    def _cancel_held(self):
        held, self._held = self._held, None
        self.tx._p3_armed = None
        if held is not None:
            self._observations.append(('disarmed', held.reply.slot, held.reply.cs))

    def _commit_held(self):
        held = self._held
        if held is None or self.sample != held.key_sample:
            return
        if (held.grid is not self.tx.raster or held.reply.slot != self.tx.slot
                or not self.ptc.arq.p3_tx_allowed(held.owner)):
            self._cancel_held()
            return
        self.tx._p3_forcing = True
        try:
            done = self.tx._send_p3_control(held.reply.cs, maxdown=held.reply.maxdown)
        finally:
            self.tx._p3_forcing = False
        def emitted(value):
            if value != REFUSED and self.tx._p3_emitted_cs is not None:
                self.ptc.on_cs_emitted(self.tx._p3_emitted_cs)
        then(done, emitted)

    def _submit(self, pcm, what, lead, *, placed=False):
        if self._pending is not None:
            raise RuntimeError('one native emission may be outstanding')
        start = (self.sample + self.settle if self.tx.boundary is None
                 else self.tx.boundary - lead)
        # A P3 completion/tick may prepare the next turn while the consumed
        # burst's carrier tail drains. Its future key must wait for that unkey.
        if (self._unkey is not None and (self.ptc.protocol != spec.Protocol.PACTOR3
                or start - self.settle < self._unkey)):
            raise RuntimeError('emission overlaps the preceding carrier tail')
        late = max(0, self.sample - (start - self.settle))
        if late:
            if not placed:
                raise ValueError('emission missed its key deadline')
            tol = (0 if getattr(self.tx.live, "p4_answer_residual_n", 0)
                   else round(onair.BREAKIN_CLAMP_TOL_S * FS))
            if late > tol:
                self.tx.n += 1
                self.tx._late_unkeyed(what, late)
                return REFUSED
            # A later slot would no longer answer the packet we placed against.
            start += late
        self._cancel_held()
        # Immutable backing storage, not just a writable flag on an owned array.
        pcm = np.frombuffer(np.asarray(pcm, np.float64).tobytes(), dtype=np.float64)
        token = Token(self._sequence)
        self._sequence += 1
        emission = Transmission(token, pcm, start - self.settle, start,
                                start + len(pcm), start + len(pcm) + self.tail)
        done = Completion()
        self.tx.n += 1
        self.tx.refused = False
        self.tx.refusal_cause = None
        self.tx._sent_invert = None
        self._pending = (emission, done, what, False, False, placed, late)
        self._transmissions.append(emission)
        return done

    def complete(self, sample, *, key_outcome='sent'):
        if key_outcome not in ('sent', 'refused'):
            raise ValueError('unknown key outcome')
        self._integer(sample)
        if sample < self.sample:
            raise ValueError('sample clock cannot move backwards')
        due = self.next_event_sample()
        if due is not None and due < sample:
            raise ValueError('split the interval at next_event_sample')
        self.sample, self._stage = sample, 0
        # Release the preceding carrier before a held key on the same sample.
        if self._unkey is not None and sample == self._unkey:
            self._observations.append(('key', False))
            self._unkey = None
        self._commit_held()
        if self._pending is not None:
            emission, done, what, keyed, started, placed, late = self._pending
            if keyed is False and sample == emission.key_sample:
                refused = (key_outcome == 'refused' or self.tx.listening
                           or self.tx.answered_refusal() is not None)
                if not refused and self.tx.raster is not None:
                    refused = self.tx._refused(sample, self.settle + len(emission.pcm),
                        what, changeover=placed, audio_at=emission.start_sample)
                keyed = None if refused else True
                self._pending = (emission, done, what, keyed, started, placed, late)
                if keyed:
                    self._observations.append(('key', True))
                    if late:
                        self.tx._log_tx_event(
                            onair.KEYED_LATE, label=what, late_samples=late,
                            key_sample=sample, start_sample=emission.start_sample,
                            end_sample=emission.end_sample, unkey_sample=emission.unkey_sample)
                    self.tx.tx_key_up = sample
                    self._deaf.append((sample, emission.unkey_sample + self.guard))
            if keyed and not started and sample == emission.start_sample:
                self._pending = (emission, done, what, keyed, True, placed, late)
                self._observations.append(('start', emission.token.sequence))
        return self._ack('COMPLETE')

    def complete_tx(self, token, sample, outcome='sent'):
        self._admit(sample, 'TX-COMPLETE')
        if self._pending is None or token is not self._pending[0].token:
            raise ValueError('unknown or consumed transmission token')
        emission, done, what, keyed, started, _, _ = self._pending
        error = outcome if isinstance(outcome, BaseException) else None
        if error is None and outcome not in ('sent', 'refused', 'cancelled'):
            raise ValueError('unknown completion outcome')
        if outcome == 'sent' and sample != emission.end_sample:
            raise ValueError('successful completion requires consumed end')
        if outcome == 'refused' and (keyed is not None or sample != emission.key_sample):
            raise ValueError('refusal requires a refused key admission')
        if sample > emission.end_sample:
            raise ValueError('completion passed the consumed end')
        if outcome == 'sent' and not (keyed and started):
            raise ValueError('emission start has not been admitted')
        self._pending = None
        slot = self.tx.slot
        self.tx.refused = outcome != 'sent'
        if keyed:
            if self.tail and outcome == 'sent':
                self._unkey = emission.unkey_sample
            else:
                self._observations.append(('key', False))
        if outcome != 'sent' and keyed:
            self._deaf[-1] = (emission.key_sample, sample + self.guard)
            if sample > emission.start_sample:
                self._observations.append(('partial', token.sequence, emission.start_sample, sample))
        if self.tx.raster is None:
            self.tx.raster = self._grid(emission.start_sample)
            self._slot = 1
        if outcome == 'sent':
            self.tx.tx_audio_start, self.tx.tx_end = emission.start_sample, sample
            self.tx.tx_pulse_offsets = self.tx._pending_pulse_offsets
            self.tx.last_dur = len(emission.pcm) / FS
            self.tx.keyed.append((self.tx.slot, self.tx.last_dur))
            self.tx.keyings.append((emission.key_sample, sample))
            self.tx.slots_used.append(self.tx.slot)
            self.tx.raster.keyed_slot = self.tx.slot
            grid = self.tx.raster
            if self.ptc.protocol == spec.Protocol.PACTOR2 and self.ptc.pactor2_only:
                lead, swapped = self.tx._pending_p2
                ticks = onair.LONG_TICKS if len(emission.pcm) > grid.slot_n else 1
                grid._p2_keyed_reply = (None if lead is None or swapped is None else
                    onair._P2KeyedReply(slot, emission.start_sample + lead, sample,
                                        grid.slot_n * ticks, swapped))
            if self.ptc.protocol == spec.Protocol.PACTOR3:
                if grid.sending and self.tx.tx_pulse_offsets:
                    self._last_p3_data_pulse = (emission.start_sample
                                               + min(self.tx.tx_pulse_offsets))
                grid._p3_keyed_reply = (self.tx.slot, emission.start_sample,
                                        emission.end_sample, grid.cycle_n)
            grid.keying(self.ptc.protocol, extent_n=len(emission.pcm),
                entry_pending=self.ptc.arq.entry_pending,
                entry_variant=self.ptc.arq.entry_variant)
        self._observations.append(('tx', what, outcome))
        try:
            done.resolve(REFUSED if self.tx.refused else None, error=error)
            done.check()
        except BaseException:
            if self._unkey is not None:
                self._unkey = None
                self._observations.append(('key', False))
            self._pending = None
            raise
        if outcome != 'sent' and self._tick_after_tx:
            self._tick_due = sample
        if not self._tick_after_tx and self._pending is None:
            # Once a tick and its replacement control have used this slot,
            # refusal cannot put its book-keeping back on the same sample.
            if (outcome != 'sent' and self._tick_due is None
                    and self.ptc.protocol == spec.Protocol.PACTOR1
                    and self.tx.raster is not None):
                self._slot = self.tx.raster.next_slot(slot)
            self._sync_role()
            self._aim()
            self._schedule()
        return self._ack('TX-COMPLETE')

    def _schedule(self):
        if self.ptc.arq.state not in (State.CONNECTING, State.CONNECTED, State.DISCONNECTING):
            self._tick_due = None
            self._upgrade_due = None
            self._reset_grid()
            self._rx_due = self.sample + 4800
            return
        if self.tx.raster is not None and self._robust_start is not None:
            self._aim()
            self._rx_due = onair._robust_callee_read_until(
                self.tx.raster, self._robust_start, self.tx.slot, self.settle)
            self._tick_due = self._upgrade_due = None
        elif self.tx.raster is not None:
            self.tx.raster.regear(self.ptc.arq.cycle_long)
            self._aim()
            self._rx_due = self.tx.boundary - self.settle
            # A robust grant's entry is answered in PACTOR-3 in its own slot,
            # as AI4Y answered K4MCK's, ahead of the P2 word the grid is aimed at.
            if self.ptc.protocol == spec.Protocol.PACTOR3 or self.ptc.robust_entry_due():
                self._rx_due -= P3_RESERVE
            elif (self.ptc.protocol == spec.Protocol.PACTOR2 and self.ptc.pactor2_only
                  and not self.tx.raster.sending):
                # The marker can move the packet-relative reply ahead of the old aim.
                self._rx_due -= onair.P2_IRS_REACH_N
            self._tick_due = self._rx_due
            self._tick_ticks = self.tx.raster.ticks
            probe = self.tx._p3_short_probe(self.tx.raster)
            if probe is not None and self._slot == self.tx.raster.next_slot(self.tx.raster.keyed_slot):
                self._probe_turn(probe)
            early = self._rx_due - round(.140 * FS)
            self._upgrade_due = (early if not self.ptc.decode_pactor1_only
                and self.ptc.protocol == spec.Protocol.PACTOR1
                and not self.tx.raster.sending and early > self.sample else None)
            self.tx.arm_p3_reply()

    def _probe_turn(self, slot):
        # Interior slots are reads only until a word answers the changeover.
        grid = self.tx.raster
        available = max(self.sample, self._unkey or 0)
        while (slot < grid.next_slot(grid.keyed_slot)
               and grid.boundary(slot) - self.settle - P3_RESERVE <= available):
            slot += 1
        self._slot = slot
        self._rx_due = self.tx.aim(grid, slot) - self.settle - P3_RESERVE
        self._tick_due = self._rx_due
        self._tick_ticks = slot - grid.keyed_slot

    def _finish_turn(self):
        head, self._turn_body = self._turn_body, None
        if self.ptc.protocol == spec.Protocol.PACTOR3:
            self.rx.changeover_body(self._buffer, self._origin, head)
        elif self.sample >= head + onair.P2_PACKET_N:
            # All requested samples are already admitted, so no live collect is needed.
            onair._receive_p2_changeover(None, self.tx.raster, self.tx, self.rx,
                self._slot, self._buffer, self._origin, self.settle)
        self._sync_role()

    def _read_turn(self, width):
        # CS3 turns the grid now. Keep the same decoder cycle open through
        # the body, before the tick can commit a repeat request.
        self._sync_role()
        self._turn_body = self.rx.cs_at
        due = min(self._turn_body + width, self.tx.boundary - self.settle)
        if due > self.sample:
            self._rx_due = self._tick_due = due
        else:
            self._finish_turn()

    def receive(self, sample, pcm):
        self._admit(sample, 'RX')
        pcm = np.asarray(pcm, dtype=np.float32)
        if pcm.ndim != 1 or not np.all(np.isfinite(pcm)) or self._rx_end + len(pcm) != sample:
            raise ValueError('RX must be finite continuous admitted PCM')
        # Half duplex: retain silence in the same coordinates, never splice time.
        pcm = pcm.copy()
        for start, end in self._deaf:
            lo, hi = max(start, self._rx_end), min(end, sample)
            if lo < hi:
                pcm[lo - self._rx_end:hi - self._rx_end] = 0
        while self._deaf and self._deaf[0][1] <= sample:
            self._deaf.popleft()
        self._rx_end = sample
        self._buffer = np.concatenate((self._buffer, pcm))
        if len(self._buffer) > 8 * CYCLE:
            drop = len(self._buffer) - 8 * CYCLE
            self._buffer = self._buffer[drop:]
            self._origin += drop
        if sample == self._upgrade_due and self._pending is None:
            self._upgrade_due = None
            self.rx.new_cycle()
            lo = max(0, len(self._buffer) - 2 * CYCLE)
            onair._scan_frame(self.rx, self._buffer[lo:], self._origin + lo, upgrade=True)
        if sample == self._rx_due and self._pending is None and self._unkey is None:
            self._rx_due = None
            self._decode()
            if self.tx.raster is None and self._rx_due is None:
                self._rx_due = sample + 4800
        return self._ack('RX')

    def _decode(self):
        audio, origin = self._buffer, self._origin
        arq = self.ptc.arq
        if arq.state in (State.DISCONNECTED, State.LISTENING):
            trim = max(0, len(audio) - 2 * CYCLE)
            audio, origin = audio[trim:], origin + trim
            for end, call in p1rx.search_calls(audio, self.ptc.mycall,
                    strict=arq.cfg.conintegrity == 1):
                if self.ptc.refuses_call(call.variant):
                    continue
                end = origin + round(end * FS)
                if end > self.sample:
                    # The address is readable before the 960 ms frame ends.
                    # Revisit its measured end, not the next 100 ms poll: that
                    # poll used up most of the propagation budget on its own.
                    self._rx_due = min(self.sample + 4800, end)
                    continue
                if end < self.sample - 4800:
                    continue
                self._reset_grid()
                start = end - (p1rx.CALL_B_N if call.variant == 'Robust' else PACKET)
                self.tx.raster = onair._called_grid(start, call,
                    self.settle / FS, offset_n=0,
                    response_delay_s=onair._p1_answer_delay(
                        self.settle / FS, (self.tail + self.guard) / FS),
                    tx_residual_n=self.tx_residual)
                self._slot = 0
                self._aim()
                self.ptc.on_rx_event(rxfront.Event(end / FS, 'connect', call.report(), connect=call))
                if self.ptc.robust_answering:
                    self._robust_start = start
                    self._robust_until = self.tx.slot + onair.ROBUST_CALLEE_CYCLES
                return
            return
        grid = self.tx.raster
        if self._robust_start is not None:
            lo = max(0, len(audio) - 2 * CYCLE)
            if self.tx.slot > self._robust_until:
                arq.on_host_abort()
                self._robust_start = None
            elif (arq.state != State.CONNECTED or onair._robust_callee_slot(
                    grid, self.tx, self.ptc, self._robust_start, self.tx.slot,
                    audio[lo:], origin + lo)):
                self._robust_start = None
            return
        if self._turn_body is not None:
            return self._finish_turn()
        if not self.ptc.decode_pactor1_only:
            if not self._probing:
                self.rx.new_cycle()
            self._probing = False
            if self.ptc.protocol == spec.Protocol.PACTOR2 and self.ptc.pactor2_only:
                lo = max(0, len(audio) - grid.cycle_n)
                if grid.sending:
                    self.rx.control_signal_in(audio[lo:], origin + lo, grid)
                    if self.rx.cs_heard == onair.CS_BREAKIN and arq.role == onair.IRS:
                        return self._read_turn(onair.P2_PACKET_N)
                else:
                    phase = onair._p2_irs_phase(grid, self._slot)
                    if phase is not None:
                        at = phase - (origin + lo)
                        reach = at - onair.P2_IRS_REACH_N, at + onair.P2_IRS_REACH_N
                        onair._scan_frame(self.rx, audio[lo:], origin + lo, p2_phase_reach=reach)
                self._sync_role()
                return
            if self.ptc.protocol == spec.Protocol.PACTOR3:
                lo = max(0, len(audio) - grid.cycle_n - CYCLE // 2)
                self.rx.acquire_ahead(audio[lo:], origin + lo, grid)
                self.rx.control_signal_in(audio[lo:], origin + lo, grid)
                if (grid.sending and arq.role == onair.IRS
                        and self.rx.cs_heard == onair.CS_BREAKIN):
                    return self._read_turn(self.rx.CHANGEOVER_READ_N)
                if (self.tx._p3_short_probe(grid) is not None
                        and self._pending is None and self._slot < grid.next_slot(grid.keyed_slot)):
                    self._probing = True
                    self._probe_turn(self._slot + 1)
                    return
                if self._pending is None:
                    onair._scan_frame(self.rx, audio[lo:], origin + lo)
                self._sync_role()
                return
            # P3 upgrade is discovered by the native receiver, from PCM only.
            if arq.state in onair.LINKED:
                lo = max(0, len(audio) - 2 * CYCLE)
                onair._scan_frame(self.rx, audio[lo:], origin + lo, upgrade=True)
                if self.rx.frame_seen:
                    self._sync_role()
                    return
        # Same bounded packet search and soft-memory combiner as native P1.
        lo = max(0, len(audio) - grid.slot_n)
        onsets = [origin + lo + round(at * FS)
                  for at in rxfront.p1_burst_onsets(audio[lo:])]
        grid.update(onsets, audio[lo:], origin + lo,
                    since_tx=origin + lo - (self.tx.tx_end or 0),
                    linked=arq.state in onair.LINKED)
        event = rxfront.decode_expected_p1_packet(audio[lo:], self.rx.p1_memory)
        if event is not None:
            if event.start is None:
                # Soft-copy recovery supplies bytes, not a measured onset.
                # Preserve that distinction for the native timing observers.
                self.ptc.on_rx_event(replace(event, t=self.clock()))
                self._sync_role()
                return
            start = origin + lo + event.start
            if start > self._last_packet + PACKET // 2:
                self._last_packet = start
                grid.note_p1_packet(event, audio[lo:], origin + lo,
                    slot=self.tx.slot, linked=arq.state in onair.LINKED)
                self.ptc.on_rx_event(replace(event, t=start / FS))
                self._sync_role()
                return
        # Native anchored CS reader, positioned in this cycle's PCM envelope.
        # Older audio retained for call acquisition is not a fresh ARQ input.
        for start in onsets:
            # The onset is quantized; it can sit beyond the true first bit.
            # The anchored reader itself requires twelve captured bits, and
            # can align them right up to this window's end. Do not demand a
            # guessed end (or extra silence) before letting it look.
            if start <= self._last_word + CONTROL:
                continue
            event = onair._SessionRx._p1_cs(audio, start - origin)
            if event is not None:
                # A complete word's start cannot be later than its captured
                # end minus twelve bits, even if the energy onset quantizes
                # late. Do not project that rounding past the next key.
                start = min(start, self.sample - CONTROL)
                self._last_word = start
                name = onair._cs_name(event)
                event = replace(event, t=start / FS)
                if not self.rx._note_p1_rebreak(grid, event):
                    grid.note_peer_codeword(start, CONTROL, name,
                                            arq.dxcall, protocol=event.protocol)
                before = self._word_context()
                self.ptc.on_rx_event(event)
                self._observations.append(('rx-cs', name, start, self.tx.slot,
                                           *before, self._word_context()[1]))
                self._sync_role()
                if event.cs == onair.CS_BREAKIN and before[0] == ISS and not grid.sending:
                    self._rx_due = self._tick_due = self.tx.boundary - self.settle
                return
        if arq.role == ISS and arq.state in onair.LINKED:
            self._observations.append(('rx-cs', None, None, self.tx.slot,
                                       *self._word_context(), None))

    def _word_context(self):
        """Role, and the counter in flight, either side of a received word."""
        arq = self.ptc.arq
        return arq.role, arq.tx_seq

    def host(self, sample, sequence, command, argument=None):
        self._admit(sample, 'HOST')
        self._integer(sequence)
        if sequence != self._host_sequence:
            raise ValueError('host sequences must be contiguous')
        if command not in ('connect', 'data', 'over', 'breakin', 'close', 'abort'):
            raise ValueError('unknown core-session command')
        if command == 'connect':
            if not isinstance(argument, str) or parse_connect_arg(argument)[1] == 'robust':
                raise ValueError('connect requires a normal or longpath P1 call')
        if command == 'data':
            if not isinstance(argument, (bytes, bytearray, memoryview)):
                raise ValueError('data must be a byte buffer')
            if isinstance(argument, memoryview):
                argument = argument.cast('B')
            pending = self.flow().host_pending_original
            if len(argument) + pending > self.native_capacity:
                raise ValueError('host offer exceeds native capacity')
            argument = bytes(argument)
        self._host_sequence += 1
        self._host_queue.append((sequence, command, argument))
        self._observations.append(('offer', sequence, command, len(argument) if command == 'data' else 0))
        self._dispatch_host()
        return self._ack('HOST')

    def dispatch_host(self, sample):
        self._admit(sample, 'HOST')
        self._dispatch_host()
        return self._ack('HOST')

    def _dispatch_host(self):
        while self._host_queue and self._pending is None and self._unkey is None:
            sequence, command, argument = self._host_queue[0]
            arq = self.ptc.arq
            if command == 'data' and (not self._host_data_open()
                    or len(argument) > self.native_capacity - arq.payload_ledger.pending):
                break
            self._host_queue.popleft()
            if command == 'connect':
                if arq.state not in (State.DISCONNECTED, State.LISTENING):
                    raise ValueError('CHANNEL CONTACT ACTIVE')
                self._reset_grid()
                arq.on_host_connect(self.ptc.mycall, argument)
            elif command == 'data':
                accepted = arq.on_host_data(argument)
                self._observations.append(('admission', sequence, accepted, len(argument)))
            else:
                getattr(arq, {'close': 'on_host_disconnect'}.get(command, 'on_host_' + command))()
            self._observations.append(('host', sequence, command))

    def timers(self, sample):
        self._admit(sample, 'TIMERS')
        self.ptc.service_host_output()
        if self.ptc.busy_until is not None and self.clock() >= self.ptc.busy_until:
            self.ptc.busy_until = None
        if self._tick_due is not None and self._tick_due <= sample:
            if self.ptc.protocol == spec.Protocol.PACTOR3 and self._pending is not None:
                self._tick_due = self._pending[0].end_sample
                self._tick_after_tx = True
                return self._ack('TIMERS')
            self._tick_after_tx = False
            self._tick_due = None
            # RX may already have queued this slot's answer. The native tick
            # still owns its cycle bookkeeping, including consuming
            # _rx_this_cycle; deferring it lets that latch erase a silent slot.
            self.ptc.tick(elapsed_ticks=self._tick_ticks, cycle_ticks=self.tx.raster.ticks)
            if (self.ptc.protocol == spec.Protocol.PACTOR3 and self._pending is None
                    and self._held is None and self.tx.slot not in self.tx.slots_used):
                self.tx.emit_pending_cs()
            self._sync_role()
            if self._pending is None and self._held is None:
                self._slot = self.tx.raster.next_slot(self._slot)
                self._schedule()
        return self._ack('TIMERS')

    def barrier(self, sample):
        self._admit(sample, 'BARRIER')
        return self._ack('BARRIER')

    def events(self):
        out = []
        if self._held is not None:
            out.append(Event(self._held.key_sample, 'p3:held-key', 'COMPLETE'))
        if self._pending is not None:
            emission, _, _, keyed, started, _, _ = self._pending
            if keyed is None:
                out.append(Event(emission.key_sample, 'tx:refused', 'TX-COMPLETE'))
            else:
                if keyed is False:
                    out.append(Event(emission.key_sample, 'tx:key', 'COMPLETE'))
                if not started:
                    out.append(Event(emission.start_sample, 'tx:start', 'COMPLETE'))
                out.append(Event(emission.end_sample, 'tx:end', 'TX-COMPLETE'))
                out.append(Event(emission.unkey_sample, 'tx:unkey',
                    'TX-COMPLETE' if emission.unkey_sample == emission.end_sample else 'COMPLETE'))
        for _, end in self._deaf:
            if end > self.sample:
                out.append(Event(end, 'rx:guard', 'COMPLETE'))
        if self._unkey is not None:
            out.append(Event(self._unkey, 'tx:unkey', 'COMPLETE'))
        if self._upgrade_due is not None and self._pending is None:
            out.append(Event(self._upgrade_due, 'rx:upgrade', 'RX'))
        if self._rx_due is not None and self._pending is None:
            out.append(Event(self._rx_due, 'rx:window', 'RX'))
        if self._tick_due is not None:
            out.append(Event(self._tick_due, 'link:grid', 'TIMERS'))
        for name in ('wait_until', 'busy_until', 'host_output_deadline'):
            deadline = getattr(self.ptc, name, None)
            if deadline is not None:
                out.append(Event(self._deadline_sample(deadline), 'host:' + name, 'TIMERS'))
        if self._host_queue and self._pending is None and self._unkey is None:
            _, command, argument = self._host_queue[0]
            if command != 'data' or (self._host_data_open()
                    and len(argument) <= self.native_capacity - self.ptc.arq.payload_ledger.pending):
                out.append(Event(self.sample, 'host:queue', 'HOST'))
        return tuple(sorted(out))

    @staticmethod
    def _deadline_sample(deadline):
        # First integer sample whose native float clock reaches the deadline.
        sample = math.ceil(deadline * FS)
        while sample > 0 and (sample - 1) / FS >= deadline:
            sample -= 1
        while sample / FS < deadline:
            sample += 1
        return sample

    def next_event_sample(self):
        events = self.events()
        return max(self.sample, events[0].sample) if events else None

    def flow(self):
        arq = self.ptc.arq
        ledger = arq.payload_ledger
        packet = arq._inflight
        return Flow(sum(len(arg) for _, command, arg in self._host_queue if command == 'data'),
            ledger.pending, max(0, self.native_capacity - ledger.pending), len(arq._outbuf),
            0 if packet is None else len(packet.payload), ledger.accepted, ledger.confirmed)

    def _host_data_open(self):
        # Rule 3's source ownership survives an owed goodbye: free storage
        # grants no native admission. No stock host-reservation tape applies.
        arq = self.ptc.arq
        return arq.state == State.CONNECTED and not arq._qrt_pending and not arq._entry_p1_close
