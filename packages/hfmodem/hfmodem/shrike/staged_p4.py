# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Sample-clock P4 entry, turn ownership, and native PCM admission."""
from dataclasses import replace

from . import p4robusttx, p4waveforms, p4rx, p4sf8rx, p4robustlongtx, spec
from .arq import ISS, IRS, State as ArqState, REFUSED
from .p4host import P4Host, P4Outbox, readable_source
from .p4receiver import P4Receiver, Emission, Role, Expect, Clock, MAX_ERROR, NO_DECODE_REASON
from .p4turn import P4Turn, Proposal, Kind, State, empty_turn
from .staged_runtime import StagedPactorRuntime, Event, FS

RESPONSE_LATE_S = .130


class _Receiver(P4Receiver):
    def _sf8_long(self, audio, origin, *, work=None):
        result = super()._sf8_long(audio, origin, work=work)
        if result is not None or self.clock is None:
            return result
        at = self.clock.next_due
        if origin + len(audio) < at + round(p4robustlongtx.EMISSION_S[4] * self.fs):
            return None
        begin = at - origin - round(.1 * self.fs)
        if begin < 0:
            return None
        # The native finite pulse ends before the live RF-tail presence guard.
        # Require the complete field's symbol support and CRC on this clock.
        z = p4rx.audio_to_baseband(audio[begin:], self.fs)
        try:
            observed = self._place_sf8(z, self.clock.cfo_hz, 696)
        except ValueError:
            return None
        if observed.coherence < .4 or not self._sf8_present(observed, observed):
            return None
        decoded = p4sf8rx.decode_symbols(observed.symbols)
        if decoded is None or decoded.frame is None:
            return None
        from .p4observation import Observation
        return Observation(Kind.LONG, self.fs, origin, at-origin, at,
            p4robustlongtx.EMISSION_S[4], self.clock.cfo_hz, observed.coherence,
            frame=decoded.frame, placed=True, sf8=True, speedlevel='SL4-long',
            form='robust-long/SL4')


class _Outbox(P4Outbox):
    def __init__(self, owner):
        super().__init__(owner.ptc.arq)
        self.owner = owner

    def transfer(self, n=31):
        if not self.inflight:
            self.owner._round_demand += n
            self.owner.native_round_demand = max(self.owner.native_round_demand,
                                                self.owner._round_demand)
        return super().transfer(n)


class GatewayTurn(P4Turn):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, role='irs', **kwargs)
        self.opened = False

    def observe(self, reg, *, now=None):
        obs = reg.observation
        if (not self.opened and obs.kind == Kind.SHORT and obs.value == 38
                and not obs.provisional and not obs.weak):
            # k0003 1456.911: the called station opens with a c0 body.
            self.opened = True
            self._begin_data_turn(self.answer_at(obs.stream_sample, obs.kind))
            if self._next.kind != Kind.BODY:
                self._body(self.answer_at(obs.stream_sample, obs.kind), 0, State.ISS_DATA)
                self._data_packet = self._next
            self._callee_body = True
            return
        super().observe(reg, now=now)

    def _accepted_answer(self, obs, pending, *, checked=False):
        last = self.last
        if (obs.kind == Kind.BODY and not obs.provisional and not obs.weak
                and not obs.unexpected and last is not None and last.kind == Kind.NORMAL
                and last.status & 0x60 == 0x40
                and pending.get('responds_to') == last.stream_sample
                and (empty_turn(obs.frame.status, obs.frame.data)
                     or obs.frame.status.protocol == 0 and readable_source(obs.frame.status, obs.frame.data))):
            # An empty reply takes our normal offer too; countering it with
            # another body leaves both endpoints trying to give back the turn.
            pending['offer_request'] = True
        answer = super()._accepted_answer(obs, pending, checked=checked)
        if obs.frame.status.protocol == 1:
            # Row 48: the close body draws X27 independently of the data register.
            return Proposal(Kind.WORD, self.answer_at(obs.stream_sample, Kind.BODY),
                            word='X27', state=State.IRS_CLOSE,
                            ack_identity=(obs.frame.status.byte, obs.frame.data))
        if answer is None and pending.get('offer_request'):
            # Rows 22/26: an empty request to a normal offer draws V27.
            return Proposal(Kind.WORD, self.answer_at(obs.stream_sample, Kind.BODY),
                            word='V27', state=State.IRS_ANSWER,
                            purpose='peer-grant', current_slot=obs.stream_sample)
        return answer

    def _break_in(self, due, *, peer_raster=True):
        if self.app_done and not self._bytes_waiting() and not self._invited():
            # Row 47: a closing receiver sends the close body in the answer slot.
            self._body(due, 0x20, State.ISS_CLOSE)
            self._next = replace(self._next, purpose='close-request')
            return
        return super()._break_in(due, peer_raster=peer_raster)

    def _take_breakin_turn(self, reg, now):
        if self.app_done and not self._bytes_waiting():
            # Row 50: a closing requester follows its grant with v29, then v37.
            due = self._turn_raster(now)
            self._body(due, 0x20, State.ISS_CLOSE)
            self._next = Proposal(Kind.SHORT, due, value=29, state=State.ISS_CLOSE)
            return
        return super()._take_breakin_turn(reg, now)

    def keyed(self, at=None):
        p = super().keyed(at)
        if p.kind == Kind.SHORT and p.value == 29 and p.state == State.ISS_CLOSE:
            self._next = Proposal(Kind.SHORT, p.stream_sample + round(self.timing.cycle_s * self.fs),
                                  value=37, state=State.ISS_CLOSE)
        return p


def waveform_label(p):
    if p.kind == Kind.WORD:
        return f'P4 {p.word}'
    if p.kind == Kind.SHORT:
        return f'P4 ROBUST SHORT v{p.value}/{p.header}'
    if p.kind == Kind.CHIRP:
        return 'P4 SL1 CHIRP'
    if p.kind == Kind.LONG:
        return f'P4 SL{p.level} LONG'
    if p.kind == Kind.NORMAL:
        return 'P4 SL5 SHORT'
    return 'P4 BODY'


class StagedP4Runtime(StagedPactorRuntime):
    def __init__(self, *, level=4, **kwargs):
        self.p4 = None
        self._p4_requested = False
        self._p4_due = None
        self._p4_keyed = None
        self._p4_events = 0
        self._p4_late_clocks = []
        self._closing = False
        super().__init__(level=1, **kwargs)
        self.ptc._command('MYLEVEL 4')
        self.tx.p1_status_bits45 = 2
        self.ptc.p4_callee = self.ptc.p1_stall_shorts = self.ptc.p4_after_first_ack = True
        self.ptc.p1_grant_only = True
        self.native_round_demand = 0
        self._round_demand = 0
        self.p4rx = _Receiver(FS, admitted=True, chirp=True, breakin=True,
                              response_late_s=RESPONSE_LATE_S)
        self.p4rx.enable_hold()

    def _enter_p4(self, caller, opening=None):
        timing = self.p4rx.enter_link(self.ptc.arq.cycle_s, caller)
        self.p4rx.max_error = self.ptc.arq.cfg.host_error_limit or MAX_ERROR
        self._p4_untracked_due = self.sample + round(timing.cycle_s*FS)
        self.ptc.protocol = spec.Protocol.PACTOR4
        self.ptc.arq._settle_inflight()
        self.tx.raster = self.tx.boundary = None
        self.tx.listening = self.tx.breakin_due = False
        self._tick_due = self._upgrade_due = None
        self.ptc.busy_until = self.ptc.wait_until = None
        options = dict(timing=timing, data='long', normal_long=True, speed_ladder=True,
                       breakin='stock', wall_clock=self.clock,
                       # Sample time charges rig settle, with no live render reserve.
                       managed_application=True, prekey_lead=self.settle / FS,
                       response_late_s=RESPONSE_LATE_S)
        machine = P4Turn if caller else GatewayTurn
        self.p4 = machine(_Outbox(self), P4Host(self.ptc), **options)
        self._p4_cache = p4waveforms.Waveforms('stock', self.ptc.arq)
        for word in ('X27', 'V27', 'T27', 'U27', 'Y27', 'Z27', 'W27'):
            self._p4_cache[p4waveforms.cache_key(Kind.WORD, word=word)] = (
                p4robusttx.robust_word(word, word_render='stock'))
        if caller:
            at = self.sample + round(.1 * FS)
            if self.tx.tx_audio_start is not None:
                at = self.tx.tx_audio_start + round(timing.cycle_s * FS)
            at = max(at, self.sample + self.settle)
            self.p4._opening = True
            self.p4.ladder = (7, 38)
            self.p4.start(at)
            self._rx_due = None
            self._p4_drive()
        elif opening is not None:
            self._p4_observe([opening])
        else:
            self.p4rx.clock = Clock(Expect.PACKET, self._last_packet + round(timing.cycle_s * FS),
                                    self.p4rx._packet_after_word(), timing.cycle_s, 0.)
            self._p4_read_schedule()

    def _schedule(self):
        if self.p4 is not None:
            return
        super()._schedule()
        if self.ptc.p4_entry_due() and self._tick_due is not None:
            # Read a short before its answer slot, a repeated P1 packet at full length.
            self._rx_due = self.tx.boundary - self.tx.raster.answer_n + round(.840 * FS)
            self._tick_due = self.tx.boundary - self.settle

    def _decode(self):
        if self.p4 is None:
            if self.ptc.p4_entry_due() and self.sample < self._tick_due:
                onset = self.tx.boundary - self.tx.raster.answer_n
                self.p4rx.enter_link(self.ptc.arq.cycle_s, False)
                opening = self.p4rx.read_opening(self._buffer, self._origin, onset)
                if opening is None:
                    self._rx_due = self._tick_due
                else:
                    self.ptc.take_p4_entry()
                    self._enter_p4(False, opening)
                return
            super()._decode()
            if self._p4_requested and self._pending is None:
                self._enter_p4(True)
            return
        receiver, machine = self.p4rx, self.p4
        # Row 33: IBA c1's ACK admits the following c2 normal short.
        receiver.acked_counter = machine.acked_counter
        clock = receiver.clock
        if (clock is not None and clock.expects == Expect.PACKET
                and self.sample >= clock.next_due + round(3.230 * FS)):
            receiver.prepare_sf8(self._buffer, self._origin)
            receiver.prepare_long(self._buffer, self._origin)
        regs = []
        # As on air, confirmation behind our carrier still belongs to the old slot.
        for prior in self._p4_late_clocks:
            with receiver.scoped_clock(prior):
                word = receiver._word(self._buffer, self._origin, whole=True)
                if word is not None:
                    receiver._emit(word, regs, self._buffer, self._origin, whole=True)
            receiver.finish_cycle(prior.next_due)
        self._p4_late_clocks.clear()
        if receiver.clock is not None and receiver.clock.expects == Expect.WORD:
            regs += receiver.read_partial(self._buffer, self._origin, deadline=self.sample)
        if (clock is not None and clock.expects == Expect.PACKET
                and receiver._announced_short is not None):
            # Rows 4/35b: intervening copies keep the answer raster, but a
            # changed announcement or a real long still owns its receive span.
            for slot in range(3):
                onset = clock.next_due + round(slot * machine.timing.cycle_s * FS)
                if self.sample >= onset + round(.810 * FS):
                    regs += receiver.read_repeat_short(self._buffer, self._origin, onset=onset)
                    if receiver.clock is not clock:
                        break
        regs += receiver.read_window(self._buffer, self._origin, whole=True)
        self._p4_observe(regs)

    def _p4_observe(self, regs):
        machine = self.p4
        for reg in regs:
            self._observations.append(('p4-rx', reg.observation.kind,
                reg.observation.word, reg.observation.value,
                None if reg.observation.frame is None else reg.observation.frame.status.byte))
            machine.observe(reg, now=self.sample)
            pending = machine.pending.get(reg.observation.stream_sample)
            if pending is not None and pending.get('offer_request') and 'answer' not in pending:
                # Rows 22/26: an empty request also grants a normal idle offer.
                pending['answer'] = Proposal(Kind.WORD,
                    machine.answer_at(reg.observation.stream_sample, Kind.BODY), word='V27',
                    state=State.IRS_ANSWER, purpose='peer-grant',
                    current_slot=reg.observation.stream_sample)
        self._p4_read_schedule()
        self._p4_drive()

    def _p4_read_schedule(self):
        if self.p4.state == State.DOWN:
            self._rx_due = None
            return
        clock = self.p4rx.clock
        if clock is None:
            self._rx_due = self.sample + 4800
            return
        onset = clock.next_due
        # A delayed answer can have its first twenty symbols just before our key.
        if clock.expects == Expect.WORD:
            path = self.p4.timing.path_s
            head = self.p4rx.pending_body
            if head is not None and head.stream_sample == onset:
                path = 0.
            stages = (.245 + path, .315 + path, .810 + path)
        else:
            stages = (.840, 3.230, 3.340)
        if clock.expects == Expect.PACKET and self.p4rx._announced_short is not None:
            stages = (.840, self.p4.timing.cycle_s + .840, 3.230, 3.340)
        if (clock.expects == Expect.PACKET and clock.cycle_s == self.p4.timing.cycle_s
                and not getattr(self.p4, 'opened', True)):
            # Until v38 the caller keys only shorts, one in each slot.
            stages = (.840,)
        self._rx_due = None
        for horizon in stages:
            at = onset + round(horizon * FS)
            if at > self.sample:
                self._rx_due = at
                break
        if self._rx_due is None:
            self.p4rx.finish_cycle(onset)
            clock.next_due += round(clock.cycle_s * FS)
            if self.p4rx.peer_lost():
                self.p4.link_down(NO_DECODE_REASON)
                return
            self._p4_read_schedule()
        if self._p4_late_clocks and self._pending is not None:
            self._rx_due = min(self._rx_due, self._pending[0].end_sample)

    def _p4_drive(self):
        machine = self.p4
        if machine is None:
            return
        if machine.state != State.DOWN and self.p4rx.peer_lost():
            machine.link_down(NO_DECODE_REASON)
        if machine.state == State.DOWN:
            a = self.ptc.arq
            a.goodbye_acked = machine.reason == 'close acknowledged'
            a.state = ArqState.DISCONNECTED
            self._rx_due = self._p4_due = None
            return
        if self._pending is not None:
            return
        cipher = self.ptc.arq.cipher
        if cipher is not None and cipher.error is not None:
            self._closing = True
            self.ptc.service_cipher()
            machine.cipher_failed(self.sample)
        owing = (machine._blocked_redue
                 or any(at not in machine._decided for at in machine.pending)
                 or machine._next is not None and (machine._next.kind == Kind.WORD
                     or machine._next.purpose == 'peer-grant'))
        if (self._closing and not owing and not machine.outbox.inflight
                and not machine.outbox.queued):
            if not machine.app_done:
                machine.finish_application(self.sample)
            elif (not machine._opening and machine.state in
                    (State.ISS_LADDER, State.ISS_HOLD, State.ISS_DATA, State.ISS_DATA_ACK)):
                # Rows 47–50: a granted close cannot enter another empty idle turn.
                machine._body(machine.next_raster(self.sample), 0x20, State.ISS_CLOSE)
                machine.state = State.ISS_CLOSE
        p = machine.decide(self.sample)
        if p is None and machine.last is not None:
            due = self._p4_next_slot()
            if self.sample >= due - machine.lead:
                machine.silence(self.sample, answer_due=due)
                p = machine.decide(self.sample)
                if p is None and machine.state == State.IRS_CLOSE:
                    # Without a word emission the packet clock still needs to advance.
                    self.p4rx.new_cycle(due)
                    self._p4_read_schedule()
        self._observations.extend(('p4', row) for row in machine.link_events[self._p4_events:])
        self._p4_events = len(machine.link_events)
        if machine.state == State.DOWN:
            a = self.ptc.arq
            a.goodbye_acked = machine.reason == 'close acknowledged'
            a.state = ArqState.DISCONNECTED
            self._rx_due = self._p4_due = None
            return
        if p is not None:
            # A late ladder head can still be a body across the prepared repeat.
            head = machine._ladder_head_onset
            if (machine.timing.path_s and machine.state == State.ISS_LADDER
                    and p.kind == Kind.SHORT and head is not None
                    and head < p.stream_sample < machine.answer_at(head, Kind.BODY)):
                p = machine._place_packet(p, machine.next_raster(self.sample))
            self._p4_due = max(self.sample, p.stream_sample - machine.lead)
            if self._p4_due > self.sample or self._unkey is not None:
                answer = self._p4_next_slot() - machine.lead
                if answer > self.sample:
                    self._p4_due = min(self._p4_due, answer)
                return
            key = p4waveforms.cache_key(p.kind, p.word, p.value, p.header,
                p.payload, p.status, p.repeat, p.chirp_slot, p.level)
            audio = p4waveforms.audio_for(self._p4_cache, key, FS, self.ptc)
            if audio is None and self.ptc.arq.cipher is not None and self.ptc.arq.cipher.error:
                machine.close_unsealed(self.sample)
                return self._p4_drive()
            if audio is None:
                raise RuntimeError('P4 permutation unavailable during link')
            self.tx.boundary = p.stream_sample
            self._submit(self.tx._keyed_audio(audio, whole=p.kind == Kind.CHIRP), waveform_label(p), 0)
            for old in tuple(self._p4_cache):
                if len(self._p4_cache) <= 16:
                    break
                if old != key and old[0] not in (Kind.WORD, Kind.SHORT):
                    del self._p4_cache[old]
            self._p4_due = None
        elif machine.last is not None:
            due = self._p4_next_slot()
            self._p4_due = max(self.sample + 1, due - machine.lead)

    def _p4_next_slot(self):
        clock = self.p4rx.clock
        long = clock is not None and clock.cycle_s == self.p4.timing.period(Kind.LONG)
        if self.p4.state == State.IRS_CLOSE and not long:
            return self.p4.next_raster(self.sample)
        if clock is not None and clock.expects == Expect.PACKET:
            due = self.p4.answer_at(clock.next_due, Kind.LONG if long else Kind.SHORT)
            cycle = round(clock.cycle_s * FS)
            floor = self.sample + self.p4.lead
            # The long read ends at 3.340 s, before its 3.425 s answer.
            # Advancing the read clock leaves that answer on the old raster.
            if (long and self.p4.state in (State.IRS_ANSWER, State.IRS_CLOSE)
                    and self.p4.last is not None and self.p4.last.stream_sample < clock.next_due - cycle
                    and floor <= due - cycle):
                due -= cycle
            # A missed slot advances by cycles, rather than polling every sample.
            due += max(0, -(-(floor - due) // cycle)) * cycle
        else:
            due = self.p4.next_raster(self.sample)
            if (due == self.sample + self.p4.lead and due == self.p4.idle_request_slot()
                    and self.p4.peer_watch is not None):
                # The WORD clock cannot see a long repeated under our request.
                phase = self.p4.peer_phase
                onset = due - (due - phase.onset) % phase.cycle
                answer = self.p4.answer_at(onset, phase.kind)
                if due < answer:
                    self.p4rx.sync_peer_watch(self.p4.peer_watch)
                    if self.p4rx.hear_peer_extent(self.p4rx.peer_watch, self._buffer, self._origin, onset):
                        due = answer
                    self.p4rx.sync_peer_watch(None, receiving=True)
        # Rule 1 / row 22: an owed answer follows the peer, not our ISS raster.
        pending = [self.p4.answer_at(at, row['body'].kind if row.get('body') else Kind.BODY)
                   for at, row in self.p4.pending.items() if at not in self.p4._decided
                   and (row.get('body') or row.get('word')) is not None]
        if self.p4._deferred is not None:
            pending.append(self.p4._deferred[1]['due'])
        return min([due] + [at for at in pending if at >= self.sample + self.p4.lead])

    def complete(self, sample, *, key_outcome='sent'):
        if (self.p4 is not None and self._pending is not None
                and sample == self._pending[0].key_sample
                and self._pending[3] is False and not self.p4.can_key(self.p4._next)):
            key_outcome = 'refused'
        ack = super().complete(sample, key_outcome=key_outcome)
        if self.p4 is not None and self._pending is not None:
            tx, _, _, keyed, _, _, _ = self._pending
            if sample == tx.key_sample and keyed and self._p4_keyed is not tx.token:
                self._p4_keyed = tx.token
                p = self.p4.keyed()
                # Row 34: a held answer preserves the receiver's role even
                # without a proposal transition; no stock staged-runtime tape.
                self.ptc.arq.role = IRS if self.p4.state.name.startswith('IRS') else ISS
                if p.word == 'T27':
                    self.p4rx.invalidate_long_phase()
                role = Role.IRS if p.kind == Kind.WORD and p.state != State.IRS_BREAKIN else Role.ISS
                prior = self.p4rx.clock
                if prior is not None and prior.expects == Expect.WORD:
                    self._p4_late_clocks.append(replace(prior))
                self.p4rx.note_emission(Emission(p.kind, role, p.stream_sample,
                    len(tx.pcm) / FS, packet_reply=p.kind in (Kind.BODY, Kind.NORMAL, Kind.LONG)
                    and p.state != State.ISS_CLOSE, word=p.word,
                    accepted_target=p.accepted_target, current_slot=p.current_slot,
                    current_slot_accepted=p.current_slot_accepted,
                    offers_turn=bool(p.status & 0x40)),
                    peer_request=p.current_slot if p.purpose == 'peer-grant' else None)
                if role == Role.ISS:
                    self.p4rx.clock.next_due = p.stream_sample + round(
                        self.p4.timing.peer_key(p.kind) * FS)
                self._p4_read_schedule()
        return ack

    def complete_tx(self, token, sample, outcome='sent'):
        if self.p4 is None:
            return super().complete_tx(token, sample, outcome)
        self._admit(sample, 'TX-COMPLETE')
        if self._pending is None or token is not self._pending[0].token:
            raise ValueError('unknown or consumed transmission token')
        tx, done, label, keyed, started, _, _ = self._pending
        if outcome not in ('sent', 'refused', 'cancelled'):
            raise ValueError('unknown completion outcome')
        if outcome == 'sent' and (sample != tx.end_sample or not keyed or not started):
            raise ValueError('successful completion requires admitted consumed end')
        if outcome == 'refused' and (keyed is not None or sample != tx.key_sample):
            raise ValueError('refusal requires a refused key admission')
        self._pending = None
        if keyed:
            if self.tail and outcome == 'sent':
                self._unkey = tx.unkey_sample
            else:
                self._observations.append(('key', False))
        if outcome == 'sent':
            self.tx.tx_audio_start, self.tx.tx_end = tx.start_sample, sample
        else:
            self.p4.refused(outcome, now=sample)
        done.resolve(None if outcome == 'sent' else REFUSED)
        self._observations.append(('tx', label, outcome))
        self._p4_drive()
        return self._ack('TX-COMPLETE')

    def timers(self, sample):
        if self.p4 is None:
            return super().timers(sample)
        self._admit(sample, 'TIMERS')
        self.ptc.service_host_output()
        if self.ptc.busy_until is not None and self.clock() >= self.ptc.busy_until:
            self.ptc.busy_until = None
        # A refused opening key has no emitted receive clock. As in Air's
        # untracked scan, local refusal cannot leave no-decode slots free.
        if self.p4rx.clock is None and self.p4.state != State.DOWN:
            cycle = round(self.p4.timing.cycle_s*FS)
            while self._p4_untracked_due <= sample:
                self.p4rx.finish_cycle(self._p4_untracked_due-cycle)
                self._p4_untracked_due += cycle
            self._p4_drive()
        if self._p4_due is not None and self._p4_due <= sample:
            self._p4_due = None
            self._p4_drive()
        return self._ack('TIMERS')

    def _dispatch_host(self):
        if self.p4 is None:
            return super()._dispatch_host()
        while self._host_queue and self._pending is None and self._unkey is None:
            _, command, arg = self._host_queue[0]
            if command == 'data' and (not self._host_data_open()
                    or len(arg) > self.native_capacity - self.ptc.arq.payload_ledger.pending):
                break
            seq, command, arg = self._host_queue.popleft()
            if command == 'data':
                accepted = self.ptc.arq.on_host_data(arg)
                self._observations.append(('admission', seq, accepted, len(arg)))
            elif command == 'close':
                self._closing = True
            elif command == 'abort':
                self.p4.link_down('host abort')
            elif command in ('over', 'breakin'):
                # Rule 6: the final packet offers; queued IRS bytes request it.
                pass
            else:
                raise ValueError('CHANNEL CONTACT ACTIVE')
            self._observations.append(('host', seq, command))
        self._p4_drive()

    def dispatch_host(self, sample):
        self._round_demand = 0
        return super().dispatch_host(sample)

    def events(self):
        events = super().events()
        if self.p4 is not None and self._p4_due is not None and self._pending is None:
            events += (Event(self._p4_due, 'p4:turn', 'TIMERS'),)
        if self.p4 is not None and self.p4.state != State.DOWN and self.p4rx.clock is None:
            events += (Event(self._p4_untracked_due, 'p4:loss', 'TIMERS'),)
        return tuple(sorted(events))

    def flow(self):
        flow = super().flow()
        if self.p4 is None:
            return flow
        return replace(flow, inflight_wire=len(self.ptc.arq._p4_lent))
