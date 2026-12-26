# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from copy import copy, deepcopy
from dataclasses import fields, is_dataclass
from functools import cache, partial

from .p4host import P4LateFrame, P4StreamFailure
from .p4observation import Kind, Observation, Registered, RegisteredObservation


class _QuietHost:
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


class _StagedHost:
    def _callback(self, name, *args):
        # Rule 3: source parsing may select a word before its key, but
        # external delivery belongs only to that keyed decision's journal.
        journal = self._delivery_journal if self._transaction else None
        identity = name, args
        if journal is not None and self._effect_cursor < len(journal['done']):
            if journal['done'][self._effect_cursor] != identity:
                raise P4StreamFailure('inconsistent retry of partially delivered P4 source')
        else:
            if self._admit is not None and not self._admit():
                raise P4LateFrame
            if journal is not None:
                journal['done'].append(identity)
        if journal is not None:
            self._effect_cursor += 1
        self._slot_callbacks.append(identity)


@cache
def _staged_host(cls):
    return type('_StagedSource', (_StagedHost, cls), {})


class _Effects:
    def __init__(self, target, preview, journal, *, source=False):
        self.__dict__.update(target=target, preview=preview, journal=journal, source=source)

    def __getattr__(self, name):
        value = getattr(self.preview, name)
        if not callable(value) or name.startswith('_') or name == 'admission':
            return value

        def stage(*args, **kwargs):
            first = len(self.preview._slot_callbacks) if self.source else 0
            try:
                result = value(*args, **kwargs)
            except P4StreamFailure:
                if self.source:
                    # A receive gap is terminal source state even when no
                    # payload can be delivered by this keyed answer.
                    self.journal.append(partial(setattr, self.target, 'failure',
                                                self.preview.failure))
                raise
            if self.source:
                state = deepcopy({k: v for k, v in vars(self.preview).items()
                    if k not in ('host', '_admit', '_delivery_journal', '_transaction', '_effect_cursor')
                    and not k.startswith('_slot_')})
                callbacks = tuple(self.preview._slot_callbacks[first:])
                token = (('accept', args[0].status.byte, args[0].data) if name == 'accept'
                         else ('cancel', args[0]) if name == 'cancel'
                         else ('end-epoch', args[0]) if name == 'end_epoch' else None)
                self.journal.append(partial(_commit_source, self.target, state, callbacks, token))
            else:
                if name == 'transfer':
                    self.journal.append(partial(_transfer, self.target, result))
                elif name != 'ahead':
                    self.journal.append(partial(getattr(self.target, name), *args, **kwargs))
            return result
        return stage

    def __setattr__(self, name, value):
        setattr(self.preview, name, value)


def _commit_source(target, state, callbacks, token):
    def apply():
        for name, args in callbacks:
            target._callback(name, *args)
        vars(target).update(state)
    # Rule 3: publication already admitted this parse. The actual key owns
    # commit after its read budget; the live journal still owns callback identity.
    admit = (lambda: True) if target._delivery_journal is not None else None
    return target._guarded(token, apply, admit=admit) if token is not None else apply()


def _transfer(outbox, field):
    # Rule 3: host writes after publication belong behind the keyed field,
    # never to a larger loan than the waveform actually carries.
    if field:
        if outbox.transfer(len(field)) != field:
            raise RuntimeError('published P4 source changed before key')
    elif not outbox.queued:
        outbox.transfer()


class SlotDecision:
    def __init__(self, turn, slot, now, peer_present):
        self.slot = slot
        self.observations = []
        self.accepted = 0
        self.peer_present = peer_present
        self.view, self.effects = self.fork(turn)
        if self.view.armed_repeat() == slot:
            # Rows 2/7/34: an armed sender's fallback is its owned repeat,
            # before silence policy can choose a different idle/turn action.
            if self.view._opening_wait:
                self.view._repeat_opening(now)
            elif (self.view._data_ahead is None
                  or self.view._next is not self.view._data_ahead.proposal):
                # Row 14: a first BODY's unread fallback retains the v13
                # policy before a checked answer replaces it.
                self.view._repeat(silent=self.view._shorts_follow('V27'))
        self.proposal = self.select(self.view, now)

    @staticmethod
    def fork(turn):
        from .p4turn import GrantReceiveOrigin, Proposal
        journal = []
        arq = copy(turn.outbox.arq)
        # Rule 3: speculative loans cannot call a live lender's hooks.
        for name in ('lend_bytes', 'settle_bytes', 'return_bytes'):
            vars(arq).pop(name, None)
        arq._outbuf = bytearray(arq._outbuf)
        arq.payload_ledger = deepcopy(arq.payload_ledger)
        arq.io = _QuietHost()
        outbox = copy(turn.outbox)
        outbox.arq = arq
        adapter = deepcopy(turn.adapter, {id(turn.adapter.host): _QuietHost()}
                           if turn.adapter.host is not None else {})
        adapter.__class__ = _staged_host(type(adapter))
        adapter._slot_callbacks = []
        view = copy(turn)
        memo, seen = {id(turn.timing): turn.timing}, set()

        def evidence(value):
            if id(value) in seen:
                return
            seen.add(id(value))
            # Rule 3: response/receive authority refers to the actual
            # registry and keyed proposal, across a staged decision too.
            if (isinstance(value, (Observation, RegisteredObservation, GrantReceiveOrigin))
                    or isinstance(value, Proposal) and value.control_run is None):
                memo[id(value)] = value
            elif isinstance(value, dict):
                for item in value.values():
                    evidence(item)
            elif isinstance(value, (tuple, list, set)):
                for item in value:
                    evidence(item)
            elif is_dataclass(value):
                for field in fields(value):
                    evidence(getattr(value, field.name))

        for name, value in vars(turn).items():
            if name not in ('outbox', 'adapter', '_slot_decision'):
                evidence(value)
        view.__dict__ = deepcopy({k: v for k, v in vars(turn).items()
                                 if k not in ('outbox', 'adapter', '_slot_decision')}, memo)
        view._slot_decision = None
        view._slot_backlog = []
        view.outbox = _Effects(turn.outbox, outbox, journal)
        view.adapter = _Effects(turn.adapter, adapter, journal, source=True)
        return view, journal

    def select(self, view, now, *, answer=None):
        lead = view.lead
        # Rule 1: the physical slot survives the planning reserve;
        # admission owns this publication.
        view.lead = max(0, (self.slot if answer is None else answer)-now)
        try:
            options = dict(peer_present=True) if self.peer_present else {}
            proposal = view.decide(now, **options)
            if proposal is None:
                view.silence(now, answer_due=self.slot, peer_present=self.peer_present)
                proposal = view.decide(now, **options)
            if (proposal is not None and view._late_rung_exit is not None
                    and proposal.stream_sample == self.slot):
                # Row 4, VE3KPG 12-12 19:39Z: a completed U27 keeps the
                # announced form's still-admissible key, even after planning.
                moved = view.owed(proposal, self.slot)
                if moved is not None:
                    view._next = proposal = moved
            if proposal is not None and proposal.stream_sample != self.slot:
                if abs(proposal.stream_sample-self.slot) > round(.035*view.fs):
                    # Rule 1 / row 4: a rolled v60 or its announced long
                    # still owns this admissible slot (VE3KPG 12-12 19:39Z).
                    moved = view.owed(proposal, self.slot)
                    if moved is not None:
                        # Rule 1: a retained opening cannot acquire another
                        # phase (WS8EOC 12-12 21:11Z's unread Y27 crossing).
                        cycle = round(view.timing.period(view.last.kind)*view.fs)
                        gap = self.slot-view.last.stream_sample
                        if abs(gap-round(gap/cycle)*cycle) > round(.035*view.fs):
                            return None
                        view._next = proposal = moved
                # Rule 1 / row 28: a placed onset may refine within the
                # existing answer tolerance; no full raster cycle can roll.
                if abs(proposal.stream_sample-self.slot) > round(.035*view.fs):
                    return None
            return proposal
        finally:
            view.lead = lead

    def replacement(self, turn, now):
        from .p4turn import State
        view, effects = self.fork(turn)
        lead = view.lead
        answer = None
        for reg, completed in self.observations:
            obs = reg.observation
            receiver_run = (view.state == State.IRS_ANSWER and view.last is not None
                and view.last.kind == Kind.WORD and view.last.word != 'Y27'
                and obs.kind == Kind.WORD and obs.word == 'V27')
            # Row 46 / K5RAV 22:27Z: a receiver run retains the bundle's
            # planning cutoff; admission cannot take its held word's slot.
            view.lead = lead if receiver_run else min(lead, max(0, self.slot-completed))
            view.observe(reg, now=completed)
            if (obs.kind in (Kind.SHORT, Kind.NORMAL, Kind.BODY, Kind.LONG, Kind.CHIRP)
                    and not obs.provisional and not obs.weak and not obs.unexpected
                    and reg.outcome not in (Registered.EXPIRED, Registered.CONTRADICTED)
                    and (obs.frame is not None or obs.value is not None)):
                measured = obs.stream_sample+round(view.t[obs.kind]*view.fs)
                if abs(measured-self.slot) <= round(.035*view.fs):
                    # Rule 1 / row 28: WS8EOC 00:21Z's FS Y long completes
                    # two samples beyond its prefix's answer coordinate.
                    answer = measured
        view.lead = lead
        if view._standing_ask is not None and now+lead > self.slot:
            if self.proposal.kind == Kind.WORD and self.proposal.state == State.IRS_ANSWER:
                view._next = self.proposal
                return view, effects, self.proposal
            return view, effects, None
        proposal = self.select(view, now, answer=answer)
        return view, effects, proposal

    def commit(self, turn):
        # Rule 3 / rows 13-14: source/ACK effects belong to the keyed
        # decision; P4Host retains its external-delivery journal authority.
        for effect in self.effects:
            effect()
        outbox, adapter = turn.outbox, turn.adapter
        turn.__dict__ = {k: v for k, v in vars(self.view).items()
                        if k not in ('outbox', 'adapter', '_slot_decision')}
        turn._slot_decision = None
        turn.outbox, turn.adapter = outbox, adapter
        turn._next = self.proposal
