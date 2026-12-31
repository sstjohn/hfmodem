# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import dataclass
from time import monotonic

import numpy as np

from . import p4breakin, p4breakintx, p4frame, p4host, p4rx, p4short, p4shorttx
from .p4observation import P4Timing
from .p4turn import short_counter


@dataclass
class Copy:
    onset: int
    offset: int
    cfo: float
    q: float
    llr: np.ndarray
    inline_q: float | None = None
    coherence: float = 0.


class BreakinHold:
    def __init__(self, fs, timing=P4Timing()):
        self.timing = timing
        self.fs = fs
        self.events = []
        self.epoch = 0
        self.unread = 0
        self.kind = "body"
        self.acked_counter = None
        self.announced = None
        self.now = monotonic
        self.decode_times = []
        self.quick_decode_times = []
        self.behind_decode_times = []
        self.behind_quick_decode_times = []
        self._behind = False
        self.reset()

    def reset(self, reason=None):
        if reason and self.members:
            self.events.append(dict(event='epoch closed', reason=reason, epoch=self.epoch))
        self._normal_results = {}
        self._normal_deferred = set()
        self._normal_refined = False
        self.members = []
        self.passed = None
        self.frame = self.codeword = self.work = None
        self.offset = 0
        self.last = None
        self.unread = 0
        self.epoch += 1

    def peer(self, obs):
        if obs.kind.value == 'short' and obs.value is not None and not obs.provisional:
            # The packet keyed after a robust short carries its counter, and
            # a run of taken shorts walks it past our last data ACK (VE3KPG-40
            # 12-19 00:13Z: v11 c3, then normal 0x43 against an ACKed c0).
            self.announced = short_counter(obs.value)
        kind = 'normal' if obs.kind.value == 'normal' else 'body'
        if (kind != self.kind or (obs.kind.value not in ('body', 'normal') and obs.word != 'Y27')):
            self.reset('peer kind')

    def _select(self, kind):
        if self.kind != kind:
            self.reset('peer kind')
            self.kind = kind

    def status_ok(self, frame, *, combined):
        status = frame.status
        c = self.acked_counter
        counters = {0, 1} if c is None else {0, c, (c + 1) % 4}
        if self.passed is not None:
            counters.add((self.passed + 1) % 4)
        if self.announced is not None:
            counters.add(self.announced)
        valid = status.counter in counters
        if combined:
            valid &= (p4host.readable_source(status, frame.data)
                      and (self.kind == 'normal' or status.protocol in (0, 1, 2)))
        return valid

    def _decode(self, scores):
        if self.kind == 'body':
            return p4breakin.decode_scores(scores)
        return self._decode_normal(scores, iterations=8)

    def _decode_normal(self, scores, *, iterations):
        frame, polarity = p4short.decode_scores(scores, iterations=iterations)
        self._normal_crc_valid = frame is not None
        if frame is not None and polarity != 1:
            self.events.append(dict(event='polarity-inverted', at=self.last))
            return None
        return frame

    def _codeword(self, frame):
        renderer = p4shorttx if self.kind == 'normal' else p4breakintx
        return renderer.coded_bits(p4frame.encode_field(frame.data, frame.status))

    def _accept(self, frame=None):
        if not self.members:
            return None
        if frame is None:
            frame = self._decode(sum(m.llr for m in self.members))
        if frame is None:
            return None
        if not self.status_ok(frame, combined=len(self.members) > 1):
            self.events.append(dict(event='status-rejected', status=frame.status.byte))
            return None
        codeword = self._codeword(frame)
        keep = [m for m in self.members if p4breakin.distance(m.llr, codeword) <= .40]
        if sum(m.q for m in keep) < .5 * sum(m.q for m in self.members):
            return None
        for member in self.members:
            if not any(member is m for m in keep):
                self.events.append(dict(event='member dropped', at=member.onset))
        self.members = keep
        return self._hold_frame(frame, codeword)

    def _hold_frame(self, frame, codeword):
        self.frame, self.codeword = frame, codeword
        self.announced = None
        self.events.append(dict(event='held', at=self.last, copies=len(self.members)))
        return frame

    def quick_body(self, head, z, start, matched):
        # A single CRC-checked copy can stand alone. On a miss leave
        # the combining history untouched for the full read.
        llr = p4breakin.body_scores(z, first_training_start=start, frequency_offset=head.cfo_hz,
                                    matched=matched)
        if llr is None:
            return None
        frame = p4breakin.decode_scores(llr, iterations=1)
        if frame is None or not self.status_ok(frame, combined=False):
            return None
        codeword = p4breakintx.coded_bits(p4frame.encode_field(frame.data, frame.status))
        if p4breakin.distance(llr, codeword) > .40:
            return None
        self.reset('valid single copy')
        self.kind = "body"
        self.last = head.stream_sample
        q = float(np.mean(abs(llr)))
        self.members = [Copy(self.last, 0, head.cfo_hz, q, llr, q)]
        return self._hold_frame(frame, codeword)

    def inline(self, audio, origin, head):
        self._select("body")
        at = head.stream_sample
        if self.last == at:
            return self.frame
        if self.last is not None:
            cycles = round((at - self.last) / (self.timing.cycle_s * self.fs))
            if cycles < 1 or abs(at - self.last - cycles * self.timing.cycle_s * self.fs) > .005 * self.fs:
                self.reset('off raster')
        if at < origin:
            return None
        lo = max(0, at-origin-round(.050*self.fs))
        hi = min(len(audio), at-origin+round(.820*self.fs))
        z = p4rx.audio_to_baseband(np.asarray(audio)[lo:hi], self.fs)
        nominal = round((at-origin-lo)*28800/self.fs) + 432*16
        offset = self.offset
        llr = p4breakin.body_scores(z, first_training_start=int(nominal + offset),
                                    frequency_offset=head.cfo_hz)
        self.last = at
        if llr is None:
            return None
        q = float(np.mean(abs(llr)))
        if self.frame is not None:
            apart = p4breakin.distance(llr, self.codeword)
            if apart > .45 and q >= np.median([m.q if m.inline_q is None else m.inline_q for m in self.members]):
                self.reset('different body')
                self.last = at
                self.members.append(Copy(at, offset, head.cfo_hz, q, llr, q))
                self.work = (z, nominal, head.cfo_hz, at)
                return None
            # Row 1: a peer that heard only the repeat of our word moves on. Two
            # short bodies share their padding, so the next one can sit well
            # inside the distance above; its own CRC names it.
            frame = p4breakin.decode_scores(llr) if apart > .10 else None
            if (frame is not None and frame != self.frame
                    and self.status_ok(frame, combined=False)):
                self.reset('different body')
                self.last = at
                self.members.append(Copy(at, offset, head.cfo_hz, q, llr, q))
                return self._accept(frame)
            self.events.append(dict(event='held-same', at=at))
            return self.frame
        self.members.append(Copy(at, offset, head.cfo_hz, q, llr, q))
        self.work = (z, nominal, head.cfo_hz, at)
        frame = self._accept()
        if frame is None and len(self.members) > 1:
            single = (p4breakin.body_scores(z, first_training_start=int(nominal),
                                           frequency_offset=head.cfo_hz) if offset else llr)
            frame = None if single is None else p4breakin.decode_scores(single)
            if frame is not None and not self.status_ok(frame, combined=False):
                self.events.append(dict(event='fallback status-rejected', status=frame.status.byte))
                return None
            if frame is not None:
                q = float(np.mean(abs(single)))
                self.members[-1] = Copy(at, 0, head.cfo_hz, q, single, q)
            if frame is not None:
                member, work = self.members[-1], self.work
                self.reset('valid single copy')
                self.last, self.work = at, work
                self.members = [member]
                frame = self._accept(frame)
        return frame

    # A refine runs behind our key, sharing the host with it, so its cost
    # overstates an in-time decode's (WS8EOC-40 12-12 14:28Z: 8-12 ms there
    # against 3.4-4.2 ms in time). It still bounds one. Without it the cold
    # allowance stood for the whole link: VE3KPG-40 12-19 15:39Z declined all
    # nine first copies on the 12 ms default with 4.7-10.2 ms in hand, while
    # its refines measured the pass at 1.9 ms.
    @property
    def decode_budget(self):
        times = self.decode_times or self.behind_decode_times
        if times:
            return float(np.percentile(times, 95))
        # Calibrate the cold full pass from the same trellis's one-pass cost.
        return (min(.055, 8*self.quick_decode_budget)
                if self.quick_decode_times or self.behind_quick_decode_times else .055)

    @property
    def quick_decode_budget(self):
        times = self.quick_decode_times or self.behind_quick_decode_times
        return float(np.percentile(times, 95)) if times else .012

    def normal(self, at, offset, cfo, coherence, scores, work, *, deadline=None, first=False, quick=False):
        self._select('normal')
        if first and self.members and self.last != at:
            # A sender marks every first copy A and every repeat B (117 of 117
            # decoded pairs on the 12-12 flights), so it has moved on from
            # whatever we hold, decoded or not. WS8EOC 12-09 15.9975 s: c2 on
            # A was taken for the held c1's repeat and never decoded. K4MSU-40
            # 12-12 19:35Z 21.012: c2 summed with undecoded c1 repeats failed
            # CRC where 19.762 + 21.012 alone decode.
            passed = self.passed if self.frame is None else self.frame.status.counter
            self.reset('first copy')
            self.passed = passed
        if self.last != at:
            if self.last is not None:
                cycles = round((at-self.last)/(self.timing.cycle_s*self.fs))
                if cycles < 1 or abs(at-self.last-cycles*self.timing.cycle_s*self.fs) > .005*self.fs:
                    self.reset('off raster')
            q = float(np.mean(abs(scores)))
            if self.frame is not None:
                if q >= np.median([m.q for m in self.members]) and p4breakin.distance(scores, self.codeword) > .45:
                    self.reset('different body')
                else:
                    self.last = at
                    self.events.append(dict(event='held-same', at=at))
                    return self.frame
            self.last = at
            self.members.append(Copy(at, offset, cfo, q, scores, q, coherence))
            self._normal_results.clear()
            self._normal_deferred.clear()
            self.work = work
            self._normal_refined = False
        if quick:
            return self._normal_decode(deadline, quick=True)
        return self._normal_decode(deadline)

    def _normal_decode(self, deadline=None, *, quick=False):
        if self.frame is not None or not self.members:
            return self.frame
        stages = (False, True) if len(self.members) > 1 else (False,)
        if (deadline is not None and len(self.members) > 1
                and deadline-self.now() < 2*self.decode_budget):
            # A header misread as B, or a CRC-failed copy of another packet,
            # poisons the sum; a copy that decodes alone keeps the allowance.
            stages = (True, False)
        for single in (stages[:1] if quick else stages):
            members = self.members[-1:] if single else self.members
            order = (1, 8)
            if deadline is not None:
                allowance = deadline-self.now()
                full = self.decode_budget
                if full <= allowance < full+self.quick_decode_budget:
                    order = (8, 1)
            for iterations in ((1,) if quick else order):
                event = None
                key = (iterations, tuple((m.onset, m.offset, m.cfo, m.llr.tobytes()) for m in members))
                if key not in self._normal_results:
                    start = self.now()
                    budget = self.quick_decode_budget if iterations == 1 else self.decode_budget
                    allowance = None if deadline is None else deadline-start
                    event = dict(event='normal-decode', at=self.last,
                        stage='single' if single else 'sum', copies=len(members), iterations=iterations,
                        allowance_ms=None if allowance is None else 1000*allowance,
                        budget_ms=1000*budget, elapsed_ms=0., crc_valid=None)
                    if allowance is not None and budget > allowance:
                        if key not in self._normal_deferred:
                            self.events.append(dict(event, reason='budget'))
                            self._normal_deferred.add(key)
                        continue
                    scores = sum(m.llr for m in members)
                    frame = (self._decode_normal(scores, iterations=1) if iterations == 1
                             else self._decode(scores))
                    elapsed = max(0., self.now()-start)
                    times = ((self.behind_quick_decode_times if iterations == 1
                              else self.behind_decode_times) if self._behind else
                             self.quick_decode_times if iterations == 1 else self.decode_times)
                    times.append(elapsed)
                    del times[:-32]
                    self._normal_results[key] = frame
                    event.update(elapsed_ms=1000*elapsed, crc_valid=self._normal_crc_valid,
                                 reason='CRC' if not self._normal_crc_valid else 'polarity')
                    self.events.append(event)
                frame = self._normal_results.get(key)
                if frame is None:
                    continue
                if not self.status_ok(frame, combined=len(members) > 1):
                    if event is not None:
                        event['reason'] = 'status'
                    self.events.append(dict(event='status-rejected', status=frame.status.byte))
                    continue
                if single:
                    self.members = members
                    self.events.append(dict(event='valid single copy', at=self.last))
                accepted = self._accept(frame)
                if event is not None:
                    event['reason'] = 'accepted' if accepted is not None else 'distance'
                if accepted is not None:
                    return accepted
        return None

    def partial(self, deadline):
        """Run the SL5 iterations that fit when the whole decode does not.

        On a slow host the whole decode can miss every answer allowance while
        a decodable copy usually passes CRC in a few iterations. Spending the
        allowance here, before unestablished level candidates, answers it in
        its own cycle; the refine still owns the whole decode.
        """
        if self.kind != 'normal' or self.frame is not None or not self.members:
            return self.frame
        identity = tuple((m.onset, m.offset, m.cfo, m.llr.tobytes()) for m in self.members)
        if any(key[1] == identity and key[0] >= 8 for key in self._normal_results):
            return None
        start = self.now()
        allowance = deadline-start
        budget = self.decode_budget
        iterations = (min(7, int(allowance // (budget/8))) if budget > 0 else
                      7 if allowance > 0 else 0)
        if iterations < 2 or any(key[1] == identity and key[0] >= iterations
                                 for key in self._normal_results):
            return None
        event = dict(event='normal-decode', at=self.last, stage='partial',
                     copies=len(self.members), iterations=iterations,
                     allowance_ms=1000*allowance, budget_ms=1000*self.decode_budget*iterations/8)
        frame = self._decode_normal(sum(m.llr for m in self.members), iterations=iterations)
        self._normal_results[(iterations, identity)] = frame
        event.update(elapsed_ms=1000*max(0., self.now()-start), crc_valid=self._normal_crc_valid,
                     reason='CRC' if not self._normal_crc_valid else 'polarity')
        self.events.append(event)
        if frame is None:
            return None
        if not self.status_ok(frame, combined=len(self.members) > 1):
            event['reason'] = 'status'
            self.events.append(dict(event='status-rejected', status=frame.status.byte))
            return None
        accepted = self._accept(frame)
        event['reason'] = 'accepted' if accepted is not None else 'distance'
        return accepted

    def refine(self, *, deadline=None):
        self._behind = True
        try:
            return self._refine(deadline)
        finally:
            self._behind = False

    def _refine(self, deadline):
        if self.kind == 'normal':
            deadline = self.now()+.250 if deadline is None else deadline
            frame = self._normal_decode(deadline)
            if frame is not None or self.work is None or self._normal_refined:
                return frame
            if self.now()+self.decode_budget+.010 > deadline:
                return None
            self._normal_refined = True
            z, nominal, cfo, at = self.work
            placed = p4short.place_short(z, nominal, cfo, offsets=np.arange(-48, 49, 2))
            if placed is None:
                return None
            coherence, start, refined = placed
            member = next((m for m in self.members if m.onset == at), None)
            if member is None or coherence <= member.coherence:
                return None
            result = p4short.short_scores(z, first_training_start=start,
                                          frequency_offset=refined, refine=0)
            if result is not None:
                member.offset, member.cfo, member.llr = start-nominal, refined, result[2]
                member.q, member.coherence = float(np.mean(abs(member.llr))), coherence
                return self._normal_decode(deadline)
            return None
        if self.work is None or self.frame is not None:
            return self.frame
        deadline = monotonic() + .250 if deadline is None else deadline
        z, nominal, cfo, at = self.work
        self.work = None
        result = p4breakin.search_scores(z, nominal, cfo, deadline=deadline)
        if result is None or monotonic() >= deadline:
            self.events.append(dict(event='search overrun', at=at))
            return None
        offset, q, llr = result
        member = next((m for m in self.members if m.onset == at), None)
        if member is None:
            return None
        old = member.offset, member.q, member.llr
        members, events = self.members.copy(), len(self.events)
        member.offset, member.q, member.llr = offset, q, llr
        frame = self._accept()
        if monotonic() >= deadline:
            member.offset, member.q, member.llr = old
            self.frame = self.codeword = None
            self.members = members
            del self.events[events:]
            self.events.append(dict(event='search overrun', at=at))
            return None
        self.offset = int(round(np.median([m.offset for m in self.members])))
        return frame
