# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Mail rendezvous on a single 2G ALE controller, driven by its owner."""
from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass
import re
import secrets
from zlib import crc32

from . import words as W
from .history import CALL

WAITS = (30, 60)
JITTER_S = 20
AGREEMENT_S = 45
SERVICE = re.compile(r'WL|RP(?:/(?:[0-9]|1[0-5]))?')
OFFER = re.compile(r'MAIL (' + SERVICE.pattern + r') ([0-9A-F]{6}) ([1-9][0-9]{6,7}) '
                   r'((?:[A-Z0-9]+/[0-9]+|(?:[A-Z][0-9])+)(?: (?:[A-Z0-9]+/[0-9]+|(?:[A-Z][0-9])+))*)( HEARD\?)?')
MODES = dict(A='AETHER', B='BURST', D='DATA2G', H='PACKET', I='ION',
             M='MERCURY', N='MODEM73', O='OHF2800', P='PACTOR', R='RPR', S='SABIR', T='ARDOP', V='VARA')
WIDTHS = (200, 500, 1000, 1200, 2000, 2300, 2400, 2450, 2500, 2750)


SHORT = {'S0': 'SABIR/1500', 'O0': 'OHF2800/2800'}


def protocol(mode):
    return 'ardop' if mode == 'burst' else mode


def offer(service, token, dial, choices):
    head = f'MAIL {service} {token} {dial} '
    text = head + ' '.join(choices)
    if len(text) > 90:
        letters = {name: code for code, name in MODES.items()}
        compact = {pair: code for code, pair in SHORT.items()}
        pairs = []
        for pair in choices:
            name, width = pair.split('/')
            pairs.append(compact.get(pair) or letters[name] + str(WIDTHS.index(int(width))))
        text = head + ' '.join(''.join(pairs[i:i+4]) for i in range(0, len(pairs), 4))
    if len(text) > 90:
        raise ValueError('mail offer exceeds 90 characters')
    return text + ' HEARD?' if len(text) <= 83 else text


def expand(modes):
    for group in modes.split():
        if '/' in group:
            yield group
        else:
            for name, width in zip(group[::2], group[1::2]):
                if name + width in SHORT:
                    yield SHORT[name + width]
                elif name in MODES:
                    yield f'{MODES[name]}/{WIDTHS[int(width)]}'


def destination(call, service):
    _, _, ssid = service.partition('/')
    return f'{call}-{ssid}' if ssid and ssid != '0' else call


def slots(call, minutes, pilots):
    """Seconds past the hour, evenly spread through the available minutes."""
    result = {}
    for i, dial in enumerate(pilots):
        offset = int((i + crc32(call.encode('ascii')) / 2**32) * len(minutes) * 60 / len(pilots))
        result[dial] = minutes[offset // 60] * 60 + offset % 60
    return result


@dataclass(frozen=True)
class Window:
    dial: int
    pair: str
    until: float
    pilot: int


@dataclass(frozen=True)
class Move:
    peer: str
    dial: int
    mode: str
    width: int
    calling: bool
    service: str = ''

    @property
    def protocol(self):
        return protocol(self.mode)


class Gateway:
    """On the ALE owner thread. The station reports the subsequent link with connected/returned."""

    def __init__(self, ctl, history, channels, working, service, allowed, say=print, *,
                 rank=None, accepts=None, fits=None, default=None):
        self.ctl, self.history, self.channels = ctl, history, channels
        ctl.individual_only = True
        self.working, self.allowed, self.say = working, allowed, say
        self.services = (service,) if isinstance(service, str) else tuple(service)
        self.default = self.services[0] if len(self.services) == 1 else default
        self.accepts = accepts or self.services.__contains__
        self.rank, self.fits = rank, fits
        self.target = self.result = None
        self.attempt = None
        self.move = None
        self.window = None
        self._reset()

    def _reset(self):
        self.pending = self.offer = self.agreed = None
        self.confirmed = False
        self.deadline = float('inf')

    def reach(self, peer, service=None, *, window=None):
        """A scheduled visit gets one pilot, one working pair and a deadline."""
        future = Future()
        if service is None:
            service = self.default
        if not service or service.partition('/')[0] not in self.services or not SERVICE.fullmatch(service):
            future.set_exception(ConnectionError('choose an enabled mail service (WL or RP)'))
        elif not CALL.fullmatch(peer) or peer in self.ctl.me or peer in self.ctl.cfg.nets:
            future.set_exception(ConnectionError('expected another individual station callsign'))
        elif window and (window.dial not in self.working or window.pair not in
                         self._choices(peer, window.dial, service, True)):
            future.set_exception(ConnectionError('working channel refused'))
        elif self.target or self.move:
            future.set_exception(ConnectionError('gateway busy'))
        else:
            self.target, self.result, self.outbound = peer, future, service
            self.round, self.next_try, self.remaining = 0, 0, []
            self.jitter = True
            self.window = window
            self.work_index = self.working.index(window.dial) if window else 0
        return future

    def who_can_reach(self, peer):
        return self.history.who_can_reach(peer)

    def _finish(self, why):
        if self.result and not self.result.done():
            self.result.set_exception(ConnectionError(why))
        self.target = self.result = self.attempt = self.window = None

    def matches_target(self):
        return self.move.peer == self.target and self.move.service == self.outbound

    def connected(self, link):
        if self.matches_target() and not self.result.done():
            self.result.set_result(link)

    def _next_round(self, now, why, *, change=False):
        if self.window or self.round == len(WAITS):
            self._finish(why)
            return
        if change:
            self.work_index = (self.work_index + 1) % len(self.working)
        self.next_try = now + WAITS[self.round]
        self.jitter = True
        self.round += 1
        self.remaining = []

    def returned(self, why, now):
        if self.matches_target():
            if self.result.done():
                self._finish(why)
            else:
                self._next_round(now, why, change=True)
        self.move = None
        self._reset()
        self.say(f'{why}. Returning to scan')

    def _queue(self, text, now, leave=False):
        self.pending = now + 1, text, leave
        self.deadline = now + AGREEMENT_S

    def _choices(self, peer, dial, service, calling):
        if dial not in self.working:
            return ()
        return [pair for pair in self.allowed(dial)
                if not self.fits or self.fits(pair, peer, service, calling)]

    def _request(self, now, lqa):
        dial = self.working[self.work_index]
        self.service = self.outbound
        choices = self._choices(self.target, dial, self.service, True)
        if self.window:
            choices = [pair for pair in choices if pair == self.window.pair]
        if self.rank and lqa:
            choices = self.rank(choices, lqa)
        if not choices:
            self._next_round(now, 'no permitted working mode', change=True)
            self.ctl.hang_up(now)
            return
        token = secrets.token_hex(3).upper()
        text = offer(self.service, token, dial, choices)
        self.offer = token, dial, choices, text.endswith(' HEARD?')
        self._queue(text, now)

    def _text(self, peer, text, now, end):
        if len(text) > 90 or self.pending:
            return
        if self.offer:
            token, dial, choices, asked = self.offer
            if peer != self.target:
                return
            if end == W.TWAS:
                if text == f'NO {token}':
                    self._next_round(now, 'handover refused', change=True)
                    self._reset()
                return
            head, _, report = text.partition(' HEARD ')
            selected = head.split(' ')[-1]
            if (head != f'READY {token} {dial} {selected}' or selected not in choices
                    or selected not in self._choices(peer, dial, self.service, True)):
                return
            if asked and report:
                self.history.hints(peer, report)
            self.agreed = token, dial, selected
            self._queue(f'GO {token} {dial} {selected}', now, leave=True)
            return
        if self.agreed:
            token, dial, selected = self.agreed
            self.confirmed = (end == W.TWAS and text == f'GO {token} {dial} {selected}'
                              and selected in self._choices(peer, dial, self.service, False))
            return
        request = OFFER.fullmatch(text)
        if end != W.TIS or not request or not CALL.fullmatch(peer) or peer in self.ctl.me:
            return
        service, token, hz, modes, ask = request.groups()
        dial = int(hz)
        permitted = self._choices(peer, dial, service, False) if self.accepts(service) else ()
        selected = next((mode for mode in expand(modes) if mode in permitted), None)
        if not selected:
            self._queue(f'NO {token}', now, leave=True)
            return
        self.agreed = token, dial, selected
        self.service = service
        answer = f'READY {token} {dial} {selected}'
        if ask:
            answer += ' HEARD '
            answer += self.history.report([*self.ctl.me, peer], 90 - len(answer))
        self._queue(answer, now)

    def _move(self, peer, calling, now):
        _, dial, selected = self.agreed
        if selected in self._choices(peer, dial, self.service, calling):
            mode, width = selected.split('/')
            self.move = Move(peer, dial, mode.lower(), int(width), calling, self.service)
        elif calling:
            self._next_round(now, 'working channel refused', change=True)
        self._reset()

    def event(self, ev):
        now, peer = ev.t, ev.peer
        if ev.lqa and ev.channel >= 0 and peer not in self.ctl.me:
            self.history.note(peer, self.channels[ev.channel], ev.lqa,
                              worked=True if ev.kind == 'LINKED' else None)
        if ev.kind in ('CALL_FAILED', 'REJECTED') and self.attempt is not None and peer == self.target:
            self.history.note(peer, self.attempt, worked=False)
            self.attempt = None
            if not self.remaining:
                self._next_round(now, ev.text or 'call rejected')
        elif ev.kind == 'LINKED' and peer == self.target and self.attempt is not None:
            self.attempt = None
            self._request(now, ev.lqa)
        elif ev.kind == 'LINKED':
            self.deadline = min(self.deadline, now + AGREEMENT_S)
        elif ev.kind == 'AMD' and ev.in_link_end is not None and now < self.deadline:
            self._text(peer, ev.text, now, ev.in_link_end)
        elif ev.kind == 'LINK_ENDED':
            if self.offer:
                self._next_round(now, 'peer left before handover', change=True)
            elif self.agreed and self.confirmed and ev.text == 'by the far end':
                self._move(peer, False, now)
            self._reset()

    def tick(self, now, *, scanning=True):
        c = self.ctl
        if self.move or now < c._tx_end:
            return
        if self.window and now >= self.window.until and self.attempt is None:
            outbound = self.offer is not None
            self._finish('partner window closed')
            if outbound:
                self._reset()
                if c.state == c.LINKED:
                    c.hang_up(now)
                return
        if now >= self.deadline or (self.pending or self.agreed or self.offer) and len(c.linked) != 1:
            if self.offer:
                self._next_round(now, 'no mail agreement', change=True)
            self._reset()
            if c.state == c.LINKED:
                c.hang_up(now)
            return
        if self.pending and now >= self.pending[0] and c.state == c.LINKED:
            _, text, leave = self.pending
            self.pending = None
            peer, = c.linked
            self.say(f'AMD to {peer} {text}')
            if not c.order_wire(text, now, leave=leave):
                if self.offer:
                    self._next_round(now, c.refusal or 'AMD refused', change=True)
                self._reset()
                c.hang_up(now)
            elif leave:
                if self.offer:
                    self._move(peer, True, now)
                else:
                    self._reset()
            else:
                self.deadline = c._tx_end + AGREEMENT_S
        elif (scanning and self.target and self.attempt is None and c.state == c.AVAILABLE
              and now >= max(self.next_try, c._pause_until)):
            if self.jitter:
                self.jitter = False
                self.next_try = now + c._rng.uniform(0, JITTER_S)
                if now < self.next_try:
                    return
            if not self.remaining:
                self.remaining = self.history.rank(self.target, self.channels)
                if self.window:
                    self.remaining = [self.remaining[self.window.pilot % len(self.remaining)]]
            self.attempt = self.remaining.pop(0)
            self.say(f'Calling {self.target} on {self.attempt} Hz, round {self.round + 1}')
            c.call(self.target, now, channel=self.channels.index(self.attempt))
