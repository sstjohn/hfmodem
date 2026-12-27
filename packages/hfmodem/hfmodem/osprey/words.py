# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One line for the operator about each Mercury burst."""
from hfmodem.core.spelling import count, signal

from . import frames as f
from .profile import CONTROL, FAST_CONTROL, MODES, RATE


def speed(name):
    m = MODES[name]
    return signal(m.w, m.k/m.n, tones=m.w == 5)


def width(name):
    return f'{MODES[name].width} Hz'


def waveform(name):
    return f'{width(name)} {speed(name)}'


def seconds(name, parts=1):
    m = MODES[name]
    return f'{.3+parts*m.samples/RATE+(parts-1)*m.gap:.1f} s'


def controls(name, raw):
    return name in (CONTROL, FAST_CONTROL) or raw[0] == 7


def control(raw, ladder):
    return f.Control.read(raw if len(raw) == 14 else raw[1:15], ladder)


def disconnects(raw):
    return raw[:3] == bytes([0, 4, 0])


def asks(state, burst):
    """What a burst is, where it wants an answer."""
    if burst.pattern:
        return None
    raw = burst.payloads[0]
    if burst.seed:
        if not controls(burst.name, raw):
            return 'data'
        msg = control(raw, state.ladder)
        return 'poll' if msg.kind == 1 else 'request' if msg.count else None
    return 'disconnect' if disconnects(raw) else 'call'


def request(msg, ladder):
    return f'asks for {count(msg.count, "part")} of {speed(ladder[msg.rung])}' if msg.count else ''


def accepts(state):
    narrower = state.active and state.bandwidth < state.width
    return 'accepts the call'+(f' at {state.bandwidth} Hz, narrower than our {state.width}' if narrower else '')


def heard(name, what, db):
    return f'{what}, {waveform(name)}, {seconds(name)}, {db:.0f} dB SNR'


def tones(name, closing):
    """The short tone patterns that stand for a whole answer."""
    return f'answer, {width(name)} short tones: ' + ('confirms the close' if closing else
                                                      'carry on with new data at this speed')


def sent(state, burst):
    air = f'{burst.duration:.1f} s'
    if burst.pattern:
        return tones(burst.name, state.state == 'closing')
    raw, how = burst.payloads[0], waveform(burst.name)
    if state.state in ('calling', 'answering', 'cq'):
        what = {'calling': f'call {getattr(state, "target", "")}', 'answering': 'accepts the call', 'cq': 'CQ'}[state.state]
    elif not burst.seed:
        what = 'disconnect'
    elif controls(burst.name, raw):
        msg = control(raw, state.ladder)
        what = ('poll' if msg.kind == 1 else 'answer')
        says = ('asks what arrived' if msg.kind == 1 else request(msg, state.ladder)
                or ('nothing to send' if msg.kind == 2 else 'got it, asks for nothing'))
        return f'{what}, {how}, {air}' + (f': {says}' if says else '')
    else:
        return (f'data, {how}, {count(len(burst.payloads), "part")}, {air}'
                + (f', after an answer, {waveform(burst.control.name)}' if burst.control else ''))
    return f'{what}, {how}, {air}'


def report(state, msg, sent):
    """What the peer says of our signal, of our data and of what it wants next."""
    says = []
    if msg.snr is not None and msg.kind != 1:
        says.append(f'hears us at {msg.snr:.0f} dB SNR')
        if msg.kind != 2 and state.tx.next:
            says.append(f'{100*msg.loss/15:.0f}% lost')
    if sent:
        says.append(f'{count(state.tx.left, "byte")} still to arrive' if state.tx.left else 'has all we sent')
    says.append('asks what arrived' if msg.kind == 1 else request(msg, state.ladder))
    return ', '.join(filter(None, says))


class Reception:
    """The parts of one data burst, until its last is in or the turn is over."""

    def __init__(self):
        self.parts, self.name = set(), None

    def add(self, name, data, db, size):
        if not self.parts:
            self.name, self.size, self.said = name, 0, ''
        self.parts.add(data.following)
        self.db, self.size = db, self.size+size

    def take(self):
        if not self.parts:
            return
        of, got = max(self.parts)+1, len(self.parts)
        self.parts = set()
        return (f'data, {waveform(self.name)}, {count(of, "part")}, {seconds(self.name, of)}, {self.db:.0f} dB SNR'
                + (f', {got} of {of} parts read' if got < of else '')
                + (f', {count(self.size, "byte")}' if self.size else '')
                + (f': {self.said}' if self.said else ''))
