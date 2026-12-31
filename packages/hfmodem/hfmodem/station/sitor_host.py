# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""SITOR-A as one of the station's modes: a line-command host over the ARQ link.

It speaks the few commands and reports the console's chat and BBS use with every modem.
A SITOR call carries letters and not who is calling, and one end at a time has the
traffic, so the host asks callers for their callsigns and works the turns.
"""
import re
import time
import unicodedata

import numpy as np

from hfmodem.core.spelling import SPELLED
from hfmodem.lanner import ita2, sitor
from hfmodem.lanner.identity import Identity

ON = ('ON', 'TRUE', 'CQ')
CALL = re.compile(r'(?<![A-Z0-9/])(?:[A-Z0-9]{1,4}/)?'
                  r'(?:[A-Z]{1,2}|[A-Z][0-9]|[0-9][A-Z]{1,2})[0-9]{1,2}[A-Z]{1,4}'
                  r'(?:/[A-Z0-9]{1,4}){0,2}(?![A-Z0-9/])')
SLOW = 'THIS LINK CARRIES ABOUT 6 CHARACTERS A SECOND.'
#: How long the other end may sit idle with the traffic before we take it for text of ours:
#: between lines, and inside one.
IDLE_S, IDLE_IN_LINE_S = 1.5, 12.
#: Our text is over, and the traffic the other end's, when nothing has followed it for this long.
OVER_S = 1.5
#: How long a caller has to say who it is before its answerback is asked for, and that has to
#: come; then how long somebody has to type it, each of so many times.
NAME_S, TYPE_S, QUESTIONS = 6., 45., 3

_TELEX = str.maketrans({
    '"': "'", '`': "'", '^': "'", '[': '(', ']': ')', '{': '(', '}': ')', '<': '(', '>': ')', ';': ',', '!': '.',
    '_': '-', '~': '-', '|': '/', '\\': '/', '*': 'X', '&': '+', '@': '(AT)', '#': 'NO.', '%': ' PCT', '$': 'USD '})


def telex(text):
    """`text` in the telex alphabet, one LF to a line, without blank lines or `>` prompts."""
    text = re.sub(r'\r\n?', '\n', text)
    text = re.sub(r'(?m)[ \t]*>[ \t]*$', '', text).translate(SPELLED).translate(_TELEX)
    text = unicodedata.normalize('NFKD', text).upper()
    text = ''.join(c for c in text if not unicodedata.combining(c))
    text = ''.join(c if c == '\n' or not ita2.Encoder('itu').feed(c)[1] else '-' if c.isprintable() else ''
                   for c in text)
    text = re.sub(r' {2,}', ' ', re.sub(r'\n(?: *\n)+', '\n', text))
    return re.sub(r'\+(?=\?)', '+ ', text)


class Collective:
    """Read complete SITOR-B lines on the shared capture, off the ARQ thread."""

    def __init__(self, receive):
        self.receive = receive
        self.cursor = None

    def __call__(self, at, samples, gap):
        rate = sitor.FS
        if gap or self.cursor is None:
            self.cursor = sitor.Resume()
            self.audio = np.empty(0, np.float32)
            self.next = at + rate
            self.done = 0
        end = at + len(samples)
        self.audio = np.concatenate((self.audio, samples))
        if end < self.next:
            return
        sitor.transmissions(self.audio, origin=end - len(self.audio), resume=self.cursor, final=False)
        self.next = end + rate
        self.audio = self.audio[-7 * rate:]
        while self.done < len(self.cursor.texts) - int(self.cursor.locked):
            _, text = self.cursor.texts[self.done]
            self.done += 1
            self.receive(text.strip())
        if self.done >= 64 and not self.cursor.locked:
            self.cursor = None


class SitorHost:
    def __init__(self, modem, emit, *, say=print, clock=time.monotonic):
        self.modem, self.link, self.emit, self.say, self.clock = modem, modem.link, emit, say, clock
        self.call = ''
        self._mine, self._answerback = tuple(self.link.own), self.link.answerback
        self._reset()
        # The chat ends a quiet contact itself.
        self.link.quiet_cycles = 0
        self.modem.modem.answering = False
        modem.observer, modem.turn = self, self.turn

    def _reset(self):
        self._peer = None                       # their callsign, once known
        self._lost = None                       # who was here before somebody called back without a name
        self._held = ''                         # and the text for them
        self._ours = self._up = self._down = False
        self._began = self._asked = 0
        self._heard, self._early = '', []       # a line not yet ended, and those before we knew the peer
        self._idle = None                       # since when the other end has had nothing to send
        self._wrote = None                      # when our last text still without its `over` was queued
        self._naming = self._named_last = False
        self._after = 0                         # characters queued behind our callsign
        self._written = self._delivered = 0
        self._shown = (0, 0.)
        self._closing = False

    def ptt(self, on):
        self.emit('line', 'PTT ON' if on else 'PTT OFF')

    # Everything from here on runs on the modem's thread.

    def event(self, ev):
        now = self.clock()
        if ev.kind == 'LINKED':
            if self._down:
                self._gone()
            self._reset()
            self._began = now
            if self.link.caller:
                self._connected(self._called)
        elif ev.kind == 'RESUMED':
            if self.link.caller:
                self._name()                    # the other end can't tell who has called back
            elif self.link.peer is None:
                self._doubt(ev.text)
        elif ev.kind == 'TEXT':
            self._idle = None
            self._text(ev.text)
        elif ev.kind == 'IDLE':
            self._idle = self._idle or now
        elif ev.kind == 'SENDING':
            self._idle = None
            self._line()
        elif ev.kind == 'DELIVERED':
            if self._naming:
                self._naming, self._named_last = False, True
                self.emit('line', 'IDENTIFIED')
            if self._written > self._delivered:
                self._delivered = self._written
                self.emit('delivered', self._delivered)
        elif ev.kind == 'TX_REFUSED':
            self.say(f'SITOR-A: a burst was not sent: {ev.text}')
        elif ev.kind == 'ENDED':
            self._line()
            self._down = True
            if ev.text not in ('ended', 'stopped', 'ended by the other station'):
                self.say(f'SITOR-A: {ev.text}')

    @property
    def receiving(self):
        """Whether text from the other end is on its way."""
        return self.link.state == self.link.RECEIVING and self._idle is None

    def turn(self):
        link, now = self.link, self.clock()
        if self._down and link.state != link.CLOSED:
            self._gone()
            return
        if link.state not in (link.SENDING, link.RECEIVING):
            return
        sending = link.state == link.SENDING
        if not self._up:
            self._who(now, sending)
        if link.waiting:
            idle = IDLE_IN_LINE_S if self._heard else IDLE_S
            if not sending and self._idle is not None and now - self._idle >= idle:
                link.take()
        elif sending and self._wrote is not None and now - self._wrote >= OVER_S and not self._closing:
            self._wrote = None
            link.over()
        shown, at = self._shown
        waiting = len(self._held) if self._lost else link.waiting
        if (self._up or self._lost) and waiting != shown and (not waiting or now - at >= 1):
            self._shown = waiting, now
            self.emit('line', f'BUFFER {waiting}')

    def _gone(self):
        named, told = self._named_last, self._ours or self._up or self._lost
        self._unsent()
        self._reset()
        if named:
            self.emit('line', 'IDENTIFIED')
        if told:
            self.emit('line', 'DISCONNECTED')

    def _doubt(self, unsent):
        """A call of four letters has restored the contact, and anybody can send those: hold
        everything for the station that was here until this one has given its callsign."""
        self._idle, self._asked = None, 0
        self._began = self._wrote = self.clock()
        if not (self._up or self._lost):
            return
        self._lost, self._up = self._peer, False
        self._held = unsent + self._held
        self.say(f'SITOR-A: the contact with {self._lost} broke off and a station called back; asking who it is')

    def _back(self, peer):
        """Whether ``peer``, who called back, is the station we lost."""
        if peer != self._lost:
            self.say(f'SITOR-A: {peer} called, not {self._lost}')
            self._unsent()
            self._lost, self._held = None, ''
            if self._named_last:
                self.emit('line', 'IDENTIFIED')
            self.emit('line', 'DISCONNECTED')
            return False
        self.say(f'SITOR-A: {peer} is back')
        if self._held:
            self.link.send(self._held)
        self._lost, self._held, self._up, self._wrote = None, '', True, self.clock()
        return True

    def _unsent(self):
        if self._held:
            self.say(f'SITOR-A: {len(self._held)} characters for {self._lost} were not sent')

    def _who(self, now, sending):
        """Learn who called: from what they send, their answerback, or by asking."""
        busy = self.link.waiting or not sending and self._idle is None
        if self._closing or busy or now - self._began < (NAME_S if self._asked < 2 else TYPE_S):
            return
        if not self._asked:
            self.link.who()
            self.link.take()
        elif self._asked <= QUESTIONS:
            self._send(f'DE {self.call}. YOUR CALLSIGN?\n')
        else:
            self.say('SITOR-A: a caller gave no callsign')
            self._end()
        self._asked += 1
        self._began = now

    def _connected(self, peer):
        self._peer, self._up = peer, True
        ours, theirs = (self.call, peer) if self.link.caller else (peer, self.call)
        self.emit('line', f'CONNECTED {ours} {theirs} 500')
        self._name('' if self.link.caller else SLOW)

    def _name(self, more=''):
        self._send(f'DE {self.call}. {more}\n' if more else f'DE {self.call}\n')
        self._naming, self._named_last, self._after = True, False, 0

    def _send(self, text):
        self.link.send(text)
        self._wrote = self.clock()

    def _forget(self):
        """Drop the text that waits, but not our callsign."""
        self._written = self._delivered
        text = self._held if self._lost else self.link.forget()
        kept = ''
        if self._naming:
            before, named, rest = text[:max(0, len(text) - self._after)].rpartition(f'DE {self.call}')
            kept = '\n' * bool(before) + named + rest
            self._after = 0
        if self._lost:
            self._held = kept
        elif kept:
            self.link.send(kept)

    def _text(self, text):
        *lines, self._heard = re.split(r'(\n|\+\?)', self._heard + text)
        for line, end in zip(lines[::2], lines[1::2]):
            # `+?` hands us the traffic, and ends the line it is on.
            if end == '\n' or line.strip():
                self._take_line(line)

    def _line(self):
        if self._heard.strip():
            self._take_line(self._heard)
        self._heard = ''

    def _take_line(self, line):
        if self._up:
            if line.strip() != f'DE {self._peer}':
                self.emit('data', line.encode('ascii') + b'\r')
            return
        calls = [call for call in CALL.findall(line) if call != self.call]
        named = re.search(rf'\bDE ({CALL.pattern})', line)
        named = named and named[1] != self.call and named[1]
        peer = named or (calls or [None])[0]
        more = re.sub(rf'(?<![A-Z0-9/])(?:DE|{peer}|{self.call})(?![A-Z0-9/])|[^A-Z0-9]', '', line)
        # A line of the contact we lost may well speak of some other station.
        if not peer or self._lost and more and not named:
            if line.strip():
                self._early.append(line)
            return
        early, self._early = self._early, []
        if more:
            early.append(line)
        if not (self._lost and self._back(peer)):
            self._connected(peer)
        for line in early:
            self.emit('data', line.encode('ascii') + b'\r')

    def _end(self):
        if self._closing:
            return
        self._closing = True
        self.link.close()

    # From other threads.

    def command(self, text):
        self.modem.post(lambda: self._answered(self._command, text))

    def write(self, data):
        self.modem.post(lambda: self._answered(self._write, bytes(data).decode('utf-8', 'replace')))

    def _answered(self, work, value):
        try:
            work(value)
        except ValueError as error:
            self.say(f'SITOR-A: {error}')
            self.emit('line', 'WRONG')

    def _write(self, text):
        size = len(text.encode())
        text = telex(text)
        if text and self.link.linked and not self._closing:
            self._written += size
            self._named_last = False
            self._after += len(text)
            if self._lost:
                self._held += text
            else:
                self._send(text)

    def _command(self, text):
        verb, _, value = text.partition(' ')
        link = self.link
        if verb == 'MYCALL':
            self.call = value.split()[0].upper()
            own = Identity.of(self.call)
            self.modem.modem.answer_to(dict.fromkeys((*self._mine, own)))
            link.answerback = self._answerback or f'\nDE {self.call}\n'
        elif verb == 'LISTEN':
            self.modem.modem.answering = value in ON
        elif verb == 'CONNECT':
            words = value.split()
            self._called = words[1]
            identity = Identity.parse(words[3]) if words[2:3] == ['VIA'] else Identity.of(self._called)
            self._reset()
            self.modem.call(identity)
            self._ours = True
        elif verb == 'DISCONNECT':
            if link.linked:
                self._end()
        elif verb == 'ABORT':
            link.drop()
        elif verb == 'CLEANTXBUFFER':
            self._forget()
            return self.emit('line', 'CLEANTXBUFFER OK')
        elif verb == 'VERSION':
            return self.emit('line', 'VERSION SITOR-A')
        elif verb != 'MYAUX':
            raise ValueError(f'SITOR-A has no command {verb}')
        self.emit('line', 'OK')
