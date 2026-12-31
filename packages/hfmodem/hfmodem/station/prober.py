# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Sabir channel probes on the station's listener: ask one station whether it hears us, and answer the same.

Reading a probe takes a quarter of a second of arithmetic, so it runs in a
process of its own at low priority, and only while no modem has a link. With
`recognize` off nothing is read or answered but the answer to a probe of ours.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import multiprocessing
import time

import numpy as np

from hfmodem.contact.chat_geometry import FORMS, TransmitForm
from hfmodem.contact.choose import names
from hfmodem.contact.vchat import HostError, base_call, khz
from hfmodem.core.audio import CARD_RATE_HZ, StreamLane
from hfmodem.core.childproc import end_with_owner, lower_priority
from hfmodem.core.mark import FOUND
from hfmodem.core.rig import RigError
from hfmodem.sabir import sounding
from hfmodem.sabir.arq import wire
from hfmodem.sabir.phy.modem import FS
from .arbiter import BurstInvalidated, Refused
from . import openings
from .listener import Burst

FORM = replace(FORMS['sabir-500'], name='Sabir probe')
#: How often the last few seconds are searched.
STEP_S = 1.0
WINDOW_S = sounding.DURATION_S + 2 * STEP_S
#: How long after a call an answer may begin. The first three seconds still hold the call itself,
#: so an answer that finds the frequency clear starts after those.
CLEAR_S = 5
#: From the end of a call until an answer must have been read.
ANSWER_S = CLEAR_S + sounding.DURATION_S + 2 * STEP_S
#: A probe with nothing after it is identified in CW this much later.
IDENT_S = 60
#: Answers given one station in a minute.
ANSWERS = 3
#: Failures of the reading process after which probes stay off.
FAILURES = 3
_FAILURES = (Refused, RigError, OSError, BurstInvalidated)


def _quietly():
    end_with_owner()
    lower_priority(19)


def _process():
    return ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn'), initializer=_quietly)


def _described(probe):
    """What a probe says, as its sender and its reader see it."""
    if probe.kind == wire.MOVE:
        modes = "/".join(names(probe.modems)).upper()
        there = f'to change to {modes}' if modes else 'to change modem'
        return f'asks {probe.destination} {there}', f'{probe.source} asks us {there}'
    if probe.kind == wire.ANSWER:
        return f'probe answer to {probe.destination}', f'probe answer from {probe.source}'
    return f'probe for {probe.destination}', f'probe from {probe.source}'


class Prober:
    answer_s = ANSWER_S

    def __init__(self, listener, mycall, *, modems, quiet, recognize=False, answering=lambda: True,
                 follows=lambda: False, gateway=None,
                 declines=lambda call, modes, dial_hz: 'no contact with it', met=lambda call, modems: None,
                 contacts=None, marks=(), marked=lambda call: None, say=print, clock=time.monotonic, reader=_process):
        self.listener, self.mycall, self.modems = listener, mycall, modems
        #: Whether no modem has a link or a call in progress.
        self.quiet, self.answering = quiet, answering
        #: Whether other stations' probes are read, and whether we change modem or dial when one asks.
        self.recognize, self.follows = recognize, follows
        self.gateway = gateway
        #: Why not to go to a dial that a station asks us to, or None.
        self.declines = declines
        #: The console's contacts: `silent` and `drop`, as in chat_roam.
        self.contacts = contacts
        #: Told each station that calls or answers with a probe, and the modems it runs.
        self.met, self.say, self.clock = met, say, clock
        self._start, self._reader, self._failures = reader, reader(), 0
        self._lane = listener.station.audio.subscribe(StreamLane(CARD_RATE_HZ), removable=True)
        self._audio, self._end, self._searched = np.zeros(0, np.float32), None, 0
        #: Where the audio since the last gap or our last transmission begins.
        self._unbroken = 0
        #: The last of our transmissions left out of the audio, by its number.
        self._last_ours = 0
        #: The modes whose openings are looked at for the mark, who is told of one, and the look going on:
        #: (call, what it looks in and for, its score once asked for).
        self.marks, self.marked, self._look = marks, marked, None
        self._reading, self._dial = None, listener.dial_hz
        self._read_to = -FS
        self._sent_at = self._sent_dial = None
        #: Until when an answer to our probe may come.
        self._due = float('-inf')
        #: The call waiting for a clear frequency to be answered on: (probe, path, end).
        self._owed = None
        #: When each station was last answered, by its call without an SSID.
        self._answered = {}
        #: When each station was last told of as asking us elsewhere in vain.
        self._declined = {}
        #: The station last called, without its SSID, and its answer: (probe, path).
        self._asked = self.answer = None
        #: The call we wait for: (call, modems or None for the old modem, dial).
        self.invited = None

    def close(self):
        self.identify()
        self.listener.station.audio.unsubscribe(self._lane)
        if self._reader is not None:
            self._reader.shutdown(wait=False, cancel_futures=True)

    def pending(self):
        return self._sent_at is not None or self._owed is not None or self.clock() <= self._due

    def retuned(self):
        self._dial = None

    def busy(self):
        """Whether the dial carries someone's signal, or has not been listened to for long enough."""
        return self.listener.occupied(FORM) is not None

    def call(self, destination):
        """Ask `destination` whether it hears us here; its answer appears in `answer`."""
        self._ask(wire.CALL, destination, self.modems(), width_hz=self._width())

    def move(self, destination, modem, dial_hz):
        """Ask `destination` to wait for our call by `modem`, a bitmap, on `dial_hz`."""
        self._ask(wire.MOVE, destination, modem, dial_hz=dial_hz)

    def _ask(self, kind, destination, modems, **told):
        if self._reader is None:
            raise HostError('channel probes are off')
        self.answer, self._asked = None, base_call(destination)
        try:
            self._send(wire.Probe(kind, self.mycall, self._asked, modems, **told))
        except _FAILURES as error:
            raise HostError(str(error)) from error
        self._due = self.clock() + self.answer_s

    def _width(self):
        limit = getattr(getattr(self.listener, 'config', None), 'answer_bw', None)
        width = min(self.listener.channel.slot_width_hz, limit or 25500)
        # The 100 Hz field must still admit the 2450 and 2750 Hz forms.
        return width + 50 if 2450 <= width < 2500 or 2750 <= width < 2800 else width

    def answered(self, call):
        """When `call` was last answered, or None."""
        return next(reversed(self._answered.get(base_call(call), ())), None)

    def _send(self, probe):
        dial = self.listener.dial_hz
        self.listener.send(FORM, self.listener.channel, f'hz:{dial}',
                           Burst(sounding.render(probe).astype(np.float32), FS, _described(probe)[0]), override=True)
        self._sent_at, self._sent_dial = self.clock(), dial

    def _take_in(self):
        """Add what came in since the last time to the audio held, and cut that to its length."""
        for chunk in self._lane.poll():
            if chunk.at != self._end or chunk.faults:
                lost = chunk.at - self._end if self._end is not None else -1
                self._audio = (np.concatenate((self._audio, np.zeros(lost, np.float32)))
                               if 0 <= lost < openings.HEARD_S * FS else np.zeros(0, np.float32))
                self._searched = self._unbroken = chunk.at
            self._audio = np.concatenate((self._audio, chunk.samples))[-openings.HEARD_S * FS:]
            self._end = chunk.at + len(chunk.samples)
        self._leave_out_ours()

    def poll(self):
        self._take_in()
        if self._sent_at is not None:
            if not self.quiet():
                # The contact's own ID covers the probe.
                self._sent_at = self.clock()
            elif self.clock() - self._sent_at > IDENT_S:
                self.identify()
        if self.listener.dial_hz != self._dial:
            # What came in before the move was heard on another frequency.
            self._dial, self._audio = self.listener.dial_hz, np.zeros(0, np.float32)
            self._searched = self._unbroken = self._end or 0
            self._reading = self._owed = None
        if not self.gateway and not self.recognize and self.clock() > self._due and self._reading is None:
            # No probe of ours waits for an answer, so nothing here is to be read.
            self._audio, self._end = np.zeros(0, np.float32), None
        if self._owed is not None:
            self._reply()
        if self._reader is not None:
            try:
                self._look_on()
                found = self._read()
            except Exception as error:
                self._restart(error)
            else:
                if found is not None:
                    probe = found[0]
                    if isinstance(probe, bytes):
                        if self.gateway:
                            self.gateway(probe, found[1].snr_db, self._dial)
                        self._unbroken = found[2]
                        return
                    if not self.recognize and self.clock() > self._due:
                        return
                    if (self.quiet() or self._left(probe)
                            or probe.kind == wire.MOVE and not self.answering() and self._no_reply(probe) is None):
                        self._heard(*found)

    def _silent(self):
        return self.contacts.silent() if self.contacts is not None else None

    def _left(self, probe):
        """Whether `probe` shows that its station has left the link we still hold: a linked one sends none."""
        return probe.kind != wire.ANSWER and self.answering() and base_call(probe.source) == self._silent()

    def _read(self):
        """The probe just read as (probe, path, end), or None; starts the next search when one is due."""
        if self._reading is not None:
            start, future = self._reading
            if not future.done():
                return
            self._reading = None
            if (found := future.result()) is not None:
                return *found[:2], start + found[2]
        elif (self._end is not None and self._end - self._searched >= STEP_S * FS
              and self._end - self._unbroken >= sounding.DURATION_S * FS
              and (self.quiet() or self._silent() is not None)):
            self._searched = self._end
            audio = self._audio[-min(int(WINDOW_S * FS), self._end - self._unbroken):]
            self._reading = self._end - len(audio), self._reader.submit(sounding.hear_block, audio)

    def _leave_out_ours(self):
        """Silence our own last transmission, which some rigs let the receiver hear: its mark is ours."""
        last = self.listener.station.arbiter.transmit_history()
        if last.sequence == self._last_ours or last.emission_start is None or self._end is None:
            return
        self._last_ours, first = last.sequence, self._end - len(self._audio)
        self._audio[max(0, last.emission_start - first):max(0, last.end - first)] = 0

    def opened(self, mode, mycall, call, calling):
        """A link with `call` has just begun: look for the mark in what it opened with."""
        if self.recognize and mode in self.marks and self._reader is not None:
            decoded = None
            if mode not in openings.BY_CALL:
                lane = self.listener.station.lanes.get(mode)
                decoded = getattr(lane, 'opening', None)
                if decoded is None:
                    return
            if mode == 'mercury':
                audio, decoded = decoded
            else:
                # A console that was held up may have the opening still to take in.
                self._take_in()
                audio = self._audio
            if len(audio):
                caller, called = (mycall, call) if calling else (call, mycall)
                self._look = call, (audio, mode, caller, called, calling, decoded), None

    def _look_on(self):
        if self._look is None:
            return
        call, opening, score = self._look
        if score is None:
            self._look = call, opening, self._reader.submit(openings.look, *opening)
        elif score.done():
            found = score.result() > FOUND
            self._look = None
            if found:
                self.marked(call)

    def _restart(self, error):
        self._reader.shutdown(wait=False, cancel_futures=True)
        self._reading = None
        self._failures += 1
        self._reader = self._start() if self._failures < FAILURES else None
        if self._reader is None:
            self._look = None
            self.say(f'channel probes are off, the rest goes on: {error or type(error).__name__}')
        elif self._look is not None:
            self._look = *self._look[:2], None

    def _heard(self, probe, path, end):
        # The next window still holds the probe just read.
        if end <= self._read_to + FS or base_call(probe.destination) != base_call(self.mycall):
            return
        self._read_to = end
        source = base_call(probe.source)
        if not self.recognize and (probe.kind != wire.ANSWER or source != self._asked or self.clock() > self._due):
            return
        if (bursts := getattr(self.listener.station, 'bursts', None)) is not None:
            bursts.put('read', sample=end, protocol='sabir', said=_described(probe)[1])
        if probe.kind == wire.MOVE and (why := self._no_reply(probe)) is not None:
            if self.clock() - self._declined.get(source, float('-inf')) >= 60:
                self._declined[source] = self.clock()
                if probe.dial_hz == self.listener.dial_hz:
                    self.say(f'{_described(probe)[1]}. Staying here because {why}.')
                else:
                    self.say(f'{probe.source} asks you to {khz(probe.dial_hz)} kHz; staying here: {why}')
            return
        self.met(probe.source, 0 if probe.kind == wire.MOVE else probe.modems)
        if probe.kind == wire.ANSWER:
            if source == self._asked:
                self.answer = probe, path
        elif probe.kind == wire.MOVE or self.answering():
            now = self.clock()
            recent = [at for at in self._answered.get(source, ()) if now - at < 60]
            if len(recent) >= ANSWERS:
                return
            self._answered[source] = recent
            self._owed = probe, path, end
            if self.answering() and not self.quiet():
                self.contacts.drop()
            self._reply()

    def _no_reply(self, probe):
        """Why to stay silent, even if the answer would decline the move."""
        if (probe.kind == wire.MOVE and self.contacts is not None
                and self.contacts.contact_up(other_than=probe.source)):
            return 'another contact is in progress'
        moving_here = probe.kind == wire.MOVE and probe.dial_hz == self.listener.dial_hz
        if not self.answering():
            if moving_here and self.contacts is not None and self.contacts.can_decline_move(probe.source):
                return None
            return 'auto-answer is off'
        if probe.kind != wire.MOVE or moving_here:
            return None
        if not self.follows():
            return 'changing modem with hfmodem stations is off'
        return self.declines(base_call(probe.source), names(probe.modems), probe.dial_hz)

    def _reply(self):
        """Answer the call that waits, once the frequency is clear, or drop it when that comes too late."""
        probe, path, end = self._owed
        changing = probe.kind == wire.MOVE
        if not self.recognize or self._no_reply(probe) is not None:
            self._owed = None
        elif self._end is not None and self._end - end > CLEAR_S * FS:
            self._owed = None
            if self.quiet() and self.busy():
                self.say(f'{probe.source} is looking for you here, but the frequency is in use; not answered')
        elif not self.quiet() or (changing and self.contacts is not None and self.contacts.contact_up()) or self.busy():
            return
        else:
            self._owed = None
            why = None
            if changing:
                if not self.answering():
                    why = 'auto-answer is off'
                elif not self.follows():
                    why = 'upgrade is off'
                elif self.contacts is not None and not self.contacts.can_change_modem(probe.source):
                    why = 'an exchange is in progress'
            if why:
                self.say(f'{_described(probe)[1]}. Staying here because {why}.')
            elif not changing:
                self.say(f'{probe.source} is looking for you here ({path.snr_db:.0f} dB); answering')
            try:
                # An empty list declines the change but confirms the old link is down.
                self._send(wire.Probe(wire.ANSWER, self.mycall, probe.source, 0 if why else self.modems(),
                                      path.snr_db, path.fading, width_hz=self._width()))
            except _FAILURES as error:
                self.say(f'no answer sent: {error}')
            else:
                self._answered[base_call(probe.source)].append(self.clock())
                if changing:
                    self.invited = probe.source, None if why else names(probe.modems), probe.dial_hz

    def identify(self):
        """The CW ID a probe owes when no contact followed to give it. One going on gives its own, which ours
        would hold up."""
        from hfmodem.core import cwid
        if not self.quiet() or self.listener.dial_hz != self._sent_dial:
            return
        identity = self.listener.station.arbiter.identity
        owed, self._sent_at = self._sent_at is not None, None
        if not owed or identity is None or not identity.owed:
            return
        centre, half = identity.tone_hz - 1500, cwid.BANDWIDTH_HZ / 2
        try:
            self.listener.send(TransmitForm('Morse ID', 'ident', cwid.BANDWIDTH_HZ, (centre - half, centre + half)),
                               self.listener.channel, f'hz:{self._sent_dial}',
                               Burst(identity.burst(), FS), override=True)
        except _FAILURES as error:
            self.say(f'identification did not go out: {error}')
        else:
            identity.note_sent()
