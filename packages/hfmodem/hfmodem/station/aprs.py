# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""APRS sent over 300 baud HF packet from the station's radio, and what comes back."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
import queue
import time

from hfmodem.ax25 import aprs_send, heard
from hfmodem.ax25.connected import ui_frame
from hfmodem.core.config import ProtocolConfig
from hfmodem.core.regulatory import NotPermitted
from hfmodem.core.rig import RigError
from hfmodem.station import errand
from hfmodem.station.tuning import retune

#: A message goes out this many times at most, waiting longer after each for its acknowledgement.
TRIES_S = (30, 60, 90)
#: A message heard again this soon is another copy of one already acknowledged.
AGAIN_S = 30.0


def refusal(cfg, dial_hz: int) -> str | None:
    """Why the station's profile would not send this, or None."""
    from hfmodem.station.link import PacketLink
    try:
        cfg.profile.check(PacketLink.waveform.emission(dial_hz, power_w=cfg.declared_power_w), control=cfg.control)
    except NotPermitted as error:
        return str(error)
    return None


class Desk:
    """The packet lane with a person's APRS sending turned on."""

    def __init__(self, station, *, via=(), say=print, home=None, acknowledge=False, clock=time.monotonic):
        self.station, self.via, self.say, self.home, self.clock = station, via, say, home, clock
        self.acknowledge = acknowledge
        self.call = station.cfg.station.mycall.upper()
        self.lane = station.lanes['packet']
        self.lane.monitor = lambda frame: None
        self._heard = queue.SimpleQueue()
        self.lane._on_frame = self._heard.put
        self._repeats = heard.Repeats()
        self._acknowledged = OrderedDict()
        #: (sender, number, 'ack' or 'reject') of each one addressed to us.
        self.answers = set()

    @property
    def stopped(self) -> bool:
        return self.station._stop.is_set()

    def send(self, info: bytes) -> bool:
        """One frame, when the channel is clear."""
        request = self.lane.enqueue(ui_frame(self.call, aprs_send.SOFTWARE, info, self.via))
        while request.completion is None and not self.stopped:
            self.listen(.1)
        outcome, why = request.completion or ('stopped', '')
        if outcome == 'sent':
            self.say(f'sent     {info.decode()}')
        elif not self.stopped:
            self.say('not sent: ' + ('the channel stayed busy' if why == 'request expired' else why))
        return outcome == 'sent'

    def listen(self, seconds: float, until=lambda: False) -> None:
        """Show what is heard, and acknowledge messages to us where that is turned on."""
        end = self.clock() + seconds
        while not self.stopped and not until():
            try:
                raw = self._heard.get(timeout=max(0, min(.25, end - self.clock())))
            except queue.Empty:
                if self.clock() >= end:
                    return
                continue
            got = heard.read(raw)
            if not self._repeats(raw, self.clock()):
                self.say(f'heard    {got.sender:<9} {got.words(self.home)}')
                got.keep('packet')
            self._answer(got)

    def _answer(self, got):
        report = got.report
        if report is None or report.to.upper() != self.call or not report.number:
            return
        sender = report.sender.upper()
        if report.kind in ('ack', 'reject'):
            self.answers.add((sender, report.number, report.kind))
        elif report.kind == 'message' and self.acknowledge:
            key, now = (sender, report.number), self.clock()
            if now - self._acknowledged.get(key, -AGAIN_S) < AGAIN_S:
                return
            self._acknowledged[key] = now
            self._acknowledged.move_to_end(key)
            while len(self._acknowledged) > 256:
                self._acknowledged.popitem(last=False)
            self.lane.enqueue(ui_frame(self.call, aprs_send.SOFTWARE,
                                       aprs_send.acknowledge(sender, report.number), self.via))
            self.say(f'acknowledging message {report.number} from {sender}')

    def message(self, to: str, text: str, number: str) -> bool:
        """Send until it is acknowledged. False if it never was."""
        info = aprs_send.message(to, text, number)

        def answered():
            return next((kind for kind in ('ack', 'reject') if (to.upper(), number, kind) in self.answers), None)
        for wait in TRIES_S:
            if self.send(info):
                self.listen(wait, answered)
            if self.stopped or answered():
                break
        found = answered()
        self.say({'ack': f'{to.upper()} has it', 'reject': f'{to.upper()} refused it',
                  None: 'stopped' if self.stopped else f'no acknowledgement from {to.upper()}'}[found])
        return found == 'ack'

    def beacon(self, info: bytes, every_s: float) -> None:
        while not self.stopped:
            due = self.clock() + every_s
            self.send(info)
            self.listen(due - self.clock())


def fly(cfg, path, session, *, dial_hz: int | None, say=print, **options) -> int:
    """Take the station with packet alone running, and run `session(desk)`."""
    packet = cfg.protocols.get('packet', ProtocolConfig())
    if not cfg.station.transmit:
        raise RigError('transmit is disabled for this station: [station] transmit is false')

    def work(station):
        if dial_hz is not None:
            retune(station, dial_hz, protocol='packet', bandwidth=500)
        if why := refusal(cfg, station.rig.dial()):
            raise RigError(f"the station's {cfg.profile.name} profile does not allow this: {why}")
        session(Desk(station, say=say, **options))
    return errand.run(cfg, path, work, protocols={'packet': replace(packet, enabled=True, host='')})
