# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""JS8 as one of the station's modes: a line-command host over the JS8 modem.

It speaks the few commands and reports the console's chat and BBS use with every modem,
so a run of directed messages is a link like any other, only slower.
"""
from hfmodem.harrier.js8 import SPEEDS

ON = ('ON', 'TRUE', 'CQ')


class Js8Host:
    def __init__(self, modem, emit, *, say=print, report=lambda message: None):
        self.modem, self.emit, self.say, self.report = modem, emit, say, report
        self.station = modem.station
        #: The operator has turned on answers to queries, relays and stored messages.
        self.auto = False

    def start(self, **authority):
        self.modem.start(self.observe, **authority)

    def observe(self, kind, *values):
        if kind == 'connected':
            call, link = values[0], self.station.link
            pair = (self.station.call, call) if link.ours else (call, self.station.call)
            self.emit('line', f'CONNECTED {pair[0]} {pair[1]} 50')
        elif kind == 'disconnected':
            if values[0]:
                self.say(f'JS8: {values[0]}')
            self.emit('line', 'DISCONNECTED')
        elif kind == 'text':
            self.emit('data', values[0].encode('ascii', 'replace') + b'\r')
        elif kind == 'buffer':
            self.emit('line', f'BUFFER {values[0]}')
        elif kind == 'heard':
            message, speed = values
            if self.report(message):
                return
            self.emit('heard', dict(call=message.call, slot=None, bw=50, sn=round(message.snr_db), at=0.0,
                                    grid=message.grid, beacon=message.command == 'HEARTBEAT', status=speed.name))
        elif kind == 'say':
            self.say(f'JS8 {values[0]}')

    def ptt(self, on):
        self.emit('line', 'PTT ON' if on else 'PTT OFF')
        if not on and self.modem.opening:
            self.emit('line', 'IDENTIFIED')

    def speeds(self):
        """The speeds whose frames the station's key limit admits."""
        return [name for name, speed in SPEEDS.items() if self.station.fits(speed)]

    def too_long(self, name):
        speed = SPEEDS[name]
        return (f'JS8 {name} keys for {speed.signal.duration_s:.1f} s at a time, and the key limit admits '
                f'{self.station.longest_s():.1f} s; {self.station.limit(speed)}; speeds that fit now: '
                f'{", ".join(self.speeds()) or "none"}')

    def command(self, text):
        self.modem.post(self._command, text, failed=self._failed)

    def write(self, data):
        self.modem.post(self.station.write, bytes(data).decode('utf-8', 'replace'), failed=self._failed)

    def _failed(self, error):
        self.say(f'JS8: {error}')
        self.emit('line', 'WRONG')

    def _command(self, text):
        station = self.station
        verb, _, value = text.partition(' ')
        if verb == 'MYCALL':
            station.call = value.split()[0].upper()
        elif verb == 'GRIDSQUARE':
            station.grid = value.upper()[:4]
        elif verb == 'LISTEN':
            station.listening = value in ON
        elif verb == 'SPEED':
            if value.lower() not in SPEEDS:
                raise ValueError(f'speeds: {", ".join(SPEEDS)}')
            if value.lower() not in self.speeds():
                raise ValueError(self.too_long(value.lower()))
            station.speed = SPEEDS[value.lower()]
        elif verb == 'AUTO':
            self.auto = value in ON
        elif verb in ('INFO', 'STATUS'):
            setattr(station, verb.lower(), value)
        elif verb == 'HEARTBEAT':
            station.heartbeat_s = 60 * float(value)
        elif verb == 'SEND':
            station.send(value)
        elif verb == 'CONNECT':
            station.connect(value.split()[-1])
        elif verb == 'DISCONNECT':
            station.end()
        elif verb == 'ABORT':
            station.end('stopped', say=False)
        elif verb == 'CLEANTXBUFFER':
            station.clear()
            return self.emit('line', 'CLEANTXBUFFER OK')
        elif verb == 'VERSION':
            return self.emit('line', 'VERSION JS8')
        elif verb != 'MYAUX':
            raise ValueError(f'JS8 has no command {verb}')
        self.emit('line', 'OK')
