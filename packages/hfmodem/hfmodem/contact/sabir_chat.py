# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Counted records on Sabir ARQ and checked calling envelopes in single datagrams."""
from __future__ import annotations

from ..core.keying import longest_burst_s
from ..core.recording import inherit_boundaries
from ..sabir.arq import ArqConfig, SessionState, wire
from ..sabir.arq.profiles import EXTENDED
from ..sabir.host import SabirModem, ModemObserver
from ..station.listener import Host
from . import pchat
from .vchat import HostError, Unsupported


class SabirChat(ModemObserver):
    def __init__(self, bridge, lane, authority, fence, own):
        self.bridge = bridge
        self.air = air = lane.air
        if air._end is not None:
            raise HostError('Sabir is already attached')
        air.authority, air.fence = authority, fence
        rig = lane.station.cfg.rig
        limit = longest_burst_s(rig.max_key_s, rig.ptt.settle_s)
        cfg = ArqConfig(callsign=bridge.mycall, advertise_gears=EXTENDED, max_over_s=limit, bandwidth_hz=500)
        self.modem = modem = inherit_boundaries(SabirModem(air, cfg), lane.station)
        own.callback(modem.stop)
        modem.start(self)
        self.contact = air.contact
        self.confirmed = self.submitted = 0
        self.width = None
        self.listening = False
        air.permitted = lambda kind: kind != wire.CONNECT_ACK or (
            self.listening and bridge.listener.caps.get(bridge.mode) is not None)
        self.sending = False
        self.failure = None
        self.room = 19 * max(0, min(64, int(limit / modem.link.floor.duration_s(wire.CONNECTIONLESS_BYTES)) - 1))
        modem.link.on_datagram = lambda data: bridge.emit('fec', data)
        bridge.host = Host(self.command, bridge.receive, retuned=bridge.retuned, write=self.write,
                           clear=self.clear, confirmed=lambda: self.confirmed, receiving=lambda: lane.hearing,
                           engaged=lambda: lane.active or self.sending, drained=lambda: not self.queued and not self.sending,
                           room=lambda: max(0, 262144 - self.queued), in_flight=lambda: self.queued)

    def submit(self, work, *, connected=False):
        modem = self.modem
        session, epoch = modem.fsm.session, self.air.epoch
        def run():
            if connected and (not modem.connected or modem.fsm.session != session):
                return
            try:
                if epoch != self.air.epoch:
                    raise ValueError('the station moved')
                work()
            except ValueError as error:
                self.modem_transmission('refused', str(error))
                if connected:
                    modem.abort()
                elif self.bridge.outgoing:
                    self.modem_disconnected()
        modem.submit(run)

    def command(self, line):
        modem = self.modem
        if line.startswith('LISTEN '):
            self.listening = line.endswith('TRUE') and self.width is not None
            self.submit(lambda: modem.set_listen(self.listening))
        elif line.startswith('BW'):
            self.width = int(line[2:])
            self.submit(lambda: modem.configure_data(bandwidth_hz=int(line[2:])))
        elif line == 'DISCONNECT':
            self.close()
        elif line.startswith('MYCALL '):
            calls = tuple(line.split()[1:])
            self.submit(lambda: modem.set_calls(calls))
        elif line.startswith('CONNECT '):
            self.call(line.split()[2])
        elif line == 'ABORT':
            self.close(abort=True)
        else:
            raise ValueError(f'unsupported Sabir command {line}')

    def call(self, peer):
        wire.station_bytes(peer)
        self.submit(lambda: self.modem.connect(self.bridge.mycall, peer))

    @property
    def queued(self):
        return self.submitted - self.confirmed

    def write(self, data):
        if not self.modem.connected or len(data) > self.bridge.host.room():
            raise ConnectionError('Sabir link closed or queue full')
        self.submitted += len(data)
        self.submit(lambda: self.modem.transmit(data), connected=True)

    def clear(self):
        if self.queued:
            self.close(abort=True)

    def close(self, *, abort=False):
        self.modem.submit(self.modem.abort if abort else self.modem.disconnect)

    def cancel(self):
        return False

    def check_broadcast(self, text):
        overhead = len(pchat.envelope(3, self.bridge.mycall, 'ALL'))
        room = max(0, (self.room - overhead) // 4 * 3)
        if len(text.encode()) > room:
            raise ValueError(f'a Sabir broadcast takes at most {room} bytes on tones')

    def datagram(self, payload):
        if self.sending or self.modem.fsm.state not in (SessionState.DISCONNECTED, SessionState.LISTENING):
            raise HostError('Sabir is busy')
        if len(payload) > self.room:
            raise Unsupported('Sabir datagram exceeds the key limit')
        self.sending, self.failure = True, None
        self.submit(lambda: self.modem.link.send_datagram(payload, 'narrow'))

    def cq(self, call):
        self.datagram(pchat.cq_payload(call))

    def beacon(self, text):
        self.datagram(pchat.beacon_payload(text))

    def broadcast(self, frame):
        self.datagram(pchat.broadcast_payload(frame))

    def modem_transmission(self, state, reason=''):
        if state == 'refused':
            self.failure = reason
            self.bridge.emit('refused', reason)
        if self.sending and (state == 'refused' or self.air.kind == wire.DATAGRAM):
            if state == 'admitted':
                self.line('PENDING')
            else:
                self.line('PACKETS 1' if state == 'sent' else 'FRAME CANCELLED')
                self.line('CANCELPENDING')
                self.sending = False
        if state == 'sent' and (self.air.identifying or self.air.kind == wire.DATAGRAM):
            self.line('IDENTIFIED')

    def line(self, text):
        self.bridge.emit('line', text)

    def modem_connected(self, src, dst, bw):
        self.submitted = self.confirmed = 0
        caller, called = (src, dst) if self.modem.fsm._iss else (dst, src)
        self.line(f'CONNECTED {caller} {called} {bw}')

    def modem_disconnected(self, reason=0):
        self.submitted = self.confirmed
        self.line('DISCONNECTED')

    def modem_ptt(self, on):
        self.line('PTT ON' if on else 'PTT OFF')

    def modem_data_received(self, blob):
        self.bridge.emit('data', blob)

    def modem_told(self, way, text):
        self.bridge.told(way, text)

    def modem_link_stats(self, snapshot):
        self.confirmed = self.modem._tx_app - snapshot['queue_bytes']
        self.line(f'BUFFER {self.queued}')
