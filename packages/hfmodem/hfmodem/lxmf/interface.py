# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One half-duplex packet channel and a loopback KISS port."""
import math
import socket

from hfmodem.ax25 import frame, kiss
from hfmodem.modem73 import Modem, signature

from . import wire


#: Reticulum's AX.25 interface sends every packet to this address and accepts any.
AX25 = 'APZRNS'


def unframe(raw):
    """The packet and caller in an AX.25 UI frame, or raw itself and None.

    Reticulum pads a short callsign with unshifted spaces.
    """
    head = bytes(64 if b == 32 and i % 7 < 6 else b for i, b in enumerate(raw[:14]))
    try:
        ui = frame.parse(head + raw[14:])
    except ValueError:
        return raw, None
    if len(ui.addresses) != 2 or ui.control != 3 or ui.pid != 240:
        return raw, None
    return ui.info, frame.callsign(ui.addresses[1])


def _packet(raw):
    try:
        wire.Packet.parse(raw)
    except ValueError:
        return False
    return True


def _fits(raw, ui=None):
    if 20 <= len(raw) <= 500:
        return True
    if ui or not 15 <= len(raw) <= 516:
        return False
    if len(raw) > 500:
        return unframe(raw)[1] is not None
    try:
        frame.parse(raw)
    except ValueError:
        return False
    return True


class Modem73:
    """KISS data field to MODEM73 payload, one Reticulum packet per frame.

    OFDM names the caller in the waveform. Packets go out bare, or in AX.25 to
    `ui` once a station is heard sending that way. Give `ui` to use AX.25 from
    the start, including on formats without a caller. With passthrough, a
    program at the KISS port sees and frames the packets itself.
    Times are seconds from the start of the channel.
    """

    def __init__(self, call, key='O17', *, turnaround=3., ui=None, passthrough=False):
        if not call or turnaround < 0 or not math.isfinite(turnaround):
            raise ValueError('need a call and a turnaround')
        if not key.startswith('O') and not ui:
            raise ValueError('choose an AX.25 destination for a format without callsigns')
        self.call = call.upper()
        self.ui = ui
        self.fixed = ui is not None
        self.passthrough = passthrough
        if ui:
            frame.address(self.call)
            frame.address(ui)
        self.modem = Modem(self.call, key, fragment=True)
        self._checksums = kiss.AirChecksums()
        self.turnaround = turnaround
        self.ready = self.turn_at = 0.
        self.last_call = None
        self._lead = len(signature(self.modem.identifier))/48000 + .2
        self.bitrate = math.floor(min(self.rate(86, 118), self.rate(500)))
        if self.bitrate < 5:
            raise ValueError('mode too slow for Reticulum')

    def frame(self, raw):
        return frame.ui_frame(self.call, self.ui, raw) if self.ui else raw

    def seconds(self, size):
        """Count the selected frames, fragments, access signatures, gaps and tails."""
        modes = self.modem.modes
        size += 16 if self.ui else 0
        limit = modes[-1].size-2
        width = limit-5 if size > limit else limit
        remaining = 0
        seconds = 0.
        for pos in range(0, size, width):
            count = min(size-pos, width) + (5 if size > limit else 0)
            mode = next(m for m in modes if count+2 <= m.size)
            if not remaining:
                remaining = 4 if mode.key.startswith('O') and not int(mode.key[1:]) & 1 else self.modem.burst
                seconds += self._lead
            else:
                seconds += .2
            remaining -= 1
            seconds += mode.samples/48000
        return seconds

    def rate(self, *sizes):
        """Useful bit/s for one packet per turn, including modem overhead."""
        return 8*sum(sizes)/sum(self.turnaround+self.seconds(n) for n in sizes)

    def send(self, packets, now):
        """Return one transmission as a list of consecutive 48 kHz bursts."""
        if now < max(self.ready, self.turn_at)-1e-6 or self.modem.busy:
            raise BlockingIOError('channel busy')
        packets = list(packets)
        if any(not _fits(p, self.ui) for p in packets):
            raise ValueError('packet outside Reticulum MTU')
        samples = [self.modem.send(self.frame(raw)) for raw in packets]
        self.ready = now + sum(map(len, samples))/48000
        return samples

    def feed(self, samples, end):
        if end-len(samples)/48000 < self.ready-1e-6:
            raise BlockingIOError('still sending')
        frames = []
        for packet in self.modem.feed(samples):
            if packet.probe:
                continue
            raw, call = self._checksums.strip(packet.payload), packet.call
            info, sender = unframe(raw)
            if self.fixed:
                if sender is None:
                    continue
                raw, call = info, sender
            elif not self.passthrough and _packet(info):
                self.ui = AX25 if sender else None
                raw, call = info, sender or call
            if _fits(raw, self.ui):
                self.last_call = call
                frames.append(raw)
        if frames:
            self.turn_at = end + self.turnaround
        return frames


class Local:
    """Single-client TCP KISS adapter. Accept only on IPv4 loopback."""

    def __init__(self, port=0):
        self.server = socket.create_server(('127.0.0.1', port), backlog=1)
        self.address = self.server.getsockname()
        self.client = None

    def accept(self, timeout=None):
        if self.client is not None:
            self.client.close()
        self.server.settimeout(timeout)
        self.client, _ = self.server.accept()
        self.parser = kiss.Parser(checksums=True)

    def receive(self, timeout=None):
        self.client.settimeout(timeout)
        data = self.client.recv(8192)
        if not data:
            raise EOFError
        return [p for port, cmd, p in self.parser.feed(data) if port == cmd == 0 and _fits(p)]

    def send(self, packets):
        self.client.sendall(b''.join(kiss.encode(p) for p in packets))

    def close(self):
        if self.client is not None:
            self.client.close()
        self.server.close()
