# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline adapter around SPEEDBIRD's unchanged station, TNC and VARA host server.

Runs in the kit's own environment: python -I -B adapter.py MODEM_SRC station BW CALL REGISTERED.
The host server binds two loopback ports of the system's choosing and this adapter is their only
client, so every command, status line and data byte crosses SPEEDBIRD's own host server and parser.

stdin: one line per request, then binary f64le PCM for STEP:
  STEP n         process n samples (a multiple of 480, at most 4800) and return n samples
  HOST text      send "text\\r" on the command port
  DATA hex       send bytes on the data port
stdout: per request, u32le byte length + UTF-8 events ("CMD:line" or "DATA:hex"), then the PCM for STEP.
stderr: SPEEDBIRD's own log, its engine traces included, timed by the sample clock.
"""
import socket
import struct
import sys
import time

import numpy as np

BLOCK = 480
SEED = 20261025
SETTLE = 30


def fail(what):
    print(f'kestrel-speedbird-adapter: {what}', file=sys.stderr, flush=True)
    raise SystemExit(2)


def settle(ready, what):
    """Host threads hand over what the adapter wrote; the sample clock waits for them."""
    end = time.monotonic() + SETTLE
    while not ready():
        if time.monotonic() > end:
            fail(what)
        time.sleep(.0002)


def main(argv):
    if len(argv) != 6 or argv[2] != 'station' or argv[5] not in ('true', 'false'):
        fail('usage: MODEM_SRC station BW CALL REGISTERED(true|false)')
    sys.path.insert(0, argv[1])
    from speedbird_python.arq.session import Config
    from speedbird_python.hostserver import Host
    from speedbird_python.station import Options
    from speedbird_python.station.hf import Station, parse_bandwidth
    from speedbird_python.tnc import Tnc

    class Counted(Host):
        """Counts what the TNC hands each port, so every reply is read whole before it is returned."""
        def __init__(self, *args):
            self.sent = {'cmd': 0, 'data': 0}
            super().__init__(*args)

        def _send(self, port, b):
            with self._lock:
                attached = self._clients[port] is not None
            if attached:
                self.sent[port] += len(b)
            super()._send(port, b)

    bw = parse_bandwidth(argv[3])
    if bw is None:
        fail('bandwidth must be 500, 2300 or 2750')
    cfg = Config.new(bw, argv[4])
    cfg.seed = SEED
    cfg.host.registered = argv[5] == 'true'
    host = Counted.bind('127.0.0.1', 0)
    tnc = Tnc(Station(cfg, Options()), host)
    tnc.set_echo(True)

    def inputs():
        with host.input.mutex:
            return list(host.input.queue)

    clients = {}
    for port, address in (('cmd', host.cmd_addr), ('data', host.data_addr)):
        clients[port] = socket.create_connection(address[:2], timeout=SETTLE)
        settle(lambda: len(inputs()) == len(clients), 'host server did not accept the adapter')
    tnc.service()
    got = {'cmd': 0, 'data': 0}
    line = bytearray()

    def drain():
        events = []
        for port, client in clients.items():
            while got[port] < host.sent[port]:
                chunk = client.recv(65536)
                if not chunk:
                    fail(f'{port} port closed')
                got[port] += len(chunk)
                if port == 'data':
                    events.append(f'DATA:{chunk.hex()}')
                    continue
                for b in chunk:
                    if b == 0x0D:
                        events.append('CMD:' + line.decode('utf-8', 'replace'))
                        line.clear()
                    elif b != 0x0A:
                        line.append(b)
        return ''.join(event + '\n' for event in events).encode()

    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    while request := stdin.readline():
        if not request.endswith(b'\n'):
            fail('truncated request')
        verb, _, rest = request[:-1].decode().partition(' ')
        pcm = b''
        if verb == 'STEP':
            n = int(rest)
            if not 0 < n <= 10 * BLOCK or n % BLOCK:
                fail('STEP takes a multiple of 480 samples, at most 4800')
            blob = stdin.read(8 * n)
            if len(blob) != 8 * n:
                fail('short PCM')
            heard, out = np.frombuffer(blob, '<f8'), np.zeros(n)
            for i in range(0, n, BLOCK):
                tnc.process(heard[i:i + BLOCK], out[i:i + BLOCK])
            pcm = out.astype('<f8').tobytes()
        elif verb == 'HOST':
            clients['cmd'].sendall(rest.encode() + b'\r')
            settle(lambda: inputs(), 'host server did not take the command')
            tnc.service()
        elif verb == 'DATA':
            blob = bytes.fromhex(rest)
            clients['data'].sendall(blob)
            settle(lambda: sum(len(i.value) for i in inputs() if i.kind == 'Data') >= len(blob),
                   'host server did not take the data')
            tnc.service()
        else:
            fail('unknown request')
        events = drain()
        stdout.write(struct.pack('<I', len(events)) + events + pcm)
        stdout.flush()
    host.close()


if __name__ == '__main__':
    main(sys.argv)
