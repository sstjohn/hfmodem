# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""FreeDV Reporter and HamDV over Engine.IO 4."""
from collections import Counter, deque
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from http.client import HTTPException, HTTPSConnection
import json
import math
import platform
import queue
import re
import select
import socket
import ssl
import threading
import time
import unicodedata
from urllib.parse import urlencode
import zlib

from hfmodem.core import software
from hfmodem.core.band import AMATEUR_HF_BANDS
from hfmodem.core.locator import GRID, bearing, grid_miles, grid_to_latlon

MODE = 'RADEV2'
BANDS = (*AMATEUR_HF_BANDS, (50, 54, 6))
HOST = 'qso.freedv.org'
PATH = '/socket.io/?EIO=4&transport=polling'
LIMIT = 2 ** 20
_VIEW_S = 20
_ESCAPE = re.compile(r'(?:\x1b\]|\x9d).*?(?:\x07|\x1b\\|\x9c|$)|(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]|\x1b[ -/]*[@-~]', re.S)


def clipped(value, columns):
    if not isinstance(value, str):
        return ''
    out = []
    for char in _ESCAPE.sub('', value[:1024]):
        if not char.isprintable():
            continue
        columns -= 0 if unicodedata.combining(char) else 2 if unicodedata.east_asian_width(char) in 'WF' else 1
        if columns < 0:
            break
        out.append(char)
    return ''.join(out)


def _hz(value):
    return value if type(value) is int and 0 < value < 10**12 else 0


def _date(value):
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00')).astimezone(timezone.utc)
    except (ValueError, OverflowError, OSError):
        return None


def _utc(milliseconds):
    return datetime.fromtimestamp(milliseconds / 1000, timezone.utc).isoformat() if milliseconds else ''


@dataclass(frozen=True)
class Peer:
    sid: str
    callsign: str = ''
    grid_square: str = ''
    freq: int = 0
    sideband: str = ''
    mode: str = ''
    transmitting: bool = False
    last_tx: str = ''
    message: str = ''
    version: str = ''
    rx_only: bool = False

    def details(self, grid, now):
        miles = grid_miles(grid, self.grid_square)
        degrees = bearing(grid_to_latlon(grid), grid_to_latlon(self.grid_square)) if math.isfinite(miles) else None
        last = _date(self.last_tx)
        return dict(miles=round(miles) if degrees is not None else None,
                    bearing=round(degrees) % 360 if degrees is not None else None,
                    minutes_ago=max(0, int((now - last).total_seconds() // 60)) if last else None)

    def line(self, grid, now, width):
        details = self.details(grid, now)
        where = f'{details["miles"]} mi {details["bearing"]}°' if details['miles'] is not None else '?'
        minutes = details['minutes_ago']
        last = f'{minutes}m ago' if minutes is not None else '-'
        state = 'TX' if self.transmitting else 'RX' if self.rx_only else ''
        return clipped(f'{state:2} {self.callsign:<10} {where:<13} {last:<9} {self.version or "-"}  {self.message}', width)


@dataclass(frozen=True)
class Reception:
    receiver: str
    callsign: str
    snr: float
    mode: str
    at: datetime
    freq: int = field(default=0, compare=False)
    grid: str = field(default='', compare=False)


class Roster:
    def __init__(self, mode=MODE):
        self.mode = mode
        self._lock = threading.Lock()
        self._stations = {}
        self._heard = deque(maxlen=512)
        self.notices = deque(maxlen=8)

    def clear(self):
        with self._lock:
            self._stations.clear()

    def update(self, name, data):
        if not isinstance(data, dict):
            return
        call = clipped(data.get('callsign'), 20).strip().upper()
        if name == 'rx_report':
            receiver = clipped(data.get('receiver_callsign'), 20).strip().upper()
            snr = data.get('snr')
            if call and receiver and type(snr) in (int, float) and -1000 < snr < 1000:
                at = _date(clipped(data.get('last_update'), 48)) or datetime.now(timezone.utc)
                with self._lock:
                    sid = data.get('sid')
                    peer = self._stations.get(sid) if isinstance(sid, str) else None
                    if not peer or peer.callsign != receiver:
                        peers = [p for p in self._stations.values() if p.callsign == receiver]
                        peer = peers[0] if len(peers) == 1 else None
                    self._heard.append(Reception(receiver, call, snr, clipped(data.get('mode'), 12), at,
                                                 peer.freq if peer else 0, peer.grid_square if peer else ''))
            return
        if name == 'qsy_request':
            hz = _hz(data.get('frequency'))
            side = clipped(data.get('sideband'), 6)
            message = clipped(data.get('message'), 256)
            self.notices.append(f'QSY requested by {call or "?"}  {hz or "?"} Hz {side}  {message}')
            return
        sid = data.get('sid')
        if not isinstance(sid, str) or not 0 < len(sid) <= 128:
            return
        fields = {}
        if name == 'new_connection':
            fields.update(version=clipped(data.get('version'), 32), rx_only=data.get('rx_only') is True)
        elif name == 'freq_change':
            fields.update(freq=_hz(data.get('freq')), sideband=clipped(data.get('sideband'), 6))
        elif name == 'tx_report':
            fields.update(mode=clipped(data.get('mode'), 12), transmitting=data.get('transmitting') is True,
                          last_tx=clipped(data.get('last_tx'), 48))
        elif name == 'message_update':
            fields.update(message=clipped(data.get('message'), 256))
        elif name == 'remove_connection':
            with self._lock:
                self._stations.pop(sid, None)
            return
        else:
            return
        if call:
            fields.update(callsign=call)
        if 'grid_square' in data:
            fields.update(grid_square=clipped(data['grid_square'], 8).strip())
        with self._lock:
            if sid in self._stations or len(self._stations) < 4096:
                self._stations[sid] = replace(self._stations.get(sid, Peer(sid)), **fields)

    def become(self, other):
        with self._lock:
            self._stations, self._heard = other._stations, other._heard

    def peers(self, band=None, *, show_all=False, mode=None):
        with self._lock:
            peers = [p for p in self._stations.values() if p.callsign]
        if band is not None:
            peers = [p for p in peers if any(m == band and lo * 1e6 <= p.freq <= hi * 1e6
                                            for lo, hi, m in BANDS)]
        mode = mode or self.mode
        others = sum(p.mode != mode for p in peers)
        if not show_all:
            peers = [p for p in peers if p.mode == mode]
        counts = Counter(p.freq for p in peers)
        active = {p.freq for p in peers if p.transmitting}
        peers.sort(key=lambda p: p.callsign)
        peers.sort(key=lambda p: p.last_tx, reverse=True)
        peers.sort(key=lambda p: (not p.freq, -counts[p.freq], p.freq not in active, p.freq, not p.transmitting))
        return peers, others

    def recent(self, now):
        with self._lock:
            return [r for r in self._heard if 0 <= (now - r.at).total_seconds() < 900]


def _event(name, **data):
    return '42' + json.dumps([name, data], separators=(',', ':'))


def _request(connection, path, packet=None):
    if packet is None:
        connection.request('GET', path)
    else:
        connection.request('POST', path, packet.encode(), {'Content-Type': 'text/plain;charset=UTF-8'})
    with connection.getresponse() as response:
        body = response.read(LIMIT + 1)
        if response.status != 200 or not body or len(body) > LIMIT:
            raise ConnectionError
        return body.decode()


def _disconnect(connection):
    sock = connection.sock
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


class Reporter:
    mode = MODE
    title = 'FreeDV Reporter'
    role = 'report'

    def __init__(self, *, call='', grid='', dial=0, rx_only=False, message=''):
        self.roster = Roster(self.mode)
        self.ready = threading.Event()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._out = self._reader = None
        self._thread = threading.Thread(target=self._run, daemon=True, name=self.title)
        self.publishing = bool(call and isinstance(grid, str) and GRID.fullmatch(grid) and _hz(dial))
        self.auth = dict(role='view', protocol_version=2)
        self._state = {}
        if self.publishing:
            self.auth.update(role=self.role, callsign=call.upper(), grid_square=grid, rx_only=rx_only,
                             version=f'hfmodem {software.VERSION}', os=platform.system())
            self.tuned(dial)
            self.transmit(False)
            self._send('message_update', message=message)

    def start(self):
        self._thread.start()
        return self

    def close(self):
        self._stop.set()
        reader = self._reader
        if reader:
            _disconnect(reader)
        self._thread.join(.15)

    def tuned(self, hz):
        self._send('freq_change', freq=hz, sideband='USB')

    def transmit(self, on):
        self._send('tx_report', mode=self.mode, transmitting=on)

    def heard(self, call, snr):
        if call and call.upper() != self.auth.get('callsign') and math.isfinite(snr):
            self._send('rx_report', callsign=call.upper(), mode=self.mode, snr=round(snr))

    def _send(self, name, **data):
        if not self.publishing:
            return
        packet = _event(name, **data)
        with self._lock:
            if name != 'rx_report':
                self._state[name] = packet
            if self._out is not None:
                try:
                    self._out.put_nowait(packet)
                except queue.Full:
                    _disconnect(self._reader)

    def _events(self, event, out, *, bulk=True):
        if not isinstance(event, list) or not event:
            return
        name, data = event[0], event[1] if len(event) > 1 else None
        if name == 'bulk_update' and bulk and isinstance(data, list):
            for child in data:
                self._events(child, out, bulk=False)
        elif name == 'connection_successful':
            with self._lock:
                for packet in self._state.values():
                    out.put_nowait(packet)
                self._out = out
                self.ready.set()
        else:
            self.roster.update(name, data)

    def _packet(self, packet, out):
        if packet == '2':
            out.put_nowait('3')
        elif packet.startswith(('1', '41', '44')):
            raise ConnectionError
        elif packet.startswith('42'):
            try:
                self._events(json.loads(packet[2:]), out)
            except (ValueError, RecursionError):
                pass

    def _run(self):
        delay = 1
        while not self._stop.is_set():
            began = time.monotonic()
            try:
                self._poll()
            except (OSError, HTTPException, ValueError, TypeError, KeyError,
                    AttributeError, OverflowError, RecursionError, queue.Full, zlib.error):
                pass
            finally:
                with self._lock:
                    self._out = self._reader = None
                    self.ready.clear()
                self.roster.clear()
            if time.monotonic() - began > 60:
                delay = 1
            self._stop.wait(delay)
            delay = min(60, delay * 2)

    def _poll(self):
        with closing(HTTPSConnection(HOST, timeout=5)) as reader:
            self._reader = reader
            opened = _request(reader, PATH)
            if not opened.startswith('0') or self._stop.is_set():
                return
            info = json.loads(opened[1:])
            if not isinstance(info, dict) or not isinstance(info.get('sid'), str) or not info['sid']:
                return
            if not all(type(info.get(k)) is int and info[k] > 0 for k in ('pingInterval', 'pingTimeout')):
                return
            path = PATH + '&' + urlencode({'sid': info['sid']})
            _request(reader, path, '40' + json.dumps(self.auth))
            timeout = min(120, max(1, (info['pingInterval'] + info['pingTimeout']) / 1000))
            reader.timeout = timeout
            if reader.sock:
                reader.sock.settimeout(timeout)
            out = queue.Queue(128)
            done = threading.Event()

            # A poll can wait until the next ping. TX transitions need their own connection.
            def write():
                try:
                    with closing(HTTPSConnection(HOST, timeout=5)) as writer:
                        while not done.is_set():
                            packet = out.get()
                            if packet is None:
                                if self._stop.is_set():
                                    _request(writer, path, '41\x1e1')
                                return
                            _request(writer, path, packet)
                except (OSError, HTTPException, ValueError):
                    done.set()
                    _disconnect(reader)

            writer = threading.Thread(target=write, daemon=True, name='freedv-post')
            writer.start()
            try:
                deadline = time.monotonic() + timeout
                while not (self._stop.is_set() or done.is_set()):
                    for packet in _request(reader, path).split('\x1e'):
                        self._packet(packet, out)
                        if packet == '2':
                            deadline = time.monotonic() + timeout
                    if time.monotonic() >= deadline:
                        return
            finally:
                with self._lock:
                    self._out = None
                if not self._stop.is_set():
                    done.set()
                try:
                    out.put_nowait(None)
                except queue.Full:
                    done.set()
                writer.join(.1)


class HamDV(Reporter):
    title = 'HamDV'
    role = 'report_wo'
    host = 'hamdv.rfcake.com'

    def __init__(self, *, mode='NORAV2', modes=(), **options):
        self.mode = mode
        self.modes = modes or (mode,)
        self.quiet_until = self._next_report = 0.
        self._last_mode = self._last_call = ''
        self._viewer = None
        self._keyed = False
        if options.get('grid'):
            options['grid'] = options['grid'][:6]
        super().__init__(**options)

    def watch(self):
        # The publishing connection is write-only. The map's own list is read
        # only when the station list is requested.
        if self.publishing:
            if self._viewer is None:
                self._viewer = HamDV(mode=self.mode, modes=self.modes).start()
            return self._viewer
        if self._thread.ident is None:
            self.start()
        return self

    def close(self):
        if self._viewer:
            self._viewer.close()
        if self._thread.ident is not None:
            super().close()

    def transmit(self, on, *, mode=None):
        if self._keyed and not on:
            self.quiet_until = time.monotonic() + 2
        self._keyed = on
        self._send('tx_report', mode=mode or self.mode, transmitting=on)

    def heard(self, call, snr, *, mode=None):
        mode = mode or self.mode
        now = time.monotonic()
        if (self._keyed or now < self.quiet_until or not math.isfinite(snr)
                or call.upper() == self.auth.get('callsign')
                or mode == self._last_mode and now < self._next_report and (not call or call == self._last_call)):
            return
        self._last_mode, self._last_call = mode, call
        self._next_report = now + 1
        self._send('rx_report', callsign=call.upper(), mode=mode, snr=round(snr, 1))

    def _poll(self):
        if self.publishing:
            self._publish()
        else:
            self._view()

    def _view(self):
        """Signing on takes a call sign, so an anonymous view reads the list the map's page reads."""
        with closing(HTTPSConnection(self.host, timeout=5)) as reader:
            self._reader = reader
            while not self._stop.is_set():
                reader.request('GET', '/api/state', headers={'Accept-Encoding': 'gzip'})
                with reader.getresponse() as response:
                    body = response.read(LIMIT + 1)
                    if response.status != 200 or not body or len(body) > LIMIT:
                        raise ConnectionError
                    if response.getheader('Content-Encoding') == 'gzip':
                        body = zlib.decompressobj(31).decompress(body, 8 * LIMIT)
                self.roster.become(self._listed(json.loads(body)))
                self.ready.set()
                self._stop.wait(_VIEW_S)

    def _listed(self, state):
        roster = Roster(self.mode)
        for one in state['stations']:
            who = dict(sid=str(one['id']), callsign=one['call'], grid_square=one['grid'])
            roster.update('new_connection', who | dict(version=one['ver'], rx_only=one['rxo']))
            roster.update('freq_change', who | dict(freq=one['freq'], sideband=one['sb']))
            roster.update('tx_report', who | dict(mode=one['mode'], transmitting=one['tx'], last_tx=_utc(one['lastTx'])))
            roster.update('message_update', who | dict(message=one['msg']))
        for over in state['overs']:
            for receiver, heard in over['heard'].items():
                if over['mode'] in self.modes:
                    roster.update('rx_report', dict(callsign=over['call'], receiver_callsign=receiver, mode=over['mode'],
                                                    snr=heard['snr'], last_update=_utc(over['end'] or over['start'])))
        return roster

    def _publish(self):
        from hfhost.kiwi import KiwiError, WebSocket
        context = ssl.create_default_context()
        with socket.create_connection((self.host, 443), timeout=5) as raw, \
                context.wrap_socket(raw, server_hostname=self.host) as sock:
            try:
                ws = WebSocket.handshake(sock, self.host, 443, '/socket.io/?EIO=4&transport=websocket')
                self._reader = ws
                self._exchange(ws)
            except KiwiError as exc:
                raise ConnectionError from exc

    def _exchange(self, ws):
        incoming = ws.messages()
        if not next(incoming, b'').startswith(b'0'):
            return
        ws.send('40' + json.dumps(self.auth))
        out = queue.Queue(40)
        deadline = time.monotonic() + 50
        while not self._stop.is_set() and time.monotonic() < deadline:
            while not out.empty():
                ws.send(out.get_nowait())
            if ws._buf or ws.sock.pending() or select.select([ws.sock], [], [], .05)[0]:
                packet = next(incoming, b'')
                if not packet:
                    return
                self._packet(packet.decode(), out)
                if packet == b'2':
                    deadline = time.monotonic() + 50
