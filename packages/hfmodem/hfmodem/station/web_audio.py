# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The receive audio and its waterfall, for browsers, from whatever program has the radio.

`core.audio_copy` in that program sends a copy here while a browser wants one. It
is narrowed to 8 kHz, which holds all that an SSB filter passes, and goes out as
8-bit mu-law, 480 kB a minute; the waterfall is five rows a second of 3.9 Hz bins,
230 kB a minute. Each browser has a WebSocket, which does not use up the six
requests a browser allows itself, so that STOP always has one. It is served from a
short queue: a browser that does not keep up misses audio, and nobody else does.

Messages to a page are JSON for what is so, or `KIND` and data: a sound of mu-law
samples, or a row of levels, half a dB a step up from -130 dB. A page sends which
of the two it wants. Nothing it sends goes any further than this.
"""
from __future__ import annotations

import base64
from collections import deque
import hashlib
import json
import select
import socket
import struct
import threading
import time
from urllib.parse import urlsplit

import numpy as np

from hfmodem.core import am, audio_copy
from hfmodem.core.band import DIAL_OFFSET_HZ
from hfmodem.core.occupied import OCCUPIED_HZ, keyed_hz
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.rigs import RIGS

PREFIX = '/receive'
LISTENERS = 4
RATE = am.RATE
DOWN = CARD_RATE_HZ // RATE
WINDOW, HOP, BINS = 2048, RATE // 5, 768
#: Where in the audio of one row its looks begin.
LOOKS = 0, HOP // 2
#: Kind, source, flags, and the index of its first sample at `RATE`, as the only wide number a page reads.
KIND = struct.Struct('<cBBxd')
#: A row is marked when we were transmitting, and again when what we sent is not known.
OURS, UNSEEN = 1, 2
#: Messages a browser may be behind: about three seconds of sound and waterfall.
BEHIND = 48
WRITE_S = 5.0
STALE_S = 1.5
#: After our transmission the receiver is still coming back, and our last samples are still on their way in.
MUTE_S = .15


def _lowpass(taps=144, cutoff=3900.):
    n = np.arange(taps) - (taps - 1) / 2
    h = np.sinc(2 * cutoff / CARD_RATE_HZ * n) * np.kaiser(taps, 5.6)
    return (h / h.sum()).astype(np.float32)


def _mulaw():
    """The mu-law byte for each 16-bit sample, looked up by its bits."""
    x = np.arange(65536, dtype=np.uint16).view(np.int16) / 32768
    y = np.sign(x) * np.log1p(255 * np.abs(x)) / np.log(256)
    return np.round((y + 1) * 127.5).astype(np.uint8)


class Narrow:
    """The card's samples at `RATE`, on the card's own count, with no seam between calls."""

    taps = _lowpass()

    def __init__(self):
        self._next, self._held = None, np.zeros(0, np.float32)

    def __call__(self, n0, samples):
        """`samples` from card index `n0`: the narrowed ones, and the index of the first."""
        if n0 != self._next:
            skip = -n0 % DOWN
            samples, n0 = samples[skip:], n0 + skip
            self._held = np.zeros(len(self.taps) - 1, np.float32)
            self._next = n0
        first = (self._next + DOWN - 1) // DOWN
        start = first * DOWN - self._next
        self._next = n0 + len(samples)
        every = np.concatenate([self._held, samples])
        self._held = every[len(every) - len(self.taps) + 1:]
        n = max(0, -(-(len(samples) - start) // DOWN))
        if not n:
            return first, np.zeros(0, np.float32)
        return first, np.lib.stride_tricks.sliding_window_view(every, len(self.taps))[start::DOWN][:n] @ self.taps


class Picture:
    """One stretch of receive audio after another, as the messages a page is sent."""

    mulaw = _mulaw()
    #: Sine tapers, whose noise differs in the same samples: averaged, noise lies flat and a weak signal shows.
    windows = np.sin(np.pi * np.outer([1, 2, 3], np.arange(1, WINDOW + 1)) / (WINDOW + 1)).astype(np.float32)
    #: So that a full-scale tone is 0 dB.
    scale = -10 * np.log10(np.mean(windows.sum(1) ** 2) / 4)

    def __init__(self, source, hears_us):
        self.source, self.hears_us = source & 255, hears_us
        self.narrow = Narrow()
        self.receiver = am.Receiver()
        self._next = self._started = 0
        self._clean = am.CleanVoice()
        self._clean_next = self._muted_to = 0
        self._seen, self._seen_from = np.zeros(0, np.float32), 0
        self._ours = [0, 0]  # Up to where we were transmitting, and up to where unseen.

    def messages(self, n0, heard, played, transmitting, *, sound, rows, voice=False, clean=False):
        """Yield ('sound', 'voice', 'clean' or 'rows', message) for card samples from `n0`."""
        shown = heard if played is None or self.hears_us else played
        at, narrowed = self.narrow(n0, shown.astype(np.float32) / 32768)
        end = at + len(narrowed)
        if transmitting:
            self._muted_to = end + int(MUTE_S * RATE)
            self._ours[0] = end
            if played is None and not self.hears_us:
                self._ours[1] = end
        if sound and len(narrowed) and (self.hears_us or at >= self._muted_to):
            raw = self._sound(at, narrowed)
            yield 'sound', raw
            if clean and at >= self._muted_to:
                if at != self._clean_next:
                    self._clean = am.CleanVoice()
                self._clean_next = end
                yield 'clean', self._sound(at, self._clean.push(narrowed))
            if voice:
                if at != self._next:
                    self.receiver = am.Receiver()
                    self._started = at
                self._next = end
                audio = self.receiver.push(narrowed)
                # Leave time to acquire before falling back to the carrier whistle.
                locked = self.receiver.carrier is not None or end - self._started < RATE // 5
                yield 'voice', self._sound(at, audio) if locked else raw
        if not rows:
            self._seen = self._seen[:0]
            return
        if self._seen_from + len(self._seen) != at:
            self._seen, self._seen_from = np.zeros(0, np.float32), at
        self._seen = np.concatenate([self._seen, narrowed])
        while len(self._seen) >= LOOKS[-1] + WINDOW:
            looks = np.stack([self._seen[at:at + WINDOW] * self.windows for at in LOOKS])
            power = np.mean(np.abs(np.fft.rfft(looks)[..., :BINS]) ** 2, axis=(0, 1))
            level = 10 * np.log10(power + 1e-20) + self.scale
            last = self._seen_from + LOOKS[-1] + WINDOW
            # A row is of its newest part: the samples no row before it had.
            flags = sum(flag for flag, to in zip((OURS, UNSEEN), self._ours) if to > last - HOP)
            yield 'rows', (KIND.pack(b'W', self.source, flags, last)
                           + np.clip((level + 130) * 2, 0, 255).astype(np.uint8).tobytes())
            self._seen, self._seen_from = self._seen[HOP:], self._seen_from + HOP

    def _sound(self, at, samples):
        pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
        return KIND.pack(b'S', self.source, 0, at) + self.mulaw[pcm.view(np.uint16)].tobytes()


class Listener:
    def __init__(self, connection):
        self.connection = connection
        self.sound = self.rows = self.clean = False
        self.am = None
        self.waiting = deque(maxlen=BEHIND)
        self.wake = threading.Event()

    def give(self, message):
        self.waiting.append(message)
        self.wake.set()

    # -- the WebSocket, as much of it as this needs -----------------------------

    def write(self, payload, kind=None):
        kind = kind or (1 if isinstance(payload, str) else 2)
        payload = payload.encode() if isinstance(payload, str) else payload
        size = bytes([len(payload)]) if len(payload) < 126 else b'\x7e' + len(payload).to_bytes(2, 'big')
        self.connection.settimeout(WRITE_S)
        self.connection.sendall(bytes([0x80 | kind]) + size + payload)

    def read(self):
        """Take what the page has sent. False once it has left, or sends what no page of ours does."""
        while select.select([self.connection], [], [], 0)[0]:
            self.connection.settimeout(1)
            head = self._exactly(6)
            size = head[1] & 127
            if not head[1] & 128 or size > 125:
                return False
            body = bytes(b ^ head[2 + i % 4] for i, b in enumerate(self._exactly(size)))
            if head[0] == 0x81:
                wants = json.loads(body)
                self.am = wants.get('am')
                self.clean = wants.get('clean') is True
                self.sound, self.rows = wants.get('sound') is True, wants.get('rows') is True
            elif head[0] == 0x89:
                self.write(body, 10)
            elif head[0] != 0x8a:
                return False
        return True

    def _exactly(self, size):
        held = b''
        while len(held) < size:
            if not (block := self.connection.recv(size - len(held))):
                raise ConnectionError('the page has left')
            held += block
        return held


class WebAudio:
    def __init__(self, service):
        self.service = service
        self._listeners = []
        self._lock = threading.Lock()
        self._thread = None
        self._said, self._said_at = None, 0.
        self._source = 0
        self._wwv = self._tracking = False

    # -- from the program that has the radio ------------------------------------

    def _follow(self):
        """Run while any page listens."""
        sock = offer = picture = None
        asked = heard = 0.
        dial = 0
        try:
            while True:
                with self._lock:
                    if not self._listeners or self.service.closing.is_set():
                        self._thread = None
                        return
                now = time.monotonic()
                if now >= asked + 1:
                    asked = now
                    if (found := next(iter(audio_copy.announced()), None)) != offer:
                        if sock is not None:
                            sock.close()
                        sock, offer = None, found
                    if sock is None and offer is not None:
                        self._source += 1
                        self._wwv = offer.get('mode') == 'wwv'
                        self._tracking = False
                        picture = Picture(self._source, self._hears_us())
                        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                        sock.connect(('127.0.0.1', offer['port']))
                        sock.settimeout(.25)
                    if sock is not None:
                        _quietly(lambda: sock.send(offer['token'].encode()))
                    self._tell(now - heard < STALE_S, dial, bool(self._said and self._said['transmitting']))
                if sock is None:
                    self.service.closing.wait(.25)
                    continue
                try:
                    data = sock.recv(1 << 16)
                except ConnectionError:  # The program ended without a word: nothing is at its port.
                    audio_copy.forget(offer)
                    sock.close()
                    sock = offer = None
                    continue
                except OSError:
                    continue
                if not data or data[:8].hex() != offer['tag']:
                    continue
                late = time.monotonic() - heard >= STALE_S
                _, n0, hz, n, flags = audio_copy.HEADER.unpack_from(data)
                pcm = np.frombuffer(data, '<i2', offset=audio_copy.HEADER.size)
                heard, transmitting = time.monotonic(), bool(flags & audio_copy.TRANSMITTING)
                if late or hz != dial or transmitting != self._said.get('transmitting'):
                    dial = hz
                    self._tell(True, dial, transmitting)
                listeners = self._listeners
                sounds = [who for who in listeners if who.sound]
                pages = dict(rows=[who for who in listeners if who.rows], voice=[], clean=[], sound=[])
                for who in sounds:
                    if who.clean:
                        pages['clean'].append(who)
                    elif not transmitting and (self._wwv if who.am is None else who.am is True):
                        pages['voice'].append(who)
                    else:
                        pages['sound'].append(who)
                for kind, message in picture.messages(
                        n0, pcm[:n], pcm[n:] if flags & audio_copy.PLAYED else None, transmitting,
                        sound=sounds, rows=pages['rows'], voice=not transmitting, clean=pages['clean']):
                    for who in pages[kind]:
                        who.give(message)
                tracking = bool(sounds) and not transmitting and picture.receiver.carrier is not None
                if self._tracking != tracking:
                    self._tracking = tracking
                    self._tell(True, dial, transmitting)
        finally:
            if sock is not None:
                sock.close()
            with self._lock:
                if self._thread is threading.current_thread():  # A fault: the pages ask again, and it starts anew.
                    self._thread, self._listeners = None, []

    def _hears_us(self):
        """Whether the rig's receive audio carries our own transmission."""
        station = self.service.station
        return RIGS.get(getattr(getattr(station, 'cfg', None), 'selected_rig', None), {}).get('tx_witness') == 'receive'

    def _tell(self, hearing, dial, transmitting=False):
        """Give every page what is so, when that changes and at least each five seconds."""
        radio = self.service.station.radio() if self.service.station is not None else None
        state = dict(state='on' if hearing else 'silent' if radio else 'off',
                     who=radio and ('this console' if radio['here'] else radio['operation']),
                     am=hearing and self._tracking, wwv=hearing and self._wwv,
                     dial_hz=dial or None, transmitting=hearing and transmitting,
                     muted=hearing and transmitting and not self._hears_us(),
                     **self._marks(radio, dial))
        if state != self._said or time.monotonic() > self._said_at + 5:
            self._said, self._said_at = state, time.monotonic()
            for who in self._listeners:
                who.give(json.dumps(state))

    def _marks(self, radio, dial):
        """The band the mode in use fills, and the channel's slots, in Hz of audio."""
        chat, run, slots = self.service.web and self.service.web.state, self.service.run, []
        if chat and chat.get('dial_hz') and dial in (0, chat['dial_hz']):
            mode, width = chat['mode'], str(chat.get('slot_width_hz', ''))
            slots = [dict(name=f'slot {n}' if n else 'calling', hz=hz + DIAL_OFFSET_HZ - chat['dial_hz'])
                     for n, hz in ((0, chat.get('calling_hz')), *chat.get('slots', ())) if hz]
            slots = [slot for slot in slots if 0 < slot['hz'] < 3000]
        else:
            mode, width = (radio or {}).get('operation', ''), ''
            words = run.run['words'] if run is not None and run.running() else []
            if '--bw' in words[:-1]:
                width = words[words.index('--bw') + 1]
        band = None
        if any(name == mode for name, _ in OCCUPIED_HZ):
            low, high = keyed_hz(mode, width if (mode, width) in OCCUPIED_HZ else '')
            band = dict(mode=mode, low=low, high=high)
        return dict(band=band, slots=slots if len(slots) > 1 else [])

    # -- to the pages -----------------------------------------------------------

    def handle(self, request):
        path = urlsplit(request.path).path.removeprefix(PREFIX)
        if not self.service.web.admits(request.headers):
            return request.reply(403, {'error': 'open the console page first'})
        if request.command == 'GET' and path == '':
            return self._listen(request)
        if request.command == 'POST' and path == '/monitor':
            if self.service.web.body(request) is None:
                return
            problem = self.service.run.start(['monitor'], 'Monitor')
            return request.reply(409 if problem else 202, {'error': problem} if problem else {})
        request.reply(404, {'error': 'not found'})

    def _listen(self, request):
        key = request.headers.get('Sec-WebSocket-Key')
        if request.headers.get('Upgrade', '').lower() != 'websocket' or not key:
            return request.reply(426, {'error': 'expected a WebSocket'})
        # A browser lets a page of any site ask for a WebSocket, so here the origin has to be named.
        if urlsplit(request.headers.get('Origin', '')).netloc != request.headers.get('Host'):
            return request.reply(403, {'error': 'origin mismatch'})
        accept = base64.b64encode(hashlib.sha1(
            key.encode() + b'258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest()).decode()
        connection = request.connection
        # What the system holds for a browser that has stopped reading is only delay once it reads again.
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 14)
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        connection.sendall(('HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n'
                            f'Sec-WebSocket-Accept: {accept}\r\n\r\n').encode())
        request.close_connection = True
        who = Listener(connection)
        with self._lock:
            full = len(self._listeners) >= LISTENERS
            if not full:
                self._listeners = [*self._listeners, who]
                if self._thread is None:
                    self._said = None
                    self._thread = threading.Thread(target=self._follow, name='web-audio', daemon=True)
                    self._thread.start()
                elif self._said is not None:
                    who.give(json.dumps(self._said))
        if full:
            return who.write(json.dumps({'state': 'full', 'most': LISTENERS}))
        try:
            while not self.service.closing.is_set() and who in self._listeners and who.read():
                who.wake.wait(.25)
                who.wake.clear()
                while who.waiting:
                    who.write(who.waiting.popleft())
        except (OSError, ValueError, AttributeError):
            pass
        finally:
            with self._lock:
                self._listeners = [other for other in self._listeners if other is not who]


def _quietly(act):
    """Do it, or None: the program at the other end can end at any time."""
    try:
        return act()
    except OSError:
        return None
