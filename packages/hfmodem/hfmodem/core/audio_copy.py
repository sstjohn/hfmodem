# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A copy of the receive audio, for the station console to show and play.

Whatever process has the sound card open can be asked for what it captures. It
says where in a file of its own, and a thread of its own waits there on a loopback
UDP socket: until somebody asks, a captured block costs one comparison, and while
somebody listens it costs one append. The copy is sent as datagrams that nobody
waits for, so a console that stalls or dies loses audio and holds nothing up.
Several consoles can listen at once: each asks again every second, and is forgotten
when it stops.
"""
from __future__ import annotations

import atexit
from collections import deque
from contextlib import contextmanager, suppress
import hmac
import json
import os
import secrets
import socket
import struct
import threading
import time

import numpy as np

from . import claim
from .rates import CARD_RATE_HZ

#: Tag, first sample's index on the card, dial in Hz or 0, frames, flags. PCM follows as
#: int16: what was captured, then what was played in the same frames if `PLAYED` is set.
HEADER = struct.Struct('<8sQIHH')
TRANSMITTING, PLAYED = 1, 2
#: Small enough for one datagram with both lanes under macOS's 9216-byte limit.
FRAMES = 2000
STEP_S = .1
#: How long after it last asked a console is still sent audio.
ASKED_S = 3.0
#: Blocks kept while the sender is late: 5 s at the station's block size.
KEPT = 2048

#: The capture this process offers, the dial it listens on where known, and whether
#: `core.audio.play_drained` is playing a transmission.
offered = None
dial_hz = int(os.environ.get('HFMODEM_CAPTURE_DIAL_HZ') or 0)
_playing = False


def announcement(tag):
    return claim.state_dir() / f'receive-{tag}.json'


def announced():
    """What the programs with audio to offer say of it, the latest to begin first."""
    found = []
    try:
        for path in claim.state_dir().glob('receive-*.json'):
            with suppress(OSError, ValueError, AttributeError):
                offer = json.loads(path.read_text(encoding='utf-8'))
                if {'port', 'token', 'tag'} <= offer.keys() and path == announcement(offer['tag']):
                    found.append((path.stat().st_mtime_ns, offer['tag'], offer))
    except (OSError, claim.ClaimError):
        return []
    return [offer for *_, offer in sorted(found, key=lambda each: each[:2], reverse=True)]


def forget(offer):
    """Remove what a program that has ended left behind."""
    with suppress(OSError, claim.ClaimError):
        announcement(offer['tag']).unlink()


class AudioCopy:
    """The copy of one capture. `source` is whatever its owner knows the capture by."""

    def __init__(self, source=None):
        self.source = source
        self._blocks = deque(maxlen=KEPT)
        self._asked = {}  # Until when each console that asked is sent audio.
        self._at = 0
        self._closed = False
        self._token, self._tag = secrets.token_urlsafe(24), secrets.token_bytes(8)
        self._address = None
        self._thread = threading.Thread(target=self._run, name='audio-copy', daemon=True)
        self._thread.start()

    def block(self, n0, samples, sent=None, *, transmitting=False):
        """One captured block, float32 or int16, which must not change afterwards. `sent` is its
        `audio_io.blocks` entry. Never waits."""
        if self._asked:
            self._blocks.append((n0, samples, sent, transmitting or _playing or sent is not None))

    def next(self, samples, transmitting=False):
        """The block after the last one, for an owner that keeps no count."""
        self.block(self._at, samples, transmitting=transmitting)
        self._at += len(samples)

    def close(self):
        self._closed = True
        with suppress(OSError):
            if self._address is not None:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as wake:
                    wake.sendto(b'', self._address)

    def _run(self):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.bind(('127.0.0.1', 0))
                self._address = sock.getsockname()
                self._announce()
                try:
                    self._serve(sock)
                finally:
                    forget(dict(tag=self._tag.hex()))
        except (OSError, claim.ClaimError):
            pass  # The capture goes on; only the page has nothing to show.

    def _announce(self):
        path = announcement(self._tag.hex())
        path.parent.mkdir(parents=True, exist_ok=True)
        draft = path.with_suffix('.draft')
        with open(os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w', encoding='utf-8') as stream:
            json.dump(dict(port=self._address[1], token=self._token, tag=self._tag.hex(),
                           mode=os.environ.get('HFMODEM_CAPTURE_MODE')), stream)
        os.replace(draft, path)

    def _serve(self, sock):
        due = 0.
        while not self._closed:
            now = time.monotonic()
            if self._asked and now >= min(self._asked.values()):
                self._asked = {who: until for who, until in self._asked.items() if until > now}
                if not self._asked:
                    self._blocks.clear()
            sock.settimeout(max(.001, due - now) if self._asked else None)
            try:
                asked, address = sock.recvfrom(256)
                if hmac.compare_digest(asked, self._token.encode()):
                    if not self._asked:
                        due = time.monotonic() + STEP_S
                    self._asked = {**self._asked, address: time.monotonic() + ASKED_S}
            except OSError:
                pass  # Nothing asked, or Windows reporting that a console is gone.
            if self._asked and time.monotonic() >= due:
                due = time.monotonic() + STEP_S
                self._send(sock)

    def _send(self, sock):
        for start, transmitting, heard, played in self._runs():
            for at in range(0, len(heard), FRAMES):
                lanes = [heard[at:at + FRAMES]] + ([played[at:at + FRAMES]] if played is not None else [])
                flags = TRANSMITTING * transmitting | PLAYED * (played is not None)
                data = (HEADER.pack(self._tag, start + at, dial_hz or 0, len(lanes[0]), flags)
                        + b''.join(map(_pcm, lanes)))
                for console in self._asked:
                    with suppress(OSError):
                        sock.sendto(data, console)

    def _runs(self):
        """What has been captured since the last look, as stretches with no block missing."""
        blocks = []
        with suppress(IndexError):
            while True:
                blocks.append(self._blocks.popleft())
        while blocks:
            start, end, n, transmitting = blocks[0][0], blocks[0][0], 0, blocks[0][3]
            while n < len(blocks) and blocks[n][0] == end and blocks[n][3] == transmitting:
                end += len(blocks[n][1])
                n += 1
            run, blocks = blocks[:n], blocks[n:]
            played = None
            if any(sent is not None for _, _, sent, _ in run):
                played = np.zeros(end - start, np.float32)
                for n0, _, sent, _ in run:
                    if sent is not None:
                        at = n0 - start + sent[2]
                        played[at:at + len(sent[3])] = sent[3]
            yield start, transmitting, np.concatenate([samples for _, samples, _, _ in run]), played


def _pcm(samples):
    if samples.dtype == np.int16:
        return samples.astype('<i2', copy=False).tobytes()
    return (np.clip(samples, -1., 1.) * 32767).astype('<i2').tobytes()


def offer(source=None, rate=CARD_RATE_HZ):
    """Offer the capture just opened, in place of any before it. The capture does without where that fails."""
    global offered
    withdraw()
    if rate == CARD_RATE_HZ:
        with suppress(OSError, RuntimeError):
            offered = AudioCopy(source)
    return offered


def captured(source, samples, *, transmitting=False):
    """The next block `source` captured, copied if `source` is what is offered. Never waits."""
    if (copy := offered) is not None and copy.source is source:
        copy.next(samples, transmitting)


def withdraw(source=None):
    """End the offer, or only `source`'s when one is named."""
    global offered
    copy = offered
    if copy is not None and (source is None or copy.source is source):
        offered = None
        copy.close()


@atexit.register
def _leave():
    if offered is not None:
        forget(dict(tag=offered._tag.hex()))


@contextmanager
def playing():
    """Around a transmission played on a stream that does not report what it plays."""
    global _playing
    _playing = True
    try:
        yield
    finally:
        _playing = False
