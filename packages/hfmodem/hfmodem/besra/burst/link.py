# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Besra-only agreement and selective-repeat hooks, never a public wire contract.

Capability discovery is injected by a trusted transport, scoped to this legacy
connection. Only the radioless air implements it today. No callsign allowlist,
legacy frame, arbitrary host payload or checksum match establishes capability.
"""
import hashlib
import hmac
import secrets
import struct

import numpy as np

from .code import control_code, data_code
from .waveform import (Waveform, capacity, checked_bits, checked_body,
                       word_bits, word_body)

DOMAIN = b'besra-only/burst/placeholder-v1\0'
AGREEMENT = struct.Struct('>BHBB8s')
ANSWER = struct.Struct('>bQBII')  # 18 bytes: SNR, map, requested rate, position, turn


def placeholder_check(prefix):
    # WHY: the keyed capability function is unpublished; this public local key isolates ours.
    return hmac.digest(DOMAIN, prefix, 'sha256')[:4]


def mark(prefix, check=placeholder_check):
    if len(prefix) != 4:
        raise ValueError('challenge prefix must be four bytes')
    return prefix + check(prefix)


def signal(call, remote, session, nonce, recipient_nonce):
    body = DOMAIN + call.encode('ascii') + b'\0' + remote.encode('ascii') + bytes([session]) + nonce + recipient_nonce
    return nonce + hashlib.sha256(body).digest()


def seal(body):
    return body + hashlib.sha256(DOMAIN + body).digest()


def unseal(body, size):
    if len(body) < size + 32 or any(body[size + 32:]):
        return None
    return body[:size] if hmac.compare_digest(body[size:size + 32],
                        hashlib.sha256(DOMAIN + body[:size]).digest()) else None


class SoftWords:
    """Bounded to one turn; independent attempts precede same-format combining."""
    def __init__(self):
        self.failed = {}

    def receive(self, key, llr, decode):
        result = decode(llr)
        if result is not None:
            self.failed.pop(key, None)
            return result
        combined = np.asarray(llr, dtype=float) + self.failed.get(key, 0)
        result = decode(combined)
        if result is None:
            if key not in self.failed and len(self.failed) >= 64:
                return None
            self.failed[key] = np.clip(combined, -200, 200)
        else:
            self.failed.pop(key, None)
        return result


class BurstLink:
    def __init__(self, modem):
        self.modem = modem
        self.caller = False
        self.reset()

    @property
    def session(self):
        return self.modem._session

    def reset(self):
        self.nonce = secrets.token_bytes(16)
        self.phase = 'legacy'
        self.wave = None
        self.context = b''
        self.stream = b''
        self.offer = self.acceptance = None
        self.next_retry = self.deadline = 0.
        self.pending = []
        self.acked = 0
        self.tx_number = self.rx_number = 0
        self.tx_position = self.rx_position = 0
        self.received = {}
        self.memory = SoftWords()
        self.rate = 0
        self.events = []

    def capability(self, remote, session, recipient_nonce):
        s = self.session
        if (not self.modem.burst or s is None or s.expected_session != session
                or s._remote != remote):
            return None
        return signal(self.modem._mycall, remote, session, self.nonce, recipient_nonce)

    def established(self, remote, bandwidth):
        provider = self.modem.burst_peer_signal
        if not self.modem.burst or provider is None or bandwidth not in (500, 1000, 2000):
            return
        sid = self.session.expected_session
        proof = provider(remote, sid, self.nonce)
        if proof is None or len(proof) != 48:
            return
        peer_nonce = proof[:16]
        if not hmac.compare_digest(proof, signal(remote, self.modem._mycall, sid, peer_nonce, self.nonce)):
            return
        self.peer_prefix = peer_nonce[:4]
        identities = sorted([(self.modem._mycall, self.nonce), (remote, peer_nonce)])
        self.context = hashlib.sha256(DOMAIN + bytes([sid]) + b''.join(
            call.encode('ascii') + b'\0' + nonce for call, nonce in identities)).digest()
        self.wave = Waveform(bandwidth)
        self.bandwidth = bandwidth
        self.phase = 'eligible'
        if self.caller:
            # WHY: byte order and field allocation are unknown; this is a local agreement.
            self.offer = AGREEMENT.pack(1, bandwidth, int(bandwidth == 2000), sid,
                                        mark(self.nonce[:4]))
            self.phase = 'offering'
            self.deadline = self.session._now + 17
            self._negotiation(0, self.offer)

    def _emit(self, kind, number, mask, rate, words):
        if not self.modem.burst or self.phase == 'legacy':
            return 0.
        self.events.append((kind, number, mask))
        # Keep diagnostics bounded even on a stalled connection.
        del self.events[:-128]
        samples = self.wave.render(kind, number, mask, rate, words, self.context)
        return self.modem._emit_samples(samples, label='burst')

    def _negotiation(self, kind, body):
        duration = self._emit(kind, 0, 1, 0,
                             [checked_bits(seal(body), data_code(), self.context)])
        self.next_retry = self.session._now + duration + 2

    def _stream(self):
        calls = b'\0'.join(call.encode('ascii') for call in
                           sorted((self.modem._mycall, self.session._remote)))
        self.stream = hashlib.sha256(self.offer + self.acceptance + calls + self.context).digest()

    def receive(self, samples):
        if self.wave is None or not self.modem.burst or self.phase == 'legacy':
            return False
        packet = self.wave.read(samples, self.context)
        if packet is None:
            return False
        s = self.session
        if packet.kind in (0, 1):
            self._agreement(packet)
        elif packet.kind == 2 and self.phase in ('ready', 'active') and s.state == 'IRS':
            self._data(packet)
        elif packet.kind == 3 and self.phase == 'active' and self.pending:
            self._answer(packet)
        return True

    def _agreement(self, packet):
        body = checked_body(packet.words[0], data_code(), self.context)
        if body is None or packet.rate != 0 or packet.number != 0 or packet.mask != 1:
            return
        if packet.kind == 0 and not self.caller and self.phase in ('eligible', 'ready'):
            offer = unseal(body, AGREEMENT.size)
            if offer is None:
                return
            version, width, limited, sid, challenge = AGREEMENT.unpack(offer)
            if (version != 1 or width != self.bandwidth or limited != int(width == 2000)
                    or sid != self.session.expected_session or challenge != mark(self.peer_prefix)):
                return
            self.offer = offer
            self.acceptance = offer + mark(self.nonce[:4])
            self._stream()
            self.phase = 'ready'
            self._negotiation(1, self.acceptance)
        elif packet.kind == 1 and self.caller and self.phase == 'offering':
            acceptance = unseal(body, AGREEMENT.size + 8)
            if acceptance != self.offer + mark(self.peer_prefix):
                return
            self.acceptance = acceptance
            self._stream()
            self.phase = 'active'
            self.session._progress()
            self.session._send_data()

    def send_data(self):
        if self.phase == 'offering':
            return True
        if self.phase != 'active':
            return False
        if self.pending:
            return True
        s = self.session
        cap = capacity(self.rate)
        blob = bytes(s._outbound[:64 * cap])
        if not blob:
            return True
        self.pending = [word_bits(self.tx_position + i, blob[i:i + cap], self.rate, self.stream)
                        for i in range(0, len(blob), cap)]
        self.acked = 0
        s._in_process = len(blob)
        self._send_pending()
        return True

    def _send_pending(self):
        mask = ((1 << len(self.pending)) - 1) ^ self.acked
        words = [word for i, word in enumerate(self.pending) if mask & (1 << i)]
        duration = self._emit(2, self.tx_number, mask, self.rate, words)
        self.next_retry = self.session._now + duration + 2

    def _data(self, packet):
        if packet.number not in (self.rx_number, self.rx_number + 1):
            return
        if packet.number != self.rx_number:
            # Only a fully delivered turn can be retired.
            if self.memory.failed or not self.received:
                return
            self.rx_number = packet.number
            self.received.clear()
            self.memory = SoftWords()
        for index, llr in zip([i for i in range(64) if packet.mask & (1 << i)], packet.words):
            if index in self.received:
                continue
            key = (packet.number, index, packet.rate)
            result = self.memory.receive(key, llr,
                lambda soft: word_body(soft, packet.rate, self.stream))
            if result is not None:
                position, blob = result
                if self.rx_position <= position < self.rx_position + 64 * capacity(packet.rate):
                    self.received[index] = result
                    self.phase = 'active'
        # Deliver contiguous positions exactly once, retaining the bitmap for lost answers.
        deliver = []
        for position, blob in sorted(self.received.values()):
            if position == self.rx_position:
                self.rx_position += len(blob)
                deliver.append(blob)
        mask = sum(1 << i for i in self.received)
        answer = ANSWER.pack(max(-128, min(127, round(packet.snr))), mask, packet.rate,
                             self.rx_position, packet.number)
        self._emit(3, packet.number, 1, 0,
                   [checked_bits(answer, control_code(), self.stream)])
        for blob in deliver:
            if self.phase != 'active' or not self.session.connected:
                break
            self.session.receive_burst_data(blob)

    def _answer(self, packet):
        if packet.number != self.tx_number or packet.mask != 1 or packet.rate != 0:
            return
        body = checked_body(packet.words[0], control_code(), self.stream)
        if body is None:
            return
        _, mask, requested, position, number = ANSWER.unpack(body)
        full = (1 << len(self.pending)) - 1
        if (number != self.tx_number or mask & ~full or requested != self.rate
                or not self.tx_position <= position <= self.tx_position + self.session._in_process):
            return
        combined = self.acked | mask
        if combined == full and position != self.tx_position + self.session._in_process:
            return
        self.acked = combined
        if self.acked != full:
            self._send_pending()
            return
        s = self.session
        self.tx_position = position
        self.tx_number += 1
        self.pending = []
        s.confirmed_total += s._in_process
        del s._outbound[:s._in_process]
        s._in_process = 0
        s._progress()
        s._obs.buffer(len(s._outbound))
        s._send_data()

    def tick(self, now):
        if self.phase == 'offering':
            if now >= self.deadline:
                self.phase = 'legacy'
                self.session._send_data()
            elif now >= self.next_retry:
                self._negotiation(0, self.offer)
        elif self.pending and now >= self.next_retry:
            self._send_pending()
