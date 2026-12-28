# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Ion HF link frames, tiny messages, acknowledgements, and PHY user words."""
from dataclasses import dataclass
from math import isfinite
from zlib import crc32

REQUEST, DATA, FULL_ACK, STREAM = 1, 3, 4, 5
POLL, TURN, IDLE, DISCONNECT, DISCONNECT_ACK = 3, 4, 5, 6, 7

TURN_FLAG = 1
DISCONNECT_FLAG = 2
RETAINED_FLAG = 4
COMPRESS_FLAG = 8

FRAME_SIZES = (32, 180)
PAYLOAD_SIZES = {32: 22, 180: 170}

ENTRY_SNR = (-12., -9., -8., -6.5, -4.5, -3., -.5, 2., 6.5, 2.5, 5.5,
             8., 12., 13.5, 15.5, 20.5, 23.5)

ACK_KINDS = {
    (0, 0, False): 1, (0, 0, True): 8,
    (1, 0, False): 9, (1, 0, True): 12,
    (2, 0, False): 10, (2, 0, True): 13,
    (0, 1, False): 11, (0, 1, True): 14,
    (0, 2, False): 0, (0, 2, True): 15,
}
ACK_REPORTS = {kind: report for report, kind in ACK_KINDS.items()}


@dataclass(frozen=True)
class Frame:
    kind: int
    flags: int = 0
    field: int = 0
    payload: bytes = b''

    @property
    def turn(self):
        return bool(self.flags & TURN_FLAG)

    @property
    def disconnect(self):
        return bool(self.flags & DISCONNECT_FLAG)

    @property
    def retained(self):
        return bool(self.flags & RETAINED_FLAG)


@dataclass(frozen=True)
class User:
    code: int
    session: int
    high: int

    @property
    def burst(self):
        return self.high & 3

    @property
    def harq(self):
        return self.high >> 2

    @property
    def tiny(self):
        return self.high if self.code == 14 else None


@dataclass(frozen=True)
class Answer:
    snr_db: int
    channel: int = 0
    compression: bool = False
    slice: int = 0
    capabilities: int = 0


@dataclass(frozen=True)
class Ack:
    burst: int
    bitmap: int
    snr_db: int
    turn: bool = False
    disconnect: bool = False
    retained: bool = False
    channel: int = 0
    slice: int = 0
    delivered: int | None = None
    effective_snr_db: int | None = None
    spread_ms: float | None = None
    doppler_hz: float | None = None
    narrowed: bool = False


def _u24(value):
    if not 0 <= value < 1 << 24:
        raise ValueError('a 24-bit value is out of range')
    return value.to_bytes(3, 'little')


def pack(frame, size=None):
    """Pack one 32- or 180-byte full frame, including its CRC."""
    if size is None:
        size = 32 if len(frame.payload) <= 22 else 180
    if size not in FRAME_SIZES:
        raise ValueError('an Ion frame is 32 or 180 bytes')
    payload = bytes(frame.payload)
    if len(payload) > PAYLOAD_SIZES[size]:
        raise ValueError(f'{len(payload)} bytes do not fit a {size}-byte frame')
    if not 0 <= frame.kind <= 255 or not 0 <= frame.flags <= 255:
        raise ValueError('frame kind and flags are bytes')
    body = bytes((frame.kind, frame.flags)) + _u24(frame.field) + bytes((len(payload),)) + payload
    body = body.ljust(size - 4, b'\0')
    return body + crc32(body).to_bytes(4, 'little')


def read(raw):
    """Read and validate one full frame."""
    raw = bytes(raw)
    if len(raw) not in FRAME_SIZES:
        raise ValueError('an Ion frame is 32 or 180 bytes')
    if crc32(raw[:-4]) != int.from_bytes(raw[-4:], 'little'):
        raise ValueError('bad frame check')
    length = raw[5]
    if length > len(raw) - 10:
        raise ValueError('payload length exceeds the frame')
    return Frame(raw[0], raw[1], int.from_bytes(raw[2:5], 'little'), raw[6:6 + length])


def user_word(level, session, *, burst=0, harq=0, tiny=None):
    """Pack the PHY user word for a data, control, or tiny burst."""
    if not 0 <= session <= 255:
        raise ValueError('session is a byte')
    if tiny is not None:
        if not 0 <= tiny <= 15:
            raise ValueError('tiny kind is a nibble')
        code, high = 14, tiny
    else:
        if not 0 <= level <= 16:
            raise ValueError('level is outside the baseline ladder')
        code = level if level <= 4 else level - 3
        if not 0 <= burst <= 3 or not 0 <= harq <= 3:
            raise ValueError('burst and HARQ checks are two bits')
        high = burst | harq << 2
    return code | session << 4 | high << 12


def control_user(session):
    if not 0 <= session <= 255:
        raise ValueError('session is a byte')
    return 15 | session << 4


def read_user(word):
    if not 0 <= word <= 0xffff:
        raise ValueError('user word is 16 bits')
    return User(word & 15, word >> 4 & 255, word >> 12)


def level_of(word, ofdm=False):
    """The ladder level named by a data user word; codes 2–4 need the PHY family."""
    code = read_user(word).code
    if code <= 4 and not ofdm:
        return code
    if 2 <= code <= 13:
        return code + 3
    return None


def _report(value):
    return max(0, min(63, round(value) + 24))


def _snr(value):
    return value - 24


def answer(answer):
    if answer.channel not in range(4) or answer.slice not in range(3):
        raise ValueError('bad channel class or slice')
    return (_report(answer.snr_db) | answer.channel << 6 | answer.compression << 8
            | answer.slice << 9 | (answer.capabilities & 15) << 11)


def read_answer(extra):
    if extra & 0x8000:
        raise ValueError('reserved answer bit is set')
    return Answer(_snr(extra & 63), extra >> 6 & 3, bool(extra & 0x100),
                  extra >> 9 & 3, extra >> 11 & 15)


def ack_kind(channel=0, slice=0, retained=False):
    try:
        return ACK_KINDS[channel, slice, bool(retained)]
    except KeyError:
        raise ValueError('bad ACK channel class or slice') from None


def tiny_ack(ack):
    """The tiny kind and extra word for an acknowledgement."""
    if not 0 <= ack.burst <= 3 or not 0 <= ack.bitmap <= 0x3f:
        raise ValueError('a tiny ACK carries at most six frame bits')
    extra = (ack.burst | ack.bitmap << 2 | _report(ack.snr_db) << 8
             | bool(ack.turn) << 14 | bool(ack.disconnect) << 15)
    return ack_kind(ack.channel, ack.slice, ack.retained), extra


def read_tiny_ack(kind, extra):
    try:
        channel, slice, retained = ACK_REPORTS[kind]
    except KeyError:
        raise ValueError('not a tiny ACK kind') from None
    return Ack(extra & 3, extra >> 2 & 0x3f, _snr(extra >> 8 & 63),
               bool(extra & 0x4000), bool(extra & 0x8000), retained, channel, slice)


def _spread(value, step):
    return 255 if value is None or not isfinite(value) else max(0, min(254, round(value / step)))


def full_ack(ack, session):
    """A packed 32-byte full ACK frame."""
    if ack.delivered is None:
        raise ValueError('a full ACK needs the delivered offset')
    report = (ack.channel & 3) | (ack.slice & 3) << 2 | bool(ack.narrowed) << 4
    payload = (bytes((ack.burst & 3,)) + ack.bitmap.to_bytes(8, 'little')
               + bytes((_report(ack.snr_db),)) + _u24(ack.delivered)
               + bytes((report, _report(ack.effective_snr_db if ack.effective_snr_db is not None else ack.snr_db),
                        _spread(ack.spread_ms, .25), _spread(ack.doppler_hz, .25))))
    flags = ack.turn * TURN_FLAG | ack.disconnect * DISCONNECT_FLAG | ack.retained * RETAINED_FLAG
    return pack(Frame(FULL_ACK, flags, session, payload), 32)


def read_full_ack(frame):
    if isinstance(frame, (bytes, bytearray, memoryview)):
        frame = read(frame)
    if frame.kind != FULL_ACK or len(frame.payload) != 17:
        raise ValueError('not a full ACK')
    p = frame.payload
    report = p[13]
    value = lambda byte, step: None if byte == 255 else byte * step
    return Ack(p[0] & 3, int.from_bytes(p[1:9], 'little'), _snr(p[9]),
               bool(frame.flags & TURN_FLAG), bool(frame.flags & DISCONNECT_FLAG),
               bool(frame.flags & RETAINED_FLAG), report & 3, report >> 2 & 3,
               int.from_bytes(p[10:13], 'little'), _snr(p[14]),
               value(p[15], .25), value(p[16], .25), bool(report & 0x10))


def call_frame(caller, called, highest, session):
    words = f'{caller.upper()} {called.upper()} {highest}'.encode('ascii')
    return pack(Frame(REQUEST, 0, session, words[:22]), 32)


def read_call(frame):
    if isinstance(frame, (bytes, bytearray, memoryview)):
        frame = read(frame)
    if frame.kind != REQUEST:
        raise ValueError('not a connection request')
    try:
        caller, called, highest = frame.payload.decode('ascii').split()
        highest = int(highest)
    except (UnicodeDecodeError, ValueError):
        raise ValueError('bad connection request') from None
    if not 0 <= highest <= 16:
        raise ValueError('bad highest level')
    return caller, called, highest


def data_frame(offset, payload, *, turn=False, disconnect=False, retained=False, size=180):
    flags = turn * TURN_FLAG | disconnect * DISCONNECT_FLAG | retained * RETAINED_FLAG
    return pack(Frame(DATA, flags, offset & 0xffffff, bytes(payload)), size)


def widen(value, near):
    """Widen a modulo-2²⁴ stream position to the closest value around `near`."""
    base = near & ~0xffffff
    return min((base - (1 << 24) + value, base + value, base + (1 << 24) + value),
               key=lambda candidate: abs(candidate - near))
