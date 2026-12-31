# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Unsigned mail station reports with a common text and binary grammar."""
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from binascii import crc_hqx
from itertools import islice
import hashlib
import math
import re
import sqlite3
import time

from ..bateleur.ale.gateway import MODES, SERVICE, WIDTHS as ALE_WIDTHS, destination, protocol
from ..bateleur.ale.history import History, WEEK
from ..core.band import AMATEUR_HF_BANDS
from ..core.occupied import SABIR_FORMS

MAX_TEXT = 90
BINARY_TAG = 50
PREFIXES = (b'<GW:', bytes([BINARY_TAG]))
ALPHABET = ' ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
MODE_CODES = 'ABDHIMPRTVS'
BINARY_WIDTHS = (*ALE_WIDTHS, 1500)

WIDTHS = dict(AETHER=(500, 2300), BURST=(500, 1000, 2000, 2400),
              DATA2G=(500, 1200, 2300), PACKET=(500,), ION=(2450,), MODEM73=(2400,), OHF2800=(500, 2800),
              MERCURY=(500, 2300, 2750), PACTOR=(500, 2500), RPR=(500,), SABIR=tuple(SABIR_FORMS),
              ARDOP=(200, 500, 1000, 2000), VARA=(500, 2300, 2750))
LETTERS = {mode: code for code, mode in MODES.items()}
CALL = re.compile(r'(?=[A-Z0-9]*[A-Z])(?=[A-Z0-9]*[0-9])[A-Z0-9]{3,9}')
DIAL = re.compile(r'([1-9][0-9]{3,4})(?:\.([0-9]{1,3}))?')
HOURS = re.compile(r'[0-9]{2}-[0-9]{2}(?:,[0-9]{2}-[0-9]{2})*')


def office_tag(domain):
    return int.from_bytes(hashlib.sha256(domain.lower().encode('ascii')).digest()[:3], 'big') >> 6


def band(dial):
    return next((m for lo, hi, m in (*AMATEUR_HF_BANDS, (50, 54, 6)) if lo * 1e6 <= dial <= hi * 1e6), None)


def schedule(scans):
    if not scans:
        return '24'
    spans = []
    start = None
    for minute in range(61):
        if minute == 60 or minute in scans:
            if start is not None:
                spans.append(f'{start:02}-{minute:02}')
                start = None
        elif start is None:
            start = minute
    return ','.join(spans)


def home_hours(gateway, now, scans):
    if not gateway.listen:
        start = hashlib.sha256(gateway.settings['call'].encode()).digest()[0] % 31
        home = range(start, start + 30)
    else:
        hour = now // 3600 * 3600
        home = [m for m in range(60) if any(
            (hour + m*60 - w['at_s']) % w['every_s'] < w['length_s'] for w in gateway.listen)]
    return schedule((set(range(60)) - set(home)) | set(scans))


@dataclass(frozen=True)
class Notice:
    call: str
    services: tuple
    dials: tuple
    pairs: tuple
    hours: str
    names: tuple = ()
    carry: bool = False
    routes: tuple = ()
    internet: bool = False
    route_first: bool = field(default=False, compare=False)
    span: int = field(default=0, compare=False)

    def codes(self):
        yield from self.services
        if self.carry:
            yield 'CI' if self.internet else 'C'
        for tag, hops, age in self.routes:
            yield f'O{tag:05X}/{4*hops + age}'

    @property
    def gateway(self):
        ssid = next((s[3:] for s in self.services if s.startswith('RP/')), '')
        return self.call + ('-' + ssid if ssid else '')

    def variants(self):
        for limit in range(len(self.routes), -1, -1):
            yield from replace(self, routes=self.routes[:limit])._sizes()

    def _sizes(self):
        for n in range(len(self.names), 0, -1):
            yield replace(self, names=self.names[:n])
        for count in range(len(self.dials), 0, -1):
            for size in range(len(self.pairs), 0, -1):
                yield replace(self, dials=self.dials[:count], pairs=self.pairs[:size], names=())

    def fields(self, *, compact=False):
        codes = []
        for pair in self.pairs:
            mode, width = pair.split('/')
            codes.append('P' if pair == 'PACTOR/2500' else LETTERS[mode] + width)
        dials = (khz(d).removesuffix('.0') if compact else khz(d) for d in self.dials)
        return ';'.join((','.join(self.codes()), ','.join(dials),
                         ','.join(codes), self.hours))

    def text(self):
        names = '<GWM:' + ','.join(self.names) + '>' if self.names else ''
        return '<GW:' + self.fields() + '>' + names

    def plain(self):
        return self.fields(compact=True) + (';GWM:' + ','.join(self.names) if self.names else '')

    def binary(self, *, size=None):
        flags = (int('RP' in self.services) | int('WL' in self.services) << 1
                 | int(self.hours != '24') << 2 | int(size is not None) << 3)
        data = bytearray((BINARY_TAG, 0x10 | flags))
        if size is not None:
            data.extend(pack_call(self.call))
        ssid = next((int(s[3:]) for s in self.services if s.startswith('RP/')), 0)
        extra = bytearray()
        scheduled = self.hours != '24'
        if len(self.routes) > 1:
            raise ValueError('one binary route')
        if size == 22 and self.carry and self.routes and not scheduled:
            if self.route_first:
                return replace(self, carry=False, internet=False).binary(size=size)
            return replace(self, routes=()).binary(size=size)
        if self.carry:
            extra.append(0xB2 if self.internet else 0xB0)
        if self.routes:
            tag, hops, age = self.routes[0]
            n = hops * 4 + age
            if size == 22 and scheduled:
                # A single schedule and route share the five remaining floor bytes.
                spans = self.hours.split(',')
                start, stop = map(int, spans[self.span % len(spans)].split('-'))
                data[1] += 0x10
                service = 2 if self.internet else int(self.carry)
                extra = (service << 35 | start << 29 | stop << 23 | tag << 5 | n).to_bytes(5, 'big')
                scheduled = False
            else:
                extra.append(0xB1)
                extra.extend(0xC0 | (tag >> shift & 63) for shift in (12, 6, 0))
                extra.append(0xC0 | n)
        count = len(self.pairs) + len(extra)
        if len(self.names) > 15 or len(self.dials) > 16 or count > 15:
            raise ValueError('too many entries')
        data.extend((ssid << 4 | (len(self.dials) - 1), count << 4 | len(self.names)))
        for dial in self.dials:
            data.extend(dial.to_bytes(4, 'big'))
        for pair in self.pairs:
            mode, width = pair.split('/')
            if mode == 'MODEM73':
                data.append(0xB5)
            elif mode == 'OHF2800':
                data.append(0xB3 if width == '500' else 0xB4)
            else:
                data.append(MODE_CODES.index(LETTERS[mode]) << 4 | BINARY_WIDTHS.index(int(width)))
        data.extend(extra)
        if scheduled:
            spans = self.hours.split(',')
            data.append(len(spans))
            for span in spans:
                data.extend(map(int, span.split('-')))
        for call in self.names:
            data.extend(pack_call(call))
        if size is not None:
            if len(data) > size - 2:
                raise ValueError('report too long')
            data = data.ljust(size - 2, b'\0')
        return bytes(data) + crc_hqx(data, 65535).to_bytes(2, 'big')


def khz(dial):
    return f'{dial / 1000:.3f}'.rstrip('0') if dial % 1000 else f'{dial // 1000}.0'


def pack_call(call):
    value = 0
    for c in call.ljust(9):
        value = value * 40 + ALPHABET.index(c)
    return value.to_bytes(6, 'big')


def unpack_call(data):
    value = int.from_bytes(data, 'big')
    call = ''
    for _ in range(9):
        value, index = divmod(value, 40)
        call = ALPHABET[index] + call
    if value:
        raise ValueError('bad call')
    return call.rstrip()


def unpack(source, body):
    if len(body) < 11 or body[1] >> 4 not in (1, 2) or crc_hqx(body, 65535):
        raise ValueError('bad version or check')
    flags = body[1]
    data = iter(body[2:-2])

    def take(n):
        chunk = bytes(islice(data, n))
        if len(chunk) != n:
            raise ValueError('truncated report')
        return chunk

    if flags & 8:
        call = unpack_call(take(6))
        if source and call != source:
            raise ValueError('sender mismatch')
        source = call
    address, counts = next(data), next(data)
    services = (['RP'] if flags & 1 else []) + ([f'RP/{address >> 4}'] if address >> 4 else [])
    if flags & 2:
        services.append('WL')
    dials = [khz(int.from_bytes(take(4), 'big')) for _ in range((address & 15) + 1)]
    codes = []
    pairs = take(counts >> 4)
    hours = '24'
    if flags >> 4 == 2:
        if len(body) != 22 or flags & 12 != 12 or len(pairs) != 6:
            raise ValueError('bad floor report')
        packed = int.from_bytes(pairs[1:], 'big')
        pairs = pairs[:1]
        service = packed >> 35
        if service > 2:
            raise ValueError('bad service')
        if service:
            services.append('CI' if service == 2 else 'C')
        hours = f'{packed >> 29 & 63:02}-{packed >> 23 & 63:02}'
        services.append(f'O{packed >> 5 & 0x3ffff:05X}/{packed & 31}')
    for index, code in enumerate(pairs):
        if code == 0xB5:
            codes.append('N2400')
        if code in (0xB3, 0xB4):
            codes.append('O500' if code == 0xB3 else 'O2800')
        if code in (0xB0, 0xB2):
            services.append('C' if code == 0xB0 else 'CI')
        if code == 0xB1:
            digits = pairs[index+1:index+5]
            if len(digits) == 4 and min(digits) >= 0xC0:
                value = sum((n & 63) << shift for n, shift in zip(digits, (12, 6, 0)))
                services.append(f'O{value:05X}/{digits[3] & 63}')
        if code >> 4 < len(MODE_CODES) and code & 15 < len(BINARY_WIDTHS):
            codes.append(MODE_CODES[code >> 4] + str(BINARY_WIDTHS[code & 15]))
    if flags >> 4 == 1 and flags & 4:
        spans = []
        for _ in range(next(data)):
            a, b = take(2)
            spans.append(f'{a:02}-{b:02}')
        hours = ','.join(spans)
    names = tuple(unpack_call(take(6)) for _ in range(counts & 15))
    rest = bytes(data)
    if rest and (not flags & 8 or any(rest)):
        raise ValueError('bad padding')
    return source, [','.join(services), ','.join(dials), ','.join(codes), hours], names


def parse(source, body, *, plain=False):
    if not body or len(body) > MAX_TEXT:
        return
    if not plain and body[0] == BINARY_TAG:
        try:
            source, fields, names = unpack(source, body)
        except (ValueError, IndexError, StopIteration):
            return
    else:
        if not body.isascii():
            return
        text = body.decode()
        if not plain:
            if not text.startswith('<GW:') or not text.endswith('>') or ';GWM:' in text:
                return
            text = text[4:-1].replace('><GWM:', ';GWM:')
        text, sep, waiting = text.partition(';GWM:')
        names = tuple(waiting.split(',')) if sep else ()
        fields = text.split(';')
    if not CALL.fullmatch(source) or any(not CALL.fullmatch(name) for name in names) or len(set(names)) != len(names):
        return
    if len(fields) < 4 or any(not re.fullmatch(r'[A-Z0-9./,-]+', f) for f in fields[4:]):
        return
    services, dials, pairs = [], [], []
    carry = internet = False
    routes = []
    for word in fields[0].split(','):
        if word == 'RP/0':
            word = 'RP'
        if word in ('C', 'CI'):
            if carry:
                return
            carry = True
            internet = word == 'CI'
        elif re.fullmatch('O[0-9A-F]{5}/[0-9]+', word):
            tag, n = int(word[1:6], 16), int(word[7:])
            if tag >= 1 << 18 or n >= 20 or len(routes) == 4:
                return
            routes.append((tag, *divmod(n, 4)))
        elif SERVICE.fullmatch(word):
            if word in services or word.startswith('RP/') and any(s.startswith('RP/') for s in services):
                return
            services.append(word)
        elif word.partition('/')[0] in ('RP', 'WL') or not re.fullmatch(r'[A-Z][A-Z0-9]*(?:/[0-9]+)?', word):
            return
    if not services or (carry or routes) and not any(s.startswith("RP") for s in services):
        return
    for word in fields[1].split(','):
        match = DIAL.fullmatch(word)
        if not match:
            return
        dial = int(match[1]) * 1000 + int((match[2] or '').ljust(3, '0'))
        if not band(dial) or dial in dials:
            return
        dials.append(dial)
    for code in fields[2].split(','):
        if code == 'P':
            code = 'P2500'
        if not re.fullmatch(r'[A-Z](?:[1-9][0-9]{0,4})?', code):
            return
        name = MODES.get(code[0])
        if name is None:
            continue
        if len(code) == 1:
            return
        if int(code[1:]) in WIDTHS[name]:
            pair = f'{name}/{code[1:]}'
            if pair in pairs:
                return
            pairs.append(pair)
    if not pairs:
        return
    hours = fields[3]
    if hours != '24':
        if not HOURS.fullmatch(hours):
            return
        end = 0
        for span in hours.split(','):
            start, stop = map(int, span.split('-'))
            if not end <= start < stop <= 60:
                return
            end = stop
    notice = Notice(source, tuple(services), tuple(dials), tuple(pairs), hours, names, carry, tuple(routes), internet)
    if len(notice.text()) <= MAX_TEXT:
        return notice


@dataclass(frozen=True)
class Heard:
    notice: Notice
    mode: str
    received: int | None
    stamp: int
    sn: float | None
    quality: int | None = None

    def display(self, me, live=True):
        n = self.notice
        when = datetime.fromtimestamp(self.stamp, timezone.utc).strftime('%Y-%m-%d %H:%MZ')
        if not live:
            when = 'recording'
        where = f'{band(self.received)} m' if self.received and band(self.received) else 'band unknown'
        quality = f'{self.sn:+.1f} dB' if self.sn is not None else 'signal unknown'
        if self.quality is not None:
            quality = f'quality {self.quality}/100'
        waiting = ' · mail waiting for you' if me in n.names else ''
        dials = ', '.join(f'{dial/1000:.3f}' for dial in n.dials)
        hours = 'all day' if n.hours == '24' else f'minutes {n.hours} UTC each hour'
        return (f'heard {n.call} (unsigned) {" ".join(n.codes())} {dials} kHz USB '
                f'{" ".join(n.pairs)} {hours} · {when} {self.mode.upper()} {where} {quality}{waiting}')

    def commands(self, system=None):
        n = self.notice
        for service in n.services:
            name = service.partition('/')[0].lower()
            if system is None or name == system:
                for dial in n.dials:
                    yield f'hfmodem {name} mail heard {destination(n.call, service)} --dial {dial} --dry-run'


class Book:
    def __init__(self, root, me, clock=time.time, heard=None):
        self.heard = heard
        self.me, self.clock = me.upper().partition('-')[0], clock
        self.path = root / 'ale' / self.me / 'heard.db' if CALL.fullmatch(self.me) else None

    def receive(self, source, destination, body, mode, dial, say, *, sn=None, quality=None, live=True):
        if destination != 'ALL' or not (notice := parse(source, body)):
            return
        if notice.call == self.me:
            return
        if sn is not None and not math.isfinite(sn):
            sn = None
        item = Heard(notice, mode, dial, int(self.clock()), sn, quality)
        if not live:
            say(item.display(self.me, live=False))
            return
        say(item.display(self.me))
        try:
            if self.heard:
                self.heard(item)
            if self.path is None:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            history = History(self.path, self.clock)
            with history.open() as db:
                db.execute("""CREATE TABLE IF NOT EXISTS mailgate(
                    peer TEXT PRIMARY KEY, body BLOB, mode TEXT, received INTEGER, stamp INTEGER, sn REAL, quality INTEGER)""")
                db.execute('INSERT OR REPLACE INTO mailgate VALUES (?,?,?,?,?,?,?)',
                           (notice.call, body, mode, dial, item.stamp, sn, quality))
                history._trim(db, 'mailgate', item.stamp)
        except (OSError, sqlite3.Error) as exc:
            say(f'cannot save gateway report: {exc}')
            return
        for command in item.commands():
            say(command)

    def recent(self, system=None, mode=None, metres=None):
        if self.path is None or not self.path.is_file():
            return
        now = int(self.clock())
        with History(self.path, self.clock).open() as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='mailgate'").fetchone():
                return
            rows = db.execute('SELECT peer,body,mode,received,stamp,sn,quality FROM mailgate '
                              'WHERE stamp BETWEEN ? AND ? ORDER BY stamp DESC,peer', (now - WEEK, now)).fetchall()
        for peer, body, via, dial, stamp, sn, quality in rows:
            if not (notice := parse(peer, body)):
                continue
            if system and not any(s.partition('/')[0].lower() == system for s in notice.services):
                continue
            if mode and not any(protocol(p.partition('/')[0].lower()) == mode for p in notice.pairs):
                continue
            if metres:
                dials = tuple(hz for hz in notice.dials if band(hz) == metres)
                if not dials:
                    continue
                notice = replace(notice, dials=dials)
            yield Heard(notice, via, dial, stamp, sn, quality)

    def show(self, say, system=None, mode=None, metres=None):
        try:
            rows = list(self.recent(system, mode, metres))
        except (OSError, sqlite3.Error) as exc:
            say(f'cannot read gateway reports: {exc}')
            return
        for item in rows:
            say(item.display(self.me))
            for command in item.commands(system):
                say('  ' + command)
        return len(rows)


class Announcer:
    """Take the answer widths at home, before the calling channel changes them."""

    def __init__(self, listener, *, office=None, direct=None, winlink=None, scans=(), declared=None, queued=lambda: ()):
        self.listener, self.office, self.direct, self.winlink = listener, office, direct, winlink
        self.cfg = listener.station.cfg
        self.declared = declared
        self.scans, self.queued = scans, queued
        self.notice = None

    def check(self):
        if self.cfg.station.transmit is not True:
            raise ValueError('mail announcements need [station] transmit = true')
        if not (self.winlink or self.office or self.direct):
            raise ValueError('start the listener with mail answering')
        if not CALL.fullmatch(self.listener.mycall):
            raise ValueError('mail announcements need a plain station call')

    @property
    def direct_call(self):
        return self.direct and (not self.office or self.office.call != self.listener.mycall)

    def services(self):
        now = time.time()
        active = self.listener.services
        if 'radiopost' in active:
            if self.direct_call and self.direct.credential.expires > now:
                yield 'RP', self.listener.mycall
            if self.office and self.office.store.credential.expires > now:
                base, _, ssid = self.office.call.partition('-')
                if base == self.listener.mycall:
                    yield ('RP/' + ssid if ssid and ssid != '0' else 'RP'), self.office.call
        if self.winlink and 'mail' in active:
            yield 'WL', self.listener.mycall

    def armed(self, mode, services):
        listener = self.listener
        if mode not in listener.hosts or mode in listener.failed or not listener._armed.get(mode):
            return False
        calls = listener._calls(mode)
        for tag, call in services.items():
            service = listener.services['mail' if tag == 'WL' else 'radiopost']
            if (call not in listener._armed_calls.get(mode, ()) or call not in calls
                    or not service.answers(mode) or not service.accepts_call(call)):
                return False
        return True

    def prepare(self, home, modes, names, *, listening=False):
        listener = self.listener
        self.notice = None
        if not home or listener.channel != home or home.dial_hz != listener.dial_hz or listener.on_calling_frequency:
            return 'the station is not on its home dial'
        services = dict(self.services())
        hours = schedule(self.scans)
        if self.network:
            hours = home_hours(self.network.gateway, int(time.time()), self.scans)
        if not services or not hours:
            return 'no mail service is listening'
        from .mail_carriers import answers
        pairs = [pair for mode in modes if self.armed(mode, services)
                 for pair in answers(listener, home.dial_hz, mode)]
        if not pairs:
            return 'no armed modem answers all the advertised services'
        waiting = set()
        if names:
            try:
                if 'WL' in services:
                    waiting.update(self.queued())
                if self.direct_call and 'RP' in services:
                    waiting.update(self.direct.waiting_calls())
                if self.office and self.office.call in (c for s, c in services.items() if s != 'WL') and (
                        self.office.store.credential.expires > time.time()):
                    waiting.update(self.office.waiting_calls())
            except (OSError, sqlite3.Error, ValueError):
                listener.warn('could not read waiting mail, omitting names')
                waiting.clear()
        calls = tuple(sorted(c for c in waiting if CALL.fullmatch(c) and c != listener.mycall)[:16])
        self.notice = Notice(listener.mycall, tuple(services), (listener.dial_hz,), tuple(pairs), hours, calls)
        if not listening and self.network and any(tag.startswith('RP') and station == self.office.call
                                                  for tag, station in services.items()):
            self.notice = self.network.announce(self.notice)

    @property
    def network(self):
        maintenance = getattr(self.office, 'maintenance', None)
        return getattr(getattr(maintenance, 'gateway', None), 'network', None)

    def current(self, home, modes):
        n = self.notice
        services = dict(self.services())
        return (self.cfg.station.transmit is True
                and n and home and n.dials == (home.dial_hz,) and tuple(services) == n.services
                and all(mode in modes and self.armed(mode, services)
                        for mode in (protocol(pair.partition('/')[0].lower()) for pair in n.pairs)))
