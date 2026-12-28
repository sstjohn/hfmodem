# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""APRS reports read into plain facts, and those facts put into words (APRS 1.0.1).

`read` takes the information field of any UI frame, whichever modem it came by. It
answers None for a body it cannot make out, and the reader then shows the body itself.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import re

from hfmodem.core.locator import GRID, bearing, compass, distance_km, grid_to_latlon

from .frame import callsign, parse

MPH = 1.852 / 1.609344
FEET = 1 / 0.3048


@dataclass(frozen=True)
class Place:
    lat: float
    lon: float
    #: How many degrees north to south and east to west it may lie within, centred here.
    box: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class Report:
    kind: str
    sender: str
    text: str = ''
    place: Place | None = None
    #: Its table or overlay, and the code in that table.
    symbol: str = ''
    #: The object or item reported, where that is not the sender.
    name: str = ''
    live: bool = True
    when: str = ''
    course: int | None = None
    mph: float | None = None
    feet: int | None = None
    #: Transmitter power and antenna, or a stated range.
    station: str = ''
    weather: dict = field(default_factory=dict)
    to: str = ''
    number: str = ''
    #: The station that passed it on from another network.
    through: str = ''

    def facts(self) -> dict:
        """What is known of it, for an event record."""
        return {k: v for k, v in asdict(self).items() if v not in (None, '', {})}


#: What each symbol stands for: the primary table, then the alternate one, whose
#: symbols may also carry an overlay letter or digit.
SYMBOLS = {
    '/!': 'police', '/#': 'digipeater', '/$': 'telephone', '/%': 'DX cluster', '/&': 'HF gateway',
    "/'": 'small aircraft', '/(': 'mobile satellite station', '/)': 'wheelchair', '/*': 'snowmobile',
    '/+': 'Red Cross', '/,': 'Scouts', '/-': 'house', '/:': 'fire', '/;': 'campsite', '/<': 'motorcycle',
    '/=': 'train', '/>': 'car', '/?': 'file server', '/@': 'hurricane forecast', '/A': 'aid station', '/B': 'BBS',
    '/C': 'canoe', '/E': 'event', '/F': 'tractor', '/G': 'grid square', '/H': 'hotel', '/I': 'network station',
    '/K': 'school', '/L': 'computer user', '/N': 'traffic net station', '/O': 'balloon', '/P': 'police',
    '/R': 'recreational vehicle', '/S': 'space shuttle', '/T': 'slow-scan TV', '/U': 'bus', '/V': 'ATV',
    '/W': 'National Weather Service site', '/X': 'helicopter', '/Y': 'sailing boat', '/[': 'person',
    '/\\': 'direction finder', '/]': 'mail station', '/^': 'large aircraft', '/_': 'weather station',
    '/`': 'dish antenna', '/a': 'ambulance', '/b': 'bicycle', '/c': 'incident command post', '/d': 'fire station',
    '/e': 'horse', '/f': 'fire engine', '/g': 'glider', '/h': 'hospital', '/i': 'island', '/j': 'jeep',
    '/k': 'truck', '/l': 'laptop', '/m': 'Mic-E repeater', '/n': 'node', '/o': 'emergency operations centre',
    '/p': 'rover', '/r': 'repeater', '/s': 'ship', '/t': 'truck stop', '/u': 'large truck', '/v': 'van',
    '/w': 'water station', '/y': 'house with a beam',
    '\\!': 'emergency', '\\#': 'digipeater', '\\%': 'power plant', '\\&': 'gateway', "\\'": 'incident',
    '\\-': 'house', '\\/': 'destination', '\\0': 'internet-linked station', '\\8': 'network node',
    '\\9': 'gas station', '\\;': 'park', '\\<': 'weather advisory', '\\>': 'vehicle', '\\?': 'information',
    '\\@': 'hurricane', '\\C': 'Coast Guard', '\\E': 'smoke', '\\I': 'rain shower', '\\L': 'lighthouse',
    '\\M': 'MARS station', '\\N': 'navigation buoy', '\\O': 'balloon', '\\P': 'parking', '\\Q': 'earthquake',
    '\\R': 'restaurant', '\\S': 'satellite', '\\T': 'thunderstorm', '\\U': 'sunny', '\\V': 'air navigation beacon',
    '\\W': 'National Weather Service site', '\\X': 'pharmacy', '\\Y': 'radio', '\\^': 'aircraft',
    '\\_': 'weather station', '\\`': 'rain', '\\a': 'amateur radio group', '\\d': 'DX spot', '\\e': 'sleet',
    '\\f': 'funnel cloud', '\\g': 'gale warning', '\\h': 'store', '\\i': 'point of interest', '\\j': 'work zone',
    '\\k': 'special vehicle', '\\l': 'area', '\\s': 'ship', '\\t': 'tornado', '\\u': 'truck', '\\v': 'van',
    '\\w': 'flooding', '\\x': 'obstruction', '\\y': 'storm spotter', '\\z': 'shelter'}


def symbol_words(symbol: str) -> str:
    return SYMBOLS.get(symbol) or SYMBOLS.get('\\' + symbol[1:] if symbol[:1].isalnum() else '', '')


def readable(text: str) -> str:
    """Text off the air: UTF-8 where it is that, with nothing in it a screen would act on."""
    text = text.encode('latin-1').decode('utf-8', 'backslashreplace')
    return ''.join(c if c.isprintable() else f'\\x{ord(c):02x}' for c in text.strip(' \r\n\0'))


_TABLE = r'[/\\0-9A-Z]'
_PLAIN = re.compile(rf'(\d\d)([0-5 ][\d ])\.([\d ]{{2}})([NSns])({_TABLE})(\d{{3}})([0-5 ][\d ])\.([\d ]{{2}})([EWew])(.)', re.S)
_PACKED = re.compile(r'([/\\A-Za-j])([!-{]{4})([!-{]{4})([!-~])([ -{][!-{][!-~])')
_TIME = re.compile(r'(\d\d)(\d\d)(\d\d)([z/h])')
#: Minutes of latitude and longitude left open by each digit withheld.
_WITHHELD = (0, 0.1, 1, 10, 60)


def _open(whole: str, minutes: str, withheld: int) -> tuple[float, float]:
    """Degrees at the middle of what the digits allow, and how wide that is."""
    digits = minutes[:4 - withheld].ljust(4, '0')
    width = _WITHHELD[withheld]
    return int(whole) + (int(digits.replace(' ', '0')) / 100 + width / 2) / 60, width / 60


def _place(body: str):
    """``(place, symbol, rest, packed)`` where a position begins the body, else None."""
    if m := _PLAIN.match(body):
        minutes = m[2] + m[3]
        withheld = 4 - len(minutes.rstrip(' '))
        if ' ' in minutes.rstrip(' '):
            return None
        lat, tall = _open(m[1], minutes, withheld)
        lon, wide = _open(m[6], m[7] + m[8], withheld)
        symbol = m[5] + m[10]
        if lat > 90 or lon > 180:
            return None
        place = Place(lat if m[4] in 'Nn' else -lat, lon if m[9] in 'Ee' else -lon, (tall, wide))
        if symbol == '\\.' and not lat and not lon:
            place = None
        return place, symbol, body[m.end():], ''
    if m := _PACKED.match(body):
        lat, lon = 90 - _base91(m[2]) / 380926, _base91(m[3]) / 190463 - 180
        if lat < -90 or lon > 180:
            return None
        table = str(ord(m[1]) - 97) if m[1] in 'abcdefghij' else m[1]
        return Place(lat, lon), table + m[4], body[m.end():], m[5]
    return None


def _base91(text: str) -> int:
    value = 0
    for c in text:
        value = value * 91 + ord(c) - 33
    return value


def _time(text: str) -> str:
    a, b, c, zone = _TIME.fullmatch(text).groups()
    if zone == 'h':
        return f'{a}:{b}:{c} UTC'
    return f'{b}:{c} {"UTC" if zone == "z" else "their time"} on day {int(a)}'


def _packed_extra(cst: str) -> dict:
    c, s = ord(cst[0]) - 33, ord(cst[1]) - 33
    if c < 0:
        return {}
    if (ord(cst[2]) - 33) >> 3 & 3 == 2:
        return dict(feet=round(1.002 ** (c * 91 + s)))
    if c == 90:
        return dict(station=f'range {2 * 1.08 ** s:.0f} miles')
    return dict(course=c * 4 or 360, mph=(1.08 ** s - 1) * MPH)


_STEERED = re.compile(r'(\d{3}|\.{3}| {3})/(\d{3}|\.{3}| {3})')
_POWER = re.compile(r'PHG(\d)([0-~])(\d)(\d)')
_RANGE = re.compile(r'RNG(\d{4})')
_DIRECTION = re.compile(r'/(\d{3})/(\d)(\d)(\d)')
_FEET = re.compile(r'/A=(-?\d{5,6})')


def _extended(symbol: str, rest: str) -> tuple[dict, str]:
    """The seven bytes that may follow a position, read by their form."""
    known = {}
    if symbol[1] == 'l':
        return known, rest
    if m := _STEERED.match(rest):
        course, speed = (int(v) if v.isdigit() else 0 for v in m.groups())
        rest = rest[m.end():]
        if course or speed:
            known = dict(course=course or None, mph=speed * MPH)
        if symbol == '/\\' and (m := _DIRECTION.match(rest)):
            known['station'] = f'hears a signal at {int(m[1])}°'
            rest = rest[m.end():]
    elif m := _POWER.match(rest):
        watts, high, gain, toward = int(m[1]) ** 2, 10 * 2 ** (ord(m[2]) - 48), int(m[3]), int(m[4])
        known['station'] = (f'{watts} W, antenna {high} ft up, {gain} dB'
                            + (f' to the {compass(45 * toward)}' if toward else ''))
        rest = rest[m.end():]
    elif m := _RANGE.match(rest):
        known['station'] = f'range {int(m[1])} miles'
        rest = rest[m.end():]
    return known, rest


#: Each letter's name here, how many characters follow it, and what its unit is worth.
_WEATHER = {'g': ('gust_mph', 3, 1), 't': ('temp_f', 3, 1), 'r': ('rain_1h_in', 3, 0.01),
            'p': ('rain_24h_in', 3, 0.01), 'P': ('rain_today_in', 3, 0.01), 'h': ('humidity', 2, 1),
            'b': ('hpa', 5, 0.1), 'L': ('light_w_m2', 3, 1), 'l': ('light_w_m2', 3, 1), 's': ('snow_in', 3, 1),
            '#': ('rain_count', 3, 1)}


def _weather(rest: str) -> tuple[dict, str]:
    """Weather fields off the front, and what follows them."""
    known = {}
    while rest and rest[0] in _WEATHER:
        name, width, unit = _WEATHER[rest[0]]
        value = rest[1:1 + width]
        if re.fullmatch(r'-?\d+', value) and len(value) == width:
            number = int(value)
            known[name] = (100 if name == 'humidity' and not number else
                           number + 1000 if rest[0] == 'l' else round(number * unit, 2))
        elif not re.fullmatch(r'[. ]+', value) or len(value) != width:
            break
        rest = rest[1 + width:]
    return known, rest


_STORM = re.compile(r'/(TS|HC|TD)/(\d{3})\^(\d{3})/(\d{4})((?:[>&%]\d{3})*)')
_STORMS = {'TS': 'tropical storm', 'HC': 'hurricane', 'TD': 'tropical depression'}


def _storm(m) -> str:
    return (f'{_STORMS[m[1]]}, winds {round(int(m[2]) * MPH)} mph gusting {round(int(m[3]) * MPH)}, '
            f'{int(m[4])} hPa ')


def _positioned(kind: str, sender: str, body: str, **known) -> Report | None:
    if (found := _place(body)) is None:
        return None
    place, symbol, rest, packed = found
    extra, weather = _packed_extra(packed) if packed else {}, {}
    if not packed:
        extra, rest = _extended(symbol, rest)
    if symbol[1] == '_':
        if 'mph' in extra:
            weather = dict(wind_mph=round(extra.pop('mph'), 1))
            if course := extra.pop('course'):
                weather['wind_from'] = course
        more, rest = _weather(rest)
        weather |= more
    if m := _FEET.search(rest):
        extra['feet'] = int(m[1])
        rest = rest[:m.start()] + rest[m.end():]
    rest = _STORM.sub(_storm, rest, count=1)
    return Report(kind, sender, readable(rest), place, symbol, weather=weather, **known | extra)


def _reported(sender: str, info: str) -> Report | None:
    """A position, with a time ahead of it or without."""
    if info[0] in '!=':
        return _positioned('position', sender, info[1:])
    if not _TIME.match(info[1:8]):
        return None
    return _positioned('position', sender, info[8:], when=_time(info[1:8]))


def _object(sender: str, info: str) -> Report | None:
    m = re.match(r';(.{9})([*_])', info, re.S)
    if not m:
        return None
    known = dict(name=readable(m[1]), live=m[2] == '*')
    rest = info[m.end():]
    if (stamp := _TIME.match(rest)) and (r := _positioned('object', sender, rest[7:], when=_time(stamp[0]), **known)):
        return r
    return _positioned('object', sender, rest, **known)


def _item(sender: str, info: str) -> Report | None:
    m = re.match(r'\)([^!_]{3,9})([!_])', info)
    return m and _positioned('item', sender, info[m.end():], name=readable(m[1]), live=m[2] == '!')


def _message(sender: str, info: str) -> Report | None:
    m = re.match(r':(.{9}):(.*)', info, re.S)
    if not m:
        return None
    to, text = readable(m[1]), m[2].rstrip('\r\n')
    if to.startswith('BLN'):
        return Report('bulletin', sender, readable(text), to=to[4:].strip(), number=to[3:4])
    if to.startswith('NWS'):
        return Report('bulletin', sender, readable(text), to=to)
    if re.match(r'(PARM|UNIT|EQNS|BITS)\.', text):
        return Report('telemetry', sender, readable(text), to=to)
    if m := re.fullmatch(r'(ack|rej)([!-z]{1,5})(?:\}.{0,5})?\s*', text):
        return Report({'ack': 'ack', 'rej': 'reject'}[m[1]], sender, to=to, number=m[2])
    m = re.fullmatch(r'(.*?)(?:\{([!-z]{1,5})(?:\}.{0,5})?)?', text, re.S)
    return Report('message', sender, readable(m[1]), to=to, number=m[2] or '')


_BEAM = re.compile(r'\^([0-9A-Z])([1-9:;<=>?@A-K])$')


def _status(sender: str, info: str) -> Report:
    text, known = info[1:].rstrip('\r\n'), {}
    if m := re.match(r'\d{6}z', text):
        known['when'], text = _time(m[0]), text[7:]
    elif m := re.match(rf'({GRID.pattern})({_TABLE}[!-~])(?= |$)', text):
        known.update(place=grid_place(m[1]), symbol=m[2])
        text = text[m.end():]
    if m := _BEAM.search(text):
        known['station'] = f'beam at {10 * int(m[1], 36)}°, {10 * (ord(m[2]) - 48) ** 2} W radiated'
        text = text[:m.start()]
    return Report('status', sender, readable(text), **known)


def grid_place(grid: str) -> Place:
    """The middle of a grid square, and its size."""
    fine = len(grid) >= 6
    return Place(*grid_to_latlon(grid), (2.5 / 60, 5 / 60) if fine else (1.0, 2.0))


def _bare_weather(sender: str, info: str) -> Report | None:
    m = re.match(r'_(\d\d)(\d\d)(\d\d)(\d\d)c(\d{3}|[. ]{3})s(\d{3}|[. ]{3})', info)
    if not m:
        return None
    weather = dict(wind_mph=float(m[6])) if m[6].isdigit() else {}
    if m[5].isdigit() and int(m[5]):
        weather['wind_from'] = int(m[5])
    more, rest = _weather(info[m.end():])
    return Report('weather', sender, readable(rest), symbol='/_', weather=weather | more,
                  when=f'{m[3]}:{m[4]} UTC on day {int(m[2])}')


def _telemetry(sender: str, info: str) -> Report | None:
    m = re.match(r'T#(MIC,?|[^,]{1,5},)((?:[-.\d]*,){0,5}[-.\d]*)(.*)', info, re.S)
    if not m:
        return None
    values = m[2].split(',')
    return Report('telemetry', sender, readable(', '.join(values[:5])
                  + (f'; switches {values[5]}' if values[5:] else '') + (f' {m[3]}' if m[3] else '')),
                  number=readable(m[1].rstrip(',')))


#: What the three message bits of a Mic-E destination say, 1 1 1 first.
_DUTIES = ('off duty', 'en route', 'in service', 'returning', 'committed', 'special', 'priority')


def _mic_e(sender: str, to: str, info: str) -> Report | None:
    to = to.split('-')[0]
    if len(info) < 9 or not re.fullmatch(r'[0-9A-LP-Z]{3}[0-9LP-Z]{3}', to):
        return None
    digits = ''.join(' ' if c in 'KLZ' else c if c.isdigit() else chr(ord(c) - (17 if c < 'K' else 32)) for c in to)
    withheld = 4 - len(digits[2:].rstrip(' '))
    if ' ' in digits.rstrip(' ') or withheld > 4:
        return None
    lat, tall = _open(digits[:2], digits[2:], withheld)
    d, m, h, sp, dc, se = (ord(c) - 28 for c in info[1:7])
    d += 100 * (to[4] >= 'P')
    d -= 80 if 180 <= d <= 189 else 190 if 190 <= d <= 199 else 0
    m -= 60 * (m >= 60)
    if min(d, m, h) < 0 or d > 179 or m > 59 or h > 99 or int(digits[2:].replace(' ', '0')) >= 6000:
        return None
    lon, wide = _open(str(d), f'{m:02}{h:02}', withheld)
    knots, course = sp * 10 % 800 + dc // 10, (dc % 10 * 100 + se) % 400
    place = Place(lat if to[3] >= 'P' else -lat, -lon if to[5] >= 'P' else lon, (tall, wide))
    marks = ['P' if c >= 'P' else 'A' if 'A' <= c <= 'K' else '0' for c in to[:3]]
    said = ''.join('0' if mark == '0' else '1' for mark in marks)
    if said == '000':
        duty = 'EMERGENCY'
    elif {'P', 'A'} <= set(marks):
        duty = ''
    else:
        duty = _DUTIES[7 - int(said, 2)] if 'P' in marks else f'custom {7 - int(said, 2)}'
    rest, feet = info[9:], None
    if m := re.fullmatch(r"(`)([0-9A-F]{4})|(')([0-9A-F]{10})", rest):
        rest = 'telemetry ' + ', '.join(str(v) for v in bytes.fromhex(m[2] or m[4]))
    elif rest[:1] in tuple(">]`'"):
        maker, rest = rest[0], rest[1:]
        rest = rest[:-2] if maker in "`'" else re.sub('[=^]$', '', rest)
    if m := re.match(r'([!-{]{3})\}', rest):
        feet = round((_base91(m[1]) - 10000) * FEET)
        rest = rest[4:]
    return Report('position', sender, ': '.join(filter(None, (duty, readable(rest)))), place, info[8] + info[7],
                  course=course or None, mph=knots * MPH if knots else None, feet=feet)


def _nmea(sender: str, info: str) -> Report | None:
    """A position in a sentence straight from a satellite receiver."""
    body, _, check = info[1:].strip().partition('*')
    total = 0
    for c in body:
        total ^= ord(c)
    parts = body.split(',')
    at = {'GGA': 2, 'GLL': 1, 'RMC': 3}.get(parts[0][-3:])
    if at is None or len(parts) < at + 4 or check and check.lower() != f'{total:02x}':
        return None
    sides = []
    for text, side, whole in ((parts[at], parts[at + 1], 2), (parts[at + 2], parts[at + 3], 3)):
        if not re.fullmatch(rf'\d{{{whole + 2}}}(\.\d*)?', text) or not side or side not in 'NSEW':
            return None
        value = int(text[:whole]) + float(text[whole:]) / 60
        sides.append(-value if side in 'SW' else value)
    return Report('position', sender, place=Place(*sides)) if abs(sides[0]) <= 90 and abs(sides[1]) <= 180 else None


def read(sender: str, to: str, info: bytes, *, nested: bool = False) -> Report | None:
    """What an APRS body says, or None where it follows no form known here."""
    text = info.decode('latin-1')
    kind = text[:1]
    if kind in tuple('!=/@'):
        found = _reported(sender, text)
    elif kind in tuple("`'\x1c\x1d"):
        found = _mic_e(sender, to, text)
    elif reader := {';': _object, ')': _item, ':': _message, '>': _status, '_': _bare_weather, 'T': _telemetry,
                    '$': _nmea}.get(kind):
        found = reader(sender, text)
    elif kind == '[' and (m := re.match(rf'\[({GRID.pattern})\](.*)', text, re.S)):
        found = Report('position', sender, readable(m[2]), grid_place(m[1]))
    elif kind == '<':
        found = Report('capabilities', sender, readable(text[1:]))
    elif kind == '?':
        found = Report('query', sender, readable(text[1:].rstrip()))
    elif kind == '}' and not nested and (m := re.match(r'\}([A-Z0-9-]{1,9})>([A-Z0-9-]{1,9})[^:]{0,120}:(.*)', text, re.S)):
        inner = read(m[1], m[2], m[3].encode('latin-1'), nested=True)
        found = inner and replace(inner, through=sender)
    else:
        found = None
    if found is None and 0 < (at := text.find('!')) < 40:
        # A digipeater may put its own words ahead of its position.
        found = _positioned('position', sender, text[at + 1:])
    return found


def of_frame(raw: bytes) -> Report | None:
    """The report an AX.25 UI frame carries, if it carries one."""
    frame = parse(raw)
    if frame.control & 0xEF != 3 or frame.pid != 0xF0 or not frame.info:
        return None
    return read(callsign(frame.addresses[1]), callsign(frame.addresses[0]), frame.info)


def _number(value: float) -> str:
    return f'{value:.0f}'


def weather_words(w: dict) -> list[str]:
    out = []
    if 'temp_f' in w:
        out.append(f"{w['temp_f']} °F")
    if 'wind_mph' in w:
        wind = f"wind {_number(w['wind_mph'])} mph" if w['wind_mph'] else 'calm'
        out.append(wind + (f" from the {compass(w['wind_from'])}" if w.get('wind_from') and w['wind_mph'] else ''))
    if w.get('gust_mph'):
        out.append(f"gusts {w['gust_mph']} mph")
    out += [f'{w[key]:g} in of {what}' for key, what in (
        ('rain_1h_in', 'rain in the last hour'), ('rain_24h_in', 'rain in 24 hours'),
        ('rain_today_in', 'rain since midnight'), ('snow_in', 'snow in 24 hours')) if w.get(key)]
    if 'humidity' in w:
        out.append(f"humidity {w['humidity']} %")
    if 'hpa' in w:
        out.append(f"{w['hpa']:.1f} hPa")
    if 'light_w_m2' in w:
        out.append(f"sunlight {w['light_w_m2']} W/m²")
    return out


def coordinates(place: Place) -> str:
    fine = 4 if not any(place.box) else 2 if place.box[0] < 0.05 else 1
    return (f'{abs(place.lat):.{fine}f} {"S" if place.lat < 0 else "N"} '
            f'{abs(place.lon):.{fine}f} {"W" if place.lon < 0 else "E"}')


def away(place: Place, home: tuple[float, float] | None) -> tuple[float, float] | None:
    """Miles and bearing to it from home."""
    here = (place.lat, place.lon)
    return (distance_km(home, here) / 1.609344, bearing(home, here)) if home else None


def place_words(place: Place, home: tuple[float, float] | None = None) -> str:
    said = coordinates(place)
    if any(place.box):
        said += f' to within {max(1, round(place.box[0] * 69))} miles'.replace(' 1 miles', ' 1 mile')
    if far := away(place, home):
        said += f', {far[0]:.0f} miles {compass(far[1])} ({far[1]:.0f}°)'
    return said


def words(report: Report, home: tuple[float, float] | None = None) -> str:
    """The report in one line, without its sender."""
    r = report
    if r.kind == 'message':
        said = f'to {r.to}: {r.text}' + (f'  (message {r.number})' if r.number else '')
    elif r.kind == 'ack':
        said = f'tells {r.to} that message {r.number} arrived'
    elif r.kind == 'reject':
        said = f'tells {r.to} that message {r.number} was refused'
    elif r.kind == 'bulletin':
        said = ' '.join(filter(None, ('bulletin', r.number, r.to and f'to {r.to}'))) + f': {r.text}'
    elif r.kind == 'telemetry':
        said = ' '.join(filter(None, ('telemetry', r.number, r.to and f'for {r.to}'))) + f': {r.text}'
    elif r.kind == 'query':
        said = f'asks for {r.text.strip("?") or "reports"}'
    elif r.kind == 'capabilities':
        said = f'offers {r.text}'
    else:
        what = symbol_words(r.symbol)
        if r.name:
            what = f'{r.kind} {r.name}' + (f', {what}' if what else '') + ('' if r.live else ', now gone')
        parts = [what, place_words(r.place, home) if r.place else '' if r.kind in ('status', 'weather') else 'position unknown']
        if r.mph is not None and r.mph >= 0.5:
            parts.append(f'moving {r.mph:.0f} mph' + (f' {compass(r.course)}' if r.course else ''))
        if r.feet is not None:
            parts.append(f'{r.feet:,} ft up')
        parts += [r.station, *weather_words(r.weather), r.when and f'at {r.when}']
        said = ', '.join(filter(None, parts))
        if r.text:
            said += (': ' if said else '') + r.text
    return said + (f'  (passed on by {r.through})' if r.through else '')
