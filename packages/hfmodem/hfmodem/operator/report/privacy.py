# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""What a report may hold.

By default a part keeps only what `known` lists, and gives the kind and length
of everything else, so a new event or log line is private until somebody lists
it. An operator can ask for the log and events in full; passwords, keys, the
login exchange, the home folder and adapter serial numbers stay out even then.
"""
from __future__ import annotations

import builtins
import json
import os
from pathlib import Path
import re

from . import forms, known

SECRET = '<secret removed>'

_SECRET_NAME = re.compile(r'pass(?!through|band)|secret|token|api_?key|lp_key|credential|(?:^|_)key$', re.I)
_NAMED = r'[\w-]*(?:secret|token|api[_-]?key|lp[_-]?key)[\w-]*'
_ASSIGNED = re.compile(rf"""(?i)(--{_NAMED}[= ]\s*|{_NAMED}['"]?\s*[=:]\s*)"""
                       r"""(?!None\b|False\b|True\b|<)('[^']*'|"[^"]*"|[^\s,;)}\]]+)""")
#: A password may hold spaces, so the rest of its line goes with it.
_PASSWORD = re.compile(r"""(?i)([\w-]*(?:password|passwd|passphrase)[\w-]*['"]?\s*(?:[=:]|\bis\b|\s)\s*|authorization:\s*)"""
                       r"""(?!\s*(?:None\b|False\b|True\b|<)).+""")
_LOGIN = re.compile(r"""(;P[QRM]):(?:(?!\\r|\\n)[^'"\r\n])*""")

#: An adapter's own serial number, which names one adapter in the world.
_PORT = (re.compile(r'(?i)((?:usbserial|usbmodem|SLAB_USBtoUART|wchusbserial)-?)[\w.]+'),
         re.compile(r'(/by-id/\S*?_)[^_\s-]*\d[^_\s-]*(?=-if|-port|$|\s)'))
_LOCATOR = re.compile(r'([A-Ra-r]{2}\d\d)(?:[A-Xa-x]{2}(?:\d\d)?)?', re.ASCII)
_NUMBER = re.compile(r'[-+]?\d{1,10}(?:\.\d{1,20})?(?:e[-+]?\d\d?)?', re.ASCII)
#: Past any sample count or time this program writes, and short of a telephone number.
_LARGEST = 1_999_999_999
_FILE = re.compile(r'  File "[^"]*?[\\/](hfmodem(?:[\\/]\w+)+\.py)", line (\d{1,6}), in (\w+|<module>)', re.ASCII)
#: How Windows and ALSA dress a device's own name.
_DRESSED = re.compile(r'(?:\d{1,2}- ?)?(?:(?:Microphone|Line|Line In|Speakers|Headphones|Headset|Digital Audio Interface)'
                      r' ?(?:\(\d{1,2}- ?|\())?(.*?)\)?(?: ?[(:,].*)?', re.ASCII)
_ADAPTERS = {'usbserial': 'USB serial adapter', 'usbmodem': 'USB modem port', 'SLAB_USBtoUART': 'CP210x serial adapter',
             'wchusbserial': 'CH340 serial adapter', 'ttyUSB': 'USB serial adapter', 'ttyACM': 'USB modem port',
             'by-id': 'USB serial adapter'}
_HERE = re.compile(re.escape(str(Path.home())) + r'(?=$|[\\/\s\'":,])')
_USER = re.compile(r'([\\/](?:Users|home)[\\/]+)[^\\/\s\'":,]+')


def withheld(value):
    """What stands in for a value nobody has listed."""
    if isinstance(value, str):
        return f'<text, {len(value)} character{"" if len(value) == 1 else "s"}>'
    if isinstance(value, (list, tuple, dict)):
        return f'<{"fields" if isinstance(value, dict) else "list"}, {len(value)} item{"" if len(value) == 1 else "s"}>'
    return '<number>' if isinstance(value, (int, float)) else '<value>'


def without_home(text):
    return _USER.sub(r'\1<user>', _HERE.sub('~', text))


def without_serial(text):
    for pattern in _PORT:
        text = pattern.sub(r'\1<number>', text)
    return text


def _plain(name):
    return ' '.join(name.split()).casefold()


_DEVICES = {_plain(name): name for name in known.SOUND_DEVICES}


def device(name):
    """The listed name of a sound card, or the kind of a serial adapter; nothing of any other."""
    name = str(name)
    if name.startswith(('/dev/', '\\\\.\\')) or re.fullmatch(r'COM\d{1,3}', name, re.ASCII):
        return next((kind for mark, kind in _ADAPTERS.items() if mark in name), 'serial port')
    for each in (name, (_DRESSED.fullmatch(name) or [None, ''])[1] or ''):
        if _plain(each) in _DEVICES:
            return _DEVICES[_plain(each)]
    return 'other device'


def _number(item):
    return abs(item) <= _LARGEST if isinstance(item, (int, float)) else bool(
        _NUMBER.fullmatch(item) and abs(float(item)) <= _LARGEST)


def _fact(text):
    if _number(text) or text in known.FACT_WORDS or text.lower() in known.FACT_WORDS:
        return True
    mode, _, width = text.partition(' ')
    return mode in ('PKTUSB', 'PKTLSB', 'USB', 'LSB', 'CW', 'RTTY') and width.isascii() and width.isdecimal() and len(width) <= 5


def value(item, kind):
    """`item` when it is the `kind` of thing its field may hold, or what is said in its place."""
    if item is None or isinstance(item, bool):
        return item
    if isinstance(item, (list, tuple)):
        return [value(each, kind) for each in item[:1000]]
    if kind is known.NUMBER:
        if isinstance(item, (int, float, str)) and _number(item):
            return item
    elif isinstance(item, str):
        if isinstance(kind, tuple):
            good = item in kind
        elif kind is known.CALL:
            good = forms.call(item)
        elif kind is known.TIME:
            good = forms.utc(item)
        elif kind is known.LOCATOR:
            found = _LOCATOR.fullmatch(item)
            return found[1] if found else withheld(item)
        elif kind is known.DEVICE:
            return device(item)
        elif kind is known.LABEL:
            good = forms.label(item)
        elif kind is known.HOST:
            good = forms.host(item)
        else:
            good = False
        if good:
            return item
    return withheld(item)


def event(row):
    """An event's listed fields as they are, and how much else it held."""
    kind = row.get('kind')
    listed = known.EVENTS.get(kind) if isinstance(kind, str) else None
    kept = {'record': row['record']} if row.get('record') in ('events.jsonl', 'host.jsonl', 'contacts.jsonl') else {}
    if isinstance(row.get('utc'), str) and forms.utc(row['utc']):
        kept['utc'] = row['utc']
    kept['kind'] = kind if listed is not None else withheld(kind)
    listed = listed or {}
    kept |= {name: value(item, listed[name]) for name, item in row.items() if name in listed}
    others = len(set(row) - set(listed) - {'record', 'utc', 'kind', 'monotonic_ns'})
    return kept | ({'left_out': f'<{others} field{"" if others == 1 else "s"}>'} if others else {})


def facts(item, name=''):
    """Listed settings and measurements, by name, from however deep a record holds them."""
    if isinstance(item, dict):
        kept, others = {}, 0
        for key, each in item.items():
            listed = str(key).replace(' ', '_')
            if isinstance(each, dict) and listed in known.GROUPS or listed in known.FACTS | known.DEVICES:
                kept[key] = facts(each, listed)
            else:
                others += 1
        return kept | ({'not listed': others} if others else {})
    if isinstance(item, (list, tuple)):
        return [facts(each, name) for each in item[:100]]
    if item is None or isinstance(item, bool):
        return item
    if isinstance(item, (int, float)):
        return item if _number(item) else withheld(item)
    if name in known.DEVICES:
        return device(item)
    text = str(item)
    return text if _fact(text) else withheld(text)


def _trace(text):
    """A traceback's line about this program's own code, once its file and function are found to exist here."""
    found = _FILE.fullmatch(text)
    if not found:
        return None
    name = found[1].replace('\\', '/')
    source = Path(__file__).parents[3] / name
    try:
        real = found[3] == '<module>' or re.search(rf'\bdef {found[3]}\(', source.read_text(encoding='utf-8'))
    except OSError:
        return None
    return f'  File "{name}", line {found[2]}, in {found[3]}' if real else None


def _fault(text):
    name, _, rest = text.partition(': ')
    kind = getattr(builtins, name, None)
    return (name + (f': {withheld(rest)}' if rest else '')
            if isinstance(kind, type) and issubclass(kind, BaseException) else None)


def line(text):
    """A log line of a listed form, with only the length of what it quotes; the length of any other."""
    if text.startswith(('tx_event {', 'application_event {')):
        name, _, row = text.partition(' ')
        try:
            return f'{name} {json.dumps(event(json.loads(row)), ensure_ascii=False)}'
        except (ValueError, AttributeError, TypeError, RecursionError):
            pass
    for kept in (forms.line(text, withheld), _trace(text), _fault(text)):
        if kept is not None:
            return kept
    return withheld(text).replace('<text', '<line')


class Secrets:
    """What is taken out even of a log given in full."""

    def __init__(self, secrets=()):
        self.secrets = sorted({s for s in secrets if s and len(s) >= 4}, key=len, reverse=True)

    def line(self, text):
        for secret in self.secrets:
            text = text.replace(secret, SECRET)
        text = _LOGIN.sub(rf'\1: {SECRET}', text)
        text = _PASSWORD.sub(rf'\1{SECRET}', text)
        text = _ASSIGNED.sub(rf'\1{SECRET}', text)
        return without_home(without_serial(text))

    def event(self, item, name=''):
        if isinstance(item, dict):
            return {key: self.event(each, str(key)) for key, each in item.items()}
        if isinstance(item, (list, tuple)):
            return [self.event(each, name) for each in item]
        if _SECRET_NAME.search(name) and item not in (None, '', False, True):
            return SECRET
        return self.line(item) if isinstance(item, str) else item


def known_secrets(environ=None, config=None):
    """The passwords and keys this station holds, so that no log can carry one by accident."""
    environ = os.environ if environ is None else environ
    found = [value for name, value in environ.items() if _SECRET_NAME.search(name)]
    if config is not None:
        import dataclasses
        def walk(value, name=''):
            if dataclasses.is_dataclass(value):
                value = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
            if isinstance(value, dict):
                for key, item in value.items():
                    walk(item, str(key))
            elif isinstance(value, str) and _SECRET_NAME.search(name):
                found.append(value)
                try:
                    if len(value) < 1024 and Path(value).expanduser().is_file():
                        found.extend(Path(value).expanduser().read_text(encoding='utf-8')[:4096].split())
                except (OSError, UnicodeError, ValueError):
                    pass
        walk(config)
    return found
