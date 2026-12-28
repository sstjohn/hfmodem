# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The APRS reports this station's own receiver heard, in whichever mode, and where they put each sender."""
from __future__ import annotations

from collections import deque
import json
import time

from hfmodem.ax25 import aprs
from hfmodem.core.locator import distance_km
from hfmodem.core.public_data import data_root

#: The file is put aside at this size, and the one before it dropped.
MOST_BYTES = 2 << 20
STATIONS, TRAIL, TEXT = 500, 24, 200
#: A station has moved when it reports itself this much farther on.
MOVED_KM = 0.2


def file():
    return data_root() / 'logs' / 'aprs-heard.jsonl'


def note(mode: str, sender: str, to: str, info: bytes, path: str = '', *, at: float | None = None) -> bool:
    """Keep one unnumbered frame, if it is an APRS report. A disk that takes nothing loses only this."""
    if aprs.read(sender, to, info) is None:
        return False
    row = dict(at=round(time.time() if at is None else at, 1), mode=mode, sender=sender, to=to, path=path[:120],
               info=info[:512].decode('latin-1'))
    target = file()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.stat().st_size > MOST_BYTES:
            target.replace(target.with_suffix('.1.jsonl'))
        with target.open('a', encoding='utf-8') as out:
            out.write(json.dumps(row) + '\n')
    except OSError:
        return False
    return True


def rows(since: float):
    """Each report kept since a time, oldest first, with the line it came from."""
    for path in (file().with_suffix('.1.jsonl'), file()):
        try:
            stream = path.open(encoding='utf-8', errors='replace')
        except OSError:
            continue
        with stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    if not since <= row['at'] <= time.time() + 60:
                        continue
                    report = aprs.read(row['sender'], row['to'], row['info'].encode('latin-1'))
                    known = dict(at=float(row['at']), mode=str(row['mode']), path=str(row['path']))
                except (ValueError, KeyError, TypeError, AttributeError):
                    continue
                if report is not None:
                    yield known, report


def stations(since: float, home: tuple[float, float] | None = None) -> list[dict]:
    """Every station and object placed since then, the latest heard first."""
    found = {}
    for row, report in rows(since):
        call = report.name or report.sender
        one = found.get(call)
        if not report.live:
            found.pop(call, None)
            continue
        if one is None:
            if report.place is None:
                continue
            one = found[call] = dict(call=call[:20], trail=deque(maxlen=TRAIL), what='', text='', weather='')
        one.update(at=row['at'], mode=row['mode'], path=row['path'], sender=report.sender[:20])
        if report.kind not in ('message', 'ack', 'reject', 'bulletin', 'telemetry', 'query', 'capabilities'):
            one['text'] = report.text[:TEXT] or one['text']
            one['what'] = aprs.symbol_words(report.symbol) or one['what']
            one['weather'] = ', '.join(aprs.weather_words(report.weather)) or one['weather']
        if (place := report.place) is None:
            continue
        here, last = (place.lat, place.lon), one.get('here')
        if last is None or distance_km(last, here) > max(MOVED_KM, 111 * place.box[0]):
            one['trail'].append(here)
            one['here'] = here
        away = aprs.away(place, home)
        one.update(lat=place.lat, lon=place.lon, box=place.box, position=aprs.coordinates(place),
                   miles=away and round(away[0]), bearing=away and round(away[1]))
    newest = sorted(found.values(), key=lambda one: one['at'], reverse=True)[:STATIONS]
    return [{**{k: v for k, v in one.items() if k != 'here'}, 'trail': list(one['trail'])} for one in newest]
