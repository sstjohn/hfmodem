# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The logbook, read back from the arms themselves, on a map and in a table.

    .venv/bin/python tools/desk/face.py [--root PATH] [--adif PATH ...]
    .venv/bin/python tools/desk/face.py --export DIR [--audio-base URL]

Every arm directory's provenance.json is a line in the log, the attempts from
before the arms among them as legacy.py converted them (and, until it writes
them, as it would: a transcript shows on the next reload), with what the newest
rehear of its audio (the operator data replay directory, rehear_arms.py) heard added, and the mail its
recipient's inbox shows it delivered (the optional delivery-evidence file,
delivered.py). Additional contacts can be imported from explicitly supplied --adif files. Completed contacts export as ADIF for LoTW at /api/log.adi. The live face does not write source evidence.
The explicit --imap action refreshes the delivery-evidence file.

--export writes the public snapshot for static hosting: the page, log.json and
a CNAME, without transcripts, local paths or the LoTW export. Audio stays out of
DIR; DIR/../audio-manifest.txt maps each recording to the object key the page
expects under --audio-base.
"""
from __future__ import annotations

import argparse
import base64
import csv
import functools
import hashlib
import json
import math
import os
import mimetypes
import re
import shlex
import sqlite3
import stat
import sys
import threading
import tomllib
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from zoneinfo import ZoneInfo
from urllib.parse import parse_qs, quote, unquote, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "packages" / package)
               for package in ("hfmodem", "hfhost")]
from hfmodem.core.band import AMATEUR_HF_BANDS as BANDS
from hfmodem.core.rigs import tx_witness
from hfmodem.station import capture
from hfmodem.station.qsolog import read_adif

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'logbook_view'))
from logbook_view import audio, link, viewer
from logbook_view.viewer_jobs import Replays, roots

HERE = Path(__file__).resolve().parents[1] / 'logbook_view'
INLINE_SCRIPT = re.compile(rb'<script(?: type="module")?>(.*?)</script>', re.DOTALL)
mimetypes.add_type('audio/flac', '.flac')  # the stdlib table still says audio/x-flac

# Our own sense and keying; anything past these means the far end was heard.
OURS = {'cleared', 'keyed'}


def unreadable(exc: Exception) -> str:
    return f'{type(exc).__name__}: {exc}'


def tried(skipped: dict[str, str] | None, source: str, build, *args, default=None):
    """What build makes of one record or input, or default with it named in skipped, once.
    Serving the log, whatever it raises, a bug included, is named on the page rather than
    failing the log. With skipped None, as when converted records are written, it raises,
    and so does a stop (InterruptedError) always."""
    try:
        return build(*args)
    except InterruptedError:
        raise
    except Exception as exc:
        if skipped is None:
            raise
        skipped.setdefault(source, unreadable(exc))
        return default


def an_object(record):
    if not isinstance(record, dict):
        raise TypeError(f'a record holds {type(record).__name__}, not an object')
    return record


# A contact LoTW can confirm: an arm that reached connect, or a QSO another program logged.
COMPLETE = {'connect', 'qso'}

# One QSO logged by two programs can differ by a decode cycle or two.
SAME_QSO_S = 120

# Optional location history is supplied with operator data, never baked into code.
AWAY = ()

# rehear_arms.py's LIMITS, the fixed half of each `limits` line, in words the row detail can use.
LIMIT_WORDS = {
    'VARA high-SL overs undecoded': "Couldn't read {n} VARA data transmission{s} at the higher speed levels.",
    'VARA overs undecoded at the base rate': "Couldn't read {n} VARA data transmission{s}, even at the base rate.",
    'VARA BW2750 handshakes unattributed': "Couldn't tie {n} 2750 Hz VARA handshake{s} to a station.",
    'VARA handshakes off the candidate list': "Couldn't name the station behind {n} VARA handshake{s}; none on the gateway list fit.",
    'ARDOP peer payload text not emitted': "Couldn't read the text in {n} ARDOP data frame{s}.",
    'PACTOR-2 shape only': "Couldn't read {n} PACTOR-2 transmission{s}, only recognise the shape.",
    'PACTOR-4 entry chirp only': "Couldn't read {n} PACTOR-4 opening chirp{s}, only recognise the shape.",
    'PACTOR capture windows only, no continuous audio': "Couldn't hear the whole session: only short snippets after each of our calls were saved.",
    'PACTOR capture windows replayed deaf': "Couldn't fully hear {n} snippet{s}, lacking the session details the live decoder had.",
    'our keyings not separable on a witness recording': "Couldn't tell our transmissions from the gateway's on the remote receiver's recording.",
}
# rehear_arms.py withholds ARDOP levels: the frames it decodes cannot be told apart by sender.
REHEARD_SPEED = {'vara', 'pactor'}

def grid_to_latlon(grid: str) -> tuple[float, float]:
    g = grid.strip().upper()
    lon = (ord(g[0]) - 65) * 20 - 180 + int(g[2]) * 2
    lat = (ord(g[1]) - 65) * 10 - 90 + int(g[3])
    if len(g) >= 6:
        lon += (ord(g[4]) - 65) * 5 / 60
        lat += (ord(g[5]) - 65) * 2.5 / 60
        return lat + 1.25 / 60, lon + 2.5 / 60
    return lat + 0.5, lon + 1.0


def distance_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(h))


def band_m(hz: int) -> int | None:
    return next((m for lo, hi, m in BANDS if lo <= hz / 1e6 <= hi), None)


def stamp(t: datetime) -> str:
    return t.astimezone(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')


def duration(s: int) -> str:
    return f'{s // 60}m{s % 60:02d}s' if s >= 60 else f'{s}s'


def messages(n: int) -> str:
    return f"{n} message{'s' * (n != 1)}"


def mail_words(sent: int, received: int, delivered: int = 0) -> str:
    """Which way mail went, "mail sent (1 message)", "mail received (2 messages)" or both, from
    the messages the transcript shows moving and the ones the recipient's inbox confirms."""
    said = []
    if sent := max(sent, delivered):
        confirmed = '' if not delivered else ' delivered' if delivered == sent else f', {delivered} delivered'
        said.append(f'mail sent ({messages(sent)}{confirmed})')
    if received:
        said.append(f'mail received ({messages(received)})')
    return '; '.join(said)


def verdict_levels(levels: dict | None) -> dict:
    """A VARA verdict's own ladder: what we decoded of the peer's overs, and the fastest of ours it took."""
    level = lambda v: v if v is None or str(v).startswith('L') else f'L{v}'
    return {k: v for k, v in (('decoded', level(((levels or {}).get('rx') or {}).get('decoded_max'))),
                              ('acknowledged', level(((levels or {}).get('tx') or {}).get('acknowledged_max')))) if v}


def summary(e: dict) -> str:
    """How far the contact got, in plain words: what came back, how fast, how long."""
    reached, call, p4 = set(e['reached']), e['call'], e.get('p4')
    if 'connect' in reached:
        how = ' '.join(filter(None, (e['speed'] and f"at up to {e['speed']['top']}", e['bw_hz'] and f"({e['bw_hz']} Hz)")))
        if p4 and p4['reached'] != 'probed':
            how = f"at {p4['opening']}, then " + P4_WORDS[p4['reached']].format(**p4_evidence(p4))
        elif p4:
            how += '; ' + P4_WORDS['probed'].format(**p4_evidence(p4))
        if moved := mail_words(**e['mail']):
            mail = 'logged in; ' * ('login' in reached) + moved
        else:
            banner = p4 and any(x.startswith('banner ') for x in p4['peer'])
            mail = ('mail exchanged' if 'mail' in reached else 'logged in; no mail moved' if 'login' in reached
                    else 'greeting received; no mail' if 'greeting' in reached
                    else 'no SID after the banner' if banner else 'no greeting received')
        said = f'Connected to {call} {how}'.rstrip() + '; ' + mail
    elif 'answer' in reached:
        said = e.get('call_answer') or f'Called {call}; it answered, but no link came up'
    elif 'keyed' in reached:
        said = f'Called {call}; no answer'
    else:
        return 'Did not transmit.'
    return said + (f". Lasted {duration(e['duration_s'])}." if e['duration_s'] else '.')


# How far a link went in PACTOR-4, from link.pactor's `p4`.
P4_WORDS = {'exchange': 'PACTOR-4 both ways (the peer: {peer}; ours: {ours})',
            'answered': 'PACTOR-4 words from the peer answering ours (the peer: {peer}; ours: {ours})',
            'heard': 'PACTOR-4 heard from the peer only ({peer}); nothing of ours in PACTOR-4',
            'probed': 'our PACTOR-4 went unanswered ({ours})'}


def p4_evidence(p4: dict) -> dict:
    return {side: ', '.join(p4[side]) for side in ('peer', 'ours')}


@functools.lru_cache(maxsize=None)
def reading(log: Path, version: int, protocol: str) -> dict:
    """What an arm's own transcript says, read once for each version of it."""
    text = link.ANSI.sub('', log.read_text(errors='replace'))
    got = {'named': audio.named(text), 'reached': link.milestones(text, protocol), 'mail': link.mail(text)} | link.tx_power(text)
    if answers := link.CALL_ANSWER.findall(text):
        got['call_answer'] = answers[-1]
    if protocol == 'pactor':
        got |= link.pactor(text) | {'submode': next((sub for line, sub in link.PACTOR_ENTRY.items() if line in text), None)}
    elif protocol == 'ardop':
        got |= link.ardop(text)
    return got


@functools.lru_cache(maxsize=None)
def rehearing(path: Path, version: int) -> dict:
    """One rehear of an arm, read once for each version of it."""
    r = json.loads(path.read_text())
    return {'commit': r['rehearer']['commit'][:8], 'run_utc': r['rehearer']['run_utc'],
            'heard': r['heard'] or {}, 'limits': r['limits'], 'identity': r.get('identity')}


def limit_words(line: str) -> str:
    what, _, n = line.rpartition(': ')
    if what not in LIMIT_WORDS:
        return line
    return LIMIT_WORDS[what].format(n=n, s='' if n == '1' else 's')


def adif_field(name: str, value) -> str:
    value = str(value)
    return f'<{name}:{len(value)}>{value}'


def adif_logs(extra: Iterable[Path] = ()) -> list[Path]:
    return list(dict.fromkeys(p.resolve() for p in extra))


def qso_time(r: dict, date: str, time: str) -> datetime | None:
    if not r.get(date) or not r.get(time):
        return None
    return datetime.strptime(r[date] + r[time].ljust(6, '0')[:6], '%Y%m%d%H%M%S').replace(tzinfo=UTC)


def adif_band(r: dict) -> int | None:
    if m := re.fullmatch(r'(\d+)m', r.get('BAND', '').strip().lower()):
        return int(m[1])
    return band_m(float(r['FREQ']) * 1e6) if r.get('FREQ') else None


def imported(paths: Iterable[Path]) -> tuple[list[tuple[dict, str, str]], Counter, list[tuple[str, Exception]]]:
    """Every QSO in the logs once, each with the program that logged it and the name it is
    known by. Programs that share or copy a log record the same QSO more than once; of those
    the fullest record stays. Returns the survivors, the collapses per pair of files, and the
    records that could not be read."""
    seen: dict[tuple, list] = {}
    collapsed = Counter()
    unread = []
    for path in paths:
        try:
            text = path.read_bytes().decode('utf-8', errors='replace')
        except OSError as exc:
            print(f'logbook: skipping {path}: {exc.strerror or exc}', file=sys.stderr)
            continue
        try:
            program = (re.search(r'<programid:\d+(?::[^>]*)?>([^<\r\n]*)', text, re.I) or [None, path.stem])[1].strip()
            rows = read_adif(text)
        except Exception as exc:
            unread.append((path.name, exc))
            continue
        for row, r in enumerate(rows, 1):
            name = adif_name(path, row, r)
            try:
                if not (r.get('CALL') and (on := qso_time(r, 'QSO_DATE', 'TIME_ON'))):
                    continue
                key = (r['CALL'].upper().split('-')[0], adif_band(r), (r.get('SUBMODE') or r.get('MODE', '')).lower())
            except Exception as exc:
                unread.append((name, exc))
                continue
            kept = seen.setdefault(key, [])
            twin = next((k for k in kept if abs((k[0] - on).total_seconds()) <= SAME_QSO_S), None)
            if twin is None:
                kept.append([on, r, program, path, name])
                continue
            collapsed[tuple(sorted((str(twin[3]), str(path))))] += 1
            if sum(map(bool, r.values())) > sum(map(bool, twin[1].values())):
                twin[:] = [on, r, program, path, name]
    return [(r, program, name) for kept in seen.values() for _, r, program, _, name in kept], collapsed, unread


def adif_name(path: Path, row: int, r: dict) -> str:
    return f"{path.name} row {row}: {r.get('CALL', '?')} {r.get('QSO_DATE', '')}".rstrip()


def qso_adif(e: dict, station: dict) -> str:
    """One contact as ADIF. A gateway's own export must agree on CALL, BAND,
    mode group and a TIME_ON within 30 minutes for LoTW to match the pair.
    A QSO read from another program's log goes back out as that program wrote it."""
    if 'adif' in e:
        return ' '.join(adif_field(k, v) for k, v in e['adif'].items() if v) + ' <EOR>\n'
    started = datetime.fromisoformat(e['started_utc'])
    fields = {
        'CALL': e['call'].split('-')[0],  # a Winlink SSID is not part of the callsign
        'QSO_DATE': f'{started:%Y%m%d}', 'TIME_ON': f'{started:%H%M%S}',
        'BAND': f"{e['band_m']}m", 'FREQ': f"{(e['centre_hz'] or e['dial_hz']) / 1e6:.6f}",
        # ADIF 3.1.7 carries ARDOP as its own MODE with no listed submodes.
        'MODE': {'pactor': 'PAC', 'vara': 'DYNAMIC', 'ardop': 'ARDOP', 'rpr': 'PKT', 'packet': 'PKT', 'mercury': 'DYNAMIC',
                 'data2g': 'DYNAMIC', 'aether': 'DYNAMIC', 'ion': 'DYNAMIC', 'ohf2800': 'DYNAMIC', 'modem73': 'DYNAMIC', 'sabir': 'DYNAMIC'}[e['protocol']], 'SUBMODE': e['submode'],
        'GRIDSQUARE': e['grid'],
        'STATION_CALLSIGN': station['call'], 'MY_GRIDSQUARE': e['my_grid'],
    }
    if e.get('tx_w'):
        fields['TX_PWR'] = f"{e['tx_w']:g}"
    if e['ended_utc']:
        ended = datetime.fromisoformat(e['ended_utc'])
        fields |= {'QSO_DATE_OFF': f'{ended:%Y%m%d}', 'TIME_OFF': f'{ended:%H%M%S}'}
    return ' '.join(adif_field(k, v) for k, v in fields.items() if v) + ' <EOR>\n'


def matches_filters(e: dict, only: dict) -> bool:
    """Keep ADIF exports aligned with the page's date and hour filters."""
    if any(str(e[field]) != only[key] for key, field in
           (('protocol', 'protocol'), ('band', 'band_m'), ('bw', 'bw_hz'), ('call', 'call')) if key in only):
        return False
    if only.get('q', '').upper() not in e['call'].upper():
        return False
    date = e['started_utc'][:10]
    if only.get('since') and date < only['since'] or only.get('until') and date > only['until']:
        return False
    if only.get('hourFrom', '') != '' or only.get('hourThrough', '') != '':
        hour = datetime.fromisoformat(e['started_utc']).astimezone(ZoneInfo(only.get('timeZone') or 'UTC')).hour
        start, end = int(only.get('hourFrom') or 0), int(only.get('hourThrough') or 23)
        if not (start <= hour <= end if start <= end else hour >= start or hour <= end):
            return False
    return True


def adif(entries: Iterable[dict], station: dict) -> str:
    now = datetime.now(UTC)
    head = (f"{station['call']} logbook, completed contacts, exported {stamp(now)}\n"
            + adif_field('ADIF_VER', '3.1.7') + '\n' + adif_field('PROGRAMID', 'hfmodem-logbook') + '\n'
            + adif_field('CREATED_TIMESTAMP', f'{now:%Y%m%d %H%M%S}') + '\n<EOH>\n\n')
    return head + ''.join(qso_adif(e, station) for e in entries if COMPLETE & set(e['reached']))


def default_root() -> Path:
    from consolelib.operator import data_root
    return data_root()


class Logbook:
    def __init__(self, root: Path, adif_paths: Iterable[Path] = (), viewer_root: Path | None = None,
                 station_path: Path | None = None, station=None, adif_dir: Path | None = None,
                 stop=None, also: Iterable[Path] = ()):
        self.root = root.resolve()
        # The data root first, then older trees passed in `also`.
        self.roots = tuple(dict.fromkeys(r.resolve() for r in (root, *also)))
        self.viewer_root = (viewer_root or self.root / 'working' / 'viewer-artifacts').resolve()
        self.adif_paths = list(adif_paths)
        self.adif_dir = adif_dir
        self.station_log = None
        self.stop = stop or threading.Event()
        self.workings = [r / 'working' for r in self.roots]
        # What /file/ serves: the arms and transcripts, and the recordings they name.
        self.served = tuple((r / d).resolve() for r in self.roots for d in ('working', 'captures', 'logs/onair', 'logs/sense'))
        self.receivers = audio.kiwis(self.root)
        self.converters, self.converted, self.converting = None, (None, {}, {}), threading.Lock()
        from consolelib.operator import station_file
        config_path = station_path or self.root / 'station.toml'
        if station_path is None and (os.environ.get('HFMODEM_STATION') or not config_path.is_file()):
            config_path = station_file()
        if station is None:
            station = tomllib.loads(config_path.read_text()).get('station', {})
        history = self.root / 'location-history.json'
        try:
            self.away = [(row['grid'], datetime.fromisoformat(row['since']), datetime.fromisoformat(row['until']))
                         for row in json.loads(history.read_text())] if history.is_file() else list(AWAY)
        except (OSError, ValueError, KeyError, TypeError):
            self.away = list(AWAY)
        self.station = {'call': station.get('mycall', ''), 'grid': station.get('grid', '')}
        self.replays = Replays(self)

    def my_grid(self, started_utc: str) -> str:
        t = datetime.fromisoformat(started_utc)
        return next((grid for grid, since, until in self.away if since <= t < until), self.station['grid'])

    def gateways(self, skipped: dict[str, str] | None = None) -> dict[str, tuple[str, str]]:
        found = {}

        def listing(name: str):
            with (self.root / name).open(newline='') as f:
                rows = csv.DictReader(f)
                if missing := {'Callsign', 'GridSquare', 'QTH'} - set(rows.fieldnames or ()):
                    raise KeyError(f"no {', '.join(sorted(missing))} column")
                for i, row in enumerate(rows, 1):
                    tried(skipped, f'{name} row {i}', lambda row=row: row['GridSquare'] and found.setdefault(
                        row['Callsign'].upper(), (row['GridSquare'], row['QTH'])))
        for name in ('winlink-vara-gateways.csv', 'winlink-pactor-gateways.csv'):
            if (self.root / name).is_file():
                tried(skipped, name, listing, name)
        return found

    def open_served(self, rel: str | Path):
        from hfhost.recordings import open_segment
        for root in self.roots:
            path = (root / rel).resolve()
            if not any(path.is_relative_to(directory) for directory in self.served):
                continue
            try:
                stream = open_segment(path) if path.suffix in ('.wav', '.flac') else path.open('rb')
            except FileNotFoundError:
                continue
            try:
                candidate = Path(stream.name).resolve()
                if not candidate.is_relative_to(path.parent) or not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    stream.close()
                    continue
                if candidate.suffix in ('.wav', '.flac'):
                    from hfmodem.core.capture_identity import validate_artifact
                    validate_artifact(candidate)
                return stream
            except (OSError, ValueError):
                stream.close()
                continue
            except BaseException:
                stream.close()
                raise
        return None

    def served_path(self, rel: str | Path) -> Path | None:
        if stream := self.open_served(rel):
            with stream:
                return Path(stream.name).resolve()
        from hfmodem.core.wav import recording_base, segments
        for root in self.roots:
            path = (root / rel).resolve()
            if (path.suffix not in ('.wav', '.flac') or recording_base(path) != path
                    or not any(path.is_relative_to(directory) for directory in self.served)):
                continue
            if local := audio.on_disk(path):
                if all(part.resolve().is_relative_to(path.parent) for part in segments(local)):
                    return local
        return None

    def url(self, path: Path) -> str | None:
        return (local := self.served_path(path)) and '/file/' + quote(
            local.relative_to(next(r for r in self.roots if local.is_relative_to(r))).as_posix())

    def recording(self, kind: str, rel: str | Path) -> dict | None:
        if not (local := self.served_path(rel) or self.served_path(Path(rel).with_suffix('.flac'))):
            return None
        from hfmodem.core.wav import recording_base
        base = recording_base(local)
        side = audio.sidecar(base) or audio.sidecar(local)
        return {'url': self.url(local), 'recording': self.url(base),
                'kind': kind, 'label': audio.label(kind, side, self.receivers),
                'duration_s': audio.duration_s(local, side if base == local else {})}

    def recordings(self, kind: str, rel: str | Path, selection=None) -> list[dict]:
        if selection is not None:
            from hfmodem.station import sessionlog
            from hfhost.recordings import intervals
            candidate = Path(rel) if Path(rel).is_absolute() else self.root / rel
            root = sessionlog.source_root(selection, candidate)
            selected = sessionlog.select(selection, candidate, root=root)
            ref = next((r for r in selection.get('lanes', {}).values()
                        if (root / r['source']).with_suffix('.wav') == candidate.with_suffix('.wav')), {})
            bounds = ref.get('selection', ref.get('actual'))
            if not bounds or not ref.get('rate'):
                return []
            lo, hi = bounds
            playlist = []
            try:
                for (a, b), part in intervals(candidate, start=lo, stop=hi):
                    origin = a
                    spans = [(max(a, lo), min(b, hi))]
                    for g0, g1 in ref.get('gaps', []):
                        spans = [(c, d) for x, y in spans for c, d in ((x, min(y, g0)), (max(x, g1), y)) if c < d]
                    for a, b in spans:
                        if a < b and (url := self.url(part)):
                            playlist.append(dict(url=url, start_s=(a-lo)/ref['rate'],
                                duration_s=(b-a)/ref['rate'], source_offset_s=(a-origin)/ref['rate']))
            except (OSError, ValueError):
                pass
            if not playlist:
                return []
            return [dict(kind=kind, label=audio.label(kind, {}, self.receivers),
                url=playlist[0]['url'], recording='/file/'+quote(candidate.relative_to(next(r for r in self.roots if candidate.is_relative_to(r))).as_posix()),
                segments=playlist, duration_s=(hi-lo)/ref['rate'], selection=ref,
                context=dict(state='complete' if selected.complete else 'incomplete', reason=selected.reason))]
        if not (local := self.served_path(rel)):
            return []
        from hfmodem.core.wav import recording_base, segments
        local = recording_base(local)
        if local.is_file():
            return [self.recording(kind, local)]
        parts = segments(local)
        listed = [self.recording(kind, part) for part in parts]
        start = 0.0
        playlist = []
        from hfhost.recordings import audio_info
        for item, part in zip(listed, parts):
            rate, samples = audio_info(part)
            duration = samples / rate
            playlist.append({'url': item['url'], 'start_s': start, 'duration_s': duration})
            start += duration
        for item in listed:
            item['segments'] = playlist
        return listed

    def rehears(self, arms: set[str], skipped: dict[str, str] | None = None) -> dict[str, dict]:
        """The newest rehear of each arm, whichever decoder commit made it."""
        newest = {}
        for p in (q for w in self.workings for q in (w / 'rehear').glob('*/*.json')):
            if p.stem in arms:
                tried(skipped, self.rel(p), self.newer, p, arms, newest)
        return newest

    @staticmethod
    def newer(p: Path, arms, newest: dict[str, dict]):
        r = rehearing(p, p.stat().st_mtime_ns)
        if isinstance(arms, dict) and arms[p.stem] and (arms[p.stem].get('policy') or arms[p.stem].get('lanes') or 'context' in arms[p.stem]):
            from hfmodem.station.sessionlog import identity
            if any((r.get('identity') or {}).get(k) != v for k, v in identity(arms[p.stem]).items()):
                return
        if p.stem not in newest or r['run_utc'] > newest[p.stem]['run_utc']:
            newest[p.stem] = r

    def delivered(self, skipped: dict[str, str] | None = None) -> Counter:
        """How many messages the recipient's inbox shows each arm delivered."""
        sent = Counter()
        for path in (w / 'winlink-delivered.json' for w in self.workings):
            if path.is_file():
                sent |= tried(skipped, self.rel(path), lambda: Counter(d['arm'] for d in json.loads(path.read_text())), default=Counter())
        return sent

    def unconverted(self) -> dict[str, dict]:
        """The attempts legacy.py has not written yet, converted here the way it would write them,
        and again only once a transcript, arm or recording it reads has changed."""
        import legacy  # it reads the gateway listings through this module
        with self.converting:
            if self.converters is None:
                self.converters = [legacy.Converter(r, book=self, stop=self.stop) for r in self.roots]
            if self.stop.is_set():
                return {}
            failed = {}
            seen = tuple(tried(failed, 'legacy conversion', c.fingerprint) for c in self.converters)
            if seen != self.converted[0] or failed:
                records = {}
                for c in reversed(self.converters):
                    records |= tried(failed, 'legacy conversion', c.pending, default={})
                    failed |= c.unread
                self.converted = seen, records, failed
            return self.converted[1]

    def rel(self, path: Path) -> str:
        return next((path.relative_to(r).as_posix() for r in self.roots if path.is_relative_to(r)), path.name)

    def arm(self, path: Path, rehear: dict | None = None, delivered: int = 0, p: dict | None = None) -> dict:
        """One arm's line, from its provenance.json or from a record legacy.py has yet to write there."""
        p = p or json.loads(path.read_text())
        verdict = p.get('verdict') or {}
        peer = p.get('peer') or {}
        said = p.get('adjustments') or {}
        started = datetime.fromisoformat(p['started_utc'])
        ended = p.get('ended_utc') and datetime.fromisoformat(p['ended_utc'])
        protocol = p.get('protocol') or p['arm'].split('-', 1)[0]
        reached = verdict.get('reached', [])
        # A converted arm keeps its transcript and recordings where they were made, and says what they held.
        converted = (p.get('source') or {}).get('converted_from')
        log = (self.served_path(converted) or self.root / converted) if converted else path.parent / 'arm.log'
        # A contact keeps the full live session for inspection. Its clipped
        # event stream alone describes this contact's recordings and clock.
        events = (p.get('source') or {}).get('contact_events')
        timing_log = self.served_path(events) if events else None
        evidence = timing_log or log
        read, rederived = {}, []
        # The TX power a converted arm flew is read from its transcript here too,
        # not from what legacy.py stored: that field only catches up when it is re-run.
        if evidence.is_file():
            read = reading(evidence, evidence.stat().st_mtime_ns, protocol)
        if converted:
            got = p.get('link') or {}
            found = [(r['kind'], r['path']) for r in p.get('audio') or []]
        else:
            got = ({'bw_hz': said.get('bw_hz')} | (verdict_levels(verdict.get('levels'))
                                                     or link.vara_levels(verdict.get('line'))) if protocol == 'vara'
                   else dict(read, bw_hz=read.get('bw_hz') or said.get('bw_hz')))
            lane = tx_witness(p.get('env')) == 'receive' and capture.receive_witness(
                log.read_text(errors='replace', encoding='utf-8') if log.is_file() else '',
                [r / 'captures' for r in self.roots])
            tap = self.served_path(lane[0] if lane else path.parent / 'tap.wav')
            found = [('rig receive lane' if lane else 'rig tap', tap)] * bool(tap) + read.get('named', [])
            # The live verdicts miss what their anchored patterns cannot see, and PACTOR's starts at
            # connect; the transcript is read the way a converted arm's was, adding and never removing.
            rederived = [m for m in read.get('reached', []) if m not in reached]
            reached = link.merged(reached, rederived, protocol)
        # A converted transcript can hold several attempts, so the converter kept each one's own mail.
        moved = verdict.get('mail', {}) if converted else read.get('mail', {})
        reheard, faster = [], {}
        # Only an arm that called can be answered: a rehear also hears whatever else shares its
        # capture folder, and an arm stopped before keying would take a later arm's link.
        if rehear and ({'keyed', 'connect'} & set(reached)):
            heard, order = rehear['heard'], [name for name, _ in link.MILESTONES[protocol]]
            reheard = [m for m in heard.get('reached', []) if m in order and m not in reached]
            reached = link.merged(reached, reheard, protocol)
            got = dict(got)
            for way in ('decoded', 'acknowledged') if protocol in REHEARD_SPEED else ():
                level = heard.get(f'{way}_max')
                if (link.rank(level) or 0) > (link.rank(got.get(way)) or 0):
                    got[way] = faster[way] = level
        # A message in its recipient's inbox is mail the gateway took and passed on, whatever the transcript saw.
        confirmed = ['mail'] if delivered else []
        reached = link.merged(reached, confirmed, protocol)
        recordings = {}
        rec = p.get('recording') or {}
        if rec.get('policy') != 'off':
            for kind, rel in found:
                try:
                    from hfmodem.core.wav import recording_base
                    candidate = Path(rel) if Path(rel).is_absolute() else self.root / rel
                    rec_root = Path(rec.get('run_directory', self.root))
                    bound = any(recording_base(candidate).with_suffix('.wav') ==
                                (rec_root / r['source']).with_suffix('.wav') for r in rec.get('lanes', {}).values())
                    listed = (self.recordings(kind, rel, selection=rec if bound else None)
                              if bound or not rec.get('policy') else [])
                except (OSError, ValueError):
                    listed = []
                if not listed:
                    listed = [dict(url=None, path=str(rel), kind=kind,
                        label=audio.label(kind, {}, self.receivers), state='unavailable')]
                recordings.update({r.get('url') or str(rel): r for r in listed})
            for lane, ref in rec.get('lanes', {}).items():
                if lane not in ('rx', 'tx', 'tap', 'witness'):
                    continue
                root = Path(rec.get('run_directory', self.root))
                kind = {'tap': 'rig tap', 'witness': 'sdr witness', 'tx': 'submitted tx'}.get(lane, 'rig rx')
                for item in self.recordings(kind, root / ref['source'], selection=rec):
                    recordings[item['url']] = item
        top = link.fastest(got.get('decoded'), got.get('acknowledged'))
        e = {
            'id': p['arm'], 'protocol': protocol, 'call': p['call'],
            'application': p.get('application'), 'local_role': p.get('local_role', 'caller'),
            'recording': p.get('recording'),
            'viewer': '/inspect?arm=' + quote(p['arm']) if protocol in ('vara','pactor','ardop') else None,
            'band_m': p['band_m'], 'dial_hz': p['dial_hz'], 'centre_hz': p.get('centre_hz'),
            'started_utc': stamp(started), 'ended_utc': ended and stamp(ended),
            'duration_s': ended and round((ended - started).total_seconds()),
            'level': (p.get('level') or {}).get('name'), 'flymode': p.get('mode'),
            'reached': reached, 'rederived': rederived, 'reheard': reheard, 'confirmed': confirmed,
            'rehear': rehear and {'commit': rehear['commit'], 'date': rehear['run_utc'][:10], 'faster': faster,
                                  'limits': [limit_words(line) for line in rehear['limits']]},
            'bw_hz': got.get('bw_hz'), 'tx_w': read.get('tx_w'), 'tx_w_max': read.get('tx_w_max'),
            'mail': {'sent': max(len(moved.get('sent', ())), delivered), 'received': len(moved.get('received', ())),
                     'delivered': delivered},
            'speed': top and {'top': top, 'rank': link.rank(top),
                              'decoded': got.get('decoded'), 'acknowledged': got.get('acknowledged')},
            'tx_bytes': verdict.get('tx_bytes', p.get('tx_bytes')),
            'rx_bytes': verdict.get('rx_bytes', p.get('rx_bytes')),
            'rst_sent': verdict.get('rst_sent'), 'rst_rcvd': verdict.get('rst_rcvd'),
            'grid_source': 'Station list' if peer.get('grid') and (peer.get('id') or converted) else None,
            'grid': peer.get('grid'), 'qth': peer.get('qth'),
            'my_grid': p.get('my_grid') or p.get('locator'),
            'audio': sorted(recordings.values(), key=lambda r: audio.KINDS.index(r['kind'])),
            'transcript': self.url(log),
            'timing_transcript': self.url(timing_log) if timing_log else None,
            'p4': got.get('p4'),
            # PACTOR connects at level 1, which ADIF gives no submode; only a read entry packet, or
            # PACTOR-4 both ways, moved the link up.
            'submode': 'VARA HF' if protocol == 'vara' else 'PAC4' if (got.get('p4') or {}).get('reached') == 'exchange'
                       else read.get('submode') if 'entry read' in reached else None,
        }
        if 'answer' in reached and 'connect' not in reached:
            if answer := verdict.get('call_answer') or read.get('call_answer'):
                e['call_answer'] = answer
        if rec:
            e['audio_state'] = ('disabled' if rec.get('policy') == 'off' else
                                'available' if any(r.get('url') for r in e['audio']) else
                                'contact-only' if rec.get('policy') == 'contacts' else 'unavailable')
        if rec.get('policy') and not any(r.get('url') for r in e['audio']):
            e['viewer'] = None
        description = (f"{p['application']} contact with {e['call']}"
                       + (f". Lasted {duration(e['duration_s'])}." if ended else '; end not recorded.')
                       if p.get('application') else summary(e))
        return e | {'summary': description}

    @staticmethod
    def qso(r: dict, program: str) -> dict:
        started = qso_time(r, 'QSO_DATE', 'TIME_ON')
        ended = qso_time(r, 'QSO_DATE_OFF', 'TIME_OFF')
        protocol = (r.get('SUBMODE') or r['MODE']).lower()  # FT4 and JS8 are MFSK submodes
        band = adif_band(r)
        freq = r.get('FREQ') and round(float(r['FREQ']) * 1e6)
        reports = ', '.join(f'{k} {r[f]}' for k, f in (('sent', 'RST_SENT'), ('received', 'RST_RCVD')) if r.get(f))
        return {
            'id': f"{protocol}-{r['CALL'].lower()}-{band}-{started:%Y%m%dT%H%M%SZ}",
            'protocol': protocol, 'submode': r.get('SUBMODE'), 'call': r['CALL'],
            'band_m': band, 'dial_hz': None, 'centre_hz': freq,
            'started_utc': stamp(started), 'ended_utc': ended and stamp(ended),
            # WSJT-X stamps TIME_OFF at logging and often TIME_ON with it, which says nothing about length.
            'duration_s': round((ended - started).total_seconds()) if ended and ended > started else None,
            'level': None, 'flymode': None,
            'reached': ['qso'], 'summary': f"Logged by {program}" + (f"; reports {reports}." if reports else '.'),
            'bw_hz': None, 'tx_w': float(r['TX_PWR']) if r.get('TX_PWR') else None, 'tx_w_max': None, 'speed': None,
            'grid': r.get('GRIDSQUARE') or None, 'qth': r.get('QTH') or None, 'my_grid': r.get('MY_GRIDSQUARE') or None,
            'audio': [], 'transcript': None, 'adif': r,
        }

    def placed(self, e: dict, grids: dict[str, tuple[str, str]]) -> dict | None:
        """The entry where both ends were, or None for a session that never named its peer."""
        if not e['call']:
            return None
        e = dict(e, answered=bool(set(e['reached']) - OURS))
        if not e['grid']:
            e['grid'], qth = grids.get(e['call'].upper()) or grids.get(e['call'].split('-')[0].upper()) or (None, None)
            e['qth'] = e['qth'] or qth
            if e['grid']:
                e['grid_source'] = 'Station list'
        if not e.get('my_grid'):
            on = datetime.fromisoformat(e['started_utc'])
            e['my_grid_source'] = ('Location history' if any(start <= on < end for _, start, end in self.away)
                                   else 'Station settings')
            e['my_grid'] = self.my_grid(e['started_utc'])
        e['lat'], e['lon'] = grid_to_latlon(e['grid']) if e['grid'] else (None, None)
        home = e['my_grid'] and grid_to_latlon(e['my_grid'])
        # peer.distance_km was measured from whatever station.toml said at the time, so measure again.
        e['distance_km'] = e['grid'] and home and round(distance_km(home, (e['lat'], e['lon'])), 1)
        return e

    def entries(self) -> dict:
        """The log, whatever the data. A record that cannot be read is left out and named under
        'skipped'; so is a whole input that fails, and the rest of the log is served."""
        skipped = {}
        grids = tried(skipped, 'gateways', self.gateways, skipped, default={})
        arms = tried(skipped, 'arms', lambda: {p.parent.name: p for w in reversed(self.workings)
                                               for p in w.glob('*/arms/*/provenance.json')}, default={})
        pending = {name: r for name, r in tried(skipped, 'legacy conversion', self.unconverted, default={}).items()
                   if name not in arms}
        skipped |= self.converted[2]
        loaded = {name: (p, r) for name, p in arms.items()
                  if (r := tried(skipped, self.rel(p), lambda p=p: an_object(json.loads(p.read_text())))) is not None}
        selections = {name: r.get('recording') for name, (_, r) in loaded.items()}
        selections.update({name: r.get('recording') for name, r in pending.items()})
        heard = tried(skipped, 'rehears', self.rehears, selections, skipped, default={})
        sent = tried(skipped, 'delivered', self.delivered, skipped, default=Counter())
        built = [(self.rel(p), self.arm, p, heard.get(name), sent[name], r) for name, (p, r) in loaded.items()]
        built += [((r.get('source') or {}).get('converted_from') or name, self.arm,
                   Path(r['directory']) / 'provenance.json', heard.get(name), sent[name], r)
                  for name, r in pending.items()]
        paths = tried(skipped, 'imported logs', lambda: self.adif_paths + (sorted(self.adif_dir.glob("*.adi")) if self.adif_dir else []),
                      default=[])
        if self.station_log and self.station_log.is_file() and self.station_log not in paths:
            paths.append(self.station_log)
        qsos, _, unread = imported(paths)
        skipped.update((source, unreadable(exc)) for source, exc in unread)
        built += [(source, self.qso, r, program) for r, program, source in qsos]
        out = [e for source, build, *args in built
               if (e := tried(skipped, source, lambda: self.placed(build(*args), grids)))]
        out.sort(key=lambda e: e['started_utc'])
        homes = {}
        for e in out:
            if not e['my_grid']:
                continue
            lat, lon = grid_to_latlon(e['my_grid'])
            home = homes.setdefault(e['my_grid'], {'grid': e['my_grid'], 'lat': lat, 'lon': lon, 'first_utc': e['started_utc']})
            home['last_utc'] = e['started_utc']
        out.reverse()
        return {'station': {'call': self.station['call'], 'homes': list(homes.values())}, 'entries': out,
                'skipped': {'count': len(skipped),
                            'records': [{'source': k, 'why': v} for k, v in sorted(skipped.items())]}}


class Handler:
    def __init__(self, request, book):
        self.request = request
        self.book = book

    def __getattr__(self, name):
        return getattr(self.request, name)

    def do_GET(self):
        url = urlsplit(self.path)
        path = unquote(url.path)
        if path == '/':
            self.send_page('index.html')
        elif path == '/globe.html':
            self.send_page('globe.html')
        elif path == '/api/globe':
            try:
                snapshot = self.book.globe.snapshot()
            except sqlite3.Error:
                return self.send_error(HTTPStatus.SERVICE_UNAVAILABLE)
            body = json.dumps(snapshot, separators=(',', ':')).encode()
            tag = '"' + hashlib.sha256(body).hexdigest() + '"'
            if self.headers.get('If-None-Match') == tag:
                self.send_response(HTTPStatus.NOT_MODIFIED)
                self.end_headers()
            else:
                self.send_bytes(body, 'application/json', ('ETag', tag))
        elif path == '/earth.json':
            self.send_bytes((HERE / 'earth.json').read_bytes(), 'application/json')
        elif path == '/world.json':
            self.send_bytes((HERE / 'world.json').read_bytes(), 'application/json')
        elif path in ('/globe.mjs', '/earth.mjs', '/views.mjs', '/run.mjs', '/chat.mjs', '/receive.mjs', '/waterfall.mjs', '/listen.mjs',
                      '/mail.mjs', '/live.mjs', '/sounding.mjs', '/games.mjs', '/battleship.mjs', '/chess.mjs'):
            self.send_bytes((HERE / path[1:]).read_bytes(), 'text/javascript; charset=utf-8')
        elif path == '/live.css':
            self.send_bytes((HERE / 'live.css').read_bytes(), 'text/css; charset=utf-8')
        elif path == '/recording_audio.js':
            self.send_bytes((HERE / 'recording_audio.js').read_bytes(), 'text/javascript; charset=utf-8')
        elif path == '/summary.js':
            self.send_bytes((HERE / 'summary.js').read_bytes(), 'text/javascript; charset=utf-8')
        elif path == '/leaflet.js':
            self.send_bytes((HERE / 'leaflet.js').read_bytes(), 'text/javascript; charset=utf-8')
        elif path in ('/globe.css', '/leaflet.css', '/mail.css', '/sounding.css', '/games.css', '/battleship.css'):
            self.send_bytes((HERE / path[1:]).read_bytes(), 'text/css; charset=utf-8')
        elif path == '/inspect':
            self.send_page('viewer.html')
        elif path in ('/viewer.js', '/viewer.css', '/link_state.mjs', '/waveforms.json'):
            name = {'/viewer.js': 'viewer.js', '/viewer.css': 'viewer.css', '/link_state.mjs': 'link_state.mjs', '/waveforms.json': 'waveforms.json'}[path]
            kind = {'/viewer.js': 'text/javascript', '/viewer.css': 'text/css', '/link_state.mjs': 'text/javascript', '/waveforms.json': 'application/json'}[path]
            self.send_bytes((HERE / name).read_bytes(), kind + '; charset=utf-8')
        elif path == '/api/inspect/job':
            key = parse_qs(url.query).get('id', [''])[0]
            job = self.book.replays.status(key)
            if job is None:
                self.send_error(HTTPStatus.NOT_FOUND)
            else:
                self.send_bytes(json.dumps(job).encode(), 'application/json')
        elif path == '/api/inspect':
            arm = parse_qs(url.query).get('arm', [''])[0]
            command = shlex.join([sys.executable, str(HERE / 'vara_view.py'),
                                  *roots(self.book), '--arm', arm,
                                  '--out', str(self.book.viewer_root)])
            self.send_bytes(json.dumps({'artifacts': viewer.artifacts(self.book.viewer_root, arm, selection=next((e.get('recording') for e in self.book.entries()['entries'] if e['id'] == arm), None)),
                                        'build_command': command}).encode(), 'application/json')
        elif path.startswith('/viewer-data/'):
            local = viewer.data_path(self.book.viewer_root, path.removeprefix('/viewer-data/'))
            if local is None:
                self.send_error(HTTPStatus.NOT_FOUND)
            else:
                self.send_bytes(local.read_bytes(), 'application/json' if local.suffix == '.json'
                                else 'application/octet-stream')
        elif path == '/log.json':
            self.send_bytes(json.dumps(self.book.entries() | {'lotw': '/api/log.adi'}).encode(), 'application/json')
        elif path == '/api/log.adi':
            self.send_adif({k: v[0] for k, v in parse_qs(url.query).items()})
        elif path.startswith('/file/'):
            self.send_file(path.removeprefix('/file/'))
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if urlsplit(self.path).path != '/api/inspect/rehear':
            return self.send_error(HTTPStatus.NOT_FOUND)
        # Only same-origin JSON requests from this local viewer can start work.
        # No shell interpolation or caller-supplied paths/commands.
        origin = self.headers.get('Origin')
        if origin and urlsplit(origin).netloc != self.headers.get('Host'):
            return self.send_error(HTTPStatus.FORBIDDEN)
        if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
            return self.send_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 4096:
                raise ValueError('Invalid request size.')
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict) or not isinstance(request.get('arm'), str):
                raise ValueError('A QSO ID is required.')
            job = self.book.replays.start(request['arm'])
        except (ValueError, OSError) as exc:
            return self.send_error(HTTPStatus.BAD_REQUEST, str(exc))
        self.send_bytes(json.dumps(job).encode(), 'application/json')

    def send_adif(self, only: dict):
        book = self.book.entries()
        try:
            entries = [e for e in book['entries'] if matches_filters(e, only)]
        except (ValueError, KeyError):
            self.send_error(HTTPStatus.BAD_REQUEST, 'Invalid logbook filter')
            return
        entries.reverse()
        name = f"{book['station']['call']}-{datetime.now(UTC):%Y%m%d}.adi"
        self.send_bytes(adif(entries, book['station']).encode(), 'text/plain; charset=utf-8',
                        ('Content-Disposition', f'attachment; filename="{name}"'))

    def send_page(self, name):
        """The page may run only its own scripts and reach only this service and the map's tiles."""
        body = (HERE / name).read_bytes()
        scripts = ' '.join(f"'sha256-{base64.b64encode(hashlib.sha256(script).digest()).decode()}'"
                           for script in INLINE_SCRIPT.findall(body))
        self.send_bytes(body, 'text/html; charset=utf-8', ('Content-Security-Policy', '; '.join([
            "default-src 'self'", f"script-src 'self' {scripts}".rstrip(), "style-src 'self' 'unsafe-inline'",
            # Some browsers do not count a WebSocket to the page's own address as its own.
            f"connect-src 'self' ws://{self.headers.get('Host')}",
            "img-src 'self' data: https://tile.openstreetmap.org", "media-src 'self' blob:",
            "object-src 'none'", "base-uri 'none'", "form-action 'self'", "frame-ancestors 'self'"])))

    def send_bytes(self, body: bytes, kind: str, *headers: tuple[str, str]):
        self.send_response(HTTPStatus.OK)
        for header in headers:
            self.send_header(*header)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    def send_file(self, rel: str):
        stream = self.book.open_served(rel)
        if stream is None:
            return self.send_error(HTTPStatus.NOT_FOUND)
        with stream:
            return self._send_open_file(Path(stream.name), stream)

    def _send_open_file(self, path, stream):
        size = os.fstat(stream.fileno()).st_size
        first, last = 0, size - 1
        ranged = re.fullmatch(r'bytes=(\d*)-(\d*)', self.headers.get('Range', '').strip())
        if ranged and any(ranged.groups()):
            a, b = ranged.groups()
            first, last = (max(0, size - int(b)), last) if not a else (int(a), min(int(b), last) if b else last)
            if first < 0 or first > last:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header('Content-Range', f'bytes */{size}')
                self.end_headers()
                return
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header('Content-Range', f'bytes {first}-{last}/{size}')
        else:
            self.send_response(HTTPStatus.OK)
        kind = 'text/plain; charset=utf-8' if path.suffix == '.log' else mimetypes.guess_type(path)[0]
        self.send_header('Content-Type', kind or 'application/octet-stream')
        self.send_header('Content-Length', str(last - first + 1))
        self.send_header('Accept-Ranges', 'bytes')
        self.end_headers()
        if self.command == 'HEAD':
            return
        stream.seek(first)
        left = last - first + 1
        try:
            while left and (chunk := stream.read(min(left, 1 << 16))):
                self.wfile.write(chunk)
                left -= len(chunk)
        except ConnectionError:
            pass  # a seeking <audio> drops the old request mid-stream

    def do_HEAD(self):
        self.do_GET()

    def log_message(self, fmt, *args):
        pass


def export(book: Logbook, out: Path, audio_base: str | None, hostname: str | None = None):
    """The public snapshot. Each recording is named by object key, <arm id>/<file name>,
    and left for a separate upload; transcripts carry Winlink login responses,
    message subjects and addresses, so they stay home."""
    log = book.entries()
    # What could not be read is named by transcript paths and error text, which stay home like the transcripts.
    log['skipped'] = {'count': log['skipped']['count']}
    manifest = []
    exported_urls = {}
    for e in log['entries']:
        e.pop('viewer', None)  # replay artifacts are local, not part of the public snapshot
        e.pop('adif', None)
        e.pop('transcript')
        e.pop('timing_transcript', None)
        e.pop('recording', None)
        keys = set()
        for r in e['audio']:
            r.pop('recording', None)
            r.pop('path', None)
            if not r.get('url'):
                continue
            local = book.served_path(unquote(r['url'].removeprefix('/file/')))
            if local is None:
                r.update(url=None, state='unavailable')
                continue
            # Two witness.wav of one arm come from two session folders; the folder tells them apart.
            key = f"{e['id']}/{local.name}"
            if key in keys:
                key = f"{e['id']}/{local.parent.name}-{local.name}"
            keys.add(key)
            manifest.append(f'{local}\t{key}\n')
            old_url = r['url']
            r['url'] = audio_base and f"{audio_base.rstrip('/')}/{quote(key)}"
            exported_urls[old_url] = r['url']
    for entry in log['entries']:
        for item in entry['audio']:
            if item.get('segments'):
                item['segments'] = [part | {'url': exported_urls.get(part['url'])} for part in item['segments']]
    body = json.dumps(log)
    if str(Path.home()) in body:
        raise SystemExit(f'refusing to publish: log.json names a path under {Path.home()}')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'index.html').write_bytes((HERE / 'index.html').read_bytes())
    for name in ('recording_audio.js', 'summary.js', 'leaflet.js', 'leaflet.css'):
        (out / name).write_bytes((HERE / name).read_bytes())
    (out / 'log.json').write_text(body)
    if hostname:
        (out / 'CNAME').write_text(hostname + '\n')
    (out.parent / 'audio-manifest.txt').write_text(''.join(manifest))
    print(f"{len(log['entries'])} entries to {out}; {len(manifest)} recordings listed in {out.parent / 'audio-manifest.txt'}")


def mount(service, data_root, config):
    directory = Path(config.desk.adif_dir).expanduser() if config.desk.adif_dir else None
    if directory is not None and not directory.is_absolute():
        directory = Path(service.station_file).parent / directory
    book = Logbook(Path(data_root), station_path=Path(service.station_file),
                   station={'mycall': config.station.mycall, 'grid': config.station.grid},
                   adif_dir=directory, stop=service.closing)

    from desk.globe import Globe
    book.station_log = book.root / 'working' / 'qso-log.adi'
    book.globe = Globe(book, Path(config.audio.capture_dir).expanduser() if config.audio.capture_dir
                       else book.root / 'captures')

    def warm():
        try:
            book.unconverted()
        except InterruptedError:
            pass
        except Exception as exc:
            print(f'logbook warm-up: {exc}', file=sys.stderr)

    book.warmup = threading.Thread(target=warm, name='logbook-warmup', daemon=True)
    book.warmup.start()

    def handle(request):
        handler = Handler(request, book)
        method = getattr(handler, 'do_' + request.command, None)
        if method is None:
            request.send_error(HTTPStatus.METHOD_NOT_ALLOWED)
        else:
            method()

    service.mount('/', handle)
    from hfmodem.contact import pchat, vchat
    from hfmodem.contact.chat_channels import JS8_HZ
    from hfmodem.station import web_audio, web_live, web_run
    from hfmodem.station.web_chat import PREFIX, WebChat
    console = [sys.executable, str(HERE.parent / 'console.py')]
    service.web = WebChat(service, sessions=Path(data_root) / 'working' / 'vara-chat' / 'sessions',
                          command=[*console, 'chat'],
                          bands={mode: sorted(dials, reverse=True) for mode, dials in (
                              ('vara', vchat.CALLING_HZ), ('pactor', pchat.CALLING_HZ), ('js8', JS8_HZ))})
    book.globe.web = service.web
    service.mount(PREFIX, service.web.handle)
    service.run = web_run.WebRun(service, console)
    service.mount(web_run.PREFIX, service.run.handle)
    service.mount(web_audio.PREFIX, web_audio.WebAudio(service).handle)
    from desk import plans, web_chess, web_mail
    service.mount(web_mail.PREFIX, web_mail.WebMail(service).handle)
    service.mount(plans.PREFIX, plans.Plans(service).handle)
    service.mount(web_chess.PREFIX, web_chess.WebChess(service).handle)
    service.mount(web_live.PREFIX, web_live.WebLive(
        service, Path(data_root) / 'working' / 'rtty-qso' / 'buttons.json').handle)
    if config.desk.lan_address:
        try:
            service.open_lan(config.desk.lan_address)
            print(f'station console also on http://{service.lan}:{service.port}/; its Chat page has the link')
        except OSError as exc:
            print(f'[desk] lan_address {config.desk.lan_address} not opened: {exc}', file=sys.stderr)
    return book


def build_parser():
    ap = argparse.ArgumentParser(prog='console logbook', description=__doc__.splitlines()[0])
    ap.add_argument('--root', type=Path, default=None, help='repository that holds station.toml and the working folder')
    ap.add_argument('--viewer-root', type=Path, help='derived replay artifact directory')
    ap.add_argument('--adif', type=Path, action='append', default=[], help='another ADIF log to import (repeatable)')
    ap.add_argument('--export', type=Path, metavar='DIR', help='write the public snapshot to DIR and exit')
    ap.add_argument('--audio-base', metavar='URL', help='where the exported page finds the uploaded taps')
    ap.add_argument('--hostname', help='optional hostname for the static export CNAME')
    ap.add_argument('--imap', metavar='ACCOUNT', help='refresh inbox delivery confirmations once')
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.adif and not args.export:
        ap.error('--adif needs --export')
    if not args.export and not args.imap:
        ap.print_help()
        return 0
    if args.imap:
        import delivered
        delivered.refresh((args.root or default_root()).resolve(), imap=args.imap)
        if not args.export:
            return 0
    logs = adif_logs(args.adif)
    qsos, collapsed, unread = imported(logs)
    print(f"{len(qsos)} QSOs from {', '.join(map(str, logs)) or 'no ADIF logs'}")
    if unread:
        print(f"  {len(unread)} could not be read:")
    for source, exc in unread:
        print(f"    {source}: {unreadable(exc)}")
    for pair, n in collapsed.items():
        print(f"  {n} duplicate{'s' * (n != 1)} collapsed: {' + '.join(dict.fromkeys(pair))}")
    book = Logbook((args.root or default_root()).resolve(), logs, viewer_root=args.viewer_root)
    if args.export:
        return export(book, args.export.resolve(), args.audio_base, args.hostname)
    return 0


if __name__ == '__main__':
    main()
