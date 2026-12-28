# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Open a report somebody sent: check it, unpack it, and hear its recording again."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys

from . import bundle
from .contacts import moment

#: The receiver that hears each mode. A report's own word for its mode only ever picks from here.
MONITORS = {'pactor': 'pactor', 'vara': 'vara', 'ardop': 'ardop', 'rtty': 'rtty', 'sitor': 'sitor-b',
            'sabir': 'sabir', 'rpr': 'rpr', 'packet': 'packet', 'ale': 'ale', 'cw': 'cw'}
#: The replay needs a station to name its folders; this one owns no radio and may not transmit.
STATION = '''schema = 1
[station]
mycall = "N0CALL"
grid = "AA00"
control = "local"
regulatory = "unregulated"
because = "replaying a recording"
transmit = false
[rig]
model = "generic"
centre_hz = 7100000
[audio]
capture_dir = {folder}
'''
PRINTED = 60


def plain(text, width=None):
    """A stranger's text with nothing in it a terminal would obey."""
    text = ''.join(c if c.isprintable() else ' ' if c in '\t\n\r' else '\N{REPLACEMENT CHARACTER}' for c in str(text))
    return text if width is None or len(text) <= width else text[:width - 1] + '\N{HORIZONTAL ELLIPSIS}'


def part(folder, name):
    try:
        found = json.loads((folder / name).read_text(encoding='utf-8', errors='replace'))
    except (OSError, ValueError, RecursionError):
        return {}
    return found if isinstance(found, dict) else {}


def rows(path):
    try:
        stream = path.open(encoding='utf-8', errors='replace')
    except OSError:
        return
    with stream:
        for line in stream:
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if isinstance(row, dict):
                yield row


def hear(folder, mode, audio, seconds):
    """Run the mode's monitor over `audio`; what it wrote, one row an event."""
    runs = folder / 'replay'
    runs.mkdir()
    station = runs / 'station.toml'
    station.write_text(STATION.format(folder=json.dumps(str(runs))), encoding='utf-8')
    environment = {**os.environ, 'HFMODEM_STATION': str(station), 'HFMODEM_DATA_DIR': str(runs),
                   'HFMODEM_CONSOLE_DIRECT': '1'}
    for name in ('HFMODEM_RIG', 'RIG_CLAIMED'):
        environment.pop(name, None)
    command = [sys.executable, '-m', 'hfmodem', 'console', mode, 'monitor', '--wav', str(audio), '--no-record']
    with (runs / 'monitor.log').open('w', encoding='utf-8') as log:
        run = subprocess.run(command, env=environment, stdin=subprocess.DEVNULL, stdout=log,
                             stderr=subprocess.STDOUT, timeout=600 + 20 * seconds)
    found = [row for path in runs.glob('monitor-*/events.jsonl') for row in rows(path)]
    if run.returncode and not found:
        said = (runs / 'monitor.log').read_text(encoding='utf-8', errors='replace').splitlines()
        raise RuntimeError(f'the {mode} receiver stopped: {plain(said[-1], 200) if said else run.returncode}')
    return found


def logged(folder, start):
    """The operator's log and events as (seconds into the recording, line)."""
    at = None
    try:
        lines = (folder / 'log.txt').read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError:
        lines = []
    for line in lines:
        if stamp := re.fullmatch(r'\[transcript (\S{1,40})\]', line):
            when = moment(stamp[1])
            at = (when - start).total_seconds() if when else at
        elif at is not None and line.strip():
            yield at, plain(line)
    for row in rows(folder / 'events.jsonl'):
        if when := moment(row.get('utc') or row.get('started_utc')):
            rest = {k: v for k, v in row.items() if k not in ('utc', 'started_utc', 'monotonic_ns', 'kind', 'record')}
            yield (when - start).total_seconds(), plain(f'{row.get("kind", "")} {json.dumps(rest, ensure_ascii=False)}', 400)


def timeline(heard, log, length):
    """One text line per thing heard or logged, in order, the receiver on the left and the log on the right."""
    entries = [(float(row['t']), 0, plain(f'{row.get("protocol", "")} {row.get("kind", "")} {row.get("grade", "")} '
                                          f'{row.get("detail", "")}', 400))
               for row in heard if isinstance(row.get('t'), (int, float))]
    entries += [(at, 1, line) for at, line in log if -120 <= at <= length + 120]
    for at, side, line in sorted(entries, key=lambda entry: entry[:2]):
        yield (at, side, f'{at:8.1f}s  ' + (f'{plain(line, 78):<78} |' if side == 0 else f'{"":<78} | {line}'))


def _integer(value, limit):
    return value if type(value) is int and 0 <= value <= limit else None


def open_report(source, folder=None, *, replay=True, say=print):
    source = Path(source)
    folder = Path(folder) if folder else Path.cwd() / source.stem
    if folder.exists():
        raise bundle.BadReport(f'{folder} already exists; choose another folder with --into')
    manifest, recordings = bundle.unpack(source, folder)
    folder = folder.resolve()
    contact, timing = part(folder, 'contact.json'), part(folder, 'timing.json')
    say(f'Checked and unpacked into {folder}')
    say(f'{plain(manifest.get("mode"), 20)} with {plain(manifest.get("station") or "no callsign", 20)}, '
        f'{plain(contact.get("started_utc"), 40)}: {plain(contact.get("ending"), 200)}')
    say(f'hfmodem {plain(manifest.get("hfmodem"), 20)}. The operator said: {plain(manifest.get("said") or "nothing", 2000)}')
    missing = manifest.get('missing')
    for line in missing[:20] if isinstance(missing, list) else ():
        say(f'Not recorded: {plain(line, 200)}')
    if manifest.get('left_out'):
        say(f'Left out by the operator: {plain(manifest["left_out"], 400)}')
    for name in ('received', 'sent'):
        if name not in recordings:
            continue
        audio, rate, samples = recordings[name]
        lanes = timing.get('audio')
        lane = lanes.get(name) if isinstance(lanes, dict) else None
        lane = lane if isinstance(lane, dict) else {}
        begins, ends = (_integer(lane.get(key), samples) for key in ('contact_starts_at', 'contact_ends_at'))
        say(f'{name}: {audio}  {rate} Hz, {samples} samples'
            + (f', contact from sample {begins} to {"the end" if ends is None else ends}' if begins is not None else ''))
        if name == 'received':
            heard_from = audio, rate, samples, lane
    if not replay:
        return 0
    if 'received' not in recordings:
        say('There is no received recording to replay.')
        return 0
    mode = MONITORS.get(manifest.get('mode') if isinstance(manifest.get('mode'), str) else None)
    if mode is None:
        say(f'No receiver replays {plain(manifest.get("mode"), 20)} recordings.')
        return 0
    audio, rate, samples, lane = heard_from
    start = moment(lane.get('starts_utc')) or moment(contact.get('started_utc'))
    say(f'Replaying it through the {mode} receiver...')
    try:
        heard = hear(folder, mode, audio, samples / rate)
    except (RuntimeError, subprocess.TimeoutExpired) as error:
        say(f'The replay did not finish: {error}')
        return 1
    log = list(logged(folder, start)) if start else []
    lines = list(timeline(heard, log, samples / rate))
    target = folder / 'timeline.txt'
    header = (f'Seconds into {audio.name}' + (f', which starts at {start.isoformat()} ({plain(lane.get("utc_basis", "approximate"), 80)})'
              if start else '; the log has no times to place it by'))
    target.write_text('\n'.join([header, f'{"":>9}  {"what this hfmodem hears":<78} | the operator\'s log',
                                 *(line for _, _, line in lines)]) + '\n', encoding='utf-8')
    said = [line for _, side, line in lines if side == 0]
    say(f'{len(said)} receiver events, {len(lines) - len(said)} log lines beside them.')
    said = [line for line in said if ' confirmed ' in line] or said
    for line in said[:PRINTED]:
        say(line.removesuffix(' |').rstrip())
    if len(said) > PRINTED:
        say(f'... and {len(said) - PRINTED} more like these')
    say(f'The whole timeline: {target}')
    return 0
