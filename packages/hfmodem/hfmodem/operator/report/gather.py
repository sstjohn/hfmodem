# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Collect what a developer needs about one contact into a private folder."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import tempfile
import wave

from hfmodem.core import wav
from . import machine
from .contacts import lane_epoch, moment, own_lanes, read, recording_directory
from .privacy import Secrets, event, facts, known_secrets, line, value
from . import known

#: Seconds of recording kept either side of the contact; the recorder's own pre-roll is as long.
BEFORE_S, AFTER_S = 60, 5
#: A recording with no marked end is cut here, counting back from its last sample.
LONGEST_S = 30 * 60
LOG_HEAD, LOG_TAIL = 1 << 20, 6 << 20

TITLES = {
    'audio/received': 'Recording of what your radio heard',
    'audio/sent': 'Recording of what hfmodem sent to the radio',
    'log.txt': 'Log of the contact',
    'events.jsonl': 'Event record of the contact',
    'contact.json': 'Contact details: stations, times, how it ended',
    'timing.json': 'Whether the computer kept up; recording clocks',
    'computer.json': 'hfmodem version, computer and sound cards',
    'settings.json': 'Settings that matter',
}
#: Launcher facts that describe how the contact was set up.
_ARM = ('mode', 'level', 'generation', 'pounce_s', 'adjustments', 'codec_gain_working_point', 'readings',
        'readings_at_end', 'tx_timing_plan')
#: Troubles worth counting out of a log, as the programs word them.
_TROUBLE = {
    'sound samples lost': r'CAPTURE LOSS',
    'transmit times missed': r'MISSED|ARMED AND NEVER|too late to key',
    'late keying': r'PTT LEAD SHORT|KEYED LATE',
    'busy computer warnings': r'LOAD ADVISORY',
    'program errors': r'Traceback \(most recent call last\)',
}


@dataclass
class Item:
    name: str
    title: str
    size: int
    note: str = ''
    kept: bool = True


@dataclass
class Gathered:
    folder: Path
    items: list[Item] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    settings: dict = field(default_factory=dict)
    include_texts: bool = False
    #: What the operator can choose instead when the whole report is too large to attach.
    small: bool = False


class NoAudio(ValueError):
    """Why a recording cannot be given, in words that name nothing on this computer."""


def lane_kind(name):
    return 'sent' if 'tx' in name else 'received'


def _cut(source, start, stop, target):
    """Samples [start, stop) of a lane as one WAV; the span it covers and the holes filled with silence.

    A lane from a crashed session reads as far as its journal vouches for.
    """
    from hfhost.recordings import audio_info, intervals
    from hfmodem.core.contactlog import _cut_audio_file
    spans = sorted(((lo, hi, part) for (lo, hi), part in intervals(source, start=start, stop=stop)),
                   key=lambda span: span[0])
    if not spans:
        raise NoAudio('no audio was kept for this contact')
    rate = audio_info(spans[0][2])[0]
    first = max(start, spans[0][0])
    last = min(stop if stop is not None else spans[-1][1], spans[-1][1])
    if last - first > LONGEST_S * rate and stop is None:
        first = last - LONGEST_S * rate
    if last <= first:
        raise NoAudio('no audio was kept for this contact')
    at, holes = first, []
    clip = target.with_name('clip.wav')
    with wave.open(str(target), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)

        def silence(count):
            while count > 0:
                block = min(count, rate)
                out.writeframes(bytes(2 * block))
                count -= block

        for lo, hi, part in spans:
            part_rate, frames = audio_info(part)
            begin, end = max(at, lo), min(last, hi, lo + frames)
            if part_rate != rate:
                raise NoAudio('the sample rate changed during the contact')
            if end <= begin:
                continue
            _cut_audio_file(part, clip, begin - lo, end - lo)
            if begin > at:
                holes.append([at - first, begin - first])
                silence(begin - at)
            with wave.open(str(clip), 'rb') as piece:
                if (piece.getnchannels(), piece.getsampwidth()) != (1, 2):
                    raise NoAudio('the recording is not 16-bit mono')
                while block := piece.readframes(1 << 16):
                    out.writeframes(block)
            at = end
        if last > at:
            holes.append([at - first, last - first])
            silence(last - at)
    clip.unlink(missing_ok=True)
    return rate, first, last, holes


def _neighbours(contact, index, clock):
    """Where the contact before this one ended and the one after began, on the same recording."""
    begin = contact.row['positions'][clock]
    others = [row for row in index.get('contacts', {}).values() if row.get('id') != contact.row.get('id')]
    ends = [at for row in others if (at := (row.get('end_positions') or {}).get(clock)) is not None and at <= begin]
    starts = [at for row in others if (at := (row.get('positions') or {}).get(clock)) is not None and at > begin]
    return max(ends, default=0), min(starts, default=None)


def _sources(contact, small):
    """Each lane as (name, source, clock, start, stop, facts), the contact's own or the whole recording."""
    before, after = (0, 0) if small else (BEFORE_S, AFTER_S)
    index = read(contact.recording / 'recording.json') if contact.recording else {}
    lanes = own_lanes(index)
    refs = contact.row.get('lanes') or {}
    begin, end = contact.row.get('positions') or {}, contact.row.get('end_positions') or {}
    for name, lane in lanes.items():
        rate, clock = lane.get('rate'), lane.get('clock')
        source = (refs.get(name) or {}).get('source') or lane.get('source')
        if not rate or not source:
            continue
        start, stop = 0, None
        if clock in begin:
            previous, following = _neighbours(contact, index, clock)
            start = max(previous, begin[clock] - before * rate)
            stop = min((at for at in (following, end[clock] + after * rate if clock in end else None)
                        if at is not None), default=None)
        yield name, contact.recording / source, clock, start, stop, lane
    if not lanes:
        kept = contact.record.get('recording') or {}
        if kept.get('source') and kept.get('first_sample') is not None:
            rate = kept.get('sample_rate') or 48000
            last = kept.get('last_sample')
            yield ('rx', Path(kept['source']), None, max(0, kept['first_sample'] - before * rate),
                   last + after * rate if last is not None else None, kept)


def _audio(contact, out):
    (out.folder / 'audio').mkdir()
    timing, lanes = {}, {}
    for name, source, clock, start, stop, lane in _sources(contact, out.small):
        kind = lane_kind(name)
        if kind in timing or out.small and kind == 'sent':
            continue
        target = out.folder / 'audio' / f'{kind}.wav'
        try:
            rate, first, last, holes = _cut(source, start, stop, target)
        except (OSError, ValueError, EOFError, wave.Error) as error:
            for left in (target, target.with_name('clip.wav')):
                left.unlink(missing_ok=True)
            why = (error if isinstance(error, NoAudio) else 'the recording is no longer on this computer'
                   if isinstance(error, FileNotFoundError) else 'the recording could not be read')
            out.missing.append(f'{TITLES[f"audio/{kind}"]}: {why}')
            continue
        if packed := wav._flac_exe():
            wav._flac('-o', target.with_suffix('.flac'), target)
            target.unlink()
            target = target.with_suffix('.flac')
        epoch, basis = (lane_epoch(contact.recording, lane.get('source', '')) if contact.recording
                        else (contact.started - timedelta(seconds=lane.get('first_sample', 0) / rate), 'contact start'))
        begin = (contact.row.get('positions') or {}).get(clock)
        end = (contact.row.get('end_positions') or {}).get(clock)
        timing[kind] = {
            'lane': name, 'rate': rate, 'samples': last - first, 'first_sample_in_session': first,
            'starts_utc': (epoch + timedelta(seconds=first / rate)).isoformat(), 'utc_basis': basis,
            'contact_starts_at': begin - first if begin is not None else None,
            'contact_ends_at': end - first if end is not None else None,
            'silence_where_audio_is_missing': holes}
        lanes[kind] = facts({key: item for key, item in lane.items() if key not in (
            'expected', 'gaps', 'source', 'source_id', 'index_id', 'sha256')})
        minutes, seconds = divmod(round((last - first) / rate), 60)
        out.items.append(Item(f'audio/{target.name}', TITLES[f'audio/{kind}'], target.stat().st_size,
                              f'{minutes}:{seconds:02d} long' + ('' if packed else ', uncompressed')))
    for kind in ('received',) if out.small else ('received', 'sent'):
        if kind not in timing and not any(TITLES[f'audio/{kind}'] in said for said in out.missing):
            out.missing.append(f'{TITLES[f"audio/{kind}"]}: not recorded'
                               + (' (recording was off)' if _policy(contact) == 'off' else ''))
    return timing, lanes


def _policy(contact):
    return (contact.record.get('recording') or {}).get('policy') or (
        read(contact.recording / 'recording.json').get('policy') if contact.recording else None)


def _window(contact, timing):
    """UTC of the first and last moment that belong to this contact: those of its recording, where there is one."""
    spans = [(start := datetime.fromisoformat(lane['starts_utc']), start + timedelta(seconds=lane['samples'] / lane['rate']))
             for lane in timing.values()]
    if spans:
        first, last = min(start for start, _ in spans), max(stop for _, stop in spans)
    else:
        first = contact.started - timedelta(seconds=BEFORE_S if contact.row else 0)
        last = (contact.ended or contact.started + timedelta(seconds=LONGEST_S)) + timedelta(seconds=AFTER_S)
    if contact.ended is None:
        # What a program says while it fails comes after its recording has stopped.
        last += timedelta(seconds=60)
    return first, last


def _log(path, window, whole):
    """The transcript's lines stamped inside `window`, each stamp with them.

    Lines before the first stamp have no time and are left out, unless the `whole` transcript is this contact's.
    """
    kept, skipped, inside = [], 0, whole
    for raw in path.open(encoding='utf-8', errors='replace'):
        text = raw.rstrip('\r\n')
        if stamp := re.fullmatch(r'\[transcript (\S+)\]', text):
            when = moment(stamp[1])
            inside = when is not None and window[0] <= when <= window[1]
        if inside:
            if skipped:
                kept.append(f'[{skipped} lines from outside this contact are left out]')
                skipped = 0
            kept.append(text)
        else:
            skipped += 1
    return kept


def _rows(directories, window):
    """The JSON events every record of this contact holds inside `window`, oldest first."""
    rows = []
    for directory in directories:
        for name in ('events.jsonl', 'host.jsonl', 'contacts.jsonl'):
            path = directory / name
            if not path.is_file():
                continue
            for text in path.open(encoding='utf-8', errors='replace'):
                try:
                    row = json.loads(text)
                    when = moment(row.get('utc') or row.get('started_utc'))
                except (ValueError, AttributeError):
                    continue
                if when is not None and window[0] <= when <= window[1]:
                    rows.append((when, {'record': name, **row}))
    return [row for _, row in sorted(rows, key=lambda pair: pair[0])]


def _directories(contact):
    source = contact.record.get('source') or {}
    named = [contact.arm, contact.recording, contact.recording and contact.recording.parent,
             Path(source['session']) if source.get('session') else None]
    return list(dict.fromkeys(path for path in named if path is not None and path.is_dir()))


def _transcript(contact, directories):
    source = contact.record.get('source') or {}
    named = [contact.arm and contact.arm / 'arm.log', source.get('transcript'),
             *(directory / 'arm.log' for directory in directories), *(d / 'console.log' for d in directories)]
    return next((Path(path) for path in named if path and Path(path).is_file()), None)


def _settings(contact, config):
    found = {'when the contact was made': {name: contact.record[name] for name in _ARM if contact.record.get(name)}}
    environment = contact.record.get('env') or {}
    if rig := environment.get('HFMODEM_RIG'):
        found['when the contact was made']['radio'] = rig
    if config is None:
        return found
    rig, audio, ptt = config.rig, config.audio, config.rig.ptt
    found['station file now'] = {
        'radio': dict(model=rig.model, cat=rig.cat, mode=rig.mode, centre_hz=rig.centre_hz,
                      filter_hz=list(rig.filter_hz), power_clamp_w=rig.power_clamp_w, max_key_s=rig.max_key_s,
                      ptt=ptt.backend, ptt_settle_s=ptt.settle_s),
        'sound': {name: getattr(audio, name, None) for name in
                  ('input', 'output', 'rate', 'blocksize', 'latency', 'input_gain', 'tx_drive', 'tx_latency_ms')},
        'station': dict(control=config.control.value, transmit=config.station.transmit,
                        recording=config.recording.policy),
        **{name: getattr(protocol, 'options', None) or {}
           for name, protocol in config.protocols.items() if protocol.enabled}}
    return found


def gather(contact, folder, *, include_texts=False, config=None, small=False):
    """Stage every part of a report on `contact` under `folder`.

    With `small`, the only audio is what the radio heard from the contact's first sample to its last.
    """
    out = Gathered(Path(folder), include_texts=include_texts, small=small)
    if contact.recording is None and contact.arm is not None:
        contact.recording = recording_directory(contact.record, contact.arm)
    timing, lanes = _audio(contact, out)
    window = _window(contact, timing)
    directories = _directories(contact)
    rows = _rows(directories, window)
    secrets = Secrets(known_secrets(config=config))
    log_line, log_event = (secrets.line, secrets.event) if include_texts else (line, event)

    def put(name, text, note=''):
        path = out.folder / name
        path.write_text(text, encoding='utf-8', errors='replace', newline='\n')
        out.items.append(Item(name, TITLES[name], path.stat().st_size, note))

    def put_json(name, item):
        put(name, json.dumps(item, indent=2, ensure_ascii=False) + '\n')

    said = []
    transcript = _transcript(contact, directories)
    if transcript is None:
        out.missing.append('Log of the contact: none was kept')
    else:
        # A launcher that made one call keeps one log for it; a session's log spans many contacts.
        alone = (bool(contact.record.get('call')) and not contact.record.get('source') and
                 (contact.recording is None or len(read(contact.recording / 'recording.json').get('contacts', {})) < 2))
        said = _log(transcript, window, alone)
        lines = [log_line(text) for text in said]
        if contact.ended is None or not contact.row:
            for directory in directories:
                for name in ('interrupt.log', 'recorders.log', 'console-finalization.json'):
                    if (extra := directory / name).is_file() and extra.stat().st_size:
                        lines += ['', f'=== {name} ===', *map(line, extra.read_text(
                            encoding='utf-8', errors='replace')[-LOG_HEAD // 4:].splitlines())]
        if lines:
            text = '\n'.join(lines) + '\n'
            if len(text) > LOG_HEAD + LOG_TAIL:
                text = text[:LOG_HEAD] + '\n[the middle of a very long log is left out]\n' + text[-LOG_TAIL:]
            put('log.txt', text)
        else:
            out.missing.append('Log of the contact: no line in it carries a time during this contact')
    if rows:
        text = ''.join(json.dumps(log_event(row), ensure_ascii=False) + '\n' for row in rows)
        put('events.jsonl', text[-LOG_TAIL:].partition('\n')[2] if len(text) > LOG_TAIL else text)
    else:
        out.missing.append('Event record of the contact: this mode kept none')
    verdict = contact.record.get('verdict') or {}
    put_json('contact.json', dict(
        mode=contact.public_mode, station=contact.public_station, frequency_hz=contact.freq_hz,
        started_utc=contact.started.isoformat(), ended_utc=contact.ended and contact.ended.isoformat(),
        ending=contact.public_ending, failed=contact.failed, reached=facts(verdict.get('reached') or [], 'reached'),
        returncode=value(contact.record.get('returncode'), known.NUMBER)))
    joined = '\n'.join(said)
    put_json('timing.json', dict(
        audio=timing, sound_card=lanes,
        trouble_in_the_log={what: count for what, pattern in _TROUBLE.items()
                            if (count := len(re.findall(pattern, joined)))} if said else None,
        load_average_during=_load(joined),
        clock_error_during='not measured; see clock_now in computer.json for the clock when this was packed'))
    head = str((contact.record.get('git') or {}).get('head') or '')
    head = head if re.fullmatch('[0-9a-f]{7,40}', head) else None
    put_json('computer.json', dict(machine.describe(), commit_during_contact=head,
                                   packed_utc=datetime.now(timezone.utc).isoformat(timespec='seconds')))
    out.settings = {when: facts(found) for when, found in _settings(contact, config).items()}
    put_json('settings.json', out.settings)
    if not contact.record.get('adjustments'):
        out.missing.append('Settings at the time of the contact: not recorded; the station file as it is now is used')
    if head is None:
        out.missing.append('hfmodem commit at the time of the contact: not recorded')
    out.missing.append("Your computer's clock error during the contact: not recorded; the report has its state now")
    return out


def _load(text):
    found = re.search(r'LOAD ADVISORY: load average \(1/5/15 min\)=([\d./]+)', text)
    return found[1] if found else None


def staging():
    """A private folder for the parts, gone when the report is written or abandoned."""
    return tempfile.TemporaryDirectory(prefix='hfmodem-report-', ignore_cleanup_errors=True)
