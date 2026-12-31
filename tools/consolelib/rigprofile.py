# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The station's own radio profile: measured on a dummy load, saved to a file, and
taken from one that somebody with the same radio saved."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import date, datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import tomllib

from . import operator
from .onboarding import ask

#: What each mode leaves a radio: ms from key-down to RF, and from unkey to hearing.
#: None where the mode has no reply to meet.
WINDOWS = (
    ('PACTOR-1, 2 and 3, calling', 42, 95),
    ('PACTOR-1, 2 and 3, answering', 80, 80),
    ('PACTOR-4', 71, 86),
    ('VARA', None, 85),
    ('ARDOP', None, 120),
    ('RTTY, robust packet and Sabir', None, None))
AMPLE = .8

SHARED = {'identity': str, 'model': int, 'baud': int, 'mode': str, 'keying': str, 'settle': float,
          'tr_switch_s': float, 'tr_recovery_slack_s': float, 'filter_hz': list, 'evidence': str}
TIMING = ('settle', 'tr_switch_s', 'tr_recovery_slack_s')
BENCHED = 'console rig bench '


def verdicts(key_ms, back_ms):
    """(mode, verdict, numbers) for a radio that switches in these times."""
    rows = []
    for mode, key, back in WINDOWS:
        asked = [(value, limit, what) for value, limit, what in
                 ((key_ms, key, 'to transmit'), (back_ms, back, 'to receive')) if limit]
        use = max((value / limit for value, limit, _ in asked), default=0)
        said = 'fits' if use <= AMPLE else 'fits with less margin' if use <= 1 else "doesn't fit"
        rows.append((mode, said, ', '.join(f'{value:.0f} of {limit} ms {what}' for value, limit, what in asked)
                     or 'no reply to meet'))
    return rows


def up_to(ms, step=5):
    return math.ceil(ms / step) * step / 1000


def results(found, today):
    """The settings these measurements give, and a line on where each came from."""
    given, sources, missing = {}, [], []
    rf, mute = found.get('rf'), found.get('mute')
    if key := rf or mute:
        given['settle'] = max(.01, up_to(key['most']))
        sources.append('settle from ' + (
            'the receiver muting' if not rf else 'RF in a second receiver, its own delay included'
            if found.get('second_receiver') else 'RF in the receive audio'))
    else:
        missing.append('settle')
    if back := found.get('receive'):
        given['tr_switch_s'] = max(.01, up_to(back['most']))
        sources.append('tr_switch_s from the receiver coming back')
    else:
        missing.append('tr_switch_s')
    if found.get('passband'):
        given['filter_hz'] = found['passband']
        sources.append('filter_hz from receive noise')
    else:
        missing.append('filter_hz')
    missing.append('tx_latency_ms')
    given['evidence'] = f'{BENCHED}{today}: {"; ".join(sources) or "nothing"}. Not measured: {", ".join(missing)}'
    return given


def spelled(value):
    if isinstance(value, dict):
        return '{' + ', '.join(f'{key} = {spelled(each)}' for key, each in value.items()) + '}'
    if isinstance(value, list) and value and isinstance(value[0], dict):
        return '[' + ', '.join(map(spelled, value)) + ']'
    return json.dumps(value, ensure_ascii=False) if isinstance(value, (str, bool, list)) else f'{value:g}' if isinstance(value, float) else str(value)


def edited(text, table, values):
    """Set keys in `[table]`, removing those given as None."""
    lines = text.splitlines()
    def field(key):
        return rf"""(?:{re.escape(key)}|"{re.escape(key)}"|'{re.escape(key)}')"""
    name = r'\s*\.\s*'.join(map(field, table.split('.')))
    head = next((i for i, line in enumerate(lines)
                 if re.fullmatch(rf'\s*\[\s*{name}\s*\]\s*(#.*)?', line)), None)
    if head is None:
        lines += ['', f'[{table}]']
        head = len(lines) - 1
    for key, value in values.items():
        end = next((i for i in range(head + 1, len(lines)) if lines[i].lstrip().startswith('[')), len(lines))
        at = next((i for i in range(head + 1, end) if re.match(rf'\s*{field(key)}\s*=', lines[i])), None)
        if value is None:
            if at is not None:
                lines.pop(at)
        elif at is None:
            lines.insert(head + 1, f'{key} = {spelled(value)}')
        else:
            lines[at] = f'{key} = {spelled(value)}'
    return '\n'.join(lines) + '\n'


def write(path, given, status):
    """Put these values into the station file. A file that would not load is never written."""
    text = path.read_text(encoding='utf-8')
    profile = {key: given[key] for key in TIMING if key in given}
    if profile:
        whole = {'settle', 'tr_switch_s'} <= profile.keys()
        text = edited(text, 'rig.profiles.generic', {
            **profile, 'calibration_status': status if whole else 'PROVISIONAL', 'calibration_evidence': given['evidence']})
        if 'settle' in profile:
            text = edited(text, 'rig.ptt', {'settle_s': profile['settle']})
    if 'filter_hz' in given:
        text = edited(text, 'rig', {'filter_hz': given['filter_hz']})
    cfg = save_station(path, text)
    enabled = {name for name, mode in cfg.protocols.items() if mode.enabled}
    if 'settle' in profile and (not enabled or 'pactor' in enabled):
        from hfmodem.shrike.timing import p1_settle_warning
        measured = profile['settle'] * 1000 if status == 'MEASURED' else 0
        if warning := p1_settle_warning(profile['settle'], measured_ms=measured):
            print(warning)


def save_station(path, text):
    from hfmodem.core import config
    cfg = config.parse(tomllib.loads(text))
    fd, temporary = tempfile.mkstemp(prefix='.station-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as out:
            out.write(text)
        os.chmod(temporary, path.stat().st_mode & 0o777)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return cfg


def station():
    from hfmodem.core import config
    path = operator.station_file()
    if not path.is_file():
        raise ValueError('No station is set up yet. Run hfmodem console setup first.')
    cfg = config.load(path)
    if cfg.selected_rig != 'generic':
        raise ValueError(f'{cfg.selected_rig} has a profile of its own, and these commands leave it as it is.')
    return path, cfg


def keyed_by(cfg):
    kind = cfg.resolved_profile['ptt_type']
    return {'RIG': 'cat', 'VOX': 'vox'}.get(kind, kind.lower())


def times(what, found):
    return (f'  {what}: {found["median"]:.0f} ms median of {found["count"]}, {found["least"]:.0f} to {found["most"]:.0f}'
            if found else f'  {what}: not measured')


def report(found, given):
    print('\nMeasured on this radio')
    print(times('key-down to a muted receiver', found.get('mute')))
    print(times('key-down to RF', found.get('rf')))
    print(times('unkey to receive', found.get('receive')))
    print(times('unkey to no RF', found.get('rf_end')))
    print(times('key command answered', found.get('command')))
    band = found.get('passband')
    print(f'  receive audio: {band[0]} to {band[1]} Hz' if band else '  receive audio: not measured')
    if 'settle' in given and 'tr_switch_s' in given:
        print('\nWhat that leaves each mode')
        for mode, said, numbers in verdicts(given['settle'] * 1000, given['tr_switch_s'] * 1000):
            print(f'  {mode:<30} {said:<22} {numbers}')
    else:
        print('\nThe receiver was too quiet to time the switching. Turn its audio up, or open the squelch, and run it again.')


def bench(args):
    path, cfg = station()
    if not cfg.station.transmit:
        raise ValueError('This station file does not permit transmission. Set [station] transmit = true for the bench.')
    print(f'To time your {cfg.rig.identity or "radio"}, the bench keys it 15 times for a quarter second each.\n'
          'The test transmits a 1500 Hz tone. Ctrl-C stops the test and unkeys the radio.\n'
          'Connect a dummy load, set the lowest RF power and leave receiver noise audible.\n'
          'Keep your usual AGC setting.')
    if ask('Is the dummy load connected? Type yes to transmit').lower() != 'yes':
        print('Nothing was keyed.')
        return 0
    found = tones(path, *(['--receiver', args.receiver] if args.receiver else []))
    if isinstance(found, int):
        return found
    given = results(found, date.today().isoformat())
    report(found, given)
    if ask(f'\nSave these to {path}? (y/n)', 'y').lower() not in ('y', 'yes'):
        return 0
    write(path, given, 'MEASURED')
    print('Saved the measurements in the station file.')
    return 0


def drive_table(cfg):
    return 'audio' if cfg.selected_rig == 'ft891' else 'audio.chains.' + cfg.audio_chain


def tones(path, *options):
    """Run the bench worker with these options; what it measured, or its exit code."""
    from . import station, view
    drive = '--find-drive' in options or '--low-power' in options
    what = 'Drive test' if drive else 'Bench'
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    log = operator.data_root() / 'rig-bench' / f'{stamp}-{"drive" if drive else "bench"}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    screen = view.Operation()
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory) / ('level.json' if drive else 'bench.json')
        command = station.launcher_command('bench', '--out', str(out), *options)
        with log.open('x', encoding='utf-8', buffering=1) as sink, subprocess.Popen(
                command, env=dict(os.environ, HFMODEM_STATION=str(path)), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, encoding='utf-8', errors='replace') as child:
            # Ctrl-C reaches the launcher too. Keep its pipe open through the unkey.
            while True:
                try:
                    for line in child.stdout:
                        sink.write(line)
                        if screen.bench_line(line):
                            print(line, end='', flush=True)
                    code = child.wait()
                    break
                except KeyboardInterrupt:
                    print('Stopping. Waiting for the radio to unkey.', flush=True)
        print(f'Session log: {log}')
        if code or not out.is_file():
            print(screen.stopped(what, code or 1))
            return code or 1
        if screen.unkeyed and not screen.unsafe:
            print('The radio is unkeyed.')
        return json.loads(out.read_text(encoding='utf-8'))


def low_power(path, cfg):
    from hfmodem.core.config import LowPower, spell_power
    from hfmodem.station import power
    if cfg.rig.cat == 'none' or cfg.rig.ptt.backend == 'vox':
        raise ValueError('Low power needs CAT to change the power setting, and keying by CAT or by a line, not VOX.')
    lowest, strong = spell_power(cfg.lowest_power_w), spell_power(power.strong_w(cfg))
    print(f'This measures how the power follows the audio, to send with less than {lowest}, the lowest setting used '
          'on this radio.\n'
          f"It sends about 10 tones, at most 22, of 2.5 seconds each: at up to {strong}, which the radio's meter needs, "
          f'and then at {lowest} or less.\n'
          'A dummy load is best. On an antenna it listens first, stays away from the WSPR, FT8, beacon and calling '
          'frequencies, and asks before it moves the dial. The callsign follows in Morse as the station file says.\n'
          "Use the band to be measured, the usual data mode and the computer's usual output volume. The result holds for "
          'the whole band.')
    method = 'typed'
    if cfg.rig.ptt.backend == 'rts' and ask(
            "Read the radio's own meters over CAT? n: type a wattmeter's readings (y/n)", 'y').lower() in ('yes', 'y'):
        method = 'cat'
    else:
        print('Watch the wattmeter during each tone and type what it showed. One that reads milliwatts measures lowest.')
    load = ask('Type load for a dummy load or clear for a clear frequency', '').lower()
    if load not in ('load', 'clear') or ask('Transmit now? Type yes', '').lower() != 'yes':
        print('Nothing was keyed.')
        return 0
    readings = operator.data_root() / 'rig-bench' / f'{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-low-power.json'
    found = tones(path, '--low-power', method, '--readings', str(readings), '--dummy-load' if load == 'load' else '--clear-frequency')
    if isinstance(found, int):
        return found
    row = LowPower(**found, date=date.today().isoformat())
    print(f'On {row.band_m} m this radio can send from {spell_power(row.most_w)} down to {spell_power(row.least_w)} '
          f'by quieter audio, within about {row.error_db:g} dB.\nLower than that, its carrier leakage and hum may be too '
          'strong beside the signal.')
    if ask('Save this measurement? (y/n)', 'y').lower() not in ('y', 'yes'):
        return 0
    rows = [asdict(kept) for kept in cfg.low_power if (kept.band_m, kept.output) != (row.band_m, row.output)] + [asdict(row)]
    rows = [{key: value for key, value in kept.items() if value is not None} for kept in rows]
    save_station(path, edited(path.read_text(encoding='utf-8'), drive_table(cfg),
                              {'low_power': sorted(rows, key=lambda r: -r['band_m'])}))
    print(f'Saved. Try it: hfmodem console wspr send --band {row.band_m} --power {max(row.least_w, .1):g} --execute')
    return 0


def drive(args):
    from hfmodem.core import audio_endpoints, config
    path = operator.station_file()
    cfg = config.load(path)
    if not cfg.station.transmit:
        raise ValueError('To measure drive, enable transmission in the station file.')
    if (cfg.audio.output or '').startswith(audio_endpoints.PREFIX):
        raise ValueError('hfmodem cannot read the Windows output volume in dB for this measurement. '
                         'Use a fixed tx_drive and check ALC. Nothing was keyed.')
    if args.low_power:
        return low_power(path, cfg)
    print('Set the usual data mode and operating power. Use a dummy load or a clear frequency. '
          'Check the band and identify as required. Each tone lasts two seconds. Ctrl-C stops the test.')
    method = 'panel'
    if cfg.rig.ptt.backend == 'rts' and ask(
            'Read ALC over CAT during these tones? (y/n)', 'n').lower() in ('yes', 'y'):
        method = 'cat'
    if method == 'panel':
        print('Watch the ALC meter during each tone.')
    load = ask('Type load for a dummy load or clear for a clear frequency', '').lower()
    if load not in ('load', 'clear') or ask('Transmit now? Type yes', '').lower() != 'yes':
        print('Nothing was keyed.')
        return 0
    found = tones(path, '--find-drive', method, '--dummy-load' if load == 'load' else '--clear-frequency')
    if isinstance(found, int):
        return found
    found['tx_level_date'] = date.today().isoformat()
    measured = config.TxLevel(**found)
    print(f'Last quiet step {measured.tx_level_dbfs:.1f} dBFS at {measured.tx_level_power_w:g} W '
          f'on {measured.tx_level_band_m} m, output {measured.tx_level_volume_db:.1f} dB.')
    if ask('Save this measurement? (y/n)', 'y').lower() not in ('y', 'yes'):
        return 0
    table = drive_table(cfg)
    text = edited(path.read_text(encoding='utf-8'), table, found)
    if 'tx_drive' in cfg.resolution_sources and ask(
            'Replace the fixed tx_drive with automatic drive? (y/n)', 'n').lower() in ('y', 'yes'):
        lines = []
        active = False
        for line in text.splitlines():
            if line.lstrip().startswith('['):
                active = bool(re.fullmatch(rf'\s*\[\s*{re.escape(table)}\s*\]\s*(#.*)?', line))
            if not (active and re.match(r'\s*tx_drive\s*=', line)):
                lines.append(line)
        text = '\n'.join(lines) + '\n'
    save_station(path, text)
    print('Saved the transmit level.')
    return 0


def save(args):
    _, cfg = station()
    profile = cfg.resolved_profile
    shared = dict(identity=cfg.rig.identity, model=profile.get('radio_model', profile['model']),
                  baud=profile['baud'], mode=cfg.rig.mode,
                  keying=keyed_by(cfg), **{key: float(profile[key]) for key in TIMING}, filter_hz=list(cfg.rig.filter_hz))
    evidence = profile.get('calibration_evidence', '')
    shared['evidence'] = evidence if evidence.startswith(BENCHED) else 'not measured'
    text = '# A radio profile for hfmodem: console rig load FILE\n' + ''.join(
        f'{key} = {spelled(value)}\n' for key, value in shared.items())
    with args.file.open('x', encoding='utf-8') as out:
        out.write(text)
    print(f'{text}\nSaved to {args.file}. That is all it holds.')
    return 0


def load(args):
    path, cfg = station()
    raw = tomllib.loads(args.file.read_text(encoding='utf-8'))
    for key, kind in SHARED.items():
        value = raw.get(key)
        if type(value) is not kind and not (kind is float and type(value) is int):
            raise ValueError(f'{args.file} is not a radio profile: {key} is missing or not {kind.__name__}.')
    model = cfg.resolved_profile.get('radio_model', cfg.resolved_profile['model'])
    if raw['model'] != model:
        raise ValueError(f'{args.file} is for {raw["identity"]} (Hamlib model {raw["model"]}), and this station has '
                         f'{cfg.rig.identity} (model {model}).')
    if raw['keying'] != keyed_by(cfg):
        print(f'Its times were taken with {raw["keying"].upper()} keying, and this station keys by '
              f'{keyed_by(cfg).upper()}: run console rig bench for your own.')
    write(path, {**{key: float(raw[key]) for key in TIMING}, 'filter_hz': raw['filter_hz'],
                 'evidence': f'from another {raw["identity"]}: {raw["evidence"]}'},
          'INFERRED' if raw['evidence'].startswith(BENCHED) else 'PROVISIONAL')
    print(f'{path} now has the times and receive filter of that {raw["identity"]}. '
          'Your callsign, ports, speed, sound card and audio drive are as they were.')
    return 0


def parser():
    top = argparse.ArgumentParser(prog='hfmodem console rig', description="Measure and share your radio's profile.")
    commands = top.add_subparsers(dest='action', required=True)
    command = commands.add_parser('bench', help='time the radio on a dummy load; it asks before it transmits')
    command.add_argument('--receiver', help='audio input of a second receiver that hears the radio')
    command.set_defaults(run=bench)
    command = commands.add_parser('drive', help='find the last step below ALC at operating power')
    command.add_argument('--low-power', action='store_true',
                         help="measure how the audio sets power below the radio's lowest setting")
    command.set_defaults(run=drive)
    command = commands.add_parser('save', help='save the profile to a file for others with this radio')
    command.add_argument('file', type=Path, help='the file to write')
    command.set_defaults(run=save)
    command = commands.add_parser('load', help='use a profile that somebody with this radio saved')
    command.add_argument('file', type=Path, help='the file they shared')
    command.set_defaults(run=load)
    return top


def run(argv):
    args = parser().parse_args(argv)
    return args.run(args)
