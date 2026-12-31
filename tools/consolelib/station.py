# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""CHECK THE RIG: what this station is set to, read back and said in one voice.

Nothing here writes to the radio. The console reads the whole rig in one CAT
session, prints it the same way whether an arm is flying or the band is quiet,
and records it into every arm's provenance -- none of it is recoverable from the
audio afterwards. The one thing it will write, and only when asked, is the codec
gain, which is the only gain in the whole receive chain.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import getpass
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

from . import capability as windows_capability
from . import power, roster
from hfcapture import native_command
from hfmodem.core import claim, coexist, hamlib, levels
from hfmodem.core.recording import control_fds
from hfmodem.core import config as station_config
from hfmodem.core.rigs import mode_passband, resolve_profile
from hfmodem.core.rig import RigError
from hfmodem.core.cat import power_scale

ROOT = Path(__file__).resolve().parents[2]
ONAIR = ROOT / 'tools/onair.sh'
KIWI = ROOT / 'tools/kiwi_witness.py'
CODEC_GAIN = ROOT / 'tools/codec_gain.py'
TXWITNESS = ROOT / 'tools/txwitness.py'
VENV = Path(os.environ.get('HFMODEM_PYTHON', sys.executable))

TAP_DEVICE = 'CUBILUX HLMS-C4 Line IN'


def launcher_command(verb, *args, profile=None):
    from .launch import AVAILABLE, CAT_PTT_FLIGHTS, PORTED
    # Windows has no Bash fallback; POSIX verbs switch after their rig-slot proof.
    python = verb in (AVAILABLE if os.name == 'nt' else PORTED)
    flight = args[0] if verb == 'pounce' and args else verb
    if not python and flight in AVAILABLE:
        profile = default_selection().RIG_PROFILE if profile is None else profile
        python = (flight in CAT_PTT_FLIGHTS and cat_ptt(profile)) or (
            generic(profile) and not (cat_ptt(profile) and flight in SHELL_CAT_FLIGHTS))
    head = [sys.executable, str(ONAIR.with_suffix('.py'))] if python else [str(ONAIR)]
    return [*head, verb, *args]


#: The flights onair.sh runs itself for a rig keyed by CAT.
SHELL_CAT_FLIGHTS = frozenset({'pactor', 'pactor-answer', 'preflight'})


def cat_ptt(profile):
    return profile.get('ptt_backend') == 'cat'


#: How soon after its own transmission a station must hear the answer, in seconds. A radio's VOX
#: commonly holds on for 200 ms or more; PACTOR also needs it to key promptly, which none does.
VOX_TOO_SLOW = {'pactor': ('PACTOR', 0), 'vara': ('VARA', .085)}


def vox_warning(mode, cfg):
    """What to say before a call in a mode that a radio keyed by VOX is too slow for, or None."""
    name, limit = VOX_TOO_SLOW.get(mode, (None, 0))
    if not name or cfg.rig.ptt.backend != 'vox':
        return None
    profile = cfg.resolved_profile
    if (profile.get('calibration_status') == 'MEASURED' and profile.get('tr_switch_s') or 1) <= limit:
        return None
    ways = 'by an RTS or DTR line' if cfg.rig.cat == 'none' else 'by CAT, or by an RTS or DTR line'
    return f'VOX is too slow for {name}: key the radio {ways}, which you choose with hfmodem console setup --replace.'


def generic(profile):
    """A rig with no profile of its own, whose flights onair.py runs."""
    return profile.get('audio_chain') == 'generic'


def without_cat(selection):
    cfg = getattr(selection, '_STATION_CONFIG', None)
    return cfg is not None and cfg.rig.cat == 'none'


def station_driver(selection):
    from hfmodem.station.process import cat_driver
    cfg = selection._STATION_CONFIG
    rig = cfg.rig if cfg else SimpleNamespace(cat=selection.RIG_PROFILE['cat'],
        max_key_s=30., voice_max_key_s=180., tune_max_key_s=20.,
        host="127.0.0.1", port=hamlib.rigctld_port(), ptt=SimpleNamespace(backend="cat"), max_watts=None)
    profile = dict(selection.RIG_PROFILE, cat_port=selection.CAT_PORT)
    return cat_driver(SimpleNamespace(rig=rig, resolved_profile=profile,
                                      selected_rig=selection.RIG_NAME))


@contextmanager
def driver_session(selection, *, descriptor=None):
    from hfcapture import device_claim, device_opened
    devices = claim.Devices(cat_port=selection.CAT_PORT, cat=selection.RIG_PROFILE['cat'])
    with device_claim('CAT', devices=devices, **({'descriptor': descriptor} if descriptor is not None else {})) as admission:
        driver = station_driver(selection)
        driver.claim_fd = admission.claim.fd
        try:
            driver.open()
            device_opened()
            yield driver
        finally:
            driver.close()


def driver_command(words, *, selection=None, descriptor=None):
    selection = selection or default_selection()
    with driver_session(selection, descriptor=descriptor) as driver:
        return driver.command(' '.join(map(str, words)))


def resolve_selection(rig=None, *, environ=None, allow_missing=False):
    """Resolve one call's rig, endpoints, audio and tables without hardware I/O."""
    environ = os.environ if environ is None else environ
    path = environ.get(station_config.STATION_ENV)
    cfg = station_config.load(path, rig_name=rig, environ=environ) if path and (not allow_missing or Path(path).is_file()) else None
    name, profile = ((cfg.selected_rig, cfg.resolved_profile) if cfg else
                     resolve_profile(rig, environ=environ)[:2])
    cat_port = environ.get('CAT_PORT') or profile.get('cat_port', '')
    ptt_port = '' if cat_ptt(profile) or profile.get('ptt_backend') == 'vox' else environ.get('PTT_PORT') or profile.get('ptt_port', '')
    audio_in = cfg.audio.input if cfg else profile.get('audio_device', '')
    audio_out = cfg.audio.output if cfg else profile.get('audio_device', '')
    rigctl = (hamlib.executable_path('rigctl', environ, required=False, prefer_local=True) or 'rigctl',
              '-P', 'NONE', '-m', str(profile['model']), '-r', cat_port, '-s', str(profile['baud']),
              *station_config.cat_line_argv(profile))
    return SimpleNamespace(RIG_NAME=name, RIG_PROFILE=profile, CAT_PORT=cat_port,
                           PTT_PORT=ptt_port, AUDIO_IN=audio_in, AUDIO_OUT=audio_out,
                           AUDIO_DEVICE=audio_in, RIGCTL=rigctl, _STATION_CONFIG=cfg,
                           **{key.upper(): value for key, value in profile['readback'].items()})


def warn_receive_only(selection):
    """One line when the selected station file says it does not transmit. The
    operator keys this station, so it is said and never refused."""
    cfg = selection._STATION_CONFIG
    if cfg is not None and not cfg.station.transmit:
        print('warning: the station file says [station] transmit = false, and this keys '
              'the transmitter. Going ahead on your word.', file=sys.stderr, flush=True)


def selection_for_plan(plan):
    environ = dict(os.environ, **plan.get('env', {}))
    # The launcher receives the conventional station-file path even when no
    # file exists. Readback historically works without that optional file.
    path = environ.get(station_config.STATION_ENV)
    if (not os.environ.get(station_config.STATION_ENV)
            and path == str(ROOT / 'station.toml') and not Path(path).is_file()):
        environ.pop(station_config.STATION_ENV)
    return resolve_selection(environ=environ)


# Keep the established module attributes as the default console selection.
# Explicit arms resolve separately and pass their selection through every read;
# they must never mutate these defaults. Reload also replaces all attributes,
# including ones temporarily overridden by a console consumer.
_DEFAULT_FIELDS = ('RIG_NAME', 'RIG_PROFILE', 'CAT_PORT', 'PTT_PORT', 'AUDIO_IN',
                   'AUDIO_OUT', 'AUDIO_DEVICE', 'RIGCTL', '_STATION_CONFIG',
                   'RIG_LEVELS', 'RIG_FUNCS', 'UNREPORTED_LEVELS', 'GOVERNED_BY',
                   'METERS', 'PREAMP_MEANING', 'MENU_GROUP', 'MENU_ITEMS',
                   'MENU_LABELS', 'MENU_VALUES', 'RAW_READS', 'MODE_CODES')
_initial_selection = resolve_selection(allow_missing=True)
globals().update({name: getattr(_initial_selection, name, '')
                  for name in _DEFAULT_FIELDS})
del _initial_selection


def default_selection():
    return SimpleNamespace(**{name: globals()[name] for name in _DEFAULT_FIELDS})


DIAL_TOLERANCE_HZ = 20
PEAK_TARGET_DBFS = -12.0
GAIN_FLOOR_DBFS = -45.0


def cat(*words, joined=False, selection=None, descriptor=None):
    """Read the rig. Nothing here writes; the arm's own launcher does the tuning.

    `m` answers on two lines, mode then passband, so a reader that keeps only the
    first silently drops the filter width -- which is the one receive setting the
    readback file already claimed to hold.
    """
    selection = selection or default_selection()
    if cat_ptt(getattr(selection, 'RIG_PROFILE', {})):
        arity = {'f': 0, 'm': 0, 's': 0, 'z': 0, 'l': 1, 'u': 1, 'F': 1, 'M': 2, 'L': 2}
        values = []
        try:
            with driver_session(selection, descriptor=descriptor) as driver:
                at = 0
                while at < len(words):
                    count = arity[words[at]] + 1
                    reply = driver.command(' '.join(map(str, words[at:at + count])))
                    if words[at] in 'lu':
                        values.append(driver._reading(reply, 'Level Value' if words[at] == 'l' else 'Func'))
                    else:
                        values.extend(line.partition(':')[2].strip() for line in reply.splitlines()
                                      if line.partition(':')[0] in {'Frequency', 'Mode', 'Passband', 'Split', 'XIT'})
                    at += count
        except (RigError, OSError):
            return None
        return ' '.join(values) if joined else (values[0] if values else None)
    try:
        result = native_command([*selection.RIGCTL, *words], timeout=4, descriptor=descriptor)
    except (subprocess.SubprocessError, OSError):
        return None                      # a busy port is not worth an arm
    # Given a command on its command line, rigctl exits 0 even where the radio refused it.
    if result.returncode != 0 or not result.stdout.strip() or result.stdout.startswith('error ='):
        return None
    lines = result.stdout.strip().splitlines()
    return ' '.join(lines) if joined else lines[0]


NO_CONTROL = 'no volume control'


def codec_capability(device=None, scope='input', requested=None, *, selection=None):
    selection = selection or default_selection()
    selected = device or (selection.AUDIO_IN if scope == 'input' else selection.AUDIO_OUT)
    if not selected:
        return dict(status='error', device=selected, scope=scope, value=None,
                    writable=None, error='audio device is unresolved')
    result = windows_capability.codec(selected, scope)
    if result is not None:
        return result
    argv = [str(VENV), str(CODEC_GAIN), '--device', selected, '--json', '--scope', scope]
    if requested is not None:
        argv += ['--set', str(requested)]
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=30)
        data = json.loads(result.stdout)
        if data.get('status') not in ('supported', 'unsupported', 'error'):
            raise ValueError('invalid capability status')
        if data['status'] == 'supported' and (
                not isinstance(data.get('value'), (int, float))
                or not math.isfinite(data['value']) or not 0 <= data['value'] <= 1
                or not isinstance(data.get('writable'), bool)):
            raise ValueError('invalid supported capability scalar or writability')
        return data
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError) as exc:
        return dict(status='error', device=selected, scope=scope, value=None,
                    writable=None, error=str(exc))


def codec_level(device=None, scope='input', *, selection=None):
    """The device's volume scalar, NO_CONTROL when it has none, None when unread."""
    if windows_capability.windows():
        result = codec_capability(device, scope, selection=selection)
        return result['error'] if result['status'] == 'unsupported' else None
    selection = selection or default_selection()
    if selection.RIG_NAME != 'ft891':
        result = codec_capability(device, scope, selection=selection)
        if result['status'] == 'unsupported':
            return NO_CONTROL
        return result.get('value') if result['status'] == 'supported' else None
    result = subprocess.run([str(VENV), str(CODEC_GAIN), '--device', device or selection.AUDIO_DEVICE,
                             '--scope', scope], capture_output=True, text=True, timeout=30)
    found = re.search(r'gain = ([0-9.]+)', result.stdout)
    if found:
        return float(found.group(1))
    return NO_CONTROL if 'NO settable' in result.stdout else None


def read_codec_gain(device=None, *, selection=None):
    selection = selection or default_selection()
    level = codec_level(device, selection=selection)
    return level if isinstance(level, float) else None


def codec_gains(*, selection=None):
    """Both converters. The tap is a separate ADC and carries its own scalar."""
    selection = selection or default_selection()
    if selection.RIG_NAME != 'ft891':
        return {selection.AUDIO_IN: read_codec_gain(selection.AUDIO_IN, selection=selection)} if selection.AUDIO_IN else {}
    return {selection.AUDIO_DEVICE: read_codec_gain(selection.AUDIO_DEVICE, selection=selection),
            TAP_DEVICE: read_codec_gain(TAP_DEVICE, selection=selection)}


def codec_levels(*, selection=None):
    """The FTDX10's own codec, both ways: what reaches us and what drives the rig."""
    selection = selection or default_selection()
    return {scope: codec_level(device, scope, selection=selection) for scope, device in
            (('input', selection.AUDIO_IN), ('output', selection.AUDIO_OUT))}


def gain_advice(peak_dbfs, floor_dbfs, gain):
    """What scalar puts the loudest thing heard at PEAK_TARGET_DBFS.

    The rig runs with AGC off and IPO on (set 2026-09-16) and nothing in
    software writes a receive level, so this scalar is the only gain in the whole
    chain. Setting it against the noise floor, as the per-band working points do,
    sets it against the one thing that never clips: what decides clipping is the
    strongest station present, which is not in the window when an arm calibrates.
    Hence a peak target with real headroom, and a floor check so backing off does
    not bury the band noise in the converter's own.
    """
    if peak_dbfs is None or gain in (None, 0):
        return None
    move_db = PEAK_TARGET_DBFS - peak_dbfs
    wanted = min(1.0, gain * 10 ** (move_db / 20))
    floor_after = None if floor_dbfs is None else floor_dbfs + move_db
    return dict(gain_now=gain, peak_dbfs=peak_dbfs, floor_dbfs=floor_dbfs,
                headroom_db=-peak_dbfs, move_db=move_db, gain_wanted=round(wanted, 4),
                floor_after_dbfs=floor_after,
                floor_would_be_too_low=floor_after is not None and floor_after < GAIN_FLOOR_DBFS)


def spell_advice(advice):
    if advice is None:
        return ['  no level advice: the codec gain or the capture did not read']
    lines = [f'  loudest {advice["peak_dbfs"]:.1f} dBFS leaves {advice["headroom_db"]:.1f} dB '
             f'of headroom; band noise {advice["floor_dbfs"]:.1f} dBFS',
             f'  to put the loudest at {PEAK_TARGET_DBFS:.0f} dBFS: gain '
             f'{advice["gain_now"]:.3f} -> {advice["gain_wanted"]:.4f} '
             f'({advice["move_db"]:+.1f} dB), noise would sit at '
             f'{advice["floor_after_dbfs"]:.1f} dBFS']
    if advice['floor_would_be_too_low']:
        lines.append(f'  that would drop the band noise under {GAIN_FLOOR_DBFS:.0f} dBFS, '
                     'where the converter starts to matter. Prefer the rig\'s own level.')
    return [line for line in lines if line]


def recorded_codec_output(selection):
    """The rig's one recorded codec output volume: what `vara txcal --set` measured the
    drive at, else the rig profile's, else None when nothing is recorded."""
    chain = getattr(getattr(selection._STATION_CONFIG, 'audio', None), 'codec_output', None)
    return chain if chain is not None else (selection.RIG_PROFILE or {}).get('codec_output')


def codec_warning(env, *, selection=None):
    """Compare the selected output with its calibration in decibels."""
    from hfmodem.core.volume import codec_db, unread
    selection = selection or default_selection()
    if env.get('drive_compensated'):
        return None
    level = getattr(selection._STATION_CONFIG, 'tx_level', None)
    recorded = level.tx_level_volume_db if level else None
    if recorded is None:
        recorded = codec_db(recorded_codec_output(selection))
    if recorded is None:
        return None
    output = env.get('output_db', codec_db((env.get('codec_levels') or {}).get('output')))
    if output is None:
        return f'  *** {unread(selection.AUDIO_OUT)}. Check the drive against ALC. ***'
    moved = output - recorded
    if abs(moved) < .5:
        return None
    return (f'  *** Codec output {output:.1f} dB, {abs(moved):.0f} dB '
            f'{"quieter" if moved < 0 else "louder"} than recorded. Check ALC. ***')


def menu_number(item):
    """`0811` as the front panel prints it, 08-11; `010413` as 01-04-13."""
    return '-'.join(item[at:at + 2] for at in range(0, len(item), 2))


def spell_environment(env, band_m=None, working_point=None, *, selection=None):
    """The station's state as lines. One writer, so `rig` and an arm read alike.

    An operator comparing a quiet-band dump against what an arm printed needs the
    two to be the same text, or the comparison is between two formatters.
    """
    selection = selection or default_selection()
    gain = env.get('codec_gains', {}).get(selection.AUDIO_DEVICE, env.get('codec_gain'))
    tapgain = env.get('codec_gains', {}).get(TAP_DEVICE)
    rig = env.get('rig') or {}
    levels, funcs = rig.get('levels') or {}, rig.get('funcs') or {}
    def spelt(key, value):
        if key in selection.UNREPORTED_LEVELS:
            return f'{key} {value} (not readable on this rig)'
        if key == 'PREAMP':
            return f'PREAMP {value} ({selection.PREAMP_MEANING.get(value, "unknown setting")})'
        if key == 'ATT' and value in ('0', '0.0'):
            return 'ATT 0 (off)'
        switch = selection.GOVERNED_BY.get(key)
        if switch and switch in funcs:
            return f'{key} {value} ({"ON" if funcs[switch] == "1" else "off"})'
        return f'{key} {value}'

    said = ', '.join(spelt(k, v) for k, v in levels.items()
                     if v is not None and k not in selection.METERS)
    meters = ', '.join(f'{k} {v}' for k, v in levels.items() if v is not None and k in selection.METERS)
    on = [k for k, v in funcs.items() if v == '1' and k not in selection.GOVERNED_BY.values()]
    codec = env.get('codec_levels')
    level = lambda value: ('unread' if value is None else value if value == NO_CONTROL
                           else f'{value:.3f}')
    lines = [*filter(None, [codec_warning(env, selection=selection)]),
             (f'  codec input {level(codec.get("input"))}, output {level(codec.get("output"))}'
              if codec else f'  codec gain reads {level(gain)}')
             + (f', {band_m} m has worked at {working_point}' if band_m and working_point
                else f', no {band_m} m reading is on file for this hour' if band_m else '')
             + '; the console never sets it.']
    if tapgain is not None:
        lines.append(f'  tap gain reads {level(tapgain)} on {TAP_DEVICE}; it is a separate converter with its own scale.')
    if levels or selection.RIG_LEVELS:
        lines.extend([f'  rig reads {said or "nothing"}', f'  rig meters: {meters or "none"}'])
    if funcs or selection.RIG_FUNCS:
        lines.append(f'  other functions on: {", ".join(on) or ("none" if funcs else "unread")}')
    shift = [f'{name} {rig[key]}' for name, key in (('RIT', 'rit'), ('XIT', 'xit'))
             if rig.get(key) not in (None, '0')]
    if rig.get('split') not in (None, '0'):
        shift.append(f'SPLIT on, TX on {rig.get("tx_vfo") or "?"}')
    lines.append('  receive and transmit are on the dial: RIT 0, XIT 0, no split'
                 if all(rig.get(key) == '0' for key in ('rit', 'xit', 'split')) else
                 f'  *** {", ".join(shift)} -- the dial is not where we listen or key ***'
                 if shift else '  RIT/XIT/split did not read')
    raw = rig.get('raw') or {}
    if raw:
        said_raw = []
        for _, label, meanings in selection.RAW_READS:
            if label not in raw:
                continue
            value = raw[label]
            if value is None:
                said_raw.append(f'{label} unverified')
                continue
            meaning = (meanings(value) if callable(meanings) else
                       meanings.get(value) or meanings.get(value.lstrip('0') or '0'))
            said_raw.append(f'{label} {value}' + (f' ({meaning})' if meaning else ''))
        lines.append('  ' + '; '.join(said_raw))
    menu = rig.get('menu') or {}
    if menu:
        def menu_said(key, value):
            name = selection.MENU_LABELS.get(key, menu_number(key))
            meaning = (selection.MENU_VALUES.get(key) or {}).get(value)
            return f'{name} {value}' + (f' ({meaning})' if meaning else '')

        lines.append('  menu: ' + ', '.join(menu_said(k, v) for k, v in sorted(menu.items())
                                            if v is not None))
    if rig.get('unread'):
        lines.append(f'  *** some controls did not read ({rig["unread"]}); '
                     'the port was busy or the rig answered short ***')
    if 'rfpower' in env:
        lines.append(f'  RFPOWER reads {env["rfpower"] or "unreadable"}; '
                     'written by --power, --p1-watts/--p3-watts and the station clamp')
    if rig.get('dial_hz') or rig.get('mode'):
        lines.append(f'  dial {rig.get("dial_hz") or "unreadable"}, '
                     f'mode {rig.get("mode") or "unreadable"}, ptt {rig.get("ptt") or "?"}')
    return lines


def listen(seconds, device=None):
    """Return peak dBFS, RMS dBFS and acquired sample count."""
    from hfmodem.core.recording_policy import capture_root, resolve_recording
    selection = default_selection()
    resolved = resolve_recording()
    cfg = getattr(selection, '_STATION_CONFIG', None)
    out = capture_root(cfg) / f'level-{time.time_ns()}' / 'probe.wav'
    result = subprocess.run(
        [str(VENV), str(TXWITNESS), 'record', str(seconds), str(out),
         '--device', device or selection.AUDIO_DEVICE],
        env=dict(os.environ, HFMODEM_RECORDING=resolved.policy, HFMODEM_RECORDING_PROBE='1'),
        capture_output=True, text=True, timeout=seconds + 120)
    if resolved.policy == 'everything':
        print(f'  probe recording: {out.parent}', flush=True)
    measurements = None
    for line in result.stdout.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and 'samples' in row:
            measurements = row
    if result.returncode or not measurements or not measurements['samples']:
        raise RuntimeError(f'the card gave nothing back in {seconds:g} s: '
                           f'{result.stdout.strip() or result.stderr.strip()}')
    return (measurements['peak_dbfs'] if measurements['peak'] > 0 else None,
            measurements['rms_dbfs'] if measurements['rms'] > 0 else None, measurements['samples'])


def gain_report(seconds, apply, device):
    """Measure the band and say what scalar the loudest thing heard wants."""
    if windows_capability.gain() is not None:
        return 0
    selection = default_selection()
    device = device or selection.AUDIO_DEVICE
    if not device:
        raise ValueError(f"[audio.chains.{selection.RIG_PROFILE.get('audio_chain', '')}] input is required for capture")
    capability = codec_capability(device) if selection.RIG_NAME != 'ft891' else None
    if capability and (capability['status'] != 'supported' or not capability['writable']):
        print(f"  codec gain {capability['status']}: {capability.get('error') or 'no writable volume control'}")
        return 1 if capability['status'] == 'error' else 0
    gain = capability['value'] if capability else read_codec_gain(device)
    print(f'  listening {seconds:g} s on {device}, gain reads '
          f'{gain if gain is None else f"{gain:.3f}"}', flush=True)
    peak, floor, *_ = listen(seconds, device)
    advice = gain_advice(peak, floor, gain)
    for line in spell_advice(advice):
        print(line)
    if not apply or advice is None:
        print('  nothing was written. Pass --set to apply it.' if advice else '')
        return 0
    if advice['floor_would_be_too_low']:
        print('  NOT SET: see above.')
        return 0
    if selection.RIG_NAME != 'ft891':
        result = codec_capability(device, requested=advice['gain_wanted'])
        print(f"  requested {advice['gain_wanted']:.4f}; observed {result.get('value')}; {result['status']}")
        return 0 if result['status'] == 'supported' else 1
    subprocess.run([str(VENV), str(CODEC_GAIN), '--device', device,
                    '--set', str(advice['gain_wanted'])], check=True, timeout=30)
    print(f'  set {device} to {advice["gain_wanted"]:.4f}; '
          f'it reads {read_codec_gain(device)}', flush=True)
    return 0


def rig_report(mode, as_json, against, watch, band_m=None):
    from .claim import lease
    with lease(mode) as descriptor:
        return _rig_report(mode, as_json, against, watch, band_m, descriptor)


def _rig_report(mode, as_json, against, watch, band_m, descriptor):
    """The same readback an arm takes, on a quiet band, so drift has a baseline."""
    selection = default_selection()
    first = read_environment(descriptor=descriptor)
    if as_json:
        print(json.dumps(first, indent=2))
    else:
        now = datetime.now(timezone.utc)
        print(f'{now.isoformat(timespec="seconds")}  {selection.AUDIO_DEVICE}')
        for line in spell_environment(first, band_m,
                                      band_m and selection.RIG_NAME == 'ft891' and roster.gain_hint(mode, band_m, now)):
            print(line)
    if against:
        record = json.loads((Path(against) if Path(against).is_file()
                             else mode.arms / against / 'provenance.json').read_text())
        for label in ('readings', 'readings_at_end'):
            if label in record:
                changed = differences(record[label], first)
                print(f'  vs {record["arm"]} {label}: '
                      + (', '.join(changed) if changed else 'no change'))
    while watch:
        time.sleep(watch)
        now = read_environment(descriptor=descriptor)
        changed = differences(first, now)
        stamp = datetime.now(timezone.utc).isoformat(timespec='seconds')
        print(f'{stamp}  ' + (', '.join(changed) if changed else 'no change'), flush=True)
        first = now if changed else first
    return 0


def differences(before, after):
    """Every readback that moved, named `WHERE.WHAT old -> new`."""
    selection = default_selection()
    said = []
    for where in ('codec_gains', 'codec_levels'):
        for key in sorted(set(before.get(where) or {}) | set(after.get(where) or {})):
            a, b = (before.get(where) or {}).get(key), (after.get(where) or {}).get(key)
            if a != b:
                said.append(f'{key} {a} -> {b}')
    for where in ('levels', 'funcs'):
        a_all = (before.get('rig') or {}).get(where) or {}
        b_all = (after.get('rig') or {}).get(where) or {}
        for key in sorted(set(a_all) | set(b_all)):
            if a_all.get(key) != b_all.get(key):
                said.append(f'{key} {a_all.get(key)} -> {b_all.get(key)}')
    a_all = (before.get('rig') or {}).get('menu') or {}
    b_all = (after.get('rig') or {}).get('menu') or {}
    for key in sorted(set(a_all) | set(b_all)):
        if a_all.get(key) != b_all.get(key):
            said.append(f'{selection.MENU_LABELS.get(key, key)} {a_all.get(key)} -> {b_all.get(key)}')
    for key in ('dial_hz', 'mode', 'ptt'):
        a, b = (before.get('rig') or {}).get(key), (after.get('rig') or {}).get(key)
        if a != b:
            said.append(f'{key} {a} -> {b}')
    return said


def read_environment(*, selection=None, descriptor=None, rig=None):
    """The station's own state, read at the start of every arm and again at the end.

    A later reader cannot recover any of this from the audio, and an unread packet
    cannot be explained without knowing what the receive chain was set to.
    """
    selection = selection or default_selection()
    try:
        with ThreadPoolExecutor(1) as pool:
            codec = pool.submit(_codec_environment, selection)
            if rig is None:
                rig = rig_settings(selection=selection, descriptor=descriptor)
            return dict(codec.result(), rig=rig)
    except Exception as trouble:        # a readback may never cost an arm its record
        return dict(error=f'{type(trouble).__name__}: {trouble}')


def _codec_environment(selection):
    if selection.RIG_NAME == 'ftdx10':
        capabilities = {scope: codec_capability(device, scope, selection=selection) for scope, device in
                        (('input', selection.AUDIO_IN), ('output', selection.AUDIO_OUT))}
        levels = {scope: (NO_CONTROL if c['status'] == 'unsupported' else
                         c.get('value') if c['status'] == 'supported' else None)
                  for scope, c in capabilities.items()}
        from hfmodem.core import volume
        device = capabilities['output'].get('device') or ''
        if sys.platform == 'darwin' and volume.is_usb_codec(device):
            output_db = volume.codec_db(levels['output'])
        else:
            output_db = volume.output_db(selection.AUDIO_OUT)
        gain = levels['input'] if isinstance(levels['input'], float) else None
        return dict(output_db=output_db, codec_gains={selection.AUDIO_IN: gain} if selection.AUDIO_IN else {},
                    codec_levels=levels,
                    codec_capabilities=capabilities)
    return dict(codec_gains=codec_gains(selection=selection))


def rig_settings(*, selection=None, descriptor=None):
    """Every control this rig will report, receive and transmit, in one CAT session.

    One `rigctl` with the whole list on stdin, not one process per control: the port
    is shared with the arm itself, and twenty-four opens are twenty-four chances to
    collide. That is not hypothetical -- reading them one at a time timed out inside
    a live arm's teardown on 2026-09-16 and cost it its record.

    Levels and funcs come back as bare `Level Value:` / `Func:` lines in the order
    asked, so a short reply would silently shift every reading onto the wrong name.
    Hence the count check: on any mismatch the whole group reads unread rather than
    wrong. Names are from `rigctl -m 1036 --dump-caps`.
    """
    selection = selection or default_selection()
    if without_cat(selection):
        return dict(levels={}, funcs={}, unread='no CAT; the radio is as set by hand')
    if cat_ptt(getattr(selection, 'RIG_PROFILE', {})):
        try:
            with driver_session(selection, descriptor=descriptor) as driver:
                dial = driver.freq()
                mode = driver.mode()
                levels = {name: driver._reading(driver.command(f'l {name}'), 'Level Value')
                          for name in selection.RIG_LEVELS}
                funcs = {name: driver._reading(driver.command(f'u {name}'), 'Func')
                         for name in selection.RIG_FUNCS}
            return dict(dial_hz=str(dial), mode=f'{mode.mode} {mode.passband_hz}',
                        levels=levels, funcs=funcs, menu={}, raw={}, ptt=None,
                        rit=None, xit=None, split=None, tx_vfo=None,
                        unread='RF state unknown; helper owns CAT')
        except (RigError, claim.ClaimError, OSError) as trouble:
            return dict(levels={}, funcs={}, unread=str(trouble))
    script = ''.join(f'{c}\n' for c in
                     ['f', 'm', 't', 'j', 'z', 's',
                      *(f'l {name}' for name in selection.RIG_LEVELS),
                      *(f'u {name}' for name in selection.RIG_FUNCS),
                      *(f'w EX{item};' for item in selection.MENU_ITEMS),
                      *(f'w {command}' for command, _, _ in selection.RAW_READS), 'q'])
    try:
        result = native_command(list(selection.RIGCTL), input=script, timeout=25, descriptor=descriptor)
    except claim.ClaimError as trouble:
        return dict(levels={}, funcs={}, unread=f'CAT claim problem: {trouble}')
    except (subprocess.SubprocessError, OSError) as trouble:
        return dict(levels={}, funcs={}, unread=f'{type(trouble).__name__}')
    if result.returncode:
        return dict(levels={}, funcs={}, unread=f'rigctl exit {result.returncode}')
    said = {}
    values, flags = [], []
    for line in result.stdout.splitlines():
        # Without readline, rigctl prints the first field on the prompt line.
        label, _, value = line.removeprefix('Rig command: ').partition(':')
        value = value.strip()
        if label == 'Level Value':
            values.append(value)
        elif label in ('Func', 'Func Status'):
            flags.append(value)
        elif label in ('Frequency', 'Mode', 'Passband', 'PTT', 'RIT', 'XIT', 'Split', 'TX VFO'):
            said[label] = value
    replies = ' '.join(re.findall(r'Reply: (.*)', result.stdout))
    def menu_payload(item):
        matches = re.findall(rf'\bEX{item}([^\s;]+);', replies)
        return matches[0] if len(matches) == 1 else None
    menu = ({item: (found.group(1) if (found := re.search(rf'EX{item}(\S+?);', replies))
                    else None) for item in selection.MENU_ITEMS} if selection.RIG_NAME == 'ft891' else
            {item: menu_payload(item) for item in selection.MENU_ITEMS})
    silent = [menu_number(item) for item, value in menu.items() if value is None]
    raw = {}
    raw_unread = []
    for command, label, _ in selection.RAW_READS:
        prefix = command.rstrip(';')
        if selection.RIG_NAME == 'ft891':
            found = re.search(rf'\b{prefix}(\S*?);', replies)
            if found and found.group(1):
                raw[label] = found.group(1)
        else:
            matches = re.findall(rf'\b{prefix}([^\s;]*);', replies)
            if len(matches) == 1 and matches[0]:
                raw[label] = matches[0]
            else:
                raw[label] = None
                reason = 'ambiguous replies' if len(matches) > 1 else 'did not answer'
                raw_unread.append(f'{label} ({command}) {reason}')
    levels = (dict(zip(selection.RIG_LEVELS, values)) if len(values) == len(selection.RIG_LEVELS) else {})
    funcs = (dict(zip(selection.RIG_FUNCS, flags)) if len(flags) == len(selection.RIG_FUNCS) else {})
    mode = said.get('Mode')
    if mode and said.get('Passband'):
        mode += ' ' + said['Passband']
    operating = raw.get('MODE SUB' if raw.get('VFO') == '1' else 'MODE MAIN')
    if not mode and operating:
        mode = f'{selection.MODE_CODES.get(operating, operating)} (read raw; hamlib gave none)'
    return dict(levels=levels, funcs=funcs, menu=menu, raw=raw,
                dial_hz=said.get('Frequency'), mode=mode or None, ptt=said.get('PTT'),
                rit=said.get('RIT'), xit=said.get('XIT'),
                split=said.get('Split'), tx_vfo=said.get('TX VFO'),
                unread='; '.join(
                    ([] if len(levels) == len(selection.RIG_LEVELS) and len(funcs) == len(selection.RIG_FUNCS) else
                     [f'{len(values)}/{len(selection.RIG_LEVELS)} levels, {len(flags)}/{len(selection.RIG_FUNCS)} funcs'])
                    + ([f'menu {", ".join(silent)} did not answer'] if silent else [])
                    + raw_unread) or None)


# Exact settings already named and decoded by the shared Yaesu readback tables.
# Output level and audio gain remain provisional; they are not guessed here.
_MAIL_DATA_SETTINGS = {
    'ftdx10': {'010414': '0', '010415': '1', '010416': '1', '010418': '1'},
    'ft891': {'0801': '1', '0805': '00', '0807': '00', '0809': '1', '0810': '1', '0812': '0'},
}


def prepare_radio(plan, *, descriptor=None):
    """Under the arm lease, configure data routing and verify it before keying."""
    selection = selection_for_plan(plan)
    cfg = selection._STATION_CONFIG
    if cfg is None:
        raise ValueError('No saved station was found. Run hfmodem console setup, then call again. Nothing was keyed.')
    if selection.RIG_NAME not in _MAIL_DATA_SETTINGS:
        return prepare_any(plan, selection, descriptor=descriptor)
    settings = _MAIL_DATA_SETTINGS[selection.RIG_NAME]
    watts, warning = station_config.clamp_power(cfg.rig.power_w, cfg.rig.power_clamp_w, '[rig] power_w')
    if warning:
        print(warning, flush=True)
    scale = known_scale_w(selection, descriptor=descriptor)
    print(f'Preparing {selection.RIG_NAME.upper()} data audio and {watts:g} W power…', flush=True)
    from hfmodem.core.dialcheck import settle

    def read():
        return rig_settings(selection=selection, descriptor=descriptor)

    def send(commands):
        try:
            result = native_command(list(selection.RIGCTL), input='\n'.join([*commands, 'q']) + '\n',
                                    timeout=25, descriptor=descriptor)
        except claim.ClaimError as exc:
            raise ValueError(f'CAT claim problem: {exc}. Nothing was keyed.') from exc
        except (subprocess.SubprocessError, OSError) as exc:
            raise ValueError('The radio is not responding. Check its USB control connection. Nothing was keyed.') from exc
        if result.returncode or re.search(r'RPRT -\d+|error =', result.stdout + result.stderr):
            raise ValueError('The radio did not accept its data settings. Nothing was keyed.')

    def data(row):
        return (row.get('mode') or '').startswith(('PKTUSB', 'DATA-U'))

    def changes(row):
        for item, value in settings.items():
            got = row.get('menu', {}).get(item)
            if not got or got.lstrip('0') != value.lstrip('0'):
                yield f'\\send_raw 0 EX{item}{value};'
        if watts_read(row, scale) != watts:
            yield f'L RFPOWER {watts / scale:g}'

    reading = read()
    if selection.RIG_PROFILE['answers_vs'] and reading.get('raw', {}).get('VFO') != '0':
        send(['V VFOA'])
        reading = settle(read, lambda row: row.get('raw', {}).get('VFO') == '0')
        if reading.get('raw', {}).get('VFO') != '0':
            raise ValueError('VFO A was not verified. Nothing was keyed.')
    dial = plan.get('dial_hz') if plan.get('adjustments', {}).get('retune', True) else None
    for change_mode in (True, False):
        if dial and reading.get('dial_hz') != str(dial):
            send([f'F {dial}'])
            reading = settle(read, lambda row: row.get('dial_hz') == str(dial))
            if reading.get('dial_hz') != str(dial):
                raise ValueError(f'The radio did not reach {dial} Hz. Nothing was keyed.')
        if not change_mode or data(reading):
            break
        send(['\\send_raw 0 MD0C;'])
        reading = settle(read, data)
    if commands := list(changes(reading)):
        send(commands)
        reading = settle(read, lambda row: not any(changes(row)))
    if (reading.get('unread') or '').startswith('CAT claim problem:'):
        raise ValueError(f'{reading["unread"]}. Nothing was keyed.')
    mismatches = [selection.MENU_LABELS.get(item, item) for item, value in settings.items()
                  if (reading.get('menu', {}).get(item) or '').lstrip('0') != value.lstrip('0')]
    if any(reading.get('menu', {}).get(item) is None for item in settings):
        raise ValueError('The radio did not report its data settings. Check the USB control connection; nothing was keyed.')
    if mismatches:
        raise ValueError('Radio settings were not verified: ' + ', '.join(mismatches) + '. Nothing was keyed.')
    if not data(reading):
        raise ValueError('DATA USB mode was not verified; nothing was keyed.')
    power = watts_read(reading, scale)
    if power is None:
        raise ValueError('The radio did not report its RF power; nothing was keyed.')
    if abs(power - watts) > 1:
        raise ValueError(f'Radio power reads {power:g} W instead of {watts:g} W; nothing was keyed.')
    plan['_prepared'] = reading
    print('Data audio and RF power verified.', flush=True)


def watts_read(row, scale):
    try:
        return float(row['levels']['RFPOWER']) * scale
    except (KeyError, TypeError, ValueError):
        return None


MODE_NAMES = {'PKTUSB': 'DATA USB', 'PKTLSB': 'DATA LSB'}


def radio_facts(profile):
    """What Hamlib says the radio of a generic profile can do, or None where it cannot say."""
    model = profile.get('radio_model') or profile.get('model')
    if not model or model == hamlib.NET_RIGCTL:
        return None
    from . import radios
    try:
        return radios.facts(model)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def said_mode(mode):
    return MODE_NAMES.get(mode, mode)


NO_SCALE = 'The radio did not report its full power. Check CAT and [rig] max_watts.'


def set_by_hand(settings):
    return f'Set by hand on the radio: {", ".join(settings)}.'


def confirm_dial(plan):
    """Have the person at a radio without CAT set it, and tell the launcher the dial they set."""
    cfg = selection_for_plan(plan)._STATION_CONFIG
    power = '' if cfg.declared_power_w is None else f', {cfg.declared_power_w:g} W'
    print(f'Set the radio by hand to {plan["dial_hz"] / 1000:.3f} kHz, {said_mode(cfg.rig.mode)}{power}.', flush=True)
    if sys.stdin is None or not sys.stdin.isatty():
        raise ValueError('With no CAT, only you can say what frequency the radio is on, and this run has no '
                         'terminal to ask at. Nothing was keyed.')
    if input('Is the radio set? (y/n) ').strip().lower() not in ('y', 'yes'):
        raise ValueError('The radio is not on the frequency of this call; nothing was keyed.')
    from .launch import DIAL_SET
    plan['env'][DIAL_SET] = str(plan['dial_hz'])


def prepare_any(plan, selection, *, descriptor=None):
    """Set what CAT can set for a data call, read it back and name the rest for the person to set.

    The dial comes first: many radios keep a mode and a power for each band."""
    if without_cat(selection):
        return
    cfg, dial = selection._STATION_CONFIG, plan['dial_hz']
    mode, watts = cfg.rig.mode, None
    if cfg.declared_power_w is not None:
        watts, warning = station_config.clamp_power(cfg.rig.power_w, cfg.rig.power_clamp_w, '[rig] power_w')
        if warning:
            print(warning, flush=True)
    wanted = [said_mode(mode)] + ([f'{watts:g} W power'] if watts is not None else [])
    print(f'Preparing {cfg.rig.identity or "the radio"}: {" and ".join(wanted)}…', flush=True)

    def write(*words):
        try:
            write_rig(words, selection, descriptor=descriptor)
        except claim.ClaimError as exc:
            raise ValueError(f'CAT claim problem: {exc}. Nothing was keyed.') from exc
        except (RigError, subprocess.SubprocessError, OSError):
            pass    # The readback says whether it took.
    from hfmodem.core import dialcheck
    from hfmodem.core.rxreadiness import RadioMode

    def frequency():
        value = cat('f', selection=selection, descriptor=descriptor)
        return int(value) if value and value.isdigit() else None

    def point():
        got = (dialcheck.point(dial, frequency, lambda hz: write('F', str(hz)))
               if plan['adjustments'].get('retune', True) else frequency())
        if not got:
            raise ValueError('The radio did not give its frequency. Check that it is on, its CAT cable and its CAT speed; '
                             'nothing was keyed.')
        if plan['adjustments'].get('retune', True) and abs(got - dial) > DIAL_TOLERANCE_HZ:
            raise ValueError(f'The radio did not reach {dial} Hz. Nothing was keyed.')

    def read_mode():
        text = cat('m', joined=True, selection=selection, descriptor=descriptor) or ''
        words = text.split()
        if words:
            return RadioMode(words[0], int(words[1]) if len(words) > 1 and words[1].isdigit() else 0, text)

    point()
    actual = dialcheck.mode(mode, mode_passband(selection.RIG_PROFILE, 3000), read_mode,
                            lambda name, width: write('M', name, str(width)), after=point)
    full = known_scale_w(selection, descriptor=descriptor) if watts is not None else None
    if watts is not None and full and rfpower_w(selection, scale=full, descriptor=descriptor) != watts:
        write('L', 'RFPOWER', f'{min(1., watts / full):g}')
    for name, read, clear in (('Split', 's', ('S', '0', 'VFOA')), ('XIT', 'z', ('Z', '0'))):
        def on():
            return cat(read, selection=selection, descriptor=descriptor) not in (None, '0')
        if on():
            write(*clear)
            if on():
                raise ValueError(f'{name} is on, so the radio would transmit on another frequency than this call\'s. '
                                 'Turn it off on the radio, then call again. Nothing was keyed.')
            print(f'{name} was on; it is now off.', flush=True)
    by_hand = []
    found = [actual.mode] if actual else []
    if found != [mode]:
        by_hand.append(said_mode(mode) + (f' (it reads {said_mode(found[0])})' if found else ''))
    if watts is not None:
        power = rfpower_w(selection, scale=full, descriptor=descriptor) if full else None
        if power is None or abs(power - watts) > max(1, full / 50):
            by_hand.append(f'{watts:g} W power' + ('' if power is None else f' (it reads {power:.3g} W)'))
    print(set_by_hand(by_hand) if by_hand else 'Mode and power verified.' if watts is not None else 'Mode verified.',
          flush=True)


def known_scale_w(selection, *, descriptor=None):
    cfg, profile = selection._STATION_CONFIG, selection.RIG_PROFILE

    def listed():
        return getattr(radio_facts(profile), 'watts', None)

    def ask(line):
        return cat(*line.lstrip('\\').split(), selection=selection, descriptor=descriptor)

    saved = cfg.rig.max_watts if cfg else None
    if generic(profile) and cat_ptt(profile):
        with driver_session(selection, descriptor=descriptor) as driver:
            return power_scale(profile, driver.command, saved=saved, listed=listed)
    return power_scale(profile, ask, saved=saved, listed=listed)


def rfpower_w(selection, *, scale=None, descriptor=None):
    """RFPOWER as the rig reads it, in watts, or None when it did not answer."""
    scale = scale or known_scale_w(selection, descriptor=descriptor)
    if scale is None:
        return None
    try:
        return float(cat('l', 'RFPOWER', selection=selection, descriptor=descriptor)) * scale
    except (TypeError, ValueError):
        return None


def write_level(name, value, selection, *, descriptor=None):
    """Set one rig level under the caller's lease. Returns the rig's own words when it refused."""
    return write_rig(['L', name, f'{value:g}'], selection, descriptor=descriptor)


def write_rig(words, selection, *, descriptor=None):
    """One setting under the caller's lease. Returns the rig's own words when it refused."""
    result = (subprocess.CompletedProcess(words, 0, driver_command(words, selection=selection,
              descriptor=descriptor), '') if cat_ptt(selection.RIG_PROFILE) else
              native_command([*selection.RIGCTL, *words], timeout=4, descriptor=descriptor))
    said = result.stdout + result.stderr
    if said.startswith('error ='):
        return said.strip().splitlines()[-1]
    if result.returncode or re.search(r'RPRT -\d+', said):
        return said.strip() or f'exit {result.returncode}'
    return None


def hold_power(plan, *, descriptor=None):
    """At the start of an arm, under its lease: RFPOWER to the arm's `--power`, or down
    to the station clamp when the rig reads above it. Without either nothing here reads
    or writes the rig, nor on a station with no CAT. A write that does not take is
    said, never a refusal."""
    selection = selection_for_plan(plan)
    cfg = selection._STATION_CONFIG
    if cfg is not None and cfg.rig.cat == 'none':
        return
    clamp_w = cfg.rig.power_clamp_w if cfg else None
    wanted = plan['adjustments'].get('power_w')
    if wanted is None and clamp_w is None:
        return
    # Crossing a band can recall a different setting and change the RFPOWER scale.
    if (generic(selection.RIG_PROFILE) and plan['adjustments'].get('retune')
            and not plan['adjustments'].get('prepare_radio') and plan.get('dial_hz')):
        dial = str(plan['dial_hz'])
        if cat('f', selection=selection, descriptor=descriptor) != dial:
            write_rig(['F', dial], selection, descriptor=descriptor)
            if cat('f', selection=selection, descriptor=descriptor) != dial:
                raise ValueError(f'The radio did not reach {dial} Hz. Power unchanged. Nothing was keyed.')
    scale = known_scale_w(selection, descriptor=descriptor)
    found = watts_read(plan.get('_prepared', {}), scale)
    if found is None and scale:
        found = rfpower_w(selection, scale=scale, descriptor=descriptor)
    if wanted is None:
        if found is None:
            print(f'  !! RFPOWER did not read, so the {clamp_w:g} W station clamp is unchecked', flush=True)
            return
        if found <= clamp_w + 0.5:
            return
        print(f'  RFPOWER reads {found:g} W, above the {clamp_w:g} W station clamp; '
              f'lowering it to {clamp_w:g} W', flush=True)
        wanted = clamp_w
    else:
        wanted, warning = station_config.clamp_power(wanted, clamp_w, '--power')
        if warning:
            print(warning, flush=True)
    if not scale:
        print(f'  !! {set_by_hand([f"{wanted:g} W power"])} {NO_SCALE}', flush=True)
        return
    if found == wanted:
        return
    plan.pop('_prepared', None)
    try:
        refused = write_level('RFPOWER', wanted / scale, selection, descriptor=descriptor)
        if refused:
            print(f'  !! the rig refused RFPOWER {wanted:g} W ({refused})', flush=True)
    except (claim.ClaimError, subprocess.SubprocessError, OSError, RigError) as error:
        print(f'  !! RFPOWER {wanted:g} W was not written ({error}); the rig stays where it was', flush=True)
    got = rfpower_w(selection, scale=scale, descriptor=descriptor)
    print(power_said(wanted, got, clamp_w), flush=True)


def power_said(wanted, got, clamp_w):
    """The readback line after a power write: the setting, or a `!!` line naming both
    figures when the rig did not read back what was asked."""
    clamp = f' (clamp {clamp_w:g} W)' if clamp_w is not None else ''
    if got is None:
        return f'  !! power asked {wanted:g} W, RFPOWER did not read back{clamp}'
    if abs(got - wanted) > 1:
        return f'  !! power asked {wanted:g} W, the rig reads {got:g} W{clamp}'
    return f'  power set to {got:g} W{clamp}'


def planned_drive(cfg):
    drive = cfg.audio.tx_drive
    if cfg.automatic_drive:
        drive, source = 'set by output volume at startup', 'volume'
    elif drive is None:
        drive, source = levels.TX_DRIVE, 'provisional-fallback'
    else:
        source = cfg.resolution_sources.get('tx_drive', 'provisional-fallback')
    return dict(tx_drive=drive, drive_sources=dict(tx_drive=source))


def contact_drive(mode, plan):
    """Use the arm's readback once, before starting the modem."""
    if mode not in ('vara', 'pactor', 'ardop'):
        return
    selection = selection_for_plan(plan)
    cfg = selection._STATION_CONFIG
    if not getattr(cfg, 'tx_level', None):
        return
    field = 'amplitude' if mode == 'vara' else 'tx_drive'
    flag = '--' + field.replace('_', '-')
    readings, adjustments = plan['readings'], plan['adjustments']
    sources = adjustments.setdefault('drive_sources', {})
    try:
        watts = float(readings.get('rfpower')) * readings.get('power_scale_w', cfg.full_scale_w)
    except (TypeError, ValueError):
        watts = adjustments.get('power_w')
    if not watts or not math.isfinite(watts) or watts < 0:
        watts = cfg.declared_power_w
    if 'output_db' not in readings:
        from hfmodem.core.volume import output_db
        readings['output_db'] = output_db(selection.AUDIO_OUT)
    command = list(plan['command'])
    explicit = sources.get(field) != 'provisional-fallback' and mode != 'ardop'
    if cfg.selected_rig == 'ft891' and 'tx_drive' not in cfg.resolution_sources and sources.get(field) == 'station-toml':
        explicit = False
    override = adjustments.get(field) if explicit else None
    for i, word in enumerate(adjustments.get('passthrough', [])):
        if word == flag and i + 1 < len(adjustments['passthrough']):
            override = float(adjustments['passthrough'][i + 1])
        elif word.startswith(flag + '='):
            override = float(word.split('=', 1)[1])
    preset = ''
    if mode == 'pactor':
        preset = 'p4' if (plan['level'].get('name') == 'p4-bench' or adjustments.get('p4_link')
                          or adjustments.get('p4_mail')) else 'p3'
    drive = cfg.contact_drive(override, preset=preset, volume_db=readings['output_db'], power_w=watts)
    setting = cfg.drive_setting(preset)
    if cfg.selected_rig == 'ftdx10':
        readings.update(tx_target_dbfs=cfg.tx_level.target(watts), drive_used=drive, drive_setting=setting)
    if override is not None or readings['output_db'] is None:
        return
    if flag in command:
        command[command.index(flag) + 1] = str(drive)
    else:
        command.extend([flag, str(drive)])
    plan['command'] = command
    adjustments[field] = drive
    plan['level'] = dict(plan['level'], **{field: drive})
    automatic = cfg.automatic_drive and setting == 'tx_drive'
    sources[field] = 'volume' if automatic else 'station-toml'
    if automatic and readings['output_db'] >= cfg.tx_level.target(watts):
        readings['drive_compensated'] = True
    print(f'  Drive {drive:.4g} at {readings["output_db"]:.1f} dB output', flush=True)


def check_rig(plan, *, descriptor=None):
    """Read what the rig is on. Nothing here writes to it."""
    selection = selection_for_plan(plan)
    saved = plan.pop('_prepared', None)
    env = read_environment(selection=selection, descriptor=descriptor, **({'rig': saved} if saved else {}))
    gain = env.get('codec_gains', {})
    codec_gain = (gain[selection.AUDIO_IN] if selection.AUDIO_IN in gain else
                  read_codec_gain(selection=selection))
    if without_cat(selection):
        return dict(dial_hz=plan['dial_hz'], dial_off_by_hz=0, rfpower=None, codec_gain=codec_gain, **env)
    rig = env.get('rig', {})
    dial = rig.get('dial_hz') or cat('f', selection=selection, descriptor=descriptor)
    if dial is None or not dial.isdigit():
        raise RuntimeError('rigctl read no frequency back. The CAT link is down or held; '
                           f'check `{shlex.join([*selection.RIGCTL, "f"])}` before spending the slot.')
    off_by = abs(int(dial) - plan['dial_hz'])
    if off_by > DIAL_TOLERANCE_HZ and not plan['adjustments']['retune']:
        print(f'  the rig reads {dial} and this arm is {plan["dial_hz"]} ({off_by} Hz off), '
              f'and --no-retune leaves it there. Set it with '
              f'`{shlex.join([*selection.RIGCTL, "F", str(plan["dial_hz"])])}` if that is not what you meant.',
              flush=True)
    return dict(dial_hz=int(dial), dial_off_by_hz=off_by,
                power_scale_w=known_scale_w(selection, descriptor=descriptor),
                rfpower=rig.get('levels', {}).get('RFPOWER') or cat(
                    'l', 'RFPOWER', selection=selection, descriptor=descriptor),
                codec_gain=codec_gain, **env)


# A RADIO THAT STOPPED ANSWERING CAT, AND THE ONE WAY BACK FROM IT.
#
# THE DETECTOR IS THE LAUNCHER'S OWN AND THERE IS NO SECOND ONE. kestrel_connect
# reads the dial before it keys anything, and prints this line when the daemon is
# up and the radio behind it answers nothing. Nothing here polls the rig looking
# for the fault: a CAT-polling watchdog was considered and ruled out.
#
# WHAT BRINGS IT BACK IS MAINS. The ATU's RFI is what took the interface down and
# no CAT-side reset reaches it; the plug cycles the rig and the tuner keeps its
# stored matches across the cut. See power.py for why this is a standing
# condition of the station and not something an operator can tune around.
CAT_SILENT = re.compile(r'^RIG NOT ANSWERING: .*$', re.M)

CAT_RETURN_S = 60.0     # a ceiling with slack; CAT has answered inside 15
CAT_POLL_S = 2.0


def cat_fault(directory):
    """The launcher's own words for a radio that stopped answering CAT, or None."""
    log = Path(directory or '.') / 'arm.log'
    if not log.is_file():
        return None
    found = CAT_SILENT.search(log.read_text(encoding='utf-8', errors='replace'))
    return found.group(0).strip() if found else None


def cat_returns(ceiling_s=CAT_RETURN_S, *, descriptor=None):
    """Poll a real dial query until the radio answers one, and say how long that took.

    Not a fixed sleep. The front panel takes 5-10 s to come back and CAT has
    answered inside 15, but a sleep either spends the worst case on every recovery
    or fires early and reads a booting radio as a dead one -- which is exactly the
    fault it is recovering from. What the elapsed figure is for is the trend: a
    rig taking longer to come back every time is a fact nothing else here notices.
    """
    started = time.monotonic()
    while True:
        dial = cat('f', descriptor=descriptor)
        spent = time.monotonic() - started
        if dial and dial.isdigit():
            return int(dial), spent
        if spent >= ceiling_s:
            return None, spent
        time.sleep(CAT_POLL_S)


def recover_cat(say=print, *, descriptor=None):
    """Cycle the rig's mains and wait for a real dial query to answer.

    WHAT MAKES THIS SAFE IS WHERE IT RUNS. The arm this recovers died before it
    keyed anything -- the launcher refused it over the dial read -- so the finals
    are cold when the relay opens. The meter's own refusal in `power.cycle` is a
    second line and not the first: it witnesses a carrier, and a carrier is not
    the same fact as a key.

    Nothing here keys anything and nothing is written to the radio.
    """
    measured = []
    for line in power.cycle():      # said as each step measures, not collected and dumped
        measured.append(line)
        say(line)
    dial, spent = cat_returns(descriptor=descriptor)
    return dict(power=measured, dial_hz=dial, cat_back_s=round(spent, 1),
                recovered=dial is not None)


@contextmanager
def winlink_password(named=None):
    """Put a credential where the launcher will find it, for one arm, and no longer.

    `onair.sh` turns `--mail-password-file` into WINLINK_PASSWORD before any verb
    reads it, so the environment is the one route that is always open and the one
    that keeps the secret out of argv and out of every transcript that quotes the
    line. A password the operator named on the command line is already on the
    line; everything else arrives here.

    An unattended run with no credential anywhere is refused before the rig is
    opened, rather than at the mail stage with the slot half spent.

    The source is printed and yielded, never the password: a stale one is otherwise
    found out only when the gateway refuses the login.
    """
    if not named and os.environ.get('WINLINK_PASSWORD'):
        source = 'typed' if os.environ.get(station_config.PASSWORD_TYPED_ENV) else 'from WINLINK_PASSWORD'
        print(f'Winlink password: {source}', flush=True)
        yield source
        return
    path = named or station_config.password_file()
    resolved = None
    if path:
        resolved = Path(path).expanduser().read_text().strip()
        if not resolved:
            raise ValueError(f'Winlink password file {path} is empty; nothing was opened.')
        source = f'from {path}' + ('' if named or not os.environ.get('WINLINK_PASSWORD_FILE') else ' (WINLINK_PASSWORD_FILE)')
        print(f'Winlink password: {source}', flush=True)
        if named:
            yield source
            return
    if resolved is None:
        if not sys.stdin.isatty():
            raise RuntimeError(
                'No Winlink credential: put it in ~/.winlink-pw, pass '
                '--mail-password-file PATH, or export WINLINK_PASSWORD. Nothing was opened. A run with no terminal cannot '
                'be asked for one.')
        resolved = getpass.getpass('Winlink password (hidden, this arm only): ').strip()
        if not resolved:
            raise ValueError('No Winlink password entered; nothing was opened.')
        source = 'typed'
    os.environ['WINLINK_PASSWORD'] = resolved
    del resolved
    try:
        yield source
    finally:
        os.environ.pop('WINLINK_PASSWORD', None)


def launcher_clear(fd):
    """`fd` moved to 64 or above. onair.sh keeps 6-9 and 14-16 for itself, so an end
    the launcher passes on to its modem from there arrives closed or replaced."""
    if os.name == 'nt':
        return fd
    import fcntl
    high = fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 64)
    os.close(fd)
    return high


def attached_control(plan, sender=None, *, report=print):
    from hfmodem.core.recording import resolve_recording, ChildControlSender, ChildControlReceiver
    env = dict(os.environ, **plan.get('env', {}))
    resolved = resolve_recording(environ=env)
    readfd, writefd = os.pipe()
    if sender is None:
        sender = ChildControlSender(writefd, report=report)
        source, destination = os.pipe()
        destination = launcher_clear(destination)
        outgoing = (*control_fds(plan.get('env', {})), destination)
        plan.setdefault('env', {})['HFMODEM_RECORDING_CONTROL_OUT_FDS'] = ','.join(map(str, outgoing))
        receiver = ChildControlReceiver(sender, source)
        pause = threading.Event()
        def relay():
            try:
                while not receiver._closed:
                    receiver.drain()
                    if not receiver._closed:
                        pause.wait(.02)
            finally:
                receiver._finish()
                os.close(source)
        threading.Thread(target=relay, name='witness-controls', daemon=True).start()
    else:
        sender.replace(writefd, anchors={})
    env.pop('HFMODEM_RECORDING_CONTROL_OUT_FDS', None)
    env.update(HFMODEM_RECORDING=resolved.policy, HFMODEM_RECORDING_CONTROL_FD=str(readfd))
    return env, readfd, sender


def close_attached_controls(plan):
    from hfmodem.core.recording import control_fds
    for fd in control_fds(plan.get('env', {})):
        try:
            os.close(fd)
        except OSError:
            pass
    plan.get('env', {}).pop('HFMODEM_RECORDING_CONTROL_OUT_FDS', None)


def tap_device(plan):
    """`(converter, None)` for the plan's rig, or `(None, why there is none)`."""
    selection = selection_for_plan(plan)
    device = os.environ.get('HFMODEM_TAP_DEVICE')
    if not device and not (plan['adjustments'].get('prepare_radio') or os.environ.get('HFMODEM_OPERATOR_INSTALLED')):
        device = TAP_DEVICE
    if selection.RIG_PROFILE.get('tx_witness') != 'tap':
        return None, f'no tap converter is configured for the {selection.RIG_NAME}'
    if not device:
        return None, 'HFMODEM_TAP_DEVICE names no converter'
    return device, None


def start_tap(plan, directory, *, writer=None, say=None, spawned=None, stop=None, channel=None, descriptor=None):
    """The rig's own monitor and the receive audio, on a converter the arm never mutes.

    `stream.wav` is the data jack and it is muted while we key; the tap is the only
    recording that holds both sides of a cycle, and the only one that can answer
    "the peer was audible but we did not read it" after the fact. It records on
    every arm because the question is never known in advance.
    """
    say = say or (lambda line: print(line, flush=True))
    from hfmodem.core.recording import resolve_recording
    if resolve_recording(environ=dict(os.environ, **plan.get('env', {}))).policy == 'off':
        say('  recording off: no attached recorder')
        return None
    if selection_for_plan(plan).RIG_PROFILE.get('tx_witness') == 'receive':
        say('  TX witness: the receive lane (codec-internal monitor)')
        return None
    device, absent = tap_device(plan)
    if absent:
        say(f'  NO TAP: {absent}. The arm goes on.')
        return None
    log = directory / 'tap.log'
    ownership = writer.reserve('tap.log') if writer else None
    extra = (['--capture-id', plan['capture_id'], '--capture-root', str(directory),
              '--capture-role', 'tap'] if writer else [])
    child_env, readfd, controls = channel or attached_control(plan)
    from hfmodem.core.recording import control_launch
    child_env, passed = control_launch(child_env, read=readfd)
    admission = claim.inherited(descriptor, launch=True)
    process = None
    admitted = False
    try:
        with (ownership.open() if ownership else log.open('w')) as output:
            launched = claim.spawn(descriptor,
                [str(VENV), str(TXWITNESS), 'record', str(plan['adjustments']['witness_seconds']),
                 str(directory / 'tap.wav'), '--device', device, *extra],
                role='python', env=child_env, **passed, stdout=output, stderr=subprocess.STDOUT)
            process = launched.process
            if launched.child is not None:
                launched.child.close()
        process._recording_control = controls
        coexist.event("tool_spawn", child_pid=process.pid,
                      child_started=claim.process_started(process.pid), operation="tap")
        if spawned:
            spawned(process)
        pause = stop.wait if stop else time.sleep
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if 'CLAIM ADMITTED' in log.read_text(errors='replace').splitlines():
                admitted = True
                say(f'  tap recording, pid {process.pid} -> {directory / "tap.wav"}')
                return process
            if process.poll() is not None:
                say(f'  NO TAP: {log} says why. The arm goes on.')
                return None
            if pause(0.5):
                break
        say(f'  NO TAP: CLAIM NOT ADMITTED; {log} says why. The arm goes on.')
        return None
    finally:
        if channel is None:
            os.close(readfd)
        try:
            if process is not None and not admitted and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
        finally:
            admission.failed()


def station_grid(plan):
    """`[station] grid` from the file the plan names, or an empty string."""
    path = plan.get('env', {}).get(station_config.STATION_ENV) or os.environ.get(station_config.STATION_ENV)
    try:
        return station_config.load(path).station.grid if path else ''
    except (OSError, ValueError):
        return ''


#: Miles from us a witness is sought in, by band. Inside 500 mi a 40 m or 20 m Kiwi
#: can sit in our skip zone, and its silence cannot tell a weak signal from a skipped
#: one (AUDIT-1023-TX). 80 m keeps the witness's near default.
WITNESS_MI = {40: (500, 1000), 20: (500, 1000)}


def band_m_of(plan):
    return plan.get('band_m') or {3: 80, 7: 40, 14: 20}.get(int((plan.get('dial_hz') or 0) // 1_000_000))


def place_kiwi(plan, directory, *, writer=None, say=None, spawned=None, stop=None, stem='witness', control=None, channel=None):
    """A witness that is not recording before key-down is a null [witness-must-be-placed-before-the-arm].

    `spawned` is handed the process the moment it exists, and a set `stop` ends the
    wait for readiness at once, for a caller that may be torn down mid-hunt; both
    recorders take them. `stem` names its recording and log."""
    say = say or (lambda line: print(line, flush=True))
    from hfmodem.core.recording import resolve_recording
    if resolve_recording(environ=dict(os.environ, **plan.get('env', {}))).policy == 'off':
        say('  recording off: no attached recorder')
        return None
    from .operator import witness_inventory
    inventory = witness_inventory()
    if not inventory.is_file():
        say(f'  NO WITNESS: configure witness_candidates ({inventory}).')
        return None
    grid = station_grid(plan)
    say(f'  witness placed from the station grid {grid}' if grid
        else '  witness placed without a station grid; set [station] grid to place it by distance')
    band_m = band_m_of(plan)
    witness_near = plan['adjustments'].get('witness_near', 'us')
    window = WITNESS_MI.get(band_m)
    if window and witness_near == 'us':
        say(f'  witness sought {window[0]}-{window[1]} mi out on {band_m} m, beyond the skip zone')
    log = directory / f'{stem}.log'
    ownership = writer.reserve(log.name) if writer else None
    extra = (['--capture-id', plan['capture_id'], '--capture-root', str(directory),
              '--capture-role', 'console-witness'] if writer else [])
    from .claim import spawn
    child_env, readfd, controls = channel or attached_control(plan, control)
    from hfmodem.core.recording import control_launch
    child_env, passed = control_launch(child_env, read=readfd)
    try:
        with (ownership.open() if ownership else log.open('w')) as output:
            process = spawn(None,
                [str(VENV), str(KIWI), '--dial', f'{plan["dial_hz"] / 1000:.3f}',
                 '--seconds', str(plan['adjustments']['witness_seconds']),
                 '--witness-near', witness_near,
                 '--out', str(directory / f'{stem}.wav'),
                 '--candidates', str(inventory), '--grid', grid,
                 *(['--peer', plan['call']] if plan['call'] else []),
                 *(['--prefer', plan['adjustments']['kiwi']] if plan['adjustments']['kiwi'] else []),
                 *(['--near', str(window[0]), '--far', str(window[1])] if window else []),
                 *extra],
                role='recorder', env=child_env, **passed,
                stdout=output, stderr=subprocess.STDOUT)
    finally:
        if channel is None:
            os.close(readfd)
    process._recording_control = controls
    if spawned:
        spawned(process)
    pause = stop.wait if stop else time.sleep
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if placed := re.search(r'^WITNESS PLACED.*$', log.read_text(errors='replace'), re.M):
            where = re.search(r': (\S+), (\d+ mi) from us', placed.group())
            say(f'  witness placed{f" at {where[1]}, {where[2]} from us" if where else ""}, '
                f'pid {process.pid} -> {directory / f"{stem}.wav"}')
            return process
        if process.poll() is not None:
            say(f'  NO WITNESS: {log} says why. The arm goes on.')
            return None
        if pause(1.0):
            return process
    say(f'  witness still hunting a receiver after 120s; going anyway ({log}).')
    return process
