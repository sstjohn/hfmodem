# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""CALL A HOST: build one arm, fly it, tail it, and write down what it did.

An arm is a plan before it is a flight. The plan is the whole launcher line, the
environment it runs in, the peer and the preset, the runtime digest and git HEAD;
a dry run prints it and opens nothing. A flight adds the lock, the rig readback,
the tap, the witness, the transcript and the verdict, and writes the lot to
`provenance.json` at the start and again at teardown. It also asks the arm's own
interpreter what it loaded, twice, because the digest above is a statement about
files and `residency` is the statement about imports.

Three things can stop a flight and none is a judgement about operating: the arm
lock, a dial that will not read, and `--qualify` against a snapshot this arm
would not have flown. Everything else is reported.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from copy import copy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import argparse
import io
import json
import os
from pathlib import Path
import re
import queue
import shlex
import subprocess
import sys
import time
import traceback
import wave

from hfmodem.core import goodbye, rfgain as receiver, rxwidth
from hfmodem.core.recording import control_launch
from hfmodem.core.session_transcript import SessionTranscript, ENVIRONMENT
from hfmodem.core.contactlog import atomic_json
from hfmodem.core.contact_end import REPORT_HINT, ended_badly
from hfmodem.core.launcher_args import MAIL_VALUES, mail_words
from hfmodem.winlink import MAIL_CAP_S

from . import rfgain, operator, claim, cleanup, logbook, mail, mailsystem, modes, residency, roster, station, view

PACKAGE = station.ROOT / 'packages/hfmodem'
STAGING = Path(os.environ['HFMODEM_SOURCE_BASELINE']) if os.environ.get('HFMODEM_SOURCE_BASELINE') else None

# A recorder ends with its arm. This bounds one whose arm is gone, so it allows
# the longest mail call with a pounce, the connect and the close around it.
WITNESS_SECONDS = MAIL_CAP_S + 1200
# The old console stopped the tap the instant the arm exited and lost ~15 s of a
# peer the operator could still hear after teardown. The recorder closes its own
# wav, so the tail costs nothing but the wait.
TAP_TAIL_S = 30.0
# How long a hand-stopped launcher is given to finish unwinding. The mail
# transcript, stream.wav and every rx window are written on that path and nowhere
# else, so this is the difference between an interrupted arm and a lost one.
INTERRUPT_GRACE_S = 45.0
DOWN_TIMEOUT_S = 120.0
#: The calls a Ctrl-C closes the link of.
CLOSED_BY_INTERRUPT = ('ardop', 'rpr', 'vara', 'mercury', 'data2g', 'aether', 'ion', 'ohf2800', 'modem73', 'sabir')


class AdmissionTimeout(TimeoutError):
    pass


def source_evidence():
    """Hash shipped runtime files; an explicitly supplied baseline is optional."""
    files = [p for parent in ('hfmodem', 'hfhost', 'creance')
             for p in (station.ROOT / 'packages' / parent).rglob('*')
             if p.is_file() and p.suffix in ('.py', '.c', '.h', '.npz', '.npy', '.i32', '.json', '.z')
             and '__pycache__' not in p.parts and 'tests' not in p.parts]
    files += [p for parent in ('consolelib', 'logbook_view', 'desk')
              for p in (station.ROOT / 'tools' / parent).rglob('*')
              if p.is_file() and (p.suffix in ('.py', '.sh', '.mjs', '.js', '.json') or p.name == 'console')
              and '__pycache__' not in p.parts and not p.name.startswith('test_')]
    files += [station.ROOT / 'tools' / name for name in (
        'console', 'console.py', 'onair.sh', 'onair.py', 'launcher_transcript.py', 'capture_identity.py', 'ardop_call.py', 'rpr_mail.py',
        'kestrel_connect.py', 'kiwi_witness.py', 'txwitness.py', 'codec_gain.py',
        'lib/ports.sh', 'lib/rig.sh', 'lib/attempts.sh', 'lib/launcher_args.sh')
        if (station.ROOT / 'tools' / name).is_file()]
    actual = {p.relative_to(station.ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(files)}
    if os.environ.get('HFMODEM_OPERATOR_INSTALLED') == '1':
        import importlib
        for package in ('hfmodem', 'hfhost', 'creance'):
            location = Path(importlib.import_module(package).__file__).parent
            for path in location.rglob('*'):
                if (path.is_file() and path.suffix in ('.py', '.c', '.h', '.npz', '.z')
                        and 'tests' not in path.parts and '__pycache__' not in path.parts
                        and '_operator' not in path.parts):
                    actual[f'packages/{package}/{package}/' + path.relative_to(location).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    digest = hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
    result = dict(working_tree_sha256=digest, runtime_files=len(actual), baseline_available=False,
                  v32_staging_sha256=None, is_v32_staging=False, missing=[], differs_from_v32_staging=[])
    if STAGING is not None:
        staged = roster.read_json(STAGING)
        baseline_files = staged['files']
        compared = {name: hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest()
                    for name in baseline_files if (PACKAGE / name).is_file()}
        result.update(baseline_available=True, v32_staging_sha256=staged['source_set_sha256'],
                      is_v32_staging=compared == baseline_files,
                      missing=sorted(set(baseline_files) - set(compared)),
                      differs_from_v32_staging=sorted(name for name, sha in compared.items()
                                                    if sha != baseline_files[name]))
    return result


def git_head():
    try:
        head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=station.ROOT, timeout=10,
                              capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain'], cwd=station.ROOT, timeout=20,
                               capture_output=True, text=True, check=True).stdout
        return dict(head=head, dirty=bool(dirty.strip()))
    except (OSError, subprocess.SubprocessError):
        return dict(head='unknown', dirty=None)


def arm_name(mode, peer, level, fly_mode, now):
    stamp = now.strftime('%Y%m%dT%H%M%SZ')
    return f'{mode.name}-{level["name"]}-{peer["id"].lower()}-{fly_mode}-{stamp}'


def passthrough(args):
    """The operator's own words for the launcher, in the order they were named.

    Checked against nothing on purpose: the console cannot know which flag the
    modem grew this hour, and a whitelist here is what turns a flyable arm into a
    hand-pasted launcher line. A word the modem will not read is refused by the
    modem, in its own words, and `onair.sh` already tells that apart from a band
    result. Each occurrence is split as a shell would, so a flag and its value go
    in together.
    """
    return [word for said in args.modem_arg for word in shlex.split(said)]


def passthrough_note(plan):
    """What a non-standard arm says about itself, printed and written down alike."""
    said = plan['adjustments']['passthrough']
    return (f'  passthrough: {shlex.join(said)} -- appended unchecked to the launcher line.') if said else ''


def held_power(mode, level, power, clamp_w):
    """The preset and the arm's `--power`, each held to the station clamp with a warning.

    `--power` replaces the preset's phase watts for the arm: the console sets it once
    at the start and the launcher is given no phase levels to move it off.
    """
    from hfmodem.core.config import clamp_power
    if power is not None:
        power, warning = clamp_power(power, clamp_w, '--power')
        held = dict(level, **dict.fromkeys(mode.phases))
    else:
        held, warnings = dict(level), []
        for phase in mode.phases:
            if level[phase] is not None:
                held[phase], said = clamp_power(level[phase], clamp_w, f'preset {level["name"]} {phase}')
                warnings.append(said)
        warning = '\n'.join(filter(None, warnings))
    if warning:
        print(warning, flush=True)
    return held, power


def plan(mode, args, now):
    """The whole arm, decided before anything opens. Nothing here touches hardware."""
    if mode.name == 'pactor':
        args = copy(args)
    if args.pounce < 0 or (args.pounce == 0 and not args.sense and not args.force):
        raise ValueError('--pounce takes a positive number of seconds to wait.')
    if args.kiwi and not args.witness:
        raise ValueError('--kiwi names a receiver to place and --no-witness places none.')
    from hfmodem.core import config
    extra = passthrough(args)
    for field in ('recording', 'record'):
        if getattr(args, field, None) is not None:
            extra += ['--' + field, str(getattr(args, field))]
    if getattr(args, 'no_record', False):
        extra += ['--no-record']
    controls = [group[0] for group in mail_words(extra)]
    requested = None
    for i, word in enumerate(controls):
        if word in ('--rig', '--radio') and i + 1 < len(controls):
            requested = controls[i + 1]
        elif word.startswith(('--rig=', '--radio=')):
            requested = word.split('=', 1)[1]
    selection = station.resolve_selection(requested)
    station.warn_receive_only(selection)
    selected_name = selection.RIG_NAME
    selected_cfg = selection._STATION_CONFIG
    from hfmodem.core.recording import add_recording_argument, resolve_recording
    recording_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add_recording_argument(recording_parser)
    recording_parser.add_argument('--record')
    recording_parser.add_argument('--no-record', action='store_true')
    recording_args, _ = recording_parser.parse_known_args(controls)
    recording_env = dict(os.environ)
    recording = resolve_recording(recording_args.recording, config=selected_cfg,
        record=recording_args.record, no_record=recording_args.no_record, environ=recording_env)
    args.selected_rig = selected_name
    args.selected_profile = selection.RIG_PROFILE
    args.selected_audio = (selected_cfg.audio if selected_cfg and
                           selected_cfg.selected_rig == selected_name else None)
    if selected_cfg or selected_name != 'ft891':
        for field in ('tx_drive', 'p1_drive', 'amplitude'):
            flag = '--' + field.replace('_', '-')
            for i, word in enumerate(controls):
                if word == flag and i + 1 < len(controls):
                    setattr(args, field, float(controls[i + 1]))
                elif word.startswith(flag + '='):
                    setattr(args, field, float(word.split('=', 1)[1]))
    retry = getattr(args, 'retry', None)
    try:
        peer = roster.peer_for(mode, args.peer, args.band, args)
    except ValueError:
        if args.send != mail.AGAIN or args.mail == 'rp':
            raise
        retry = retry or mail.unfinished()
        if retry['p2p'] and args.peer.upper() not in (retry['p2p'], retry['peer'].get('id', '').upper()):
            raise ValueError(f'This message is for {retry["p2p"]}.') from None
        if not (retry['p2p'] and retry['mode'] == mode.name and retry['peer'].get('incoming')
                and args.band in (None, retry['peer']['band_m'])):
            raise
        peer = retry['peer']
        if mode.name == 'vara' and args.bw is None:
            args.bw = peer['bw_hz']
    chosen = mailsystem.choose(mode, peer, args)
    args.mail_system = chosen and chosen['system']
    if args.send == mail.AGAIN and args.mail_system == 'wl':
        retry = retry or mail.unfinished()
    generation = None
    if mode.name == 'pactor':
        from . import pactor
        # A fresh roster read loses a campaign's grid origin or a plan's path estimate.
        distance = getattr(args, 'path_km', None)
        if distance is not None and distance >= 0:
            peer = dict(peer)
            peer.pop('distance_mi', None)
            peer.pop('distance_km', None)
            if distance < float('inf'):
                peer['distance_km'] = distance
        generation = pactor.generation(args, peer)
        if generation and generation['by'] != 'operator':
            pactor.fly_as(args, generation)
    level_name = args.level
    if mode.name == 'pactor' and getattr(args, 'p4_mail', False) and level_name == 'current':
        level_name = 'p4-bench'
    level = modes.level_for(mode, level_name)
    fly_mode = 'pounce' if args.pounce else 'force' if args.force else 'sense'
    name = arm_name(mode, peer, level, fly_mode, now)
    if mode.name == 'pactor' and getattr(args, 'p4_link', False) and not getattr(args, 'p4_mail', False):
        name += '-p4-link'
    if mode.name == 'pactor' and pactor.robust_call(args):
        name += '-robust'
    if mode.name == 'pactor' and getattr(args, 'longpath', False):
        name += '-longpath'
    if mode.name == 'pactor' and getattr(args, 'after_connect', 'arq') != 'arq':
        name += f'-{args.after_connect}'
    if mode.name == 'pactor' and getattr(args, 'after_robust', None) not in (None, 'listen'):
        name += f'-then-{args.after_robust}'
    if mode.name == 'pactor' and getattr(args, 'p1_level_digit', 1) != 1:
        name += f'-lvl{args.p1_level_digit}'
    if mode.name == 'pactor' and getattr(args, 'p1_supervisor', None):
        name += f'-sup{len(args.p1_supervisor)}'
    if mode.name == 'pactor' and getattr(args, 'timing_trial', None):
        name += f'-timing-{args.timing_trial.lower()}'
    if mode.name == 'pactor' and getattr(args, 'entry_timing_trial', None):
        name += f'-entry-timing-{args.entry_timing_trial.lower()}'
    if mode.name == 'pactor' and getattr(args, 'p4_mail', False):
        name += '-p4-mail-' + (getattr(args, 'p4_arm', None) or 'replica')
    directory = mode.arms / name
    named_send = args.send
    if mode.name == 'vara' and args.mail_system == 'wl' and args.direction == 'tx' and not named_send:
        named_send = mail.DELIVERY
    profile = dict(bw_hz=args.bw) if mode.name == 'vara' else None
    source, git = source_evidence(), git_head()
    metadata = dict(centre_hz=peer['centre_hz'], dial_hz=peer['dial_hz'],
                    console_argv=getattr(args, 'console_argv', None),
                    source=source, git=git)
    station_file = os.environ.get(config.STATION_ENV)
    if not station_file:
        station_file = str(station.ROOT / 'station.toml')
        config.warn_config(f"{config.STATION_ENV} is not set; using {station_file} "
                           "for the callsign, grid, rig and audio of this arm")
    present = station_file if Path(station_file).is_file() else None
    sid = getattr(args, 'client_sid', '')
    if args.mail_system != 'rp':
        args.client_sid = config.client_sid(sid, path=present)
    identity = None
    if mode.name in modes.KNOWN:
        from hfmodem.core import identification
        identity_env = dict(os.environ)
        if present:
            identity_env[config.STATION_ENV] = present
        effective = identification.options(
            extra, mycall=config.mycall(path=present),
            idcall=getattr(args, 'idcall', None))
        identity = identification.resolve(effective.mycall, effective.idcall, environ=identity_env)
    options = dict(profile=profile, metadata=metadata, station=station_file,
                   sender=identity.digital_call if identity is not None else None)
    post = {}
    if args.mail_system == 'rp':
        post = mailsystem.post_plan(args, mode.name, peer, directory, now, **options)
        send, delivery = None, post.pop('delivery', None)
    else:
        send, delivery = mail.outbound(mode.name, peer, named_send, directory, now, retry=retry, **options)
    if isinstance(named_send, list) and not retry:
        delivery = getattr(args, 'repeat_delivery', None)
    named_mail = []
    outbox = mail.queue_records(send, station_file, named=named_mail) if send and not delivery else []
    if retry and not delivery:
        expected = {row['path']: row['sha256'] for row in retry['rows']}
        if len(outbox + named_mail) != len(send) or any(
                expected.get(row['path']) != row['sha256'] for row in outbox + named_mail):
            raise ValueError('The original mail changed while preparing this call.')

    command = (mode.head(mode, peer, args, name) if mode.head else
               station.launcher_command(mode.launcher, profile=selection.RIG_PROFILE) + [peer['call'], str(peer['centre_hz']),
                '--log', name, '--band', str(peer['band_m'])])
    level, power_w = held_power(mode, level, getattr(args, 'power', None),
                                selected_cfg.rig.power_clamp_w if selected_cfg else None)
    words, adjustments = mode.flags(peer, level, args, directory, send)
    if receiver.enabled(selected_cfg, getattr(args, 'rf_gain', None)):
        adjustments['auto_rf_gain'] = True
    if sid and args.mail_system != 'rp':
        adjustments['client_sid'] = sid
    selected = any((getattr(args, 'check', False), getattr(args, 'fetch', None),
                    getattr(args, 'choose', False)))
    if selected and '--mail-fetch' not in words and '--mail-radiopost' not in words:
        raise ValueError('Receive selection requires a Winlink mail flight.')
    command += words
    if '--mail-fetch' in words:
        command += mail.receive_flags(args)
    if selected_cfg and mode.name == 'pactor':
        level = dict(level, tx_drive=args.tx_drive, p1_drive=args.p1_drive,
                     note='selected station chain; calibration remains advisory')
    if mode.name == 'pactor':
        command_path = ('p2-mail' if getattr(args, 'p2_mail', False) else
                        'p4-bench' if level_name == 'p4-bench' else 'flown')
        command += ['--tx-command-path', command_path]
    if args.witness:
        command += ['--witness']
    if args.force:
        command += ['--force']
    if getattr(args, 'cwid_optional', False):
        command += ['--cwid-optional']
    command += extra

    env = dict(CAT_PORT=selection.CAT_PORT, PTT_PORT=selection.PTT_PORT,
               POUNCE_WAIT=str(args.pounce), WITNESS_MAX_S=str(args.witness_seconds),
               WITNESS_NEAR=getattr(args, 'witness_near', 'us'),
               HFMODEM_STATION=station_file)
    choice = getattr(args, 'rx_width', None)
    if rxwidth.enabled(selected_cfg, choice):
        env[rxwidth.ENV] = adjustments['rx_width'] = 'follow'
        if mode.name == 'ardop':
            env['HFMODEM_ARQ_WIDTH'] = str(getattr(args, 'bw', None) or peer['bw_hz'])
    elif choice:
        env[rxwidth.ENV] = choice
    if send:
        env['HFMODEM_OUTBOX_MIDS'] = ' '.join(row['mid'] for row in outbox)
    if args.kiwi:
        # The launcher's own witness, the one its session aligns and reports on, takes this receiver first.
        env['WITNESS_PREFER'] = args.kiwi
    env['HFMODEM_RECORDING'] = recording.policy
    if identity is not None:
        env['MYCALL'] = identity.digital_call
        env['IDCALL'] = identity.cw_call
        if not os.environ.get(config.STATION_ENV) and not present:
            del env[config.STATION_ENV]
    if selected_name != 'ft891' or requested:
        env['HFMODEM_RIG'] = selected_name
    timing = None
    if mode.name == 'pactor':
        from hfmodem.core.rigs import resolve_tx_timing

        override = None
        selected_rig = None
        for i, word in enumerate(controls):
            if word == '--tx-latency-ms' and i + 1 < len(controls):
                override = float(controls[i + 1])
            elif word.startswith('--tx-latency-ms='):
                override = float(word.split('=', 1)[1])
            elif word == '--rig' and i + 1 < len(controls):
                selected_rig = controls[i + 1]
            elif word.startswith('--rig='):
                selected_rig = word.split('=', 1)[1]
        timing_env = dict(os.environ)
        timing_path = env.get(config.STATION_ENV)
        if timing_path and Path(timing_path).is_file():
            timing_env[config.STATION_ENV] = timing_path
        from hfmodem.shrike.onair import build_parser, p4_timing_plan, _robust_p3_admission
        timing_words = [group[0] for group in mail_words(command[1:])
                        if group[0].split('=', 1)[0] not in MAIL_VALUES]
        resolved = build_parser().parse_known_args(timing_words)[0]
        if resolved.connect == 'longpath':
            adjustments['connect'] = resolved.connect
        if resolved.p4_link or resolved.after_robust == 'p4-robust':
            adjustments['p4_entry'] = True
        try:
            _robust_p3_admission(resolved)
        except SystemExit as exc:
            raise ValueError(str(exc)) from None
        timing = asdict(p4_timing_plan(resolve_tx_timing(override, rig=selected_rig,
            command_path=command_path, environ=timing_env), resolved.p4_answer_residual_ms))
        if resolved.p4_link and resolved.connect == 'longpath':
            from hfmodem.shrike import spec
            from hfmodem.shrike.p4observation import P4Timing
            from hfmodem.shrike.p4probe import answer_offsets
            link = P4Timing(spec.CYCLE_SHORT_LONGPATH_S)
            adjustments['p4_answer_offset'] = answer_offsets(resolved, link)[0]
        elif getattr(args, 'p4_mail', False):
            adjustments['p4_answer_offset'] = resolved.p4_answer_offset
    # `mode` has meant the sense/pounce/force choice in provenance since the first
    # flown arm; the radio mode is the arm name's own prefix.
    owner = getattr(args, 'rf_gain_owner', None)
    run = owner.for_arm(selection, env) if owner and adjustments.get('auto_rf_gain') else None
    return dict(arm=name, directory=str(directory), mode=fly_mode, pounce_s=args.pounce,
                **({'rf_gain_run': run} if run else {}),
                call=peer['call'], band_m=peer['band_m'], centre_hz=peer['centre_hz'],
                **({'mail_system': chosen} if chosen else {}),
                dial_hz=peer['dial_hz'], peer=peer, level=level, delivery=delivery, outbox=outbox, **post,
                **(dict(named_mail=named_mail) if named_mail or send and not delivery and not outbox else {}),
                **(dict(again=mail.retry_notes(retry, mail.send_paths(send)), p2p=retry['p2p']) if retry else {}),
                adjustments=dict(adjustments, power_w=power_w,
                                 witness=args.witness, witness_seconds=args.witness_seconds,
                                 witness_near=getattr(args, 'witness_near', 'us'),
                                 kiwi=args.kiwi, retune=args.retune,
                                 tap_tail_s=args.tap_tail, passthrough=extra,
                                 prepare_radio=getattr(args, 'prepare_radio', False),
                                 **({"drive_sources": args.drive_sources}
                                    if hasattr(args, "drive_sources") else {})),
                codec_gain_working_point=(roster.gain_hint(mode, peer['band_m'], now)
                                          if selected_name == 'ft891' else None),
                source=source, git=git, env=env, command=command, tx_timing_plan=timing,
                console_argv=getattr(args, 'console_argv', None),
                recording=asdict(recording),
                **({'generation': generation} if generation is not None else {}),
                **({'identity': dict(asdict(identity), child_cw_source=(
                    '--idcall' if identification.options(extra, mycall='').idcall is not None
                    else 'IDCALL'))}
                   if identity is not None else {}))


def warn_after_robust_p3(mode, plan):
    if mode.name != 'pactor':
        return
    after = None
    words = [group[0] for group in mail_words(plan['command'])]
    for i, word in enumerate(words):
        if word == '--after-robust' and i + 1 < len(words):
            after = words[i + 1]
        elif word.startswith('--after-robust='):
            after = word.split('=', 1)[1]
    if after == 'p3':
        from hfmodem.shrike.onair import AFTER_ROBUST_P3_WARNING
        print(AFTER_ROBUST_P3_WARNING)


def said_first(mode, plan, indent=''):
    """What this call is, above the command that makes it."""
    for note in plan.get('again', ()):
        print(indent + note, flush=True)
    if mode.name == 'pactor':
        from . import pactor
        print(indent + pactor.choice(plan), flush=True)
        if said := pactor.suggest_longpath(plan):
            print(indent + said, flush=True)
    if chosen := plan.get('mail_system'):
        for line in mailsystem.spelled(plan['peer'], chosen).splitlines():
            print(indent + line, flush=True)
        if chosen['system'] == 'rp':
            for line in mailsystem.post_lines(plan):
                print(indent + line, flush=True)


def spelled(plan):
    line = shlex.join([f'{k}={v}' for k, v in plan['env'].items()
                       if k not in ('HFMODEM_RECORDING_CONTROL_OUT_FDS', rfgain.REQUEST)] + plan['command'])
    if plan.get('recording'):
        line += f'\n  Recording: {plan["recording"]["policy"]} ({plan["recording"]["source"]})'
    if plan['adjustments'].get('p4_mail'):
        adjustment = plan['adjustments']
        timing = plan['tx_timing_plan']
        line += f"\n  P4 arm: {adjustment['p4_arm']}; {adjustment['p4_arm_purpose']}"
        if overrides := adjustment['p4_arm_overrides']:
            line += '\n  Overrides: ' + shlex.join(word for pair in overrides.items() for word in pair if word is not None)
        evidence = timing['p4_answer_residual_evidence']
        if adjustment['p4_default_residual']:
            evidence = 'built-in default'
        elif '--p4-answer-residual-ms' in overrides:
            evidence = evidence.removesuffix('; station: ')
        line += (f"\n  Timing: answer offset {adjustment['p4_answer_offset']:.3f} s; "
                 f"tx latency {timing['tx_latency_ms']:g} ms ({timing['latency_source']}); "
                 f"P4 residual {timing['p4_answer_residual_ms']:g} ms "
                 f"({evidence or 'station setting'}); {timing['chain']}")
    generation = plan.get('generation')
    if generation:
        choice = (f'P{generation["level"]} mail' if generation['level'] is not None else
                  f'P{generation["ceiling"]} ceiling' if generation['ceiling'] is not None else
                  'operator')
        advertised = ('P' + ','.join(map(str, generation['advertised']))
                      if generation['advertised'] is not None else 'unknown')
        line += f'\n  pactor: {choice}; advertises {advertised}'
        if generation['allowed'] is not None:
            line += '; allowed P' + ','.join(map(str, generation['allowed']))
        if generation['warning']:
            line += f'\n  warning: {generation["warning"]}'
    if plan.get('peer', {}).get('warning'):
        line += f'\n  warning: {plan["peer"]["warning"]}'
    return line


def milestones(mode, text):
    return [name for name, pattern in mode.milestones if pattern.search(text)]


def verdict(mode, directory, code=0):
    if mode.verdict:
        return mode.verdict(mode, directory)
    log = Path(directory) / 'arm.log'
    if not log.is_file():
        return dict(reached=[], line='no transcript')
    text = log.read_text(errors='replace', encoding='utf-8')
    reached = milestones(mode, text)
    said = [line.strip() for line in text.splitlines() if line.startswith('verdict:')]
    line = said[-1][len('verdict:'):].strip() if said else unsaid(reached)
    if code and not said and 'keyed' not in reached:
        line += f' ({refusal(text) or f"the modem exited {code}"})'
    return dict(reached=reached, line=line)


_FAULT = re.compile(r'\b(?:error|usage):|^[\w.]*(?:Error|Exception)\b|^!! ', re.I)


def faults(directory, code):
    """The last error lines of arm.log when the launcher failed, for the operator
    who otherwise sees only its exit code."""
    log = Path(directory) / 'arm.log'
    if not code or not log.is_file():
        return []
    found = [line.strip() for line in log.read_text(errors='replace', encoding='utf-8').splitlines()
             if _FAULT.search(line.strip())]
    return list(dict.fromkeys(found[-3:]))


#: A gateway's word that the password is wrong. `Login failed - no response to challenge` is not:
#: that gateway did not read our answer. A `;PM:` line quotes a waiting message's subject.
_LOGIN_REFUSED = re.compile(r'\bmail: peer said: (?:(?:\*\*\* .*)?login failed(?! - no response)|invalid login challenge response)', re.I)


def login_refused(directory):
    log = Path(directory) / 'arm.log'
    return log.is_file() and bool(_LOGIN_REFUSED.search(log.read_text(errors='replace', encoding='utf-8')))


def recover_results(directory, sink, screen):
    """A hard stop can leave the exchange in the log without its final result lines."""
    from logbook_view import link
    text = link.ANSI.sub('', (directory / 'arm.log').read_text(encoding='utf-8', errors='replace'))
    results = re.findall(r'^  result: .*$', text, re.M)
    if screen.results is not None and os.environ.get('ONAIR_VIEW') != 'full':
        for line in results:
            if line + '\n' not in screen.results:
                screen.results.append(line + '\n')
    moved = link.mail(text)
    offered = dict.fromkeys(m[2] for m in link.B2F.finditer(text) if m[1] == 'we' and m[2])
    moved['delivery unconfirmed for'] = [mid for mid in offered if mid not in moved['sent']]
    for way, mids in moved.items():
        for mid in mids:
            if not any(f'({mid})' in line or line.endswith(' ' + mid) for line in results):
                tell(f'  result: {way} {mid}', sink, screen)


def contact_failed(directory):
    """Whether this arm reached a station and its recording says the contact went wrong."""
    try:
        recording = json.loads((Path(directory) / 'provenance.json').read_text(encoding='utf-8')).get('recording') or {}
    except (OSError, ValueError):
        return False
    return bool(recording.get('id')) and ended_badly(recording.get('reason'))


# A modem from before 2026-12-08 refuses the call phase this console sends on
# every PACTOR arm, with advice about the arm that does not apply.
_PREDATES_CALL_PHASE = '--p1-setup-phase call runs on PACTOR-1-only and P4-entry arms'


def refusal(text):
    """The last warning the modem printed after the argv it was launched with, which
    is where an argument it would not take is said."""
    _, _, after = text.rpartition('\n  argv: ')
    warned = [line[2:].strip() for line in after.splitlines()[1:] if line.startswith('!! ')]
    if warned and warned[-1].startswith(_PREDATES_CALL_PHASE):
        return ('the console and modem versions differ: this modem predates the '
                'call phase the console sends; update the modem with the console')
    return warned[-1] if warned else None


def unsaid(reached):
    """The closing line for a transcript that printed no verdict of its own. Our own
    sense and keying are not an answer, and an arm that never keyed was not flown."""
    if set(reached) - {'cleared', 'keyed'}:
        return 'answered, no verdict line'
    if 'keyed' in reached:
        return 'nothing answered'
    return 'not keyed; nothing was transmitted'


def ready(mode, plan):
    """What a mode must have in place before its launcher starts, and only then.

    Check the local RadioPost account or put the Winlink password in the
    environment of one arm. Neither belongs in the saved plan.
    """
    if plan.get('mail_system', {}).get('system') == 'rp':
        if not mailsystem.has_account():
            raise ValueError(mailsystem.NO_ACCOUNT)
        if mode.name == 'ardop':
            roster.burst_known()
        return nullcontext()
    return mode.ready(mode, plan) if mode.ready else nullcontext()


def qualified(mode, plan, named):
    """The residency this arm flies, refused before the rig is claimed if it must be.

    A named snapshot is flown as well as checked: it goes on the arm's PYTHONPATH,
    which is where the editable install's appended finder loses to it, and the
    probe then reads back what that actually resolved. Naming one and importing
    another is the failure this exists to make impossible, so the console does not
    leave the two to be spelled separately.
    """
    if named:
        manifest = roster.read_json(Path(named))
        root = residency.snapshot_root(manifest, named)
        plan = dict(plan, qualify=str(named),
                    env=dict(plan['env'], PYTHONPATH=str(root)))
    found = residency.evidence(mode, plan, named)
    if named and found['refusal']:
        raise RuntimeError(f'--qualify named {Path(named).name} and this arm is not it: '
                           + found['refusal'] + '. Nothing was claimed and nothing keyed.')
    if named and plan.get('identity'):
        from hfmodem.core.identification import CallIdentity
        identity = plan['identity']
        separate = CallIdentity(identity['digital_call'], identity['cw_call'],
                                identity['source']).separate
        if separate and 'hfmodem.core.identification' not in (found['modules'] or {}):
            raise RuntimeError('--qualify snapshot lacks separate CW identity support: '
                               'its modem did not import hfmodem.core.identification. '
                               'Nothing was claimed and nothing keyed.')
    return plan, found


def cleanup_result(text, code):
    lines = [line.strip() for line in text.splitlines()]
    line = next((line for line in reversed(lines) if line.startswith('PTT LINE ')), None)
    cat = next((line for line in reversed(lines) if line.startswith('CAT ')), None)
    # With no line, or one that gave no reading, `down` reads the radio's TX state over CAT.
    confirmed = line in ('PTT LINE low', 'PTT LINE vox') or (
        (line in (None, 'PTT LINE none') or line.startswith('PTT LINE unreadable')) and cat == 'CAT ok')
    failed = any('NOT CONFIRMED' in line or line == 'CAT failed' for line in lines)
    return dict(complete=code == 0 and 'CLEANUP COMPLETE' in lines and confirmed and not failed,
                line=line, returncode=code)


def start_output(launcher, *, bounded=None):
    from hfmodem.core.pipeio import Reader
    if not hasattr(launcher, '_output_reader'):
        launcher._output_started = time.monotonic()
        launcher._output_reader = Reader(launcher.stdout, bounded=bounded, lines=True)
    return launcher._output_reader


def spawn_launcher(descriptor, argv, **options):
    if os.name != 'nt':
        process = claim.spawn(descriptor, argv, role='python', stdout=subprocess.PIPE,
                              text=True, **options)
        start_output(process)
        return process
    from hfmodem.core import winproc, winclaim
    reader, writer = winproc.pipe_pair()
    fd = winclaim._crt(writer, os.O_WRONLY | os.O_BINARY)
    try:
        process = claim.spawn(descriptor, argv, role='python', stdout=fd, **options)
    except BaseException:
        reader.close()
        raise
    finally:
        winclaim.forget(fd)
        os.close(fd)
    start_output(process, bounded=reader)
    return process


def pump(launcher, sink, screen, *, deadline=None, ended=None):
    reader = start_output(launcher)
    admission = getattr(launcher, '_claim_admission', None)
    admission_deadline = getattr(launcher, '_admission_deadline',
                                 launcher._output_started + claim.ADMISSION_TIMEOUT_S)
    exited_at = getattr(launcher, '_output_exited_at', None)

    def admitting():
        return exited_at is None and admission is not None and admission.fd is not None

    def expire(now):
        if deadline is not None and now >= deadline:
            raise TimeoutError('launcher did not finish unwinding')
        if admitting() and now >= admission_deadline:
            # K0NTS-20 12-16: cat-free hid the witness wait; a refusal must name
            # the last reported stage. No turn-table row governs launcher admission.
            stage = getattr(launcher, '_admission_stage', 'launcher startup')
            raise AdmissionTimeout(f'waiting on {stage} for {claim.ADMISSION_TIMEOUT_S:g} s '
                '(admission timed out; launcher did not acknowledge claim admission)')

    while True:
        now = time.monotonic()
        code = launcher.poll()
        if code is not None and exited_at is None:
            exited_at = launcher._output_exited_at = now
        expire(now)
        if exited_at is not None and (now - exited_at >= 2
                                      or reader.done.is_set() and reader.queue.empty()):
            held = not reader.eof.is_set() and reader.error is None
            closed = reader.close()
            if closed and hasattr(launcher.stdout, 'close'):
                launcher.stdout.close()
            if held or not closed:
                launcher._stream_warning = 'launcher output still held open after exit'
                sink.write(launcher._stream_warning + '\n')
                print('  ' + launcher._stream_warning, flush=True)
            if reader.error is not None:
                raise reader.error
            if admission is not None and admission.fd is not None:
                launcher._admission_warning = (
                    f'CLAIM NOT ADMITTED: launcher exited {code} without acknowledgement')
                tell(launcher._admission_warning, sink, screen)
            return launcher.wait()
        try:
            # A slice never outlasts a deadline: a line landing after it is not read.
            now = time.monotonic()
            limits = [.1]
            if deadline is not None:
                limits.append(deadline - now)
            if admitting():
                limits.append(admission_deadline - now)
            line = reader.queue.get(timeout=max(0, min(limits)))
        except queue.Empty:
            if reader.error is not None:
                raise reader.error
            continue
        # A late wakeup must not let an expired line admit the claim or renew its window.
        expire(time.monotonic())
        if match := re.fullmatch(r'CALL ENDED (-?\d+)\r?\n', line):
            if ended:
                ended(int(match[1]))
                ended = None
            continue
        pending = line.strip().startswith('CLAIM PENDING')
        if pending and admission is not None and admission.fd is not None:
            stage = line.strip().removeprefix('CLAIM PENDING').strip()
            launcher._admission_stage = {'witness': 'witness search',
                'modem': 'modem admission acknowledgement'}.get(stage, stage or 'launcher startup')
            # Progress renews the admission wait only; `deadline` still stands.
            admission_deadline = launcher._admission_deadline = (
                time.monotonic() + claim.ADMISSION_TIMEOUT_S)
        if line.rstrip('\r\n') == 'CLAIM ADMITTED' and admission is not None:
            admission.failed()
        launcher._cleanup_lines = getattr(launcher, '_cleanup_lines', [])
        if (line.strip().startswith(('PTT LINE ', 'CAT '))
                or 'NOT CONFIRMED' in line or line.strip() == 'CLEANUP COMPLETE'):
            launcher._cleanup_lines.append(line)
        sink.write(line)
        if not pending or os.environ.get('ONAIR_VIEW') == 'full':
            put(screen.feed(line), sink, line)


def put(lines, sink, recorded=None):
    """Show LINES. The transcript has RECORDED already, and what the screen makes from it."""
    for shown in lines:
        if shown != recorded and not isinstance(shown, view.OnScreen):
            sink.write(shown)
        with getattr(sink, 'screen_output', nullcontext)():
            sys.stdout.write(shown)
            sys.stdout.flush()


def tell(text, sink, screen):
    """Say TEXT as the arm's own lines are said: all of it in the transcript, and on the
    screen what `view` keeps."""
    for line in (text + '\n').splitlines(keepends=True):
        sink.write(line)
        put(screen.feed(line), sink, line)


def settle(launcher, sink, screen, close_s=0.):
    try:
        return pump(launcher, sink, screen, deadline=time.monotonic() + INTERRUPT_GRACE_S + close_s)
    except (KeyboardInterrupt, TimeoutError):
        return None


def close_output(launcher, sink=None):
    reader = getattr(launcher, '_output_reader', None)
    if reader is None:
        return
    exited = launcher.poll() is not None
    if exited:
        since = getattr(launcher, '_output_exited_at', time.monotonic())
        reader.done.wait(max(0, since + 2 - time.monotonic()))
    closed = reader.close()
    if sink is not None:
        # pump can fail before consuming the queue. Retain the final launcher
        # bytes even on that path, including a non-newline-terminated tail.
        import queue
        while True:
            try:
                sink.write(reader.queue.get_nowait())
            except queue.Empty:
                break
    if closed and hasattr(launcher.stdout, 'close'):
        launcher.stdout.close()
    if exited and (not reader.eof.is_set() and reader.error is None or not closed) and not getattr(launcher, '_stream_warning', None):
        launcher._stream_warning = 'launcher output still held open after exit'
        print('  ' + launcher._stream_warning, flush=True)


def _down_once(descriptor, env, timeout):
    return cleanup.run(descriptor, [sys.executable, '-m', 'hfmodem', 'down'], timeout,
        cwd=station.ROOT, env=dict(os.environ, **(env or {})), start_new_session=True)


def bring_down(directory, descriptor, *, env=None):
    claim.hardware.inherited(descriptor)
    deadline = time.monotonic() + DOWN_TIMEOUT_S
    said, code = '', None
    with claim.uninterrupted():
        while time.monotonic() < deadline:
            try:
                code, output = _down_once(descriptor, env, max(.001, deadline - time.monotonic()))
                said += output
            except (OSError, subprocess.SubprocessError, RuntimeError) as trouble:
                said += f'`hfmodem down` failed: {type(trouble).__name__}: {trouble}\n'
                code = None
                break
            if code != 2:
                break
            time.sleep(min(.1, max(0, deadline - time.monotonic())))
        result = cleanup_result(output if code == 0 else said, code)
        try:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / 'interrupt.log').write_text(said + '\n', encoding='utf-8')
        except OSError as error:
            result['finalization_error'] = f'console finalization failed: {error}'
            print(result['finalization_error'], file=sys.stderr, flush=True)
        return result


def hand_stop(plan, launcher, sink, screen, *, close=None):
    """Stop the arm and read its teardown out.

    `close` is for a call that an interrupt closes the link of: whether to let it,
    or to have the transmitter taken down at once. None for every other arm.
    """
    if not close:
        print('\n  stopping the arm; further interrupts are absorbed during cleanup.', flush=True)
    with claim.uninterrupted():
        # Signal the launcher first so it can unkey and flush its own children;
        # closing stdout early would SIGPIPE away the only teardown evidence.
        child = launcher._claim_child
        admission = getattr(launcher, '_claim_admission', None)
        if close is False:
            child.terminate()
        elif close and (admission is None or admission.fd is None):
            child.ask()
        else:
            child.interrupt()
        code = settle(launcher, sink, screen, goodbye.LONGEST_S if close else 0.)
        if code is None:
            print('  the launcher did not finish unwinding; stream.wav and other '
                  'teardown artifacts may be incomplete.', flush=True)
        claim.end_child(launcher)
    return code


def capture_plan(mode, plan):
    """Allocate/rebind PACTOR evidence before any readiness or rig context."""
    if mode.name != 'pactor':
        return plan, None
    from hfmodem.core import capture_identity

    old = Path(plan['directory'])
    capture = capture_identity.allocate_arm(
        operator.data_root(), transcripts=operator.data_root() / 'working',
        log_label=plan['arm'], native_root=old,
        kind='arm',
        arguments=plan['command'], source={'git': plan.get('git'), 'files': plan.get('source')})
    directory = capture.root('native')
    command = list(plan['command'])
    delivery = plan['delivery']
    if delivery and Path(delivery['path']).is_relative_to(old):
        replacement = str(directory / Path(delivery['path']).relative_to(old))
        command = [replacement if word == delivery['path'] else word for word in command]
        delivery = dict(delivery, path=replacement)
    for row in plan.get('post', []):
        if 'path' in row:
            row['path'] = str(directory / Path(row['path']).name)
    command.extend(['--capture-id', capture.capture_id,
                    '--capture-root', str(capture.root('capture'))])
    return dict(plan, requested_arm=plan['arm'], arm=directory.name, directory=str(directory),
                capture_id=capture.capture_id, capture_root=str(capture.root('capture')),
                transcript=str(capture.root('transcript') / capture.record['transcript']['path']),
                command=command, delivery=delivery), capture


@contextmanager
def _preserve_primary_failure():
    original, trace = sys.exc_info()[1:]
    try:
        yield
    except BaseException:
        if original is not None:
            raise original.with_traceback(trace)
        raise


def fly(mode, plan, qualify=None):
    from .operator import station_file
    from hfmodem.core.config import load
    cfg = load(plan.get('env', {}).get('HFMODEM_STATION') or station_file())
    if not cfg.station.transmit:
        raise ValueError('Station transmit=false; no flight hardware was opened.')
    if plan.get('again'):
        from .outcomes import mail_rows
        mail.retry_paths(dict(rows=mail_rows(plan), p2p=plan['p2p'], delivery=plan['delivery']), plan['call'])
    allocated, capture = capture_plan(mode, plan)
    # Callers retain this plan across normal return and KeyboardInterrupt.
    # Publish the allocated output identity before any arm work can interrupt.
    plan.update(allocated)
    guided = mail.GUIDED.get()
    operation = None
    if plan.get('mail_system'):
        operation = guided if isinstance(guided, view.Operation) else view.Operation()
    state = {'writers': [], 'returned': False, 'results': [], 'operation': operation}
    try:
        result = _fly(mode, plan, qualify, capture=capture, capture_state=state)
        state['returned'] = True
        return result
    finally:
        if capture is not None:
            primary = sys.exc_info()[0] is not None
            trouble = None
            try:
                capture.end()
            except BaseException as error:
                trouble = error
            for writer in state['writers']:
                if not state['returned']:
                    writer._status['failed'] = True
                try:
                    writer.update_status(
                        state='finalized' if state['returned'] else 'partial',
                        written=1 if state['returned'] else 0,
                        partial=0 if state['returned'] else 1,
                        component='native-session')
                except BaseException as error:
                    writer._status['journal_error'] = type(error).__name__
                    if trouble is None:
                        trouble = error
        with _preserve_primary_failure():
            log = Path(plan['directory']) / 'arm.log'
            if operation and log.is_file():
                print(f'Session log: {log}', flush=True)
            remaining = state['results'][state.get('shown', 0):]
            if remaining:
                print(''.join(remaining), end='', flush=True)
            if plan.get('mail_system', {}).get('system') == 'rp':
                batch = mailsystem.post_batch(mailsystem.post_rows(plan))
                if batch and mailsystem.post_again(batch):
                    print('  send again: ' + mail.resend_command(mode.name, plan), flush=True)
            elif not guided and (plan.get('delivery') or plan.get('outbox') or plan.get('named_mail')):
                record = logbook.read_metadata(Path(plan['directory']) / 'provenance.json')
                if operation and not operation.launched and plan.get('outbox') and not record:
                    print(mail.unsent(plan))
                elif record and record.get('ended_utc') and mail.pending(record):
                    if operation and not operation.keyed and not state['results'] and not mail.may_have_arrived(record):
                        print(mail.unsent(record))
                    print('  send again: ' + mail.resend_command(mode.name, record), flush=True)
            mailsystem.warn(mode, plan.get('mail_system'))
            if operation and operation.failure and not guided:
                print(operation.failure, flush=True)
        if capture is not None and trouble is not None and not primary:
            raise trouble


def _fly(mode, plan, qualify=None, *, capture=None, capture_state=None):
    directory = Path(plan['directory'])
    plan, resided = qualified(mode, plan, qualify)
    now = datetime.now(timezone.utc)
    writer = capture.claim('native-metadata') if capture else None
    if writer is not None:
        capture_state['writers'].append(writer)
        writer.update_status(state='ongoing', pending=1, component='native-session')
    provenance = writer.reserve('provenance.json').versions() if writer else None
    transcript_writer = capture.claim('native-transcript') if capture else None
    if transcript_writer is not None:
        capture_state['writers'].append(transcript_writer)
        transcript_writer.update_status(state='ongoing', pending=1, component='native-session')
    transcript = transcript_writer.reserve('arm.log') if transcript_writer else None
    if capture is None:
        directory.mkdir(parents=True)
    with (io.TextIOWrapper(transcript.open(), encoding='utf-8', newline='\n') if transcript
          else (directory / 'arm.log').open('x', encoding='utf-8', newline='\n')) as output:
        sink = SessionTranscript(output)
        path = directory / 'arm.log'
        plan = dict(plan, env=dict(plan['env'], **{ENVIRONMENT: str(path.resolve())}))
        state = capture_state or {}
        screen = view.View(results=state.get('results'), operation=state.get('operation'))
        with view.terminal(mail=bool(screen.operation and not screen.operation.full)), sink.console(path.resolve()):
            try:
                return _fly_session(mode, plan, qualify, directory, resided, now,
                                    writer, provenance, sink, screen, state)
            except KeyboardInterrupt:
                # console.main prints this after fly has restored its streams.
                sink.write('\ninterrupted.\n')
                raise
            except AdmissionTimeout as error:
                # K0NTS-20 12-16: expected admission refusal needs its cause,
                # not a Python traceback. No turn-table row applies.
                sink.write(f'REFUSED: {error}\n')
                raise
            except Exception as error:
                # Keep the outer console's refusal and the underlying failure,
                # without printing a second copy to the operator's terminal.
                sink.write(f'REFUSED: {error}\n')
                traceback.print_exception(error, file=sink)
                raise


def write_record(directory, plan):
    """The call's own record: whole before the launcher starts, and whole again at the end."""
    atomic_json(directory / 'provenance.json', plan, durable=True)


def restore_width(plan, descriptor):
    selection = station.selection_for_plan(plan)
    profile = selection.RIG_PROFILE
    if profile.get('rx_filters'):
        with station.driver_session(selection, descriptor=descriptor) as cat:
            setting = rxwidth.listening(profile)
            if rxwidth.apply(cat, profile, setting, 4.):
                print(f'RX listening width {setting.width} Hz verified')
            else:
                print('RX listening filter not restored')


def recorded_drive(plan):
    """Report at most one recommendation after the final lease closes."""
    from hfmodem.core import tx_monitor
    readings = plan['readings']
    db = readings.get('output_db')
    if db is None or readings.get('tx_target_dbfs') is None:
        return
    deadline = time.monotonic() + tx_monitor.BUDGET_S
    seen = set()
    for folder in (plan.get('directory'), plan.get('capture_root')):
        if not folder:
            continue
        for path in Path(folder).rglob('recording.json'):
            if time.monotonic() >= deadline:
                return
            if path in seen:
                continue
            seen.add(path)
            try:
                line = tx_monitor.recorded(path.parent, readings['tx_target_dbfs'], db,
                                           drive=readings['drive_used'], setting=readings['drive_setting'],
                                           deadline=deadline)
            except (ValueError, OSError, KeyError, TypeError, EOFError, wave.Error):
                continue
            if line and time.monotonic() < deadline:
                print(line, flush=True)
                return


def _summary(name, result):
    line = f'  {name}: {", ".join(result["reached"]) or "no milestone"}'
    if result.get('call_answer') != result['line']:
        line += f' -- {result["line"]}'
    return line


def _fly_session(mode, plan, qualify, directory, resided, now, writer, provenance, sink, screen, state):
    with claim.lease(mode, env=plan.get('env')) as descriptor, ready(mode, plan) as password:
        tap = launcher = admission = gain = None
        code, interrupted = None, False
        operation = screen.operation
        shown = None

        def show_result(status):
            nonlocal shown
            if screen.results:
                put(map(view.OnScreen, screen.results), sink)
                state['shown'] = len(screen.results)
            if not screen.results or not operation or operation.full:
                try:
                    shown = _summary(plan['arm'], verdict(mode, directory, status))
                except Exception:
                    # A partial transcript can still be completed during cleanup.
                    return
                put([view.OnScreen(shown + '\n')], sink)

        plan = dict(plan, started_utc=now.isoformat(), residency=resided)
        if plan.get('delivery') or plan.get('outbox') or plan.get('named_mail'):
            plan['mail_owner'] = dict(pid=os.getpid(), started=claim.hardware.process_started(os.getpid()))
        try:
            said_first(mode, plan)
            mailsystem.warn(mode, plan.get('mail_system'))
            if plan.get('mail_system', {}).get('system') == 'rp' and mailsystem.post_rows(plan):
                with closing(mail.room()) as room:
                    mailsystem.file_post(room, plan)
            note = claim.spacing_note(mode, plan['call'], now)
            if note:
                print(note, flush=True)
            if station.without_cat(station.selection_for_plan(plan)):
                station.confirm_dial(plan)
            if plan['adjustments'].get('prepare_radio'):
                station.prepare_radio(plan, descriptor=descriptor)
            try:
                gain = rfgain.prepare(plan, mode.name, descriptor)
            except rfgain.TROUBLE as error:
                print(f'RF gain left alone ({error}).', flush=True)
            station.hold_power(plan, descriptor=descriptor)
            plan['readings'] = station.check_rig(plan, descriptor=descriptor)
            if gain is not None:
                rfgain.remember(plan)
            station.contact_drive(mode.name, plan)
            if plan['delivery'] and 'native' not in plan['delivery'] and Path(plan['delivery']['path']).parent == directory:
                mail.write(plan['delivery'])
            if provenance is None:
                write_record(directory, plan)
            else:
                provenance.update(plan | {'capture_state': 'ongoing'})
            for line in station.spell_environment(plan['readings'], plan['band_m'],
                    plan['codec_gain_working_point'], selection=station.selection_for_plan(plan)):
                tell(line, sink, screen)
            tell('  the launcher loads ' + residency.label(resided['modules'])
                 + (f' -- {resided["refusal"]}' if resided['refusal'] else ''), sink, screen)
            flown_with = passthrough_note(plan)
            if flown_with:
                tell(flown_with, sink, screen)
            tap = station.start_tap(plan, directory, descriptor=descriptor, writer=writer) if writer else station.start_tap(plan, directory, descriptor=descriptor)
            if tap is not None:
                claim.remember(tap)
            tell(spelled(plan), sink, screen)
            admission = claim.hardware.inherited(descriptor, launch=True)
            with claim.defer_interrupts():
                env, passed = control_launch(dict(os.environ, **plan['env']))
                env['HFMODEM_REPORT_END'] = '1'
                if operation:
                    operation.launched = True
                launcher = spawn_launcher(descriptor, plan['command'], cwd=station.ROOT, env=env,
                                          stderr=subprocess.STDOUT, **passed)
                station.close_attached_controls(plan)
                launcher._claim_admission = admission
            try:
                code = pump(launcher, sink, screen, ended=show_result)
            except KeyboardInterrupt as stop:
                interrupted = True
                close = None
                if mode.name in CLOSED_BY_INTERRUPT and os.name != 'nt':
                    # A page's STOP and a signal from elsewhere have no terminal behind them
                    # to ask a second time from, so they take the transmitter down at once.
                    close = not stop.args and sys.stdin is not None and sys.stdin.isatty()
                code = hand_stop(plan, launcher, sink, screen, close=close)
        except KeyboardInterrupt:
            interrupted = True
            raise
        finally:
            with claim.uninterrupted(), _preserve_primary_failure():
                failures = []
                def finalize(action):
                    try:
                        return action()
                    except Exception as error:
                        failures.append(f'console finalization failed: {type(error).__name__}: {error}')
                try:
                    if launcher is not None:
                        claim.end_child(launcher)
                        close_output(launcher, sink)
                finally:
                    if admission is not None:
                        admission.failed()
                finalize(lambda: put(screen.close(), sink))
                station.close_attached_controls(plan)
                tail = 0 if interrupted or claim.stopped() or sys.exc_info()[0] else plan['adjustments']['tap_tail_s']
                if tap and tap.poll() is None and tail:
                    print(f'  listening to the tap for {tail:g}s. Interrupt to '
                          + ('stop the run.' if claim.noting() else 'end it sooner.'), flush=True)
                    # Only the optional listening tail is interruptible; restore
                    # teardown's signal protection before stopping recorders.
                    try:
                        with claim.interruptible():
                            time.sleep(tail)
                    except KeyboardInterrupt:
                        pass
                if tap and tap.poll() is None:
                    finalize(tap.terminate)
                    finalize(lambda: tap.wait(timeout=60))
                if tap is not None:
                    claim.end_child(tap)
                claim.end_children(allow_cleanup=True)
                inherited = cleanup_result(''.join(getattr(launcher, '_cleanup_lines', [])), code)
                plan['cleanup'] = inherited if inherited['complete'] else bring_down(directory, descriptor, env=plan['env'])
                line = f"  {plan['cleanup']['line'] or 'NO PTT LINE evidence'}\n"
                sink.write(line)
                if launcher is not None or plan['cleanup']['line']:
                    put([line] if interrupted and plan['cleanup']['line'] == 'PTT LINE low' else screen.feed(line), sink, line)
                if launcher is not None and not plan['cleanup']['complete']:
                    print('  cleanup NOT CONFIRMED: look at the radio, and if it is transmitting, stop it there', flush=True)
                    if code == 0:
                        code = 1
                with ThreadPoolExecutor(1) as pool:
                    probe = finalize(lambda: pool.submit(residency.evidence, mode, plan, qualify))
                    try:
                        plan['readings_at_end'] = station.read_environment(descriptor=descriptor, selection=station.selection_for_plan(plan))
                    except Exception as trouble:
                        plan['readings_at_end'] = dict(error=f'{type(trouble).__name__}: {trouble}')
                        failures.append(f'console finalization failed: {trouble}')
                    if launcher is not None and plan['cleanup']['complete'] and 'HFMODEM_ARQ_WIDTH' in plan['env']:
                        finalize(lambda: restore_width(plan, descriptor))
                    if gain is not None:
                        finalize(lambda: rfgain.finish(gain, plan, descriptor))
                    ended = finalize(probe.result) if probe is not None else None
                if ended is not None:
                    plan['residency_at_end'] = dict(ended, same_as_start=ended['modules'] == resided['modules'])
                plan.update(ended_utc=datetime.now(timezone.utc).isoformat(),
                            returncode=code, verdict=verdict(mode, directory, code))
                if getattr(launcher, '_admission_warning', None):
                    plan['verdict']['line'] += '; ' + launcher._admission_warning
                if getattr(launcher, '_stream_warning', None):
                    plan['launcher_stream_unresolved'] = launcher._stream_warning
                if mode.name == 'pactor' and plan.get('adjustments', {}).get('connect') == 'robust':
                    from .pactor import robust_observations
                    plan['adjustments'].update(robust_observations(directory))
                if interrupted:
                    plan['hand_stopped'] = True
                if (interrupted or code) and plan.get('mail_system', {}).get('system') == 'wl':
                    finalize(lambda: recover_results(directory, sink, screen))
                if plan.get('outbox'):
                    moved = []
                    done = finalize(lambda: mail.archive_sent(
                        plan['outbox'], (directory / 'arm.log').read_text(encoding='utf-8', errors='replace'),
                        peer=plan.get('p2p'), moved=moved))
                    if moved or done is not None:
                        plan['sent'] = moved
                if failures:
                    plan['console finalization failed'] = failures
                if provenance is None:
                    finalize(lambda: write_record(directory, plan))
                else:
                    finalize(lambda: provenance.update(plan | {'capture_state': (
                        'finalized' if code is not None and sys.exc_info()[0] is None else 'partial')}))
                if failures:
                    print('\n'.join(failures), file=sys.stderr, flush=True)
                    try:
                        (directory / 'console-finalization.json').write_text(json.dumps({
                            'console finalization failed': failures,
                            'cleanup': plan['cleanup']}, indent=2) + '\n', encoding='utf-8')
                    except OSError:
                        pass
        summary = _summary(plan['arm'], plan['verdict'])
        found = faults(directory, code)
        concise = operation and not operation.full
        print(summary, file=sink if concise or shown == summary else None, flush=True)
        for line in found:
            print('  ' + line, file=sink if concise else None, flush=True)
        if concise:
            operation.keyed |= bool(set(plan['verdict']['reached']) & {'keyed', 'connect', 'greeting', 'mail'})
            if not interrupted and (code or operation.refused) and (operation.detail or not screen.results):
                operation.unkeyed = plan['cleanup']['complete']
                operation.failure = operation.stopped('Mail call', code)
        if password and login_refused(directory):
            print(f'  The gateway refused the Winlink login. The password was {password}.', flush=True)
        if found or contact_failed(directory):
            print('  ' + REPORT_HINT, file=sink if concise and operation.failure else None, flush=True)
        if interrupted:
            raise KeyboardInterrupt
        if plan['cleanup']['complete'] and plan.get('readings'):
            claim.after_release(lambda: recorded_drive(plan))
        return code


def status(mode, limit):
    for record in logbook.records(mode)[:limit]:
        reached = ', '.join(record.get('verdict', {}).get('reached', [])) or 'no milestone'
        print(f'{record["started_utc"][:19]}Z {record["call"]:8} {record["band_m"] or "?":>3} m  '
              f'{record["level"]["name"]:12} {record["mode"]:6}  {reached}')
        print(f'{"":22} {record.get("verdict", {}).get("line", "running")}')
    return 0
