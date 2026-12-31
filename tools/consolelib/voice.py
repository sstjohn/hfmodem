# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Supervised contacts over SSB, FreeDV's RADE V2, NORA V2, PACE V1 or CW."""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import math
import os
import shutil
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from hfmodem.contact.digital_voice import DIGITAL, MODES, net_paths
from hfmodem.station import pskreporter

from . import operator, monitor, claim

HOLDS = SimpleNamespace(name='voice', lock=operator.mode_root('voice') / 'arm.lock',
                        arms=operator.mode_root('voice') / 'sessions')


def parser():
    p = argparse.ArgumentParser(prog='console voice', description=__doc__)
    verbs = p.add_subparsers(dest='action', required=True)
    from hfmodem.station.freedv_reporter import BANDS
    digital = "FreeDV's " + ', '.join(DIGITAL.values())
    peers = verbs.add_parser('peers', help='find stations on FreeDV Reporter or HamDV')
    peers.add_argument('--waveform', type=operator.waveform_name, choices=tuple(DIGITAL), required=True,
                       help=digital)
    peers.add_argument('--station', help='station TOML for distance and bearing')
    peers.add_argument('--band', type=int, metavar='M', choices=[m for _, _, m in BANDS],
                       help='this band only, in metres')
    peers.add_argument('--all', action='store_true', help='include other modes and stations with no mode')
    peers.add_argument('--json', action='store_true', help='print the list as JSON')
    for name in ('fly', 'test', 'monitor', 'levels', 'channel'):
        sub = verbs.add_parser(name, help={'fly': 'supervised RTS-keyed SSB, digital voice or CW',
            'test': 'speakers and microphone, no CAT/PTT', 'monitor': 'receive only',
            'levels': 'render CQ through the TX filter to a WAV',
            'channel': 'offline loaded-word packet experiment, no devices or rig'}[name])
        sub.add_argument('--station', help='station TOML (default HFMODEM_STATION or station.toml)')
        if name == 'fly':
            sub.add_argument('--mic', nargs='?', const='', metavar='NAME',
                             help='Space talks through the default microphone or the one named; list names them')
        if name in ('fly', 'monitor'):
            from hfmodem.core.rfgain import add_choice
            add_choice(sub)
            sub.add_argument('--freedv-reporter', action=argparse.BooleanOptionalAction, default=None,
                             help='publish on FreeDV Reporter for this run (default [freedv_reporter] report)')
            sub.add_argument('--hamdv', action=argparse.BooleanOptionalAction, default=None,
                             help='publish your callsign, grid, dial and digital voice receptions on the public HamDV map')
            pskreporter.add_choice(sub)
            sub.add_argument('--hear', nargs='?', const='', metavar='NAME',
                             help='play clean SSB or decoded digital speech on the default output or the one named')
        if name in ('fly', 'test', 'monitor'):
            from hfmodem.core.recording import add_recording_argument
            add_recording_argument(sub)
        from hfmodem.core.rigs import RIGS
        sub.add_argument('--rig', choices=tuple(RIGS), help="radio type, in place of the station file's")
        sub.add_argument('--dial', type=float, metavar='MHZ', help='radio dial in MHz, e.g. 14.285; fly uses the radio\'s own when omitted')
        sub.add_argument('--input', help='microphone in test mode; rig receive device otherwise')
        sub.add_argument('--output', help='speakers in test mode; rig codec otherwise')
        sub.add_argument('--preview-output', help='local monitor speakers (never the rig output by default)')
        sub.add_argument('--models', metavar='MANIFEST', help='local manifest written by voice_setup.py')
        sub.add_argument('--worker-python', help='isolated speech runtime Python')
        sub.add_argument('--drive', type=float, help='TX peak drive override, 0..1')
        sub.add_argument('--compression', choices=('off', 'soft', 'medium', 'strong'),
                         help='speech compression; soft preserves the existing default')
        sub.add_argument('--phonetics', choices=('nato', 'alternate', 'varied'),
                         help='callsign pronunciation: NATO, niner/sugar, or a random mix')
        sub.add_argument('--voice', help='stock Kokoro voice name (default am_michael)')
        sub.add_argument('--waveform', type=operator.waveform_name, choices=('voice', *DIGITAL, 'cw'), default='voice',
                         help=f"SSB, {digital} or CW. Digital voice listens for all available digital modes")
        sub.add_argument('--cw-wpm', type=float, default=20., help='CW speed in words a minute (default %(default)g)')
        sub.add_argument('--cw-tone', type=float, default=700., metavar='HZ', help='CW audio tone (default %(default)g)')
        sub.add_argument('--log', help='session directory (contains WAVs, scripts and provenance)')
        if name in ('test', 'fly'):
            sub.add_argument('--cq', action='store_true', help='start with an operator-approved CQ draft')
        if name in ('test', 'levels'):
            marking = sub.add_mutually_exclusive_group()
            marking.add_argument('--mark-hfmodem', action='store_true', help='implicit hfmodem mark in every over, voice or CW')
            marking.add_argument('--mark-code', metavar='NNNN', help='implicit four-digit code in every over, preserving leading zeros')
            sub.add_argument('--mark-key-file', help='optional shared 32-byte selection key for the implicit mark')
        if name == 'test':
            sub.add_argument('--watermark', metavar='CODEBOOK', help='experimental hfmodem signature, e.g. hfmodem-v1')
            sub.add_argument('--watermark-key-file', help='optional shared 32-byte raw key; requires --watermark')
            sub.add_argument('--auto', action='store_true', help='automatic simulated QSO through computer speakers only')
            sub.add_argument('--partner', help='preconfirmed simulated partner callsign; otherwise decode it from audio')
            sub.add_argument('--report', default='', help='explicit simulated report to send; omitted by default')
            sub.add_argument('--max-turns', type=int, default=8, help='finish after this many replies (default 8)')
            sub.add_argument('--reply-timeout', type=float, default=30., metavar='S',
                             help='seconds without a reply before --auto signs off (default %(default)g)')
            sub.add_argument('--cq-interval', type=float, default=30., metavar='S',
                             help='seconds of listening between CQs with --auto (default %(default)g)')
        if name == 'fly':
            choice = sub.add_mutually_exclusive_group(required=True)
            choice.add_argument('--execute', action='store_true', help='enable Enter to key each approved over')
            choice.add_argument('--dry-run', action='store_true', help='print the plan; no models/audio/CAT/PTT')
        if name == 'monitor':
            sub.add_argument('--wav', help='decode a recording; never open the rig')
        if name == 'levels':
            sub.add_argument('--wav-out', required=True, help='conditioned 48 kHz CQ WAV destination')
        if name == 'channel':
            data = sub.add_mutually_exclusive_group(required=True)
            data.add_argument('--payload', help='UTF-8 packet payload')
            data.add_argument('--payload-file', help='binary packet payload, at most 255 bytes')
            data.add_argument('--decode-run', help='independently decode recognized speech from a saved offline experiment')
            sub.add_argument('--codebook', default='hfmodem-v1',
                             help='name both ends give the word codebook (default %(default)s)')
            sub.add_argument('--symbol-bits', type=int, choices=(1, 2, 4), default=4,
                             help='bits each sentence carries (default %(default)s)')
            sub.add_argument('--method', choices=('sentence', 'logit'), default='sentence',
                             help='carry the bits in whole sentences or in word choices (default %(default)s)')
            sub.add_argument('--cover', choices=('qso', 'free'), default='qso',
                             help='contact sentences, or free text with --method logit (default %(default)s)')
            sub.add_argument('--topic', choices=('antenna', 'amplifier', 'home', 'weather', 'appointments', 'solar', 'customs'),
                             help='keep every sentence to this topic; otherwise they take turns')
            key = sub.add_mutually_exclusive_group()
            key.add_argument('--key-file', help='shared 32-byte raw selection key; never logged')
            key.add_argument('--new-key-file', help='create a new shared selection key with private file permissions')
            sub.add_argument('--bias', type=float, default=3., help='token probability bias for the logit method')
            sub.add_argument('--temperature', type=float, default=.7,
                             help='variety of the generated text, 0.1 to 2 (default %(default)s)')
            sub.add_argument('--min-words', type=int, default=6,
                             help='codebook words needed to read a symbol with --method logit (default %(default)s)')
            sub.add_argument('--min-fraction', type=float, default=.65,
                             help='share of the evidence that must agree on a symbol (default %(default)s)')
            sub.add_argument('--min-margin', type=int, default=3,
                             help='words by which a symbol must lead the next with --method logit (default %(default)s)')
            sub.add_argument('--max-words', type=int, default=24, help='longest sentence, 8 to 40 words (default %(default)s)')
            sub.add_argument('--attempts', type=int, default=12,
                             help='tries at generating each sentence, 1 to 100 (default %(default)s)')
            sub.add_argument('--repetitions', type=int, default=1,
                             help='times each symbol is sent in a round, 1 to 5 (default %(default)s)')
            sub.add_argument('--rounds', type=int, default=2,
                             help='rounds at most, 1 to 5; each repeats what was not copied (default %(default)s)')
            sub.add_argument('--controls', type=int, default=4,
                             help='unmarked sentences to compare with, 0 to 100 (default %(default)s)')
            sub.add_argument('--noise', type=float, default=0., help='seeded added Gaussian noise RMS')
            sub.add_argument('--seed', type=int, default=1, help='random seed; the same one repeats a run (default %(default)s)')
            sub.add_argument('--text-only', action='store_true', help='model/text experiment; skips TTS and ASR')
    return p


def peers(args):
    from hfmodem.core.config import load
    from hfmodem.station.freedv_reporter import HamDV, Reporter, clipped
    path = Path(args.station or operator.station_file()).expanduser()
    grid = load(path).station.grid if args.station or path.is_file() else ''
    mode = MODES[args.waveform]
    client = (HamDV(mode=mode.spotted) if mode.hamdv else Reporter()).start()
    try:
        if not client.ready.wait(4):
            raise RuntimeError(f'{client.title} did not answer.')
        rows, others = client.roster.peers(args.band, show_all=args.all)
    finally:
        client.close()
    now = datetime.now(timezone.utc)
    if args.json:
        print(json.dumps(dict(other_modes=others, peers=[
            {k: v for k, v in asdict(p).items() if k != 'sid'} | p.details(grid, now) for p in rows])))
        return 0
    width = shutil.get_terminal_size().columns
    print(f'{client.title}  {len(rows)} listed  |  {others} in other or unknown modes')
    previous = None
    for peer in rows:
        if peer.freq != previous:
            previous = peer.freq
            print(f'{previous / 1e6:.6f} MHz' if previous else 'Dial unknown')
            print(('Mode    ' if args.all else '') + '   Call       Miles / brg   Last TX   Version / message')
        prefix = f'{peer.mode or "-":7} ' if args.all else ''
        print(clipped(prefix + peer.line(grid, now, width), width))
    return 0


def settings(args):
    from hfmodem.core.config import load
    cfg = load(args.station or operator.station_file(), rig_name=args.rig)
    overrides = {}
    if getattr(args, 'mic', None) is not None:
        if args.waveform == 'cw':
            raise ValueError('--mic needs SSB or digital voice')
        overrides['mic'] = args.mic
    elif args.action != 'fly' or args.waveform == 'cw':
        overrides['mic'] = None
    args.automatic_drive = args.drive is None and cfg.voice.drive is None
    if args.compression is not None:
        if args.waveform != 'voice':
            raise ValueError('--compression applies to synthesized voice only')
        overrides['compression'] = args.compression
    if args.phonetics is not None:
        if args.waveform == 'cw':
            raise ValueError('--phonetics applies to synthesized voice only')
        overrides['phonetics'] = args.phonetics
    if args.models:
        data = json.loads(Path(args.models).read_text())
        if cfg.voice.language_backend == 'local':
            overrides['language_model'] = data['language']['path']
        if args.waveform != 'cw':
            overrides.update(synthesis_model=data['synthesis']['path'],
                             recognition_model=data['recognition']['path'])
            synth = data['synthesis']
            overrides.update(synthesis_backend=synth.get('backend', 'kokoro'),
                             synthesis_voice=synth.get('voice', cfg.voice.synthesis_voice),
                             synthesis_speaker=synth.get('speaker', 5))
    if args.worker_python:
        overrides['worker_python'] = args.worker_python
    if args.voice:
        if not args.voice.isascii() or not args.voice.replace('_', '').isalnum():
            raise ValueError('--voice is a stock Kokoro voice name, e.g. am_michael')
        overrides['synthesis_voice'] = args.voice
    if args.drive is not None:
        if not math.isfinite(args.drive) or not 0 <= args.drive <= 1:
            raise ValueError('--drive must be finite and between 0 and 1')
        overrides['drive'] = args.drive
    elif args.automatic_drive:
        from hfmodem.core import levels
        drive = cfg.contact_drive() if args.action == 'fly' else None
        overrides['drive'] = levels.TX_DRIVE if drive is None else drive
    return replace(cfg, voice=replace(cfg.voice, **overrides))


def read_key(path):
    data = Path(path).expanduser().read_bytes()
    if len(data) != 32:
        raise ValueError('shared selection key must be exactly 32 raw bytes')
    return data


@contextmanager
def collector_claim(cfg, descriptor):
    claim.hardware.inherited(descriptor)
    yield


def session_power(cat, cfg, scale=None):
    """The watts this session sets: `power_w` held to the clamp, or the clamp itself when
    no power is configured and the rig reads above it. None leaves the rig as it is."""
    from hfmodem.core.config import clamp_power
    from hfmodem.core.rig import RigError
    rig = cfg.rig
    if rig.power_w is not None:
        watts, warning = clamp_power(rig.power_w, rig.power_clamp_w, '[rig] power_w')
        if warning:
            print(warning, flush=True)
        return watts
    if rig.power_clamp_w is None:
        return None
    try:
        from hfmodem.core.cat import RigctldCat, power_scale
        if scale is None:
            scale = power_scale(cfg.resolved_profile, cat.command, saved=rig.max_watts)
        if not scale:
            raise RigError('power scaling unknown')
        found = float(RigctldCat._reading(cat.command('l RFPOWER'), 'Level Value')) * scale
    except (IndexError, ValueError, RigError):
        print(f'warning: RFPOWER did not read, so the {rig.power_clamp_w:g} W station clamp is unchecked',
              flush=True)
        return None
    if found <= rig.power_clamp_w + 0.5:
        return None
    print(f'RFPOWER reads {found:g} W, above the {rig.power_clamp_w:g} W station clamp; '
          f'lowering it to {rig.power_clamp_w:g} W', flush=True)
    return rig.power_clamp_w


def radio(session, dial):
    from hfmodem.core.rig import Cat, Rig
    from hfmodem.core import keying
    from hfmodem.core.regulatory import Control
    from hfmodem.contact.radio import FTDX10_AGC
    cfg = session.cfg
    cat_keying = cfg.rig.ptt.backend == 'cat'
    if cfg.rig.ptt.backend not in ('cat', 'vox') and not cfg.rig.ptt.port:
        raise ValueError('[rig.ptt] port is unset; select the configured rig or set its RTS port.')
    if cfg.selected_rig == 'ftdx10' and cfg.voice.voice_agc not in FTDX10_AGC:
        raise ValueError('FTDX10 voice_agc supports Hamlib 2 (FAST), 3 (SLOW), or 5 (MID).')
    if cat_keying:
        from hfmodem.station.process import cat_driver
        cat = cat_driver(cfg)
        cat.claim_fd = getattr(session, "claim_fd", 9)
        line = cat.keying_line()
    else:
        cat = Cat(cfg.rig.host, cfg.rig.port)
        line = keying.line(cfg)
    session.rig = Rig(model=cfg.selected_rig, cat=cat, ptt=line, profile=cfg.profile,
        control=Control.LOCAL, mycall=cfg.station.mycall, transmit=cfg.station.transmit,
        max_key_s=cfg.rig.max_key_s, voice_max_key_s=cfg.rig.voice_max_key_s,
        tune_max_key_s=cfg.rig.tune_max_key_s)
    cat.open()
    notes = []
    if not session.rig._check_ptt_owner(notes):
        owner = ('the X6100 CAT helper confirms it is the sole keyer for this session'
                 if cfg.rig.cat == 'x6100_pc' else
                 'the CAT helper confirms the configured PTT method for this session' if cat_keying
                 else 'rigctld confirms it leaves RTS keying to this session')
        raise ValueError(f'hfmodem will not key until {owner}: ' + '; '.join(notes))
    # Arming reads the line back low, which only an open one can answer. No proof keying.
    line.open()
    report = session.rig.arm(prove_ptt=False)
    readback = tune_flight(session, dial)
    session.event('rig_ready', report=str(report), notes=notes, readback=readback)


def tune_flight(session, dial):
    from hfmodem.core import dialcheck
    from hfmodem.core.rig import RigError
    from hfmodem.core.cat import RigctldCat
    from hfmodem.core.rigs import RIGS
    from hfmodem.contact.radio import (FTDX10_AGC, FTDX10_ROUTE, Receiver, receive_filter, sideband,
                                      verify, voice_agc, voice_mode)
    cfg, side, cat = session.cfg, sideband(session, dial), session.rig.cat
    profile = RIGS[cfg.selected_rig]
    generic = cfg.selected_rig == 'generic'
    if session.rig.keyed:
        raise RigError('Cannot tune during transmission')

    def ask(line):
        try:
            return cat.command(line)
        except RigError as refused:
            if not generic:
                raise
            print(f'warning: {line.lstrip("L ")} is not set by CAT on this radio; check it by hand ({refused})', flush=True)

    def level(name, wanted):
        def read():
            try:
                return float(RigctldCat._reading(cat.command(f'l {name}'), 'Level Value'))
            except (RigError, ValueError):
                return None
        if read() != wanted:
            ask(f'L {name} {wanted:g}')
            actual = dialcheck.settle(read, lambda value: value == wanted)
            if actual != wanted:
                print(f'warning: check {name} on the radio.', flush=True)

    def vfo():
        try:
            return RigctldCat._field(cat.command('v'), 'VFO')
        except RigError:
            return None

    selected = vfo()
    if cfg.rig.ptt.backend != 'cat' and selected not in ('VFOA', 'Main'):
        ask('\\set_vfo VFOA')
        selected = vfo()
    ready = dict(vfo=selected, dial=session.rig.tune(dial + 1500))
    exchange = dialcheck.raw_exchange(cat)

    def confirm():
        ready['dial'] = dialcheck.hold_station_dial(session.rig, dial) or session.rig.dial()

    if cfg.selected_rig == 'ftdx10':
        code = '8' if side == 'LSB' else 'C'
        ready['MD0'] = dialcheck.raw_mode(exchange, code, confirm)
        route = {'EX' + k: v for k, v in FTDX10_ROUTE.items()}
        route.update(RT='0', XT='0', GT0=FTDX10_AGC[voice_agc(session)])
        ready.update(dialcheck.registers(exchange, [(k, v, v) for k, v in route.items()]))
    else:
        def read():
            try:
                return cat.mode()
            except RigError:
                if not generic:
                    raise

        def write(name, width):
            if cat.set_mode(name, width) is False and not generic:
                raise RigError(f'Radio refused {name}')

        name = voice_mode(cfg, dial, side)
        width = 0 if profile.get('rx_filters') else 3000
        def passes(hz):
            from hfmodem.contact.radio import listening_edges
            from hfmodem.core.rxwidth import Filter
            wave = getattr(session, 'waveform', None)
            return wave and wave.digital and hz and Filter(hz, 0, None).passes(*listening_edges(session))

        actual = dialcheck.mode(name, width, read, write, after=confirm, accepts=passes)
        ready['mode'] = actual.raw_response if actual else ''
        level('AGC', voice_agc(session))
    if profile.get('rx_filters'):
        ready['filter'] = receive_filter(session, exchange, profile)
    if cfg.rig.power_w is not None or cfg.rig.power_clamp_w is not None:
        from hfmodem.core.cat import power_scale
        from .station import radio_facts
        scale = power_scale(cfg.resolved_profile, cat.command, saved=cfg.rig.max_watts,
                            listed=lambda: getattr(radio_facts(cfg.resolved_profile), 'watts', None))
        if not scale:
            print('warning: full power is unknown. Check the power on the radio.', flush=True)
        elif (watts := session_power(cat, cfg, scale)) is not None:
            if cfg.selected_rig == 'ftdx10':
                value = f'{round(watts):03d}'
                ready.update(dialcheck.registers(exchange, [('PC', value, value)]))
            else:
                level('RFPOWER', watts / scale)
            session.tx_power_w = watts
    session.radio_check = lambda: verify(session)
    result = verify(session, ready=ready)
    if profile.get('rx_filters') and not getattr(session, 'filters', None):
        session.filters = Receiver(session)
        session.filters.next_read = time.monotonic() + 2
    return result


def automatic_drive(session):
    cfg = session.cfg
    drive = cfg.contact_drive(power_w=session.tx_power_w)
    if drive is not None:
        session.cfg = replace(cfg, voice=replace(cfg.voice, drive=drive))


def tune_monitor(hz, descriptor, *, digital=True):
    from . import rigsource
    read = rigsource.tune(hz, descriptor=descriptor)
    if digital and read.mode and read.mode not in ('USB', 'PKTUSB', 'DATA-U'):
        raise RuntimeError(f'Digital voice needs USB. Read {read.mode}.')


def join_reporter(session, args):
    from hfmodem.station.freedv_reporter import HamDV, Reporter
    cfg = session.cfg
    station = cfg.station
    modes = session.waveform.modes or MODES
    chosen = session.waveform.name
    for setting, kind in [('freedv_reporter', Reporter), ('hamdv', HamDV)]:
        names = [key for key, mode in modes.items() if mode.hamdv == (kind is HamDV)]
        if not names:
            continue
        config = getattr(cfg, setting)
        override = getattr(args, setting, None)
        publish = config.report if override is None else override
        if chosen not in names and not publish:
            continue
        options = {}
        if kind is HamDV:
            initial = chosen if chosen in names else names[0]
            options = dict(mode=modes[initial].spotted, modes=tuple(modes[key].spotted for key in names))
        client = kind(call=station.mycall if publish else '', grid=station.grid,
                      rx_only=session.monitor or not station.transmit, dial=session.dial_hz,
                      message=config.message, **options)
        session.reporters.update(dict.fromkeys(names, client))
        if client.publishing or kind is Reporter:
            client.start()
        if publish and not client.publishing:
            print(f'{client.title} needs a call sign, grid and dial. Viewing only.', flush=True)


def monitor_filters(session, selection, descriptor, gain):
    from hfmodem.contact.radio import Receiver
    from . import station

    @contextmanager
    def window():
        with gain.dial.lock if gain else nullcontext():
            with station.driver_session(selection, descriptor=descriptor) as cat:
                yield cat

    if selection.RIG_PROFILE.get('rx_filters') and not station.without_cat(selection):
        session.filters = Receiver(session, window)
        session.filters.update(tune=True)


def let_tune(session, args, descriptor, gain):
    digital = session.waveform.name in DIGITAL

    def tune(hz):
        if session.monitor:
            if gain:
                with gain.dial.lock:
                    tune_monitor(hz, descriptor, digital=digital)
                    gain.dial.hz = hz
            else:
                tune_monitor(hz, descriptor, digital=digital)
            if session.filters:
                session.filters.update(tune=True)
        else:
            tune_flight(session, hz)
            if args.automatic_drive:
                automatic_drive(session)
            if gain:
                gain.dial.hz = hz

    session.tune_radio = tune


def listening(tap, receiver):
    at = 0

    def receive(samples, own, contact):
        nonlocal at
        if receiver is not None:
            receiver(samples, own, contact)
        tap(at, None if own else samples)
        at += len(samples)

    return receive


def run(argv):
    args = parser().parse_args(argv)
    if args.action == 'peers':
        return peers(args)
    from hfmodem.contact.runtime import Session, model_hashes, write_wav
    from hfmodem.contact import terminal
    from hfmodem.contact.waveforms import select_waveform
    from hfmodem.contact.facts import facts_from
    from hfmodem.core.band import AMATEUR_HF_BANDS
    from hfmodem.core.rig import unkey_on_signal
    if getattr(args, 'hear', None) is not None and (args.waveform == 'cw' or getattr(args, 'wav', None)):
        raise ValueError('--hear needs live SSB or digital voice')
    cfg = settings(args)
    if args.action == 'channel':
        if args.waveform != 'voice' or args.dial is not None or args.input or args.output or args.preview_output:
            raise ValueError('channel is an offline voice experiment; device, dial and CW options are unavailable')
        from hfmodem.contact.channel import simulate, replay
        from hfmodem.contact.watermark import Options, pack
        if args.decode_run:
            if args.new_key_file:
                raise ValueError('--decode-run accepts an existing key, not --new-key-file')
            result = replay(args.decode_run, read_key(args.key_file) if args.key_file else None)
            print(json.dumps(result, indent=2))
            return 0 if result['status'] == 'crc_pass' else 1
        if cfg.voice.language_backend != 'local':
            raise ValueError('The channel experiment requires language_backend="local"')
        payload = args.payload.encode('utf-8') if args.payload is not None else Path(args.payload_file).read_bytes()
        pack(payload)  # Validate before opening a model or creating a session.
        options = Options(codebook=args.codebook, symbol_bits=args.symbol_bits, bias=args.bias,
            temperature=args.temperature, min_words=args.min_words, min_fraction=args.min_fraction,
            min_margin=args.min_margin, max_words=args.max_words, attempts=args.attempts,
            method=args.method, cover_mode=args.cover)
        key = read_key(args.key_file) if args.key_file else None
        if args.new_key_file:
            import secrets
            key = secrets.token_bytes(32)
            descriptor = os.open(Path(args.new_key_file).expanduser(), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, 'wb') as stream:
                stream.write(key)
        directory = Path(args.log).expanduser().resolve() if args.log else HOLDS.arms / (
            'channel-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
        directory.mkdir(parents=True, exist_ok=False)
        result = simulate(cfg, directory, payload, options, repetitions=args.repetitions, rounds=args.rounds,
            controls=args.controls, noise=args.noise, seed=args.seed, text_only=args.text_only,
            key=key, topic=args.topic)
        print(json.dumps({k: v for k, v in result.items() if k != 'decisions'}, indent=2))
        print(f'Channel experiment: {directory}', flush=True)
        return 0 if result['payload_match'] else 1
    waveform = select_waveform(args.waveform, args.cw_wpm, args.cw_tone)
    from hfmodem.core.recording import resolve_recording
    recording = resolve_recording(getattr(args, 'recording', None), config=cfg)
    script = waveform.codec
    own_call = cfg.station.mycall.upper()
    script.phonetic(own_call)  # Validate before a device or model opens.
    if args.dial is not None and (not math.isfinite(args.dial) or not 1 <= args.dial <= 60):
        raise ValueError('--dial is in MHz, e.g. 14.285')
    dial = round(args.dial * 1e6) if args.dial is not None else None
    test = args.action in ('test', 'levels')
    from hfmodem.contact.txmark import Tag
    tx_mark = Tag('hfmodem') if getattr(args, 'mark_hfmodem', False) else (
        Tag('code', args.mark_code) if getattr(args, 'mark_code', None) is not None else Tag())
    watermark = getattr(args, 'watermark', None)
    watermark_key_path = getattr(args, 'watermark_key_file', None)
    mark_key_path = getattr(args, 'mark_key_file', None)
    if mark_key_path and tx_mark.mode == 'off':
        raise ValueError('--mark-key-file requires --mark-hfmodem or --mark-code')
    if watermark_key_path and mark_key_path:
        raise ValueError('Choose the legacy watermark or integrated mark key')
    if watermark and tx_mark.mode != 'off':
        raise ValueError('Choose legacy --watermark or --mark-hfmodem/--mark-code')
    if watermark_key_path and not watermark:
        raise ValueError('--watermark-key-file requires --watermark')
    watermark_key_path = watermark_key_path or mark_key_path
    watermark_key = read_key(watermark_key_path) if watermark_key_path else None
    if watermark and args.waveform != 'voice':
        raise ValueError('--watermark currently supports voice computer tests only')
    simulation = None
    if args.action == 'test' and args.auto:
        from hfmodem.contact.calls import checked
        from hfmodem.contact.simulation import TestOptions
        simulation = TestOptions(report=args.report, partner=checked(args.partner) if args.partner else '',
            max_turns=args.max_turns, reply_timeout_s=args.reply_timeout, cq_interval_s=args.cq_interval)
        if args.waveform != 'cw' and len(args.report) == 3:
            raise ValueError('Voice uses a two-digit report; three-digit RST reports are for --waveform cw.')
    live = args.action == 'fly'
    replay = getattr(args, 'wav', None)
    if live and dial is None and args.dry_run:
        raise ValueError('voice fly --dry-run opens no radio; give it --dial in MHz')
    if live and not cfg.station.transmit:
        raise ValueError('[station] transmit = false; voice fly cannot key')
    if live and not args.dry_run and not sys.stdin.isatty():
        raise ValueError('voice fly needs an interactive terminal')
    nets = None
    if args.waveform in DIGITAL:
        nets = net_paths(cfg.voice, args.waveform)
        if args.waveform == 'norav2' and args.action != 'monitor':
            from hfmodem.caracara.nora.text import encode
            encode(own_call, cfg.station.grid[:4] or None)
        if args.waveform == 'pacev1' and args.action != 'monitor':
            from hfmodem.caracara.pace.text import numbers
            numbers(own_call)
    if live and dial is None:
        from . import rigsource
        with monitor.every_lock(env={'HFMODEM_STATION': args.station} if args.station else None) as descriptor:
            dial = rigsource.read_dial(descriptor=descriptor).hz
        if dial is None:
            raise ValueError('The radio did not give its frequency; name one with --dial in MHz')
        print(f'Dial: {dial / 1e6:.6g} MHz, from the radio', flush=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory = Path(args.log).expanduser().resolve() if args.log else HOLDS.arms / stamp
    plan = dict(arm=f'{args.waveform}-{stamp}', directory=str(directory), call=own_call,
        band_m=next((m for lo, hi, m in AMATEUR_HF_BANDS
                     if dial and lo * 1e6 <= dial <= hi * 1e6), None),
        centre_hz=(dial + (1500 if waveform.sideband(dial) == 'USB' else -1500)) if dial else None,
        dial_hz=dial, sideband=waveform.sideband(dial) if dial else None, mode=args.waveform, waveform=args.waveform,
        cw_wpm=args.cw_wpm if args.waveform == 'cw' else None,
        cw_tone_hz=args.cw_tone if args.waveform == 'cw' else None,
        level=dict(name=args.waveform, drive=cfg.voice.drive,
                   compression=cfg.voice.compression if args.waveform == 'voice' else None),
        test=test, action=args.action, simulation=asdict(simulation) if simulation else None,
        recording=asdict(recording),
        watermark=watermark,
        tx_mark=tx_mark.record(),
        watermark_keyed=watermark_key is not None,
        started_utc=datetime.now(timezone.utc).isoformat(),
        settings=asdict(cfg.voice), station_facts=facts_from(cfg),
        input=args.input if test or replay else args.input or cfg.audio.input,
        output=args.output if test else args.output or cfg.audio.output,
        cq=script.cq(own_call))
    if nets:
        plan['nets'] = str(nets[args.waveform])
        plan['receive_nets'] = {key: str(path) for key, path in nets.items()}
        plan['emission'] = dict(designator=waveform.designator, audio_hz=waveform.emission_edges(dial))
    if live and args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    need_asr = cfg.voice.mic is None and not cfg.voice.recognition_model
    if not cfg.voice.language_model or (args.waveform != 'cw' and (need_asr or not cfg.voice.synthesis_model)):
        raise ValueError('Contact models are unset. Configure [voice] language_model and, for voice, '
                         'local speech models via --models MANIFEST or [voice] paths.')
    if not replay and args.action != 'levels':
        if not test and not plan['input']:
            raise ValueError('Name the station receive device with [audio] input or --input.')
        if live and not plan['output']:
            raise ValueError('Name the rig codec with [audio] output or --output.')
    directory.mkdir(parents=True, exist_ok=False)
    record = directory / 'provenance.json'
    code = 1
    session = Session(cfg, directory, test=test, replay=replay, input_device=plan['input'],
        output_device=plan['output'], preview_device=args.preview_output,
        dial_hz=dial, monitor=args.action == 'monitor', simulation=simulation,
        waveform=args.waveform, cw_wpm=args.cw_wpm, cw_tone=args.cw_tone, watermark=watermark,
        watermark_key=watermark_key, tx_mark=tx_mark, recording_selection=recording)
    record.write_text(json.dumps(plan, indent=2) + '\n')
    try:
        with ExitStack() as held:
            print(f'Recording: {recording.policy} ({recording.source})', flush=True)
            if args.action in ('fly', 'monitor') and not replay:
                descriptor = held.enter_context(monitor.every_lock(env={'HFMODEM_STATION': args.station} if args.station else None))
                held.enter_context(collector_claim(cfg, descriptor))
                session.claim_fd = descriptor
                # Every radio here is reached through rigctld. One keyed by CAT starts its own.
                if live and cfg.rig.cat in ('rigctld', 'yaesu', 'civ') and cfg.rig.ptt.backend != 'cat':
                    from hfmodem.core import hamlib, native
                    daemon = hamlib.serve_receive_only(cfg.rig.host, cfg.rig.port, cfg.resolved_profile,
                                                       claim_fd=descriptor)
                    if daemon is not None:
                        held.callback(native._end, daemon)
            held.enter_context(unkey_on_signal(lambda: session.rig))
            held.callback(session.close)
            print(f'Loading {args.waveform} contact stack ({cfg.voice.language_backend} language)…', flush=True)
            session.start_models()
            plan['model_hashes'] = model_hashes(cfg.voice, args.waveform)
            record.write_text(json.dumps(plan, indent=2) + '\n')
            if args.action == 'levels':
                session.make_draft('cq', plan['cq'])
                session.pending.result(timeout=60)
                draft = session.poll_draft()
                write_wav(args.wav_out, draft['audio'])
                print(f'{args.wav_out}: {draft["duration_s"]:.1f}s, peak drive {cfg.voice.drive:g}, mark {session.tx_mark.label}')
            else:
                if live:
                    session.prepare_audio()
                    radio(session, dial)
                    if args.automatic_drive:
                        automatic_drive(session)
                elif args.action == 'monitor' and args.waveform in DIGITAL and not replay:
                    from . import rigsource
                    if dial:
                        tune_monitor(dial, descriptor)
                    else:
                        dial = session.dial_hz = rigsource.read_dial(descriptor=descriptor).hz
                elif args.action == 'monitor' and dial and not replay:
                    from . import rigsource
                    rigsource.tune(dial, descriptor=descriptor)
                gain = None
                if (live or args.action == 'monitor') and not replay:
                    from hfmodem.core.rfgain import enabled
                    from . import rfgain, rigsource, station
                    choice = enabled(cfg, args.rf_gain)
                    selection = station.resolve_selection(cfg.selected_rig, environ=dict(
                        os.environ, HFMODEM_STATION=str(args.station or operator.station_file())))
                    if (session.monitor and not dial and args.waveform == 'voice'
                            and selection.RIG_PROFILE.get('rx_filters') and not station.without_cat(selection)):
                        dial = session.dial_hz = rigsource.read_dial(descriptor=descriptor).hz
                    if choice or rfgain.path(selection).exists():
                        hz = dial or rigsource.read_dial(descriptor=descriptor).hz
                        gain = rfgain.Monitor(selection, descriptor, monitor.Cat(hz, descriptor),
                                              session=session, record=plan).start(held, choice)
                        if gain:
                            session.receiver = gain.voice
                if (live and args.waveform != 'cw') or args.waveform in DIGITAL or getattr(args, 'hear', None) is not None:
                    from . import hear
                    inputs = {plan['input'], cfg.audio.input or plan['input']}
                    outputs = {plan['output'], cfg.audio.output or plan['output']}
                    if live:
                        from functools import partial
                        if cfg.voice.mic in (None, 'list'):
                            session.list_inputs = partial(hear.microphone, None, inputs, outputs)
                        else:
                            session.microphone = partial(hear.microphone, cfg.voice.mic, inputs, outputs)
                    if args.waveform in DIGITAL:
                        if test or replay:
                            inputs, outputs = {cfg.audio.input} - {None, ''}, {cfg.audio.output} - {None, ''}
                        name = getattr(args, 'hear', None)
                        session.speakers = hear.Speakers(session, args.preview_output if test or replay else name,
                                                         inputs, outputs)
                        if name is not None:
                            session.speakers.toggle()
                    elif args.hear is not None:
                        tap = held.enter_context(hear.listen(args.hear, inputs, outputs, clean=True))
                        session.receiver = listening(tap, session.receiver)
                if live and (gain or args.hear is not None):
                    held.callback(session.finish_playback, cancelled=True)
                session.start_audio()
                if (live or session.monitor) and not replay:
                    if session.monitor and session.dial_hz and args.waveform != 'cw':
                        monitor_filters(session, selection, descriptor, gain)
                    let_tune(session, args, descriptor, gain)
                    if args.waveform in DIGITAL:
                        from . import harrier
                        join_reporter(session, args)
                        session.spots = held.enter_context(harrier.offering(args.pskreporter, cfg))
                if live and gain:
                    gain.ready.wait(2.5)
                terminal.run(session)
            code = 0
    finally:
        # Keep signal protection and locks through all teardown, including PTT.
        session.close()
        plan.update(ended_utc=datetime.now(timezone.utc).isoformat(), returncode=code,
                    tx_mark_final=session.tx_mark.record(),
                    verdict=dict(line='voice session finished' if code == 0 else 'voice session interrupted or failed'))
        record.write_text(json.dumps(plan, indent=2) + '\n')
        print(f'Voice session: {directory}', flush=True)
    return code
