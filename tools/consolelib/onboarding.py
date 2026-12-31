# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Station setup and guided Winlink calls."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib

from hfmodem.core import hamlib
from hfhost import executables, windows_hamlib, windows_tools

from hfmodem.core.config import line_conf
from hfmodem.core.serialline import same_port

from . import gateways, operator, radios


def ask(label, default=None):
    if not sys.stdin.isatty():
        raise ValueError(f'{label} is needed; run interactively or supply the setup option.')
    return input(label + (f' [{default}]' if default is not None else '') + ': ').strip() or default or ''


def choose(label, choices, default=0):
    if not choices:
        raise ValueError(f'No {label.lower()} found. Check the USB cable and power, then try again.')
    if len(choices) == 1:
        print(f'{label}: {choices[0][0]}')
        return choices[0][1]
    print(label)
    for i, (text, _) in enumerate(choices, 1):
        print(f'  {i}. {text}')
    while True:
        value = ask('Number', str(default + 1))
        if value.isdigit() and 1 <= int(value) <= len(choices):
            return choices[int(value) - 1][1]
        print('Choose one of the numbers above.')


def dependencies(install=False):
    windows = sys.platform == 'win32'
    names = ('rigctl', 'rigctld', 'flac', 'ffmpeg') if windows else ('rigctl', 'rigctld', 'flac', 'nc')
    if windows:
        if sys.maxsize <= 2**32:
            raise ValueError('32-bit Python is unsupported on Windows; use x64 CPython.')
        windows_tools.refresh_path()

    def available(name):
        return (hamlib.executable_path(name, required=False) if name in ('rigctl', 'rigctld')
                else executables.executable_path(name))

    def windows_instructions(missing):
        commands = [['winget', 'install', package, '--scope', 'user'] for name, package in
                    (('flac', 'Xiph.FLAC'), ('ffmpeg', 'Gyan.FFmpeg')) if name in missing]
        descriptions = [f'{label} via winget' for name, label in
                        (('flac', 'FLAC'), ('ffmpeg', 'ffmpeg')) if name in missing]
        if any(name in missing for name in ('rigctl', 'rigctld')):
            descriptions.append(f'Hamlib {windows_hamlib.HAMLIB_VERSION} downloaded from '
                                'github.com/Hamlib/Hamlib releases into '
                                f'{windows_hamlib.install_directory()}')
        instruction = '; '.join(descriptions)
        if any(name in missing for name in ('rigctl', 'rigctld')):
            if configured := os.environ.get('HAMLIB_BIN'):
                for directory in windows_tools.hamlib_directories(configured):
                    expected = [directory / (name + '.exe') for name in ('rigctl', 'rigctld')]
                    instruction += ('\nHAMLIB_BIN expected: ' + ', '.join(map(str, expected))
                                    + '; absent: ' + (', '.join(str(path) for path in expected
                                                               if not path.is_file()) or 'none'))
                instruction += ('. You may also point HAMLIB_BIN at the extracted top folder '
                                'containing hamlib-w64-*\\bin.')
        return commands, instruction

    missing = [name for name in names if not available(name)]
    if not missing:
        return
    if windows:
        commands, instruction = windows_instructions(missing)
    else:
        command = (['brew', 'install', 'hamlib', 'flac'] + ([] if shutil.which('nc') else ['netcat']) if shutil.which('brew') else
                   ['sudo', 'apt-get', 'install', '-y', 'libhamlib-utils', 'libportaudio2', 'flac', 'netcat-openbsd']
                   if shutil.which('apt-get') else None)
        commands = [command] if command else []
        instruction = ' '.join(command) if command else 'Install Hamlib using your system package manager.'
    can_install = bool(commands) or windows
    if can_install and not install and sys.stdin.isatty():
        print('Radio tools are needed: ' + instruction)
        install = ask('Install it now? (y/n)', 'y').lower() in ('y', 'yes')
    if can_install and install:
        if not windows:
            print('Installing radio control and recording tools. This may take longer than a minute.')
        for command in commands:
            if windows:
                label = 'FLAC' if command[2] == 'Xiph.FLAC' else 'ffmpeg'
                print(f'Installing {label} via winget. This may take longer than a minute.')
            try:
                subprocess.run(command, check=True)
            except subprocess.CalledProcessError as exc:
                # APPINSTALLER_CLI_ERROR_UPDATE_NOT_APPLICABLE: an installed
                # package has no newer version. HRESULT may be signed or unsigned.
                # https://github.com/microsoft/winget-cli/blob/master/doc/windows/package-manager/winget/returnCodes.md
                if not windows or (exc.returncode & 0xFFFFFFFF) != 0x8A15002B:
                    raise ValueError('The system installer did not finish. Complete the command above, then repeat the command that stopped.') from exc
        if windows:
            if any(name in missing for name in ('rigctl', 'rigctld')):
                print(f'Downloading and installing Hamlib {windows_hamlib.HAMLIB_VERSION} '
                      f'into {windows_hamlib.install_directory()}. This may take longer than a minute.')
                windows_hamlib.install()
            windows_tools.refresh_path()
            missing = [name for name in names if not available(name)]
            if not missing:
                return
            commands, instruction = windows_instructions(missing)
        elif all(available(name) for name in missing):
            return
    action = '). Setup can install: ' if windows else '). Run: '
    raise ValueError('Radio tools are missing (' + ', '.join(missing) + action + instruction +
                     '\nThen repeat your command, or use hfmodem console setup --install-system-deps.')


#: FTDI chips with several ports, whose Windows driver ends each port's serial number in its letter.
FTDI_MULTIPLE = {(0x0403, 0x6010), (0x0403, 0x6011)}


def serial_choices():
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    ports.sort(key=lambda p: ('standard' in (getattr(p, 'interface', '') or '').lower(), p.device))
    cables = Counter(map(usb_cable, ports))
    return [(f'{p.description} ({p.device})' + (f', one of {n} ports on the same USB cable'
                                                if (n := cables[usb_cable(p)]) > 1 and usb_cable(p) else ''), p.device)
            for p in ports]


def usb_cable(port):
    """What the ports of one USB device have in common, or None where the system doesn't say."""
    serial, place = port.serial_number or '', (port.location or '').partition(':')[0]
    if (port.vid, port.pid) in FTDI_MULTIPLE and serial[-1:] in tuple('ABCD') and not place:
        serial = serial[:-1]
    same = place or serial
    return (port.vid, port.pid, same) if port.vid and same else None


def beside(cat):
    """The other serial ports on the CAT port's USB cable."""
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    cable = next((usb_cable(p) for p in ports if same_port(p.device, cat)), None)
    return [p.device for p in ports if cable and usb_cable(p) == cable and not same_port(p.device, cat)]


def audio_choices(kind, devices=None):
    if sys.platform == 'win32':
        from hfmodem.core.audio_endpoints import enumerate_endpoints
        direction = 'in' if kind == 'input' else 'out'
        endpoints = [e for e in enumerate_endpoints() if e.direction == direction
                     and any(word in e.name.lower() for word in ('usb', 'signalink', 'digirig'))]
        if not endpoints:
            raise ValueError('No USB WASAPI endpoint found. Check Windows Sound settings and '
                             'the driver; use setup --audio-in/--audio-out with an endpoint selector.')
        return [(f'{e.name} [{e.direction}, {e.index}, {e.rate:g} Hz, '
                 f'{e.stable_id or e.endpoint_id}]', e.selector()) for e in endpoints]
    if devices is None:
        try:
            import sounddevice
            devices = sounddevice.query_devices()
        except (OSError, RuntimeError) as exc:
            raise ValueError('Cannot read audio devices. On Linux install PortAudio (for apt: sudo apt-get install libportaudio2), then reconnect the sound card.') from exc
    count = 'max_input_channels' if kind == 'input' else 'max_output_channels'
    usable = [d for d in devices if d[count] > 0]
    usb = [d for d in usable if any(word in d['name'].lower() for word in ('usb', 'signalink', 'digirig'))]
    # A built-in microphone/speaker is never an automatic radio choice.
    if not usb:
        raise ValueError('No USB radio sound card found. Check its cable and driver, then try again. '
                         'Use setup --audio-in and --audio-out for a differently named interface.')
    selected = usb
    names = list(dict.fromkeys(d['name'] for d in selected))
    return [(name, name) for name in names]


def windows_sound(audio_in, audio_out, **buffer):
    from hfmodem.core.audio import choose_wasapi
    from hfmodem.core.audio_endpoints import bind_endpoint, enumerate_endpoints, resolve_endpoint
    endpoints = enumerate_endpoints()
    selected = [bind_endpoint(name, kind, rate=None, endpoints=endpoints)
                for name, kind in ((audio_in, 'in'), (audio_out, 'out'))]
    devices = [resolve_endpoint(name, kind, rate=None, endpoints=endpoints)
               for name, kind in zip(selected, ('in', 'out'))]
    return *selected, choose_wasapi(*devices, **buffer)


def sound_changed(cfg, policy):
    return (cfg.audio.wasapi_mode, cfg.audio.wasapi_auto_convert) != (policy.mode, policy.auto_convert)


def sound_saved(policy, rebench):
    print(f'Saved {policy.label} at 48 kHz.')
    if rebench:
        print('Sound mode changed. Timing cleared. Run hfmodem console rig bench again.')


def recheck_sound(path):
    from hfmodem.core import config
    from . import rigprofile

    text = path.read_text(encoding='utf-8')
    raw = tomllib.loads(text)
    cfg = config.parse(raw)
    audio = cfg.audio
    inp, out, policy = windows_sound(audio.input, audio.output, blocksize=audio.blocksize,
                                     latency=audio.latency)
    values = dict(wasapi_mode=policy.mode, wasapi_auto_convert=policy.auto_convert)
    if (inp, out) != (audio.input, audio.output):
        values.update(input=inp, output=out)
    rebench = False
    if sound_changed(cfg, policy):
        rig = raw.get('rig', {})
        profile = rig.get('profiles', {}).get(cfg.selected_rig, {})
        reset = {}
        if profile.get('calibration_evidence', '').startswith(rigprofile.BENCHED):
            reset.update(settle=None, tr_switch_s=None, calibration_evidence=None,
                         calibration_status='PROVISIONAL')
            if 'settle' in profile and rig.get('ptt', {}).get('settle_s') == profile['settle']:
                text = rigprofile.edited(text, 'rig.ptt', dict(settle_s=None))
        if 'tx_latency_ms' in profile:
            reset['tx_latency_ms'] = None
        if reset:
            text = rigprofile.edited(text, 'rig.profiles.' + cfg.selected_rig, reset)
        if audio.tx_latency_ms is not None:
            values['tx_latency_ms'] = None
        rebench = bool(reset) or audio.tx_latency_ms is not None
    text = rigprofile.edited(text, rigprofile.drive_table(cfg), values)
    rigprofile.save_station(path, text)
    sound_saved(policy, rebench)


def write_station(path, *, rig, call, grid, cat, ptt, audio_in, audio_out, licence,
                  regulatory, because, drive, power, transmit, pskreporter=False, radio=None, keying='rts'):
    """`radio` is a generic rig's own facts: model, baud, mode, identity and, for a daemon
    somebody else runs, its host and port. One without CAT has cat = "none" and no model."""
    from hfmodem.core import config
    policy = None
    rebench = False
    if sys.platform == 'win32':
        audio_in, audio_out, policy = windows_sound(audio_in, audio_out)
        if path.is_file():
            from . import rigprofile
            try:
                old = config.load(path)
            except ValueError:
                pass
            else:
                measured = old.resolved_profile.get('calibration_evidence', '').startswith(rigprofile.BENCHED)
                rebench = sound_changed(old, policy) and (
                    measured or old.audio.tx_latency_ms is not None
                    or old.resolution_sources.get('tx_latency_ms') == 'station-toml')
    quote = json.dumps
    radio = dict(radio or {})
    line = keying if keying in ('rts', 'dtr') else None
    body = ('schema = 1\n[station]\n' + f'mycall = {quote(call)}\ngrid = {quote(grid)}\n'
            'control = "local"\nid_mode = "mode"\n' + f'regulatory = {quote(regulatory)}\n'
            + (f'licence = {quote(licence)}\n' if regulatory == 'part97' else f'because = {quote(because)}\n')
            + f'transmit = {str(transmit).lower()}\n\n[rig]\nmodel = {quote(rig)}\n'
            f'centre_hz = 28150000\nmode = {quote(radio.get("mode", "PKTUSB"))}\npower_w = {power:g}\n'
            + ''.join(f'{key} = {quote(radio[key])}\n' for key in ('cat', 'identity', 'max_watts', 'host', 'port')
                      if key in radio)
            + ('# Low keeps a radio that keys from one of these lines in receive while the port is open.\n'
               '# A radio with its CAT RTS menu on answers only with cat_rts = "high".\n'
               f'cat_rts = {quote(radio.get("cat_rts", "low"))}\ncat_dtr = "low"\n' if rig == 'generic' and cat else '')
            + f'[rig.ptt]\nbackend = {quote("rts" if line else keying)}\nport = {quote(ptt)}\n' + (f'line = {quote(line)}\n' if line else '')
            + f'\n[rig.profiles.{rig}]\ncat_port = {quote(cat)}\nptt_port = {quote(ptt)}\n'
            'calibration_status = "PROVISIONAL"\n'
            + (f'model = {radio["model"]}\nbaud = {radio["baud"]}\n' if 'model' in radio else '')
            + f'\n[audio]\ninput = {quote(audio_in)}\noutput = {quote(audio_out)}\n'
            f'rate = 48000\ntx_drive = {drive:g}\n'
            + (f'wasapi_mode = {quote(policy.mode)}\nwasapi_auto_convert = {quote(policy.auto_convert)}\n'
               if policy else '')
            + (f'\n[audio.chains.{"generic" if rig == "generic" else "ftdx10_usb"}]\ninput = {quote(audio_in)}\noutput = {quote(audio_out)}\n'
               f'rate = 48000\ntx_drive = {drive:g}\ncalibration_status = "PROVISIONAL"\n' if rig in ('ftdx10', 'generic') else '')
            + ('\n[pskreporter]\nreport = true\n' if pskreporter else ''))
    config.parse(tomllib.loads(body))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.station-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as out:
            out.write(body)
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    if policy:
        sound_saved(policy, rebench)


def setup_parser():
    parser = argparse.ArgumentParser(prog='hfmodem console setup', description='Set up a Hamlib radio. Nothing here transmits.')
    parser.add_argument('--rig', choices=('ftdx10', 'ft891', 'generic'), help='the radio')
    parser.add_argument('--radio', help='maker and model as Hamlib lists them, such as "Icom IC-7300"')
    parser.add_argument('--hamlib-model', type=int, help='Hamlib model number, in place of the name')
    parser.add_argument('--rigctld', metavar='HOST:PORT', help='the rigctld that controls the radio, where you run one yourself')
    parser.add_argument('--no-cat', action='store_true', help='the radio has no CAT control: you set its dial by hand')
    parser.add_argument('--cat-baud', type=int, help='CAT serial speed')
    parser.add_argument('--ptt', '--ptt-line', dest='ptt', choices=('cat', 'rts', 'dtr', 'vox'),
                        help='what keys the radio: CAT, the RTS or DTR line of a serial port, or its VOX')
    for name, said in (('mycall', 'your callsign'), ('grid', 'your grid locator'),
                       ('cat-port', 'serial port for CAT'), ('ptt-port', 'serial port that keys the radio'),
                       ('audio-in', 'audio input from the radio'), ('audio-out', 'audio output to the radio')):
        parser.add_argument('--' + name, help=said)
    parser.add_argument('--licence', choices=('technician', 'general', 'advanced', 'extra'),
                        help='US licence class')
    parser.add_argument('--regulatory', choices=('part97', 'unregulated'),
                        help='the rules hfmodem applies when it sends')
    parser.add_argument('--because', help='required explanation when limits are applied outside hfmodem')
    parser.add_argument('--drive', type=float, default=0.25, help='initial audio drive, 0–1; verify ALC on your radio')
    parser.add_argument('--power', type=float, default=20, help='actual radio RF power in watts, for emission checks')
    parser.add_argument('--transmit', action='store_true', help='enable later explicit calls; setup itself never keys')
    parser.add_argument('--pskreporter', action='store_true', help='always publish who this station hears on PSKReporter')
    parser.add_argument('--replace', action='store_true', help='replace the saved station')
    parser.add_argument('--install-system-deps', action='store_true', help='install missing radio tools (Windows: winget and a verified Hamlib download)')
    return parser


def pick_radio(words=None):
    """The radio in Hamlib's list that the operator names."""
    known = radios.listed()
    while True:
        asked = words or ask('Maker and model, such as Icom IC-7300')
        found = radios.find(asked, known)
        if 0 < len(found) <= 20:
            return choose('Your radio', [(str(radio), radio) for radio in found])
        problem = (f'Hamlib lists no radio by {asked!r}.' if not found else
                   f'{len(found)} radios match {asked!r}; add the model.')
        if words:
            raise ValueError(problem)
        print(problem)


def held(rts):
    """Hamlib settings for a look at the dial: nothing keyed, DTR low and RTS as given."""
    return 'ptt_type=None,' + line_conf(lines=dict(rts=rts == 'high', dtr=False))


def serial_speed(model, port, speeds, rts_keys=False, line_keys=False):
    """(speed, level of RTS) at which the radio answers, tried only after a yes. RTS is tried
    high only after another, and never where it keys the radio."""
    silent = ('Some radios, many Yaesu among them, answer CAT only while RTS is high: turn off CAT RTS, or '
              'hardware handshake, in the radio\'s menu')
    silent += '.' if rts_keys else ', or set [rig] cat_rts = "high" in the station file.'

    def read(rts):
        if found := radios.find_speed(model, port, speeds, held(rts)):
            print(f'The radio is on {found[1] / 1000:.3f} kHz, CAT at {found[0]} baud'
                  + (', with RTS high.' if rts == 'high' else '.'))
            return found[0], rts
    if sys.stdin.isatty():
        print('Setup can read the dial to find the speed. It holds the RTS and DTR lines of the port low, but they '
              'can rise for an instant each time the port opens. If the radio keys from one of them, it '
              'transmits for that instant: turn that menu off first, or connect a dummy load.')
        if ask('Read the dial now? (y/n)', 'n' if line_keys else 'y').lower() in ('y', 'yes'):
            if found := read('low'):
                return found
            print('The radio did not answer. Check that it is on, that the cable is in, and that its menus '
                  'put CAT on this port. ' + silent)
            if not rts_keys:
                print('Setup can also try once with RTS high. A radio with a menu that keys it from RTS would transmit '
                      'for as long as that takes.')
                if ask('RTS does not key this radio: try with it high? (y/n)', 'n').lower() in ('y', 'yes'):
                    if found := read('high'):
                        return found
                    print('The radio did not answer with RTS high either.')
        else:
            print('Setup keeps RTS and DTR of the CAT port low. ' + silent)
    return int(ask('CAT baud rate, from the radio\'s menu', str(speeds[0]))), 'low'


def keying_port(line, cat=None):
    """The port the operator picks. A radio with two on its cable takes CAT on one and is usually
    keyed from the other, so that one is offered first."""
    near = beside(cat) if cat else []
    return choose(f'Serial port whose {line.upper()} line keys the radio',
                  [(f'{label}, the CAT port itself' if cat and same_port(port, cat) else label, port)
                   for label, port in sorted(serial_choices(), key=lambda choice: choice[1] not in near)])


LINES = [('RTS line of a serial port', 'rts'), ('DTR line of a serial port', 'dtr')]
VOX = ("The radio's VOX: suits the slower modes, not PACTOR", 'vox')


def uncontrolled_radio(args):
    """`generic_radio`'s answer for a radio with no CAT."""
    if args.ptt == 'cat':
        raise ValueError('A radio with no CAT is keyed by the RTS or DTR line of a serial port, or by its VOX.')
    print('Without CAT you set the frequency, mode and power on the radio, and each mail call asks you to. '
          'Chat and the other modes that change frequency need CAT.')
    keying = args.ptt or choose('What keys the radio', [*LINES, VOX])
    ptt = '' if keying == 'vox' else args.ptt_port or keying_port(keying)
    return 'generic', dict(cat='none', mode='USB'), '', keying, ptt


def generic_radio(args):
    """The rig's name, and for a radio without a profile of its own its facts, CAT port,
    keying and PTT port."""
    if args.hamlib_model is not None:
        if args.hamlib_model <= 0:
            raise ValueError('The Hamlib model number must be a positive integer.')
        picked = next((r for r in radios.listed() if r.model == args.hamlib_model), None)
        if picked is None:
            raise ValueError(f'Hamlib lists no radio model {args.hamlib_model}.')
    else:
        picked = pick_radio(args.radio)
        if args.rig is None and picked.model in radios.NAMED:
            return radios.NAMED[picked.model], None, None, None, None
    facts = radios.facts(picked.model)
    known = dict(model=picked.model, mode=facts.mode, identity=picked.name)
    if facts.watts:
        known['max_watts'] = facts.watts
    for hint in radios.MENUS.get(picked.model, ()):
        print('On the radio: ' + hint)
    ways = ([('CAT command', 'cat')] if facts.cat_ptt else []) + [*LINES, VOX]
    interactive = args.hamlib_model is None and args.radio is None
    keying = args.ptt or (choose('What keys the radio', ways) if interactive else ways[0][1])
    ptt = args.ptt_port if keying in ('rts', 'dtr') else ''
    if facts.network or args.rigctld:
        if not args.rigctld:
            print(f'{picked} is controlled over the network. Start Hamlib for it, with its address:\n'
                  f'  rigctld -m {picked.model} -r ADDRESS')
        address = args.rigctld or ask('Address of that rigctld', '127.0.0.1:4532')
        host, _, port = address.rpartition(':')
        if not host or not port.isdigit():
            raise ValueError('Give the rigctld address as HOST:PORT.')
        known.update(host=host, port=int(port), baud=args.cat_baud or 38400)
        return 'generic', known, '', keying, ptt if ptt is not None else keying_port(keying)
    cat = args.cat_port or choose('Radio control connection', serial_choices())
    if ptt is None:
        ptt = keying_port(keying, cat)
    if args.cat_baud:
        known['baud'] = args.cat_baud
    else:
        line_keys = bool(ptt) and same_port(ptt, cat)
        known['baud'], known['cat_rts'] = serial_speed(picked.model, cat, facts.speeds or radios.SPEEDS,
                                                       line_keys and keying == 'rts', line_keys)
    if known['baud'] <= 0:
        raise ValueError('The CAT baud rate must be a positive integer.')
    return 'generic', known, cat, keying, ptt


def setup(argv=None):
    parser = setup_parser()
    args = parser.parse_args(argv)
    from . import capability, station
    capability.check('setup', 'dependencies')
    path = operator.station_file()
    if path.is_file() and not args.replace:
        if sys.platform == 'win32':
            recheck_sound(path)
            return 0
        print(f'Station already configured: {path}\nUse --replace to run setup again.')
        return 0
    if not 0 < args.drive <= 1 or not 0 < args.power <= 100:
        raise ValueError('Drive must be greater than zero and at most 1; radio power must be 1–100 W.')
    dependencies(args.install_system_deps)
    radio = cat = keying = ptt = None
    rig = 'no-cat' if args.no_cat else args.rig or ('generic' if args.radio or args.hamlib_model is not None else
                       choose('Your radio', [('Yaesu FTDX10 (USB audio)', 'ftdx10'),
                                             ('Yaesu FT-891 (external sound card)', 'ft891'),
                                             ('Another radio', 'generic'),
                                             ('A radio with no CAT control', 'no-cat')]))
    if rig == 'no-cat':
        rig, radio, cat, keying, ptt = uncontrolled_radio(args)
    elif rig == 'generic':
        rig, radio, cat, keying, ptt = generic_radio(args)
    if rig != 'generic' and args.ptt in ('cat', 'vox'):
        raise ValueError(f'{rig} is keyed by the RTS or DTR line of its second serial port.')
    keying = keying or args.ptt or 'rts'
    call = (args.mycall or ask('Your callsign')).upper()
    grid = (args.grid if args.grid is not None else ask('Your grid square, if known (nearby gateways)', '')).upper()
    if not re.fullmatch(r'[A-Z0-9]+(?:/[A-Z0-9]+)?', call) or (grid and not re.fullmatch(r'[A-R]{2}\d{2}(?:[A-X]{2})?', grid)):
        raise ValueError('Enter your callsign; an optional grid square has four or six characters.')
    regulatory = args.regulatory or choose('Operating profile', [('United States amateur licence', 'part97'),
                                                                 ('Other country / limits applied separately', 'unregulated')])
    licence = args.licence or (choose('Your licence', [(name.title(), name) for name in
                             ('technician', 'general', 'advanced', 'extra')]) if regulatory == 'part97' else None)
    because = args.because or (ask('How are your operating limits applied?') if regulatory == 'unregulated' else '')
    if cat is None:
        cat = args.cat_port or choose('Radio USB control connection', serial_choices())
    if rig != 'generic':
        ptt = args.ptt_port
    if not ptt and rig != 'generic':
        from hfmodem.core.ptt import derive_ptt_port
        try:
            candidate = derive_ptt_port(cat)
        except ValueError:
            candidate = None
        ptt = candidate if candidate and Path(candidate).exists() else choose('Radio PTT connection',
              [(label, port) for label, port in serial_choices() if not same_port(port, cat)])
    if rig != 'generic' and same_port(ptt, cat):
        raise ValueError('Choose the separate PTT interface; the CAT connection cannot also be RTS PTT.')
    if keying == 'vox':
        from hfmodem.core import vox
        print(vox.ONCE + ' On the radio, set the shortest VOX delay.')
    audio_in = args.audio_in or choose('Radio sound card input', audio_choices('input'))
    audio_out = args.audio_out or choose('Radio sound card output', audio_choices('output'))
    named = radio.get('identity', 'Radio with no CAT') if radio else rig.upper()
    control = cat or (f'rigctld at {radio["host"]}:{radio["port"]}' if 'host' in radio else 'by hand')
    print(f'{named} · {call} · {grid}\nControl: {control} · PTT: {f"{keying.upper()} {ptt}".rstrip()}\nAudio: {audio_in} → {audio_out}\n'
          + ('' if radio and 'cat' in radio else
             f'Later mail calls will prepare the radio for {station.said_mode(radio["mode"] if radio else "PKTUSB")} '
             f'at {args.power:g} W.\n') +
          'Initial audio drive is provisional; keep ALC out of compression during the first call.')
    transmit = args.transmit
    if not transmit and sys.stdin.isatty():
        transmit = ask('Enable later mail calls from this station? (y/n)', 'y').lower() in ('y', 'yes')
    report = args.pskreporter
    if not report and grid and sys.stdin.isatty():
        report = ask('Tell the public map at pskreporter.info which stations you hear, with your callsign '
                     'and grid square? (y/n)', 'n').lower() in ('y', 'yes')
    write_station(path, rig=rig, call=call, grid=grid, cat=cat, ptt=ptt, audio_in=audio_in,
                  audio_out=audio_out, licence=licence, regulatory=regulatory, because=because,
                  drive=args.drive, power=args.power, transmit=transmit, pskreporter=report,
                  radio=radio, keying=keying)
    print(f'Saved {path}. Setup has not transmitted.')
    if transmit and (sys.platform == 'win32' or (rig == 'generic' and 'cat' in radio)):
        print('On the first call, watch ALC and lower tx_drive in that file if it moves.')
    elif transmit:
        print('Run hfmodem console rig drive to measure the drive at operating power.')
    return 0


def eligible(peers, cfg, mode, band=None, *, system='wl'):
    from . import roster
    permitted = roster.licensed(mode, cfg)
    result = []
    for peer in peers:
        if peer.get('inactive_since') or peer.get('kind', 'mail') != 'mail':
            continue
        listed = gateways.systems(peer)
        if system not in (listed or ('wl',)):
            continue
        if system == 'wl' and mode == 'pactor' and peer.get('advertised_mode') and not re.search(r'\b[34]\b', peer['advertised_mode']):
            continue
        if band and peer['band_m'] != band:
            continue
        if not roster.hours_open(peer.get('hours', ''), datetime.now(timezone.utc).hour)[0]:
            continue
        if permitted(peer):
            result.append(peer)
    if cfg.station.grid and result:
        from hfcapture import grid_to_latlon, distance_km
        home = grid_to_latlon(cfg.station.grid)
        def distance(peer):
            try:
                return distance_km(home, grid_to_latlon(peer['grid']))
            except (ValueError, KeyError, IndexError):
                return float('inf')
        result.sort(key=lambda peer: (distance(peer), peer['centre_hz']))
    return result


def compose_mail(recipient, subject, body):
    """A normal text message, not kept anywhere yet; no B2F knowledge is needed by the operator."""
    from . import mail
    if not recipient or any(c.isspace() for c in recipient) or not subject or any(c in subject for c in '\r\n'):
        raise ValueError('Enter one callsign or email address and a subject on one line.')
    message = mail.written(mail.envelope(recipient, '', subject, body))
    if question := mail.lost(subject, body):
        print(f'Winlink cannot carry these characters, which will arrive as question marks: {question}')
    return message


def resend_command(mode, args, peer):
    channel = args.peer if args.peer and args.band else peer['id']
    words = ['hfmodem', 'wl', 'mail', mode, channel,
             *(['--band', str(args.band)] if args.band else []),
             *([f'--sid={args.sid}'] if args.sid else []), '--send', 'again']
    return subprocess.list2cmdline(words) if sys.platform == 'win32' else shlex.join(words)


def inbox():
    """Show the newest received Winlink mail."""
    from contextlib import closing
    from hfmodem.winlink import decompress
    from hfmodem.winlink.message import Message
    from . import mail
    with closing(mail.room()) as store:
        rows = [r for r in store.inbox() if r['form'] == 'wl' and r['raw']][:10]
    if not rows:
        print('No received mail saved yet.')
        return 0
    for row in reversed(rows):
        message = Message.parse(decompress(row['raw']))
        print('\n' + mail.display_message(message, save_with=f"hfmodem mail save {row['id']}"))
        print(f"Open: hfmodem mail read {row['id']}")
    return 0


MAIL_MODEMS = [('PACTOR: steady when signals are weak or fading', 'pactor'),
               ('VARA HF: fast when signals are good', 'vara'),
               ('ARDOP: usually slower; suits short messages', 'ardop'),
               ('Robust Packet', 'rpr'),
               ('Data2G', 'data2g'),
               ('Mercury', 'mercury'),
               ('Aether HF', 'aether'),
               ('Ion HF', 'ion'),
               ('OHF 2800', 'ohf2800'),
               ('MODEM73', 'modem73'),
               ('Sabir', 'sabir')]


def winlink_parser(verbs=()):
    parser = argparse.ArgumentParser(prog='hfmodem wl mail', description='Set up, choose a gateway and exchange Winlink mail. Ctrl-C stops the session.',
                                     epilog=f'Mail commands: {", ".join(verbs)}. Each has its own --help.' if verbs else None)
    from hfmodem.core import rxwidth
    rxwidth.add_choice(parser)
    parser.add_argument('mode', nargs='?', choices=[mode for _, mode in MAIL_MODEMS], help='mail modem')
    parser.add_argument('peer', nargs='?', help='gateway callsign or full channel ID')
    parser.add_argument('--dial', type=int, metavar='HZ', help='USB dial for an OHF 2800 or MODEM73 call')
    parser.add_argument('--bw', type=int, choices=(500, 2400, 2800), help='width with --dial (MODEM73 2400, OHF 2800 default 2800)')
    parser.add_argument('--band', type=int, help='only gateways on this band, in metres')
    parser.add_argument('--sid', default='', help='client name and version to announce; defaults to [station] client_sid')
    parser.add_argument('--refresh', action='store_true', help='bring the station list up to date first')
    parser.add_argument('--csv', type=Path, help='read a saved winlink.org channel CSV offline (PACTOR, VARA, ARDOP or RPR)')
    parser.add_argument('--dry-run', action='store_true', help='preview the mail call without opening hardware')
    parser.add_argument('--execute', action='store_true', help='start the reviewed call without another prompt')
    parser.add_argument('--install-system-deps', action='store_true', help='install missing radio tools')
    parser.add_argument('--send', metavar='FILE|outbox|again',
                        help='send a saved message, the outbox or the last unfinished mail and also fetch mail')
    parser.add_argument('--to', help='send a text message to this callsign or email address')
    parser.add_argument('--subject', help='subject for --to')
    parser.add_argument('--body', help='text for --to; otherwise ask interactively')
    parser.add_argument('--inbox', action='store_true', help='read saved received mail; no radio or network needed')
    return parser


RECEIVE_ONLY = 'Station is receive-only. Run hfmodem console setup --replace --transmit to enable explicit calls.'


def call_words(mode, peer, send=None, client_sid=None, rx_width=None, *, system='wl'):
    """The console command for one mail call. Without a send it only receives."""
    words = [mode, 'fly', peer['id'], '--mail', system, '--sense', '--no-witness', '--prepare-radio']
    if mode in ('ohf2800', 'modem73') and peer.get('manual'):
        words[2] = peer['call']
        words += ['--dial', str(peer['dial_hz']), '--bw', str(peer['bw_hz'])]
    if rx_width:
        words += ['--rx-width', rx_width]
    if client_sid is not None:
        words += [f'--mail-sid={client_sid}']
    if mode in ('vara', 'ardop'):
        words += ['--bw', str(peer['bw_hz'])]
    if mode == 'vara':
        words += ['--direction', 'tx' if send else 'rx']
    return words + (['--send', str(send)] if send else [])


def any_radio_plan(cfg, peer):
    """What a call sets on a radio with no profile of its own, how it keys it, and what is left to the person."""
    from . import station
    profile, ptt = cfg.resolved_profile, cfg.rig.ptt
    mode = station.said_mode(cfg.rig.mode)
    power = [] if cfg.declared_power_w is None else [f'{cfg.declared_power_w:g} W RF power']
    if ptt.backend == 'cat':
        line = profile.get('ptt_type', 'RIG')
        key = 'CAT command' if line == 'RIG' else line
    else:
        key = 'its VOX' if ptt.backend == 'vox' else ptt.line.upper()
    if cfg.rig.cat == 'none':
        settings = ', '.join([f'{peer["dial_hz"] / 1000:.3f} kHz', mode, *power])
        return [f'The call will ask you to set {settings} on the radio, and then key it by {key}.']
    facts = station.radio_facts(profile)
    able = [(mode, not facts or facts.sets_mode), *((watts, bool(cfg.rig.max_watts or facts and facts.watts) and (not facts or facts.sets_power))
                                                          for watts in power)]
    sets = ', '.join(['the frequency', *(what for what, can in able if can)])
    by_hand = [what for what, can in able if not can]
    hints = radios.MENUS.get(profile.get('radio_model') or profile.get('model'), ())
    return [f'The call will set {sets}, and key the radio by {key}.',
            *([station.set_by_hand(by_hand)] if by_hand else []), *('On the radio: ' + hint for hint in hints)]


def call_plan(cfg, mode, peer, send=None, *, system='wl'):
    """What one mail call will do, for the operator to read before starting it."""
    from . import station
    if cfg.selected_rig in station._MAIL_DATA_SETTINGS:
        power = 'the RF power set on the radio' if cfg.declared_power_w is None else f'{cfg.declared_power_w:g} W RF power'
        setup = [f'The call will set DATA USB, the radio data-audio route and {power}, '
                 f'and key the radio by {cfg.rig.ptt.line.upper()}.']
    else:
        setup = any_radio_plan(cfg, peer)
    from hfmodem.core.config import MAIL_SYSTEMS
    label = 'OHF 2800' if mode == 'ohf2800' else mode.upper()
    return [f'{MAIL_SYSTEMS[system]} · {label} mail via {peer["call"]}, {peer["dial_hz"]/1000:.3f}kHz USB. '
            + ('Send and receive.' if send else 'Receive mail.'),
            *setup,
            *(['After connecting, ARDOP can wait about 20 seconds to learn whether the gateway has Burst, '
               'its faster mode. That pause is normal.'] if mode == 'ardop' else [])]


def needs_password():
    """Ask for the Winlink password where the station has none. Whether it was asked for."""
    from hfmodem.core import config
    if os.environ.get(config.PASSWORD_ENV) or config.password_file():
        return False
    if not sys.stdin.isatty():
        raise ValueError('A Winlink password is needed. Run interactively for the hidden prompt, or keep it in ~/.winlink-pw. Nothing was opened.')
    password = getpass.getpass('Winlink password (hidden, not saved): ').strip()
    if not password:
        raise ValueError('No password entered; nothing was opened.')
    os.environ.update({config.PASSWORD_ENV: password, config.PASSWORD_TYPED_ENV: '1'})
    return True


def winlink(argv, verbs=()):
    from hfmodem.core import config
    from . import drafts, logbook, mail, station
    parser = winlink_parser(verbs)
    if argv and not argv[0].startswith('-') and argv[0] not in dict(map(reversed, MAIL_MODEMS)):
        parser.error(f'{argv[0]!r} is neither a mail modem ({", ".join(mode for _, mode in MAIL_MODEMS)}) '
                     f'nor a command ({", ".join(verbs)})')
    args = parser.parse_args(argv)
    if args.inbox:
        return inbox()
    from . import capability
    capability.check('winlink', 'dependencies')
    if args.send and args.to:
        raise ValueError('Choose a saved message or --to, not both.')
    if (args.subject or args.body) and not args.to:
        raise ValueError('--subject and --body need --to.')
    if args.dry_run and args.execute:
        raise ValueError('Choose --dry-run or --execute.')
    client_sid = config.client_sid(args.sid, path=operator.station_file()) if args.sid else None
    retry = mail.unfinished() if args.send == mail.AGAIN else None
    if not operator.station_file().is_file():
        setup(['--install-system-deps'] if args.install_system_deps else [])
    cfg = config.load(operator.station_file())
    mode = args.mode or choose('Mail modem', MAIL_MODEMS)
    if slow := station.vox_warning(mode, cfg):
        print(slow)
    from . import roster, modes
    profile = modes.resolve(mode)
    incoming = retry and retry['p2p'] and retry['mode'] == mode and retry['peer'].get('incoming')
    if args.bw and args.dial is None or args.dial is not None and mode not in ('ohf2800', 'modem73'):
        raise ValueError('Use --dial HZ and --bw with OHF 2800 or MODEM73.')
    if args.dial is None and mode != 'ohf2800' and (args.refresh or args.csv or not incoming and not roster.peers(profile)):
        print('Loading the Winlink stations on the air now…')
        print('\n'.join(gateways.refresh([mode], csv_path=args.csv)))
    listed = roster.peers(profile)
    if args.dial is not None:
        listed = [gateways.direct(args.peer, args.dial, args.bw, args.band, mode=mode)]
    elif mode == 'ohf2800' and not listed and not incoming:
        raise ValueError('Give a call and --dial HZ for OHF 2800.')
    if incoming:
        listed = [retry['peer'], *(p for p in listed if p['id'] != retry['peer']['id'])]
    candidates = eligible(listed, cfg, mode, args.band)
    if retry and retry['p2p']:
        candidates = [p for p in candidates if p['call'].upper() == retry['p2p']]
    if not args.band and not args.peer and sys.stdin.isatty() and candidates:
        bands = sorted({p['band_m'] for p in candidates}, reverse=True)
        band = choose('Band your antenna is ready for', [(f'{b} metres', b) for b in bands], default=bands.index(20) if 20 in bands else 0)
        candidates = [p for p in candidates if p['band_m'] == band]
    if args.peer:
        wanted = args.peer.upper()
        candidates = [p for p in candidates if wanted in (p['id'].upper(), p['call'].upper())]
    if not args.peer and not retry:
        from . import mailgate
        mailgate.book().show(print, 'wl', mode, args.band)
    if not candidates and retry and retry['p2p']:
        raise ValueError(f'This message is for {retry["p2p"]}.')
    if not candidates:
        raise ValueError('No listed gateways fit your selected band, licence and operating hours. Try another band or refresh. '
                         'The Technician profile offers HF data only on 10 m.')
    peer = choose('Choose a gateway' + (' (nearest first)' if cfg.station.grid else ''), [(f'{p["call"]} · {p["band_m"]}m · '
                  f'{p["dial_hz"]/1000:.3f}kHz USB' + (f' · {p["qth"]}' if p.get('qth') else ''), p) for p in candidates[:12]])
    if retry:
        mail.retry_paths(retry, peer['call'])
    send, message = args.send, None
    recipient = args.to
    if not send and not recipient and sys.stdin.isatty():
        action = choose('Winlink mail task', [('Receive mail', 'receive'), ('Send a text message and receive mail', 'send')])
        if action == 'send':
            recipient = ask('To (callsign or email address)')
    if recipient:
        subject = args.subject or ask('Subject')
        body = args.body if args.body is not None else ask('Message text')
        message = compose_mail(recipient, subject, body)
    summary, *expect = call_plan(cfg, mode, peer, send or message)
    print(summary)
    if args.dry_run:
        from hfmodem.operator.bootstrap import console
        with tempfile.TemporaryDirectory() as directory:
            if message:
                # The plan reads a file; the outbox gets the message only when a call is to send it.
                send = Path(directory) / f'{message.mid}.b2f'
                send.write_bytes(message.render())
            return console(call_words(mode, peer, send, client_sid, args.rx_width) + ['--dry-run'])
    queued = None
    try:
        dependencies(args.install_system_deps)
        print('\n'.join(expect))
        if not args.execute and ask('Start this mail call? (y/n)', 'y').lower() not in ('y', 'yes'):
            print('Cancelled; nothing transmitted.')
            return 0
        if not cfg.station.transmit:
            # Explicitly enabling the saved station is a separate operator choice.
            raise ValueError(RECEIVE_ONLY)
        prompted = needs_password()
        if message:
            queued = mail.queue(message)
    finally:
        if message and queued is None:
            draft = drafts.save(dict(to=recipient, cc='', subject=subject, body=body), [])
            print(f'Your message is kept as a draft: hfmodem wl mail new --draft {draft["id"]}')
    if message:
        send = queued
        print(f'Message saved in the outbox: {message.subject} → {recipient}')
    elif send and send not in (mail.OUTBOX, mail.AGAIN):
        send = Path(send).expanduser().resolve()
    since = datetime.now(timezone.utc)
    from . import view
    operation = view.Operation()
    guided = mail.GUIDED.set(operation)
    try:
        from hfmodem.operator.bootstrap import console
        result = console(call_words(mode, peer, send, client_sid, args.rx_width) + ['--execute'])
        if not result and not operation.failure:
            print('Read saved mail with: hfmodem wl mail --inbox')
        return result
    finally:
        mail.GUIDED.reset(guided)
        if prompted:
            os.environ.pop(config.PASSWORD_ENV, None)
            os.environ.pop(config.PASSWORD_TYPED_ENV, None)
        if send:
            records = logbook.records(profile, call=peer['call'])
            record = records[0] if records and logbook.started(records[0]) >= since else None
            if record and mail.pending(record):
                if mail.may_have_arrived(record):
                    print(mail.UNCONFIRMED.format('This command') + ':')
                else:
                    print(mail.unsent(record) + ' To try again, run')
                print('  ' + resend_command(mode, args, peer))
            elif not record and not operation.launched and (queued or send == mail.OUTBOX):
                waiting = [queued] if queued else mail.queued()
                if waiting:
                    print(mail.unsent({'outbox': waiting}))
        if operation.failure:
            print(operation.failure)
