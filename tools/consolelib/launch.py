# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from __future__ import annotations

import codecs
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
from datetime import datetime, timezone
import glob
import io
import json
import math
import os
from pathlib import Path
from queue import Empty
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

from hfhost import executables
from hfhost._lifecycle_worker import worker as lifecycle_worker
from hfhost.lifecycle import on_windows_worker
from hfmodem.core import claim as hardware, down, ftdx10, goodbye, hamlib, posix
from hfmodem.core.config import cat_line_argv
from hfmodem.core.generic_cat import LOCAL_HOSTS
from hfmodem.core.hamlib import rigctld_port
from hfmodem.core.launcher_args import MAIL_VALUES, mail_words
from hfmodem.core.band import AMATEUR_HF_BANDS
from hfmodem.core.native import KILL_WAIT_S, OPEN_TIMEOUT_S, REAP_GRACE_S, spawn_native
from hfmodem.core.recording import control_launch
from hfmodem.core.rigs import CAT_BACKENDS, mode_passband, refuse_device_in_test, resolve_profile
from hfmodem.station import client, handover
from rig_client import CAT_UNKEY_CONFIRMED_STATUSES, CAT_UNKEY_UNCONFIRMED

from . import launch_io
from .operator import data_root, mode_root, station_file
from .launch_io import ENCODING, ERRORS, Reader

ROOT = Path(__file__).resolve().parents[2]
PORTED = frozenset({'check', 'power', 'listen', 'down', 'bench'})
CAT_PTT_FLIGHTS = frozenset({'vara', 'vara-mail'})
#: Mail flights a private station of ours runs: the lane, and the name on the line that announces one.
STATION_MAIL = {'rpr-mail': ('rpr', 'RPR'), 'mercury-mail': ('mercury', 'Mercury'), 'data2g-mail': ('data2g', 'Data2G'),
                'aether-mail': ('aether', 'Aether HF'), 'ion-mail': ('ion', 'Ion HF')}
MAIL_FLIGHTS = CAT_PTT_FLIGHTS | {'ardop', 'ardop-mail', *STATION_MAIL}
LAST_FLIGHTS = frozenset({'sabir', 'vara-chat', 'pactor-chat', 'chat', 'vara-txcal', 'rtty', 'pounce'})
#: The attended chats: the script each runs once the rig is on the dial, and its leading flag.
CHATS = {'vara-chat': ('kestrel_host.py', ('--chat',)), 'pactor-chat': ('chat_terminal.py', ('--pactor',)),
         'chat': ('chat_terminal.py', ('--all-protocols',))}
AVAILABLE = PORTED | {'pactor', 'pactor-answer', 'preflight'} | MAIL_FLIGHTS | LAST_FLIGHTS
RECORDING_VERBS = ('pactor', 'vara', 'ardop', *STATION_MAIL, 'sabir', 'rtty', 'listen', 'pounce')

CHILD_STOP_S = 45.0
READER_CLOSE_S = 1.5
DAEMON_STOP_S = 5.0
DOWN_WAIT_S = 90.0
WITNESS_ALIGN_S = 120.0
CLAIM_CLOSE_S = 1.0
#: The dial, in Hz, that the person at a radio without CAT says it is on.
DIAL_SET = 'HFMODEM_DIAL_SET'
READOUT_S = 15.0
ACKNOWLEDGE_S = 30.0
CAT_QUERY_S = 3.0
NATIVE_COMMAND_S = 10.0
# rigctl waits out its 2 s serial timeout after each raw command the radio does not
# answer, and a Yaesu answers no setter. The FTDX10's tune sends four, so 8 s of that
# batch pass in silence with the radio set as asked.
SILENT_SETTER_S = 2.0
DAEMON_READY_S = 12.0
DAEMON_POLL_S = .1
TUNE_QUERY_S = 5.0
TUNE_SETTLE_S = 1.0
TUNE_ATTEMPTS = 3
TUNE_RETRY_S = .2
# A flight can unwind its worker and witness, sweep children twice (possession
# and lease), and reap down. Native stopping includes its published grace,
# escalation and the two subsequent waits in stop_native.
DAEMON_UNWIND_S = REAP_GRACE_S + 1 + 2 * KILL_WAIT_S + 2 * DAEMON_STOP_S
UNWIND_GRACE_S = (5 * CHILD_STOP_S + 3 * READER_CLOSE_S + DAEMON_UNWIND_S
                  + hardware.ADMISSION_TIMEOUT + DOWN_WAIT_S + WITNESS_ALIGN_S + 3 * CLAIM_CLOSE_S
                  + READOUT_S + CHILD_STOP_S + READER_CLOSE_S)


def native_budget(words):
    """Seconds for one rigctl run of `words`; a raw query is `XX;` or `XX0;`, a setter longer."""
    return NATIVE_COMMAND_S + SILENT_SETTER_S * sum(
        word == 'w' and len(command) > 4 for word, command in zip(words, words[1:]))


def pounce_stage_bounds():
    from hfmodem.core.busy import POUNCE_WINDOW_S, WINDOW_S
    native = (hardware.ADMISSION_TIMEOUT + OPEN_TIMEOUT_S + NATIVE_COMMAND_S
              + REAP_GRACE_S + 2 * KILL_WAIT_S)
    tcp_tune = TUNE_QUERY_S * (len(ftdx10.session_batch(0).splitlines()) + len(ftdx10.READBACK.splitlines()))
    return dict(launch=hardware.ADMISSION_TIMEOUT, cleanup=down.SETTLE_S,
                daemon=hardware.ADMISSION_TIMEOUT + OPEN_TIMEOUT_S + DAEMON_READY_S + CAT_QUERY_S + DAEMON_POLL_S,
                power=2 * (CAT_QUERY_S + native),
                tuning=CAT_QUERY_S + max(2 * CAT_QUERY_S + TUNE_QUERY_S + 4 * native,
                                        tcp_tune + TUNE_SETTLE_S)
                       + SILENT_SETTER_S * (1 + len(ftdx10.filter_commands())),
                sense=ACKNOWLEDGE_S + max(WINDOW_S, 2 * POUNCE_WINDOW_S),
                receive_level=ACKNOWLEDGE_S + 2, modem_start=ACKNOWLEDGE_S,
                capture_start=hardware.ADMISSION_TIMEOUT)


def pounce_acknowledge(wait):
    return math.ceil(sum(pounce_stage_bounds().values()) + int(wait))


@contextmanager
def daemon_cleanup_bound():
    started = time.monotonic()
    deadline = started + down.SETTLE_S
    previous = signal.getitimer(signal.ITIMER_REAL)
    handler = signal.getsignal(signal.SIGALRM)
    replace = not previous[0] or previous[0] > down.SETTLE_S
    def expired(*_):
        raise hardware.ClaimError('daemon cleanup deadline expired')
    if replace:
        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, max(.001, deadline - time.monotonic()))
    try:
        yield deadline
        if time.monotonic() >= deadline:
            expired()
    finally:
        if replace:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, handler)
            if previous[0]:
                signal.setitimer(signal.ITIMER_REAL,
                                 max(.001, previous[0] - (time.monotonic() - started)), previous[1])


@contextmanager
def unwind_bound(seconds):
    if os.name != 'nt':
        yield
        return
    previous, started = posix.itimer_left(), time.monotonic()
    posix.set_itimer(min(previous, seconds) if previous else seconds)
    try:
        yield
    finally:
        if previous:
            posix.set_itimer(max(.001, previous - (time.monotonic() - started)))
        else:
            posix.cancel_itimer()


class DaemonReader(Reader):
    def _run(self):
        decoder = codecs.getincrementaldecoder(ENCODING)(errors=ERRORS)
        try:
            for block in self._blocks():
                self.output.write(decoder.decode(block))
                self.output.flush()
            self.output.write(decoder.decode(b'', final=True))
            self.output.flush()
        except BaseException as exc:
            self.error = exc
        finally:
            self.done.set()

    def __init__(self, stream, output):
        self.output = output
        super().__init__(stream)


@contextmanager
def environment(values):
    previous = dict(os.environ)
    os.environ.update(values)
    try:
        yield
    finally:
        # Put back only what changed: a clear() would leave every variable briefly unset
        # for any thread that reads the environment meanwhile.
        for name in os.environ.keys() - previous.keys():
            del os.environ[name]
        for name, value in previous.items():
            if os.environ.get(name) != value:
                os.environ[name] = value


def positional(label, value, *, integer=True):
    if value.startswith('-'):
        raise Failure(f"<{label}> was given the flag '{value}'. Put {label} in before the flags -- "
                      f'otherwise it is read as {label} and every flag after it lands one place to the left.')
    return int(value) if integer else value


def key_arguments(words):
    arguments, force, flagged = [], False, False
    for group in mail_words(words):
        word = group[0]
        if word == '--force':
            force = flagged = True
        elif word == 'force':
            raise Failure("say --force -- a bare 'force' is not a flag")
        else:
            if word.startswith('-'):
                flagged = True
            if not flagged:
                raise Failure(f"'{word}' is one positional more than this verb takes -- the usage "
                              'at the top of onair.sh says what each verb reads, and its flags come after')
            arguments.extend(group)
    return arguments, force


def station_arguments(verb, words):
    result, iterator = [], iter(words)
    for group in mail_words(iterator):
        word = group[0]
        flag, separator, _ = word.partition('=')
        if flag in {'--mycall', '--idcall'}:
            if not separator:
                next(iterator, None)
        elif word in {'--cwid-optional', '--mail-fetch', '--mail-radiopost'} or flag in MAIL_VALUES:
            if word in MAIL_VALUES and len(group) == 1:
                raise Failure('mail flag needs a value')
            result.extend(group)
        else:
            raise Failure(f'unknown {verb} flag {word}')
    return result


class Failure(Exception):
    def __init__(self, message, code=1):
        super().__init__(message)
        self.code = code


class Interrupted(KeyboardInterrupt):
    def __init__(self, signum):
        self.code = 128 + signum


class MailControl:
    """A station that reads its stops from a pipe. It has its own session, so a terminal's
    Ctrl-C reaches it once, through here. SIGUSR2 is a caller's copy of the first one."""

    def __init__(self, seconds):
        self.seconds, self.code = seconds, 0
        self.process = self.deadline = None
        self.sent = 0

    def attach(self, process):
        self.process = process

    def stop(self, signum, frame):
        self.code = self.code or 128 + signum
        self.sent += 1
        now = time.monotonic()
        self.deadline = (now + self.seconds if self.deadline is None else
                         min(self.deadline, now + goodbye.LAUNCHER_ANSWER_S))
        self.send()

    def ask(self, signum, frame):
        if self.deadline is None:
            self.stop(signal.SIGINT, frame)

    def send(self):
        if self.process is not None and self.sent:
            count, self.sent = self.sent, 0
            try:
                self.process.stdin.write(b'stop\n' * count)
                self.process.stdin.flush()
            except (BrokenPipeError, OSError):
                pass

    def poll(self):
        self.send()
        if self.overdue():
            raise Interrupted(self.code - 128)

    def overdue(self):
        return self.deadline is not None and time.monotonic() >= self.deadline

    @contextmanager
    def signals(self):
        previous = {sig: signal.signal(sig, self.stop)
                    for sig in (signal.SIGINT, signal.SIGTERM, posix.SIGHUP)}
        if hasattr(signal, 'SIGUSR2'):
            previous[signal.SIGUSR2] = signal.signal(signal.SIGUSR2, self.ask)
        try:
            yield
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


@contextmanager
def signals():
    def stop(signum, frame):
        raise Interrupted(signum)
    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, posix.SIGHUP)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def copies_ignored():
    """A caller's copy of a Ctrl-C can come at any time, and must not end the cleanup."""
    if not hasattr(signal, 'SIGUSR2') or threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.signal(signal.SIGUSR2, lambda *_: None)
    try:
        yield
    finally:
        signal.signal(signal.SIGUSR2, previous)


#: The workers that close their link on the first Ctrl-C.
CLOSED_BY_INTERRUPT = frozenset({'vara', 'vara-mail', 'ardop client', 'ardop-mail'})


@contextmanager
def forward_qrt(process, enabled=True, *, ready=None):
    """Pass a request to close the link on to the modem, once.

    With `ready`, Ctrl-C is such a request when `ready()` is true. A terminal gives
    the modem its own Ctrl-C as well, so the second one stops it with no help from here.
    A `process` of None is a launcher below this one, which has its own Ctrl-C and
    passes it on: this one only waits for it.

    Yields whether the modem has had its time, to close or after a second Ctrl-C to stop,
    and must be ended from here.
    """
    sig = getattr(signal, 'SIGUSR2', None)
    if not enabled or sig is None:
        yield lambda: False
        return
    sent, end = False, None
    unwinding = UNWIND_GRACE_S if process is None else 0

    def request(signum, _frame):
        nonlocal sent, end
        if signum == signal.SIGINT and not ready():
            raise KeyboardInterrupt
        if ready and end is None:
            end = time.monotonic() + goodbye.LAUNCHER_S + unwinding
        elif signum == signal.SIGINT:
            end = min(end, time.monotonic() + goodbye.LAUNCHER_ANSWER_S + unwinding)
        if not sent and process is not None:
            sent = True
            try:
                process.send_signal(sig)
            except ProcessLookupError:
                pass

    previous = {s: signal.signal(s, request) for s in ((sig, signal.SIGINT) if ready else (sig,))}
    try:
        yield lambda: end is not None and time.monotonic() >= end
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)


def say(message):
    print(f'\n\033[1m== {message}\033[0m', flush=True)


@contextmanager
def phase(name):
    path = os.environ.get('HFMODEM_LAUNCH_LOG')
    if not path:
        yield
        return
    started = time.monotonic()
    def record(event):
        try:
            with open(path, 'a', encoding=ENCODING, errors=ERRORS) as log:
                log.write(f'{datetime.now().astimezone().isoformat(timespec="milliseconds")} '
                          f'pid={os.getpid()} mono={time.monotonic():.3f} {name} {event}\n')
        except OSError as exc:
            # Diagnostic failures must not prevent hardware cleanup.
            print(f'launcher phase log {path}: {exc}', file=sys.stderr, flush=True)
    record('BEGIN')
    try:
        yield
    except BaseException as exc:
        record(f'ERROR after {time.monotonic() - started:.3f}s: {exc!r}')
        raise
    else:
        record(f'END after {time.monotonic() - started:.3f}s')


def arguments(argv):
    words, log = [], None
    iterator = iter(argv)
    for group in mail_words(iterator):
        word = group[0]
        flag, separator, value = word.partition('=')
        if flag in MAIL_VALUES and not flag.startswith('--mail-password'):
            if word in MAIL_VALUES and len(group) == 1:
                raise Failure(f'{word} needs a value', 2)
            words.extend(group)
        elif flag in {'--log', '--mail-password', '--mail-password-file',
                    '--capture-id', '--capture-root', '--capture-parent-id', '--capture-parent-kind'}:
            if not separator:
                value = group[1] if len(group) == 2 else next(iterator, None)
                if value is None:
                    raise Failure(f'{flag} needs a value')
            if flag == '--log':
                log = value
            elif flag.startswith('--mail-password'):
                os.environ['WINLINK_PASSWORD'] = (Path(value).read_text().rstrip('\n')
                    if flag.endswith('-file') else value)
        else:
            words.append(word)
    return words, log


def recording_selection(argv):
    """Take the run-wide recording selection out of argv, wherever it stands, as onair.sh does."""
    words, explicit, record, run_dir, no_record = [], None, None, None, False
    iterator = iter(argv)
    for group in mail_words(iterator):
        word = group[0]
        flag, separator, value = word.partition('=')
        if flag in MAIL_VALUES:
            if word in MAIL_VALUES and len(group) == 1:
                raise Failure(f'{word} needs a value', 2)
            words.extend(group)
        elif flag in {'--recording', '--record', '--run-dir'}:
            if not separator:
                try:
                    value = next(iterator)
                except StopIteration:
                    raise Failure(f'{flag} needs a value', 2) from None
            if flag == '--recording':
                explicit = value
            elif flag == '--record':
                record = value
            else:
                run_dir = value
        elif word == '--no-record':
            no_record = True
        else:
            words.append(word)
    return words, dict(explicit=explicit, record=record, no_record=no_record), record or run_dir


def recording_line(verb, selection):
    """The run's one recording line, carrying the off warning when one is owed.

    One line on one stream: a warning on stderr beside the selection on stdout
    ran together mid-line in a merged transcript."""
    if not verb.startswith(RECORDING_VERBS):
        return None
    from hfmodem.core.recording import resolve_recording
    warned = []
    try:
        selected = resolve_recording(selection['explicit'], record=selection['record'],
                                     no_record=selection['no_record'], report=warned.append)
    except ValueError as exc:
        raise Failure(str(exc), 2) from None
    return f'Recording: {selected.policy} ({selected.source})' + ''.join(
        f" -- {warning.removeprefix('Recording off: ')}" for warning in warned)


class Transcript:
    def __init__(self, stream, output):
        self.stream, self.output = stream, output

    def write(self, text):
        self.output.write(text)
        self.output.flush()
        return self.stream.write(text)

    def flush(self):
        self.stream.flush()
        self.output.flush()

    def isatty(self):
        return self.stream.isatty()


@contextmanager
def transcript(name):
    if not name:
        yield
        return
    root = Path(os.environ.get('HFMODEM_DATA_DIR', ROOT / 'operator-data'))
    path = root / 'working' / datetime.now().strftime('onair-%m%d-%H%M') / f'{name}.log'
    path.parent.mkdir(parents=True, exist_ok=True)
    from hfmodem.core.session_transcript import SessionTranscript, ENVIRONMENT
    with path.open('a', encoding=ENCODING, errors=ERRORS) as output:
        # A console-owned transcript also includes its preparation and teardown.
        with SessionTranscript(output).console(os.environ.get(ENVIRONMENT, path.resolve())):
            print(f'  transcript: {path}', flush=True)
            yield


def tree_line():
    if os.environ.get('ONAIR_TREE'):
        return
    def git(*words):
        return subprocess.check_output(['git', '-C', str(ROOT), *words],
                                       stderr=subprocess.DEVNULL, text=True, encoding=ENCODING,
                                       errors=ERRORS, timeout=2).rstrip('\n')
    try:
        head, branch = git('rev-parse', '--short', 'HEAD'), git('rev-parse', '--abbrev-ref', 'HEAD')
        dirty = ', '.join(line[3:] for line in git('status', '--porcelain', '--untracked-files=no').splitlines())
        line = f'  tree: {head} ({branch}) ' + (f'dirty — {dirty}' if dirty else 'clean')
    except (OSError, subprocess.SubprocessError):
        line = '  tree: unknown'
    os.environ['ONAIR_TREE'] = line
    print(line, flush=True)


class Launcher:
    @phase('configuration')
    def __init__(self):
        from . import claim
        self.claim = claim
        from hfmodem.core import config
        path = os.environ.get('HFMODEM_STATION')
        self.cfg = config.load(path) if path else None
        self.name, self.profile = ((self.cfg.selected_rig, self.cfg.resolved_profile)
                                  if self.cfg else resolve_profile()[:2])
        ports = [os.environ.get(env) or self.profile.get(field, '')
                 for field, env in (('cat_port', 'CAT_PORT'), ('ptt_port', 'PTT_PORT'))]
        self.cat_port, self.ptt_port = ports
        if self.cat_keying or self.vox_keying:
            self.ptt_port = ''
            ports[1] = ''
        refuse_device_in_test(*ports)
        self.audio_in = self.cfg.audio.input if self.cfg else self.profile.get('audio_device', '')
        self.audio_out = self.cfg.audio.output if self.cfg else self.profile.get('audio_device', '')
        os.environ.update(HFMODEM_RIG=self.name, AUDIO_IN=self.audio_in, AUDIO_OUT=self.audio_out)
        executable = hamlib.executable_path('rigctl', required=False, prefer_local=True)
        if executable:
            os.environ['PATH'] = str(Path(executable).parent) + os.pathsep + os.environ.get('PATH', '')
        self.descriptor = self.admission = self.daemon = None
        self.daemon_readers = []
        self.admitted = self.cleaned = False
        self.attempted = False
        self.after_down = None
        self.destination = None
        self.cat_unkey_unconfirmed = False
        self._cat_survivors_pending = False

    def require_cat_unkey(self):
        if self.cat_unkey_unconfirmed:
            raise Failure('rig may be keyed; unkey it at the rig now. Ordinary CAT is blocked.',
                          CAT_UNKEY_UNCONFIRMED)

    @property
    def cat_keying(self):
        from .station import cat_ptt
        return cat_ptt(self.profile)

    @property
    def vox_keying(self):
        return self.profile.get('ptt_backend') == 'vox'

    @property
    def generic_cat_keying(self):
        return self.name == 'generic' and self.cat_keying

    @property
    def ptt_device(self):
        """What the modems' --ptt-device names: a port, or a generic rig's `cat` or `vox`."""
        return 'cat' if self.generic_cat_keying else 'vox' if self.vox_keying else self.ptt_port

    def owner_commands(self, commands, *, extended=True):
        self.require_cat_unkey()
        from . import station
        selection = station.resolve_selection(self.name)
        with station.driver_session(selection, descriptor=self.descriptor) as driver:
            from hfmodem.core.x6100_pc import HEADERS
            aliases = {'\\' + name: short for short, name in HEADERS.items() if not short.startswith('\\')}
            replies = []
            for line in commands:
                if not line or line == 'q':
                    continue
                head, _, args = line.lstrip('+').partition(' ')
                replies.append(driver.command(aliases.get(head, head) + (' ' + args if args else '')))
        if extended:
            return '\n'.join(replies) + '\n'
        return '\n'.join(line.partition(':')[2].strip() for reply in replies
                         for line in reply.splitlines() if line.partition(':')[0] in
                         {'Frequency', 'Mode', 'Passband', 'Level Value', 'Func', 'Power mW'}) + '\n'

    @property
    def rigctld_port(self):
        return rigctld_port(rig=self.cfg.rig if self.cfg else None)

    @property
    def cat_backend(self):
        return CAT_BACKENDS[self.cfg.rig.cat if self.cfg else self.profile.get('cat', 'rigctld')]

    @property
    def by_hand(self):
        """Whether the radio has no CAT, so a person sets its dial."""
        return bool(self.cfg and self.cfg.rig.cat == 'none')

    @property
    def relayed(self):
        """Whether the radio is reached through somebody else's rigctld."""
        return 'radio_model' in self.profile

    def require_cat(self, *, transmit=False):
        if transmit and self.by_hand and not os.environ.get(DIAL_SET):
            raise Failure('with no CAT the frequency is known only when you set it. Mail calls from the console '
                          'ask you to; chat and the other flights need CAT to tune')
        if self.generic_cat_keying or self.cat_port or (not transmit and self.cfg and self.cfg.rig.cat == 'none'):
            return
        how = ('list_ports' if os.name == 'nt' else
               'ls /dev/cu.*' if sys.platform == 'darwin' else 'ls /dev/serial/by-id/*')
        nodes = sorted(glob.glob('/dev/cu.usbserial-*') + glob.glob('/dev/cu.usbmodem*')
                       if sys.platform == 'darwin' else glob.glob('/dev/serial/by-id/*'))
        attached = '\n'.join('     ' + node for node in nodes) or '     (nothing — is the interface plugged in?)'
        raise Failure(f'''no serial ports configured — CAT_PORT is not set. That is a station setting,
   not a fault: device names differ on every machine, so these launchers ship
   with none rather than with one that is right here and wrong at the next rig.

     CAT_PORT   the rig's CAT interface — rigctld and rigctl own this one
     PTT_PORT   the line whose RTS keys the rig. Leave it unset on a
                two-interface adapter, where it derives from CAT_PORT

   Find yours with '{how}' — attached right now:
{attached}

   Then, in your shell profile so it outlives this session:
     export CAT_PORT=<the CAT interface above>''')

    def require_hamlib(self):
        if not all(executables.executable_path(name) for name in ('rigctl', 'rigctld')):
            raise Failure('hamlib is not on PATH, and nothing here can tune or key a radio without it.\n'
                          f'   rigctl {executables.executable_path("rigctl") or "not found"}, '
                          f'rigctld {executables.executable_path("rigctld") or "not found"}\n\n'
                          '     brew install hamlib          # or your package manager\n\n'
                          '   For a build of your own, name its bin directory and the launchers will put\n'
                          '   it on PATH for everything they start:\n\n'
                          f'     export HAMLIB_BIN={os.environ.get("HAMLIB_BIN", "<bin dir>")}\n\n'
                          '   Check with: command -v rigctl rigctld')

    @contextmanager
    def lease(self, verb):
        handover.borrow(station_file())
        saved = hardware.vacate()
        previous = os.environ.get('RIG_CLAIMED')
        descriptor = None
        try:
            devices = hardware.Devices(self.cat_port, self.ptt_port, self.audio_in, self.audio_out,
                CAT_BACKENDS[self.cfg.rig.cat if self.cfg else self.profile.get('cat', 'rigctld')])
            with phase('claim acquisition'):
                descriptor = hardware.acquire('shell', verb if verb in {'power', 'pounce'} else 'launch', devices=devices)
            if os.name != 'nt' and descriptor.fd != 9:
                os.dup2(descriptor.fd, 9, inheritable=False)
                hardware.close(descriptor)
                descriptor = hardware.ClaimDescriptor(9)
            os.environ['RIG_CLAIMED'] = str(hardware.claim_path())
            with self.claim.stopping():
                yield descriptor
        finally:
            with self.claim.uninterrupted():
                try:
                    if descriptor is not None:
                        try:
                            if not self._cat_survivors_pending:
                                with unwind_bound(CHILD_STOP_S):
                                    self.claim.end_children()
                        except BaseException:
                            hardware.close(descriptor)
                            raise
                        else:
                            with unwind_bound(CLAIM_CLOSE_S):
                                (hardware.release if self.cleaned else hardware.close)(descriptor)
                            print('CLAIM RELEASED' if self.cleaned else 'CLAIM CLOSED', flush=True)
                finally:
                    if previous is None:
                        os.environ.pop('RIG_CLAIMED', None)
                    else:
                        os.environ['RIG_CLAIMED'] = previous
                    hardware.restore(saved)

    @contextmanager
    def possession(self, verb, *, parent=False):
        if os.name == 'nt':
            from hfmodem.core import winproc
            winproc.declare_grace(UNWIND_GRACE_S)
        inherited = bool(os.environ.get('RIG_CLAIMED'))
        with (self.claim.stopping() if inherited else self.lease(verb)) as owned:
            with phase('claim inheritance/admission setup'):
                self.descriptor = hardware.received() if inherited else owned
                print('CLAIM INHERITED' if inherited else 'CLAIM ACQUIRED', flush=True)
                self.admission = hardware.received(launch=True) if inherited else hardware.inherited(owned, launch=True)
            backend = self.cat_backend
            try:
                with signals():
                    yield
            finally:
                with self.claim.uninterrupted(), phase('launcher cleanup'):
                    # The child sweep includes the native TCP delegate.
                    # Down inventories and ends workers before its CAT proof;
                    # sweep the remaining children after that delegate closes.
                    defer_children = backend == 'rigctld'
                    off_only = self.cat_unkey_unconfirmed
                    can_reap = not off_only
                    try:
                        self.admission.failed()
                        if off_only:
                            print('  rig may be keyed; unkey it at the rig now. '
                                  'Only recovery OFF is permitted.', flush=True)
                            can_reap = self.recover_cat_off()
                        if can_reap and not defer_children and (off_only or not inherited or os.name == 'nt'):
                            with phase('end children'), unwind_bound(CHILD_STOP_S):
                                self.claim.end_children()
                        # Bash preserves the configured TCP delegate for down's
                        # CAT proof. Serial CAT instead needs the port released.
                        if can_reap and backend != 'rigctld':
                            self.close_daemon()
                        if off_only:
                            self.cleaned = False
                        elif self.admitted or parent and not inherited and self.attempted:
                            from . import cleanup
                            with phase('cleanup down'), unwind_bound(hardware.ADMISSION_TIMEOUT + DOWN_WAIT_S):
                                code, output = cleanup.run(self.descriptor,
                                    [sys.executable, str(ROOT / 'tools/onair.py'), 'down'],
                                    DOWN_WAIT_S, encoding=ENCODING, errors=ERRORS)
                            print(output, end='', flush=True)
                            if code != 0:
                                raise Failure('cleanup failed')
                            self.cleaned = True
                            if self.after_down is not None:
                                try:
                                    self.worker('readout', internal=True, timeout=READOUT_S,
                                        command=[sys.executable, str(ROOT / 'tools/onair.py'),
                                                 '--readout', str(self.after_down), self.audio_in])
                                except (Failure, hardware.ClaimError, OSError, subprocess.SubprocessError):
                                    print(f'  readout abandoned after {READOUT_S:g}s', flush=True)
                        else:
                            print('CLAIM NOT ADMITTED launcher initialization or termination failed', flush=True)
                    finally:
                        try:
                            if can_reap and backend == 'rigctld':
                                self.close_daemon()
                        except BaseException:
                            self.cleaned = False
                            raise
                        finally:
                            try:
                                if can_reap and defer_children and (off_only or not inherited or os.name == 'nt'):
                                    with phase('end children'), unwind_bound(CHILD_STOP_S):
                                        self.claim.end_children()
                            except BaseException:
                                self.cleaned = False
                                raise
                            finally:
                                if inherited:
                                    with unwind_bound(CLAIM_CLOSE_S):
                                        hardware.close(self.descriptor)
                                    print('CLAIM CLOSED', flush=True)
                    if off_only and not self.cat_unkey_unconfirmed:
                        raise Failure('CAT recovery OFF accepted; flight failed; RF unknown', 1)

    def recover_cat_off(self):
        from . import station
        from hfmodem.core.rig import RigError
        self.cleaned = False
        self._cat_survivors_pending = True
        try:
            with phase('CAT survivor wait'), unwind_bound(CHILD_STOP_S):
                if not self.claim.wait_cat_survivors(self.descriptor, CHILD_STOP_S):
                    return False
            self._cat_survivors_pending = False
            driver = station.station_driver(station.resolve_selection(self.name))
            with phase('CAT recovery OFF'), unwind_bound(driver.fatal_cleanup_budget_s + CLAIM_CLOSE_S):
                result = driver.fatal_cleanup()
            print(f'  {result}', flush=True)
            self.cat_unkey_unconfirmed = not result.startswith(
                ('daemon accepted recovery OFF;', 'rigctl sent recovery OFF;', 'RTS and DTR of '))
        except (Failure, RigError, hardware.ClaimError, OSError, subprocess.SubprocessError) as exc:
            print(f'  CAT recovery unavailable: {exc}; RF unknown', flush=True)
        return not self._cat_survivors_pending

    def _daemon_cancelled(self):
        if getattr(self, '_daemon_stopped', False):
            return True
        if os.name == 'nt' and threading.current_thread() is lifecycle_worker.thread:
            lifecycle_worker.checkpoint()
            return any(request is None or request.is_call(Launcher.close_daemon, self)
                       for request in lifecycle_worker.pending)
        return False

    @on_windows_worker
    def close_daemon(self):
        self._daemon_stopped = True
        if self.daemon is None:
            return
        from hfcapture import stop_native, close_native
        try:
            with phase('stop rigctld'), unwind_bound(DAEMON_UNWIND_S):
                stop_native(self.daemon, timeout=DAEMON_STOP_S)
        finally:
            for reader in self.daemon_readers:
                with unwind_bound(READER_CLOSE_S):
                    if not reader.close():
                        raise Failure('rigctld output reader did not stop')
            if not self.daemon.alive():
                close_native(self.daemon, stopped=True)
                self.daemon = None

    def pending_line(self, stage):
        admission = self.admission
        return f'CLAIM PENDING {stage}' if admission is not None and admission.active else ''

    def pending(self, stage):
        # Each preparation stage renews an external admission wait, as bash's claim_pending does.
        line = self.pending_line(stage)
        if line:
            print(line, flush=True)

    @phase('launcher admission')
    def admit(self):
        self.admission.opened()
        self.admitted = True

    @phase('hardware preflight')
    def require_hardware(self, *, transmit=False):
        self.require_cat(transmit=transmit)
        if os.name == 'nt' and transmit:
            from hfmodem.core import posix
            try:
                posix.require_native_deadman()
            except OSError as exc:
                raise Failure(str(exc)) from exc
        disabled = (self.cfg and self.cfg.resolved_profile.get('ptt_port') == ''
                    and self.cfg.resolution_sources.get('ptt_port') == 'station-toml')
        if not self.ptt_port and not disabled and not self.cat_keying and not self.vox_keying:
            from hfmodem.core.ptt import derive_ptt_port
            try:
                self.ptt_port = derive_ptt_port(self.cat_port)
            except ValueError as exc:
                raise Failure(str(exc) + '\nset PTT_PORT or [rig.profiles.<rig>] ptt_port to the line that keys this rig, and run again') from exc
            os.environ['PTT_PORT'] = self.ptt_port
        refuse_device_in_test(self.cat_port, self.ptt_port)
        if os.name == 'nt' and not self.cat_keying:
            from hfmodem.core import serialline
            try:
                serialline.require_roles(self.cat_port, self.ptt_port)
            except OSError as exc:
                raise Failure(str(exc)) from exc
        for label, port, message in (
            ('CAT', self.cat_port, 'is the rig on and cabled?'),
            ('PTT', self.ptt_port, 'set PTT_PORT if the key is not on the second interface of the CAT adapter')):
            if label == "CAT" and self.generic_cat_keying and not (
                    self.profile.get('model') and (self.cfg is None or self.cfg.rig.host in LOCAL_HOSTS)):
                # Somebody else's rigctld has the port.
                continue
            if port and os.name != 'nt' and not hamlib.networked(port) and not Path(port).exists():
                raise Failure(f'{label} port {port} missing — {message}')

    @phase('codecs')
    def codecs(self):
        import sounddevice as sd
        from hfmodem.core.devices import find_device
        print(f'  CAT {self.cat_port} / PTT {self.ptt_device} present', flush=True)
        hardware.inherited(self.descriptor)
        self.require_hamlib()
        print(f'  rigctl {executables.executable_path("rigctl")}', flush=True)
        try:
            for kind, name in (('in', self.audio_in), ('out', self.audio_out)):
                index = find_device(name, kind, required=True)
                print(f"  codec {kind:<3} {index}: {sd.query_devices(index)['name']}", flush=True)
        except SystemExit as exc:
            print(str(exc), file=sys.stderr, flush=True)
            raise Failure(f"the modems cannot bind '{self.audio_in}' — the line above says why") from None

    def tcp(self, commands, timeout=CAT_QUERY_S):
        self.require_cat_unkey()
        requests = [line for line in commands.splitlines() if line and line != 'q']
        if self.cat_keying:
            return self.owner_commands(requests, extended=any(line.startswith('+') for line in requests))
        extended = bool(requests) and all(line.startswith('+') for line in requests)
        framed = os.name == 'nt' and (extended or len(requests) == 1)
        # Do not pipeline q on Windows: rigctld closes its socket immediately
        # and Winsock can abort the connection before we have read the reply.
        # Read the known reply boundary, then let our socket close send EOF.
        payload = ''.join(line + '\n' for line in requests) if framed else commands
        deadline = time.monotonic() + timeout
        reply, completed = bytearray(), 0
        try:
            with phase(f'rigctld TCP {requests!r}'), socket.create_connection(('127.0.0.1', self.rigctld_port), timeout=timeout) as connection:
                connection.settimeout(max(.001, deadline - time.monotonic()))
                connection.sendall(payload.encode())
                while True:
                    connection.settimeout(max(.001, deadline - time.monotonic()))
                    block = connection.recv(4096)
                    if not block:
                        break
                    reply.extend(block)
                    # Each extended command has its own RPRT terminator. Raw
                    # Yaesu setters have no serial reply, so Hamlib can spend a
                    # full serial timeout on EACH one. Budget per command, not
                    # per batch; arbitrary bytes do not extend the deadline.
                    statuses = len(re.findall(r'^RPRT -?\d+\r?\n',
                        ftdx10.normal(reply.decode(errors='replace')), re.M))
                    if extended and statuses > completed:
                        completed = statuses
                        deadline = time.monotonic() + timeout
                    # Windows rigctld may reset, or leave the socket open,
                    # after the final reply. Its framing proves completion;
                    # EOF and the optional closing q's RPRT add no evidence.
                    if framed and (completed >= len(requests) if extended
                                   else reply.endswith((b'\n', b'\0'))):
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError('reply deadline expired')
        except OSError as exc:
            raise type(exc)(f'rigctld TCP {requests!r}: {exc}; '
                            f'completed {completed}/{len(requests)}, '
                            f'partial reply {bytes(reply)!r}') from exc
        return ftdx10.normal(reply.decode(errors='replace'))

    def native(self, *words):
        self.require_cat_unkey()
        if self.cat_keying:
            arity = {'f': 0, 'm': 0, 'F': 1, 'M': 2, 'l': 1, 'L': 2, 'u': 1, '2': 3}
            commands = []
            at = 0
            while at < len(words):
                size = arity[words[at]] + 1
                commands.append(' '.join(map(str, words[at:at + size])))
                at += size
            return subprocess.CompletedProcess(words, 0, self.owner_commands(commands, extended=False), '')
        from hfcapture import native_command
        argv = [executables.executable_path('rigctl', required=True), '-P', 'NONE', '-m', str(self.profile['model']),
                '-r', self.cat_port, '-s', str(self.profile.get('baud', 38400)), *cat_line_argv(self.profile)]
        argv += list(map(str, words))
        return native_command(argv, timeout=native_budget(words), descriptor=self.descriptor)

    def query(self, commands, pattern, *fallback):
        try:
            reply = self.tcp(commands).splitlines()[0]
        except (OSError, IndexError):
            reply = ''
        if not re.fullmatch(pattern, reply):
            try:
                reply = self.native(*fallback).stdout.split('\n', 1)[0].strip()
            except (hardware.ClaimError, OSError, subprocess.SubprocessError):
                reply = ''
        return reply

    def power(self, dial):
        self.require_cat_unkey()
        self.pending('daemon')
        if self.cat_keying:
            from hfmodem.core.rig import RigError
            from . import cat_owner, station
            selection = station.resolve_selection(self.name)
            try:
                with station.driver_session(selection, descriptor=self.descriptor) as driver:
                    cat_owner.report_power(selection, driver)
            except (RigError, ValueError, OSError):
                print('  TX power: CAT did not answer; power setting unavailable', flush=True)
            return
        if self.cfg and self.cfg.rig.cat == 'none':
            print('  TX power: as set by hand; no CAT to read it', flush=True)
            return
        level = self.query('\\get_level RFPOWER\nq\n', r'[0-9.]+', 'l', 'RFPOWER')
        if not re.fullmatch(r'[0-9.]+', level):
            print('  TX power: CAT did not answer; power setting unavailable', flush=True)
            return
        from hfmodem.core.cat import power_scale

        def ask(line):
            return self.query(line + '\nq\n', r'[\w.-]+', *line.lstrip('\\').split())

        scale = power_scale(self.profile, ask, saved=self.cfg.rig.max_watts if self.cfg else None)
        if scale:
            print(f'  TX power: RFPOWER {level} -> {float(level) * scale:.1f} W setting', flush=True)
        else:
            print(f'  TX power: RFPOWER {level} (setting)', flush=True)

    @phase('rigctld startup')
    @on_windows_worker
    def start_daemon(self, *, dummy=False, operator=False):
        if getattr(self, '_daemon_stopped', False):
            if not operator:
                raise Failure('launcher deliberately stopped; explicit operator start required')
            if self.daemon is not None:
                raise Failure('rigctld retirement unresolved')
            self._daemon_stopped = False
        if self._daemon_cancelled():
            raise Failure('launcher deliberately stopped; explicit operator start required')
        self.require_cat_unkey()
        if self.cat_keying:
            return
        bind = hamlib.rigctld_bind()
        if not dummy:
            self.require_cat(transmit=True)
        if self.relayed:
            host, _, port = self.cat_port.rpartition(':')
            try:
                socket.create_connection((host, int(port)), timeout=CAT_QUERY_S).close()
            except OSError as exc:
                raise Failure(f'no rigctld answers at {self.cat_port}, where the station file says yours is. '
                              f'Start it, then call again ({exc})') from exc
            os.environ['RIGCTLD_PORT'] = str(self.rigctld_port)
        dummy = dummy or self.by_hand
        # Inventory before spawning preserves the old daemon's CAT handoff.
        self.stop_daemons()
        argv = [hamlib.rigctld_path(), '-P', 'NONE', '-m', '1' if dummy else str(self.profile['model'])]
        if not dummy:
            argv += ['-r', self.cat_port, '-s', str(self.profile.get('baud', 38400))]
        argv += ['--set-conf=ptt_type=None', *([] if dummy else cat_line_argv(self.profile))]
        if dummy:
            argv += ['-T', '127.0.0.1']
        elif bind:
            argv += ['-T', bind]
        argv += ['-t', str(self.rigctld_port)]
        with phase('rigctld spawn/handle acknowledgement'):
            if self._daemon_cancelled():
                raise Failure('launcher deliberately stopped; explicit operator start required')
            down.clear_daemon_stop()
            self.daemon = spawn_native(argv, claim_fd=self.descriptor,
                long_lived=not dummy, device=None if dummy else self.cat_port, owned=True)
        if self._daemon_cancelled():
            self.close_daemon()
            raise Failure('launcher deliberately stopped during daemon launch')
        self.daemon_readers = [DaemonReader(stream, sys.stderr)
                               for stream in (self.daemon.stdout, self.daemon.stderr) if stream is not None]
        with phase('rigctld ptt_type confirmation'):
            deadline = time.monotonic() + DAEMON_READY_S
            while self.daemon.alive() and time.monotonic() < deadline:
                if self._daemon_cancelled():
                    self.close_daemon()
                    raise Failure('launcher deliberately stopped during daemon startup')
                try:
                    if self.relayed:
                        hamlib.silence('127.0.0.1', self.rigctld_port)
                    reply = self.tcp('\\get_conf ptt_type\nq\n', min(CAT_QUERY_S, deadline - time.monotonic()))
                    if 'ptt_type=None' in reply or reply.strip() == 'None':
                        if self._daemon_cancelled():
                            self.close_daemon()
                            raise Failure('launcher deliberately stopped during daemon startup')
                        return
                except OSError:
                    pass
                time.sleep(DAEMON_POLL_S)
            raise Failure('rigctld did not confirm ptt_type=None within 12 s')

    def dial_exchange(self, dial):
        """Set the dial through rigctld and return the reply that reads it back.

        rigctld can close a finished client's descriptor twice, so a connection
        accepted onto that number, such as one right after `tune_channel`'s probe,
        loses its socket unanswered. Every command here is a setter or a query
        that keys nothing, so the whole exchange is repeated, a bounded number of
        times."""
        def answered(commands, timeout=CAT_QUERY_S):
            reply = self.tcp(commands, timeout)
            if not reply.strip():
                raise ConnectionResetError(f'rigctld closed {commands!r} unanswered')
            return reply
        for attempt in range(1, TUNE_ATTEMPTS + 1):
            try:
                if self.name == 'ftdx10':
                    return answered(ftdx10.session_batch(dial), TUNE_QUERY_S)
                answered(f'+\\set_freq {dial}\nq\n')
                return answered('+\\get_freq\nq\n', TUNE_QUERY_S)
            except OSError as exc:
                if attempt == TUNE_ATTEMPTS:
                    raise Failure(f'DIAL UNVERIFIED -- rigctld failed the dial exchange {attempt} times:\n'
                                  f'   {exc}\n'
                                  '   The channel this would key on is unknown.') from exc
                print(f'  rigctld dropped the dial exchange ({exc}); attempt {attempt + 1} '
                      f'of {TUNE_ATTEMPTS}', flush=True)
                time.sleep(TUNE_RETRY_S)

    def hold_dial(self, dial, got, read, tune):
        from hfmodem.core.dialcheck import hold_dial
        from hfmodem.core.rig import RigError

        def reading():
            hz = str(read())
            return int(hz) if hz.isdigit() else None
        try:
            return hold_dial(dial, reading, tune, got=got, error=lambda why: Failure(f'DIAL MISMATCH -- {why}'))
        except (OSError, RigError) as exc:
            raise Failure(f'DIAL UNVERIFIED -- {exc}') from exc

    @phase('tune and verify')
    def tune(self, dial):
        if self.cat_keying:
            return self.tune_owner(dial)
        reply = self.dial_exchange(dial)
        if self.name == 'ftdx10':
            got = ftdx10.session_frequency(reply, daemon=True)
        else:
            match = re.search(r'^Frequency: (\d+)$', reply, re.M)
            got = match[1] if match else ''
        if not got.isdigit():
            raise Failure('DIAL UNVERIFIED -- the rig reported no frequency, so the\n'
                          '   channel this would key on is unknown. Ask the operator what the display reads.')
        got = self.hold_dial(dial, int(got), lambda: self.daemon_field('get_freq', 'Frequency'),
                             lambda hz: self.tcp(f'+\\set_freq {hz}\nq\n'))
        print(f'  dial {got} verified', flush=True)
        if self.name == 'ftdx10':
            ftdx10.session_report(reply, daemon=True)
            time.sleep(TUNE_SETTLE_S)
            try:
                readback = self.tcp(ftdx10.READBACK, TUNE_QUERY_S)
            except OSError as exc:
                ftdx10.readback_report(str(exc), rc=1, daemon=True)
            else:
                ftdx10.readback_report(readback, daemon=True)
        elif self.name == 'ft891':
            try:
                reply = self.tcp('+\\set_level PREAMP 0\n+\\get_level PREAMP\nq\n')
            except OSError as exc:
                print(f'  !! IPO unverified (rigctl: {exc})', flush=True)
                return
            part = ftdx10.daemon_part(reply, 'set_level: PREAMP 0', 'get_level: PREAMP')
            error = ftdx10.reply_failure(part, daemon=True)
            readings = re.findall(r'^(-?\d+)$', part, re.M)
            if error or not readings:
                print(f'  !! IPO unverified (rigctl: {error or "no PREAMP reading (exit 0)"})', flush=True)
            else:
                print('  IPO verified' if readings[0] == '0' else f'  !! PREAMP reads {readings[0]} (not IPO)', flush=True)

    def worker(self, verb, *, internal=False, seconds=None, command=None, ready=None, control=None,
               handles=None, timeout=None, service=None, acknowledge=ACKNOWLEDGE_S, closes=False):
        admission = hardware.inherited(self.descriptor, launch=True)
        process = reader = None
        forwarding = ExitStack()
        admitted = False
        if command and not internal and verb != 'pounce':
            self.pending('modem')
        deadline = time.monotonic() + acknowledge
        expires = time.monotonic() + timeout if timeout is not None else None
        end = None
        try:
            with phase(f'{verb} worker spawn/admission acknowledgement'):
                options = {'stdin': subprocess.PIPE} if control else {}
                if (verb == 'ardop' and command or control) and os.name != 'nt':
                    # A terminal's Ctrl-C is not for these: an ARDOP client closes the call before
                    # its modem may end, and a controlled station reads its stops from the pipe.
                    options['own_session'] = True
                env, passed = control_launch(os.environ)
                if self.cat_keying:
                    env = dict(env, PTT_PORT='')
                passed['handles'] = {**(handles or {}), **passed.get('handles', {})}
                process = self.claim.spawn(self.descriptor, command or [sys.executable, '-u', str(ROOT / 'tools/onair.py'),
                    '--worker', verb, self.audio_in], role='python', env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    **options, **passed)
                self.attempted = True
            closing = closes or verb in CLOSED_BY_INTERRUPT
            overdue = forwarding.enter_context(forward_qrt(
                None if closes else process, verb == 'pactor' or closing,
                ready=(lambda: admitted) if closing else None))
            if control:
                control.attach(process)
            reader = Reader(process.stdout, lines=True)
            def pump():
                # Bound each drain so a talkative modem cannot starve stopping.
                for _ in range(128):
                    try:
                        print(reader.queue.get_nowait(), end='', flush=True)
                    except Empty:
                        break
                if reader.error:
                    raise reader.error
            while True:
                if service:
                    service()
                try:
                    line = reader.queue.get(timeout=.05)
                    if line.rstrip() == 'CLAIM ADMITTED' and not admitted:
                        admitted = True
                        admission.failed()
                        admission = None
                        if not internal:
                            self.admit()
                        if seconds is not None:
                            end = time.monotonic() + seconds
                        if ready:
                            ready(process, pump)
                    else:
                        if not admitted and line.startswith('CLAIM PENDING'):
                            # A child still preparing renews its wait, as bash's claim_pending does.
                            deadline = max(deadline, time.monotonic() + acknowledge)
                        print(line, end='', flush=True)
                except Empty:
                    pass
                if (overdue() or control and control.overdue()) and process.poll() is None:
                    print('  the modem does not answer; ending it', flush=True)
                    if not closes:
                        # Its keying line falls with it, and a radio keyed by CAT gets the recovery OFF.
                        process.kill()
                    if not control:
                        raise Interrupted(signal.SIGINT)
                if control:
                    control.poll()
                if reader.error:
                    raise reader.error
                if expires is not None and time.monotonic() >= expires:
                    raise Failure(f'{verb} deadline expired')
                if not admitted and time.monotonic() >= deadline:
                    raise Failure('CLAIM NOT ADMITTED child exited or acknowledgement timed out')
                if end is not None and time.monotonic() >= end and process.poll() is None:
                    with unwind_bound(CHILD_STOP_S):
                        self.claim.end_child(process)
                    end = None
                if process.poll() is not None and reader.eof.is_set() and reader.queue.empty():
                    break
                if process.poll() is not None and not reader.eof.is_set():
                    if end is None or end > time.monotonic() + 2:
                        end = time.monotonic() + 2
                    elif time.monotonic() >= end:
                        raise Failure('CLAIM NOT ADMITTED child output did not close')
            if control and control.code:
                raise Interrupted(control.code - 128)
            if not admitted:
                code = 128 - process.returncode if command and process.returncode < 0 else process.returncode
                raise Failure('CLAIM NOT ADMITTED child exited or acknowledgement timed out', code or 1)
            return 128 - process.returncode if command and process.returncode < 0 else process.returncode
        finally:
            forwarding.close()
            try:
                if process is not None:
                    with unwind_bound(CHILD_STOP_S):
                        self.claim.end_child(process)
            finally:
                if control and process is not None:
                    process.stdin.close()
                if admission is not None:
                    admission.failed()
                if reader is not None:
                    with unwind_bound(READER_CLOSE_S):
                        if not reader.close():
                            raise Failure('launcher output reader did not stop')
                    process.stdout.close()

    def cat_worker(self, verb, **kwargs):
        # An interrupted worker cannot license a fresh CAT owner.
        self.cat_unkey_unconfirmed = True
        try:
            rc = self.worker(verb, **kwargs)
        except Exception as exc:
            raise Failure(str(exc), CAT_UNKEY_UNCONFIRMED) from exc
        # An abrupt exit carries no OFF verdict, even when it resembles an ordinary error.
        self.cat_unkey_unconfirmed = rc not in CAT_UNKEY_CONFIRMED_STATUSES
        return rc

    def stop_daemons(self):
        if self.cat_keying:
            self.cat_free()
            return
        self.pending('daemon')
        if os.name == 'nt':
            return
        from hfmodem.core.down_posix import Posix, load_settings, within
        from hfmodem.core.native import NativeChild
        with daemon_cleanup_bound() as deadline:
            settings, audio = load_settings()
            inventory = Posix(settings, audio, client)
            rows = inventory.table()
            matched = {r.pid for r in hardware.holders(self.descriptor, deadline=deadline)}
            stopped = False
            for pid in rows:
                if time.monotonic() >= deadline:
                    raise hardware.ClaimError('daemon cleanup deadline expired')
                if pid != os.getpid() and within(pid, os.getpid(), rows) and 'rigctld' in rows[pid][2] and pid in matched:
                    child = NativeChild(pid, rows[pid][3], None, None, None)
                    result = self.claim.end_child(child)
                    if result is False:
                        raise hardware.ClaimError(f'rigctld pid {pid} did not stop')
                    stopped |= result is True
            if stopped:
                down.record_daemon_stop(self.descriptor)

    def cat_free(self):
        self.pending('cat-free')
        if self.generic_cat_keying or not self.cat_port or hamlib.networked(self.cat_port):
            return
        if os.name == 'nt':
            import serial
            from hfmodem.core import serialline
            port = serialline.open_port(serial.Serial, self.cat_port, baudrate=self.profile.get('baud', 38400),
                                        rts=False, dtr=False, write_timeout=.25)
            port.close()
            return
        held = subprocess.run(['lsof', self.cat_port], capture_output=True, text=True,
                              encoding=ENCODING, errors=ERRORS, timeout=5)
        if held.returncode == 0 and held.stdout.strip():
            for line in held.stdout.splitlines():
                print('  ' + line, flush=True)
            raise Failure(f'{self.cat_port} is held, and shrike opens it directly -- it would read no\n'
                          '   frequency back and refuse the run (QSY UNVERIFIED). Stop the holder above,\n'
                          '   or run tools/onair.sh down, and call again.')

    def tune_channel(self, dial):
        if self.cat_keying:
            return self.tune(dial)
        if self.by_hand:
            if os.environ.get(DIAL_SET) != str(dial):
                raise Failure(f'the radio was set by hand to {os.environ.get(DIAL_SET)} Hz, and this call is on {dial} Hz')
            mode = self.profile.get('mode', 'PKTUSB')
            self.tcp(f'+\\set_freq {dial}\n+\\set_mode {mode} {mode_passband(self.profile, 3000)}\nq\n')
            print(f'  dial {dial} as set by hand', flush=True)
            return
        try:
            with socket.create_connection(('127.0.0.1', self.rigctld_port), timeout=CAT_QUERY_S):
                pass
        except OSError:
            self.tune_native(dial)
        else:
            self.tune(dial)

    def tune_owner(self, dial):
        self.require_cat_unkey()
        from . import station
        from hfmodem.core.rig import RigError
        selection = station.resolve_selection(self.name)
        with station.driver_session(selection, descriptor=self.descriptor) as driver:
            driver.set_freq(dial)
            try:
                got = driver.freq()
            except RigError as error:
                if self.name == 'generic':
                    raise Failure(f'DIAL UNVERIFIED -- the radio did not give its frequency ({error})') from error
                print(f'  warning: dial {dial} configured; CAT readback unavailable: {error}', flush=True)
            else:
                print(f'  dial requested {dial}, CAT reads {got}', flush=True)
                self.hold_dial(dial, got, driver.freq, driver.set_freq)

    def tune_native(self, dial):
        if self.cat_keying:
            return self.tune_owner(dial)
        if self.name == 'ftdx10':
            commands = ['-o', 'V', 'VFOA', 'F', 'VFOA', dial, 'f', 'VFOA', 'w', 'MD0C;',
                        'L', 'VFOA', 'AGC', 0, 'l', 'VFOA', 'AGC',
                        'L', 'VFOA', 'PREAMP', 0, 'l', 'VFOA', 'PREAMP']
            for command in ftdx10.filter_commands():
                commands.extend(['w', command])
            result = self.native(*commands, 'v')
            reply = ftdx10.normal(result.stdout + result.stderr)
            got = ftdx10.session_frequency(reply, result.returncode)
        else:
            self.native('F', dial)
            result = self.native('f')
            got = result.stdout.split('\n', 1)[0].strip()
        if not got.isdigit():
            raise Failure('DIAL UNVERIFIED -- the rig reported no frequency, so the\n'
                          '   channel this would key on is unknown. Ask the operator what the display reads.')

        def settle(got=None):
            return self.hold_dial(dial, got, lambda: self.native('f').stdout.split('\n', 1)[0].strip(),
                                  lambda hz: self.native('F', hz))
        got = settle(int(got))
        print(f'  dial {got} verified', flush=True)
        if self.name == 'ftdx10':
            ftdx10.session_report(reply, result.returncode)
            time.sleep(TUNE_SETTLE_S)
            try:
                result = self.native('w', 'MD0;', 'w', 'SH0;', 'w', 'RF0;', 'w', 'IS0;')
            except (hardware.ClaimError, OSError, subprocess.SubprocessError) as exc:
                ftdx10.readback_report(str(exc), rc=1)
            else:
                ftdx10.readback_report(ftdx10.normal(result.stdout + result.stderr), result.returncode)
            settle()    # The batch read the dial before it set the mode, which can move it.
        elif self.name == 'ft891':
            try:
                result = self.native('L', 'PREAMP', 0, 'l', 'PREAMP')
            except (hardware.ClaimError, OSError, subprocess.SubprocessError) as exc:
                print(f'  !! IPO unverified (rigctl: {exc})', flush=True)
                return
            reply = result.stdout + result.stderr
            readings = re.findall(r'^(-?\d+)$', reply, re.M)
            error = ftdx10.reply_failure(reply, result.returncode)
            if error or not readings:
                print(f'  !! IPO unverified (rigctl: {error or "no PREAMP reading (exit 0)"})', flush=True)
            else:
                print('  IPO verified' if readings[0] == '0' else f'  !! PREAMP reads {readings[0]} (not IPO)', flush=True)

    def gate_channel(self, dial, bandwidth, words, *, modem='pactor'):
        from . import rfgain, sense
        self.pending('gate')
        arguments, force = key_arguments(words)
        wait = 0 if force else int(os.environ.get('POUNCE_WAIT') or '0')
        self.pending('power')
        print(f'  before the gate: setup {time.monotonic() - self.started:.0f}s '
              f'({time.monotonic() - self.started:.0f}s since launch)', flush=True)
        self.pending('tune')
        self.tune_channel(dial)
        if force and modem in ('mercury', 'data2g', 'aether', 'ion'):
            if rfgain.requested():
                self.gate_rx_level(force)
            print('  --force: calling now, without listening first', flush=True)
            return arguments
        if modem == 'vara':
            self.gate_rx_level(force)
            print(f'  occupancy check delegated to ready VARA caller (wait budget {wait}s)', flush=True)
            return [*(['--force'] if force else []), *arguments,
                    '--pounce-wait', str(wait), '--listen-first', '8']
        waiting = dict(gain=rfgain.Waiting(self.descriptor)) if wait and rfgain.requested() else {}
        with self.capture() as opened:
            rc = sense.sense_channel(dial, modem, bandwidth, wait, device=self.audio_in, opened=opened,
                environ=dict(os.environ, CLAIM_PENDING_LINE=self.pending_line('sense')), **waiting)
        if rc == 2:
            raise Failure(f"no '{self.audio_in}' input — this station cannot hear the channel, so it may not call on it")
        if rc == 3:
            raise Failure('', 3)
        if rc == 5:
            ident, kind, at = (sense.ROOT / 'logs/sense/host-free').read_text().split()
            print(f'  host {ident} free on {dial} — {kind}, calling now', flush=True)
            os.environ.update(HOST_FREE_IDENT=ident, HOST_FREE_AT=at)
        elif rc:
            if not force:
                raise Failure(f'channel in use, and the {wait}s wait budget is spent — listen first, '
                              'or pass --force to override', 4)
            print('  --force: calling anyway over an occupant', flush=True)
        # The gap a pounce waited for does not last while the gain is stepped.
        self.gate_rx_level(force, adjust=not wait)
        return arguments

    def gate_rx_level(self, force, *, adjust=True):
        from . import sense
        self.pending('rx-level')
        with self.capture() as opened:
            rc = sense.rx_level(device=self.audio_in, opened=opened,
                                **({} if adjust else {'adjust': False}),
                                **({'descriptor': self.descriptor} if os.environ.get('HFMODEM_RF_GAIN', 'off') != 'off'
                                   or os.environ.get('HFMODEM_ARQ_WIDTH') else {}))
        if rc == 3:
            print('  quiet but live: calling anyway; nothing keyed from here may read back', flush=True)
        elif rc == 2:
            if not force:
                raise Failure(f"no audio from '{self.audio_in}' -- this station cannot hear the channel it is\n"
                              '   about to key on; pass --force to key anyway')
            print('  --force: calling anyway on a codec delivering nothing', flush=True)
        elif rc:
            if not force:
                raise Failure('the receive level cannot carry this arm -- set the\n'
                              '   gain the line above names and call again, or pass --force to key anyway')
            print('  --force: calling anyway on a receiver at that level', flush=True)

    @contextmanager
    def capture(self):
        with self.claim.launch(self.descriptor) as admission:
            def opened():
                # Setup captures release only their own admission, as claim_worker does.
                with redirect_stdout(io.StringIO()):
                    admission.opened()
            try:
                yield opened
            finally:
                if admission.active:
                    print('CLAIM NOT ADMITTED capture open failed', flush=True)

    def key_worker(self, verb, **kwargs):
        """The flight, and after a generic rig keyed by CAT a last OFF where the flight did not confirm its own."""
        return (self.cat_worker if self.generic_cat_keying else self.worker)(verb, **kwargs)

    def mail_flight(self, words, witness=False):
        from .launch_capture import LegacyEvidence
        self.started = time.monotonic()
        evidence = LegacyEvidence()
        verb = words[0]
        vara, station = verb.startswith('vara'), verb in STATION_MAIL
        mail = verb.endswith('-mail')
        if len(words) < 2 or not words[1]:
            raise Failure('gateway callsign')
        if mail and (len(words) < 3 or not words[2]):
            raise Failure('channel centre Hz')
        gateway = words[1]
        default_centre = '7103800' if vara else '7103500'
        centre = positional('centre', (words[2] or default_centre) if len(words) > 2 else default_centre)
        bandwidth, at = ('2300' if vara else '500'), 3
        if verb == 'vara-mail':
            if len(words) > at and not words[at].startswith('-'):
                bandwidth = words[at]
                if bandwidth not in {'500', '2300', '2750'}:
                    raise Failure(f"BW '{bandwidth}' is not one this station calls -- 500, 2300 or 2750")
                at += 1
        elif verb != 'rpr-mail':
            if len(words) > at:
                bandwidth = words[at] or bandwidth
            positional('bandwidth', bandwidth, integer=False)
            at += 1
        dial = centre - 1500
        modem, title = STATION_MAIL.get(verb) or (('vara', 'VARA') if vara else ('ardop', 'ARDOP'))
        self.require_hardware(transmit=True)
        cat_keyed = vara and self.cat_keying
        if os.name == 'nt' and not self.ptt_device and not cat_keyed:
            raise Failure(f'{verb} requires a dedicated PTT port; CAT cannot key this flight')
        with self.possession(verb):
            self.codecs()
            say(f'{title}{" mail" if mail else ""} {os.environ["MYCALL"]} '
                f'{"<->" if mail else "->"} {gateway}, centre {centre} (dial {dial}), BW{bandwidth}')
            if not (self.cat_backend == 'rigctld' and os.environ.get('ONAIR_CAT_DELEGATED') == '1'
                    and os.environ.get('RIG_CLAIMED')):
                self.start_daemon()
            self.power(dial)
            extra = self.gate_channel(dial, bandwidth, words[at:], modem=modem)
            if verb == 'ardop' and extra:
                raise Failure("ardop takes <gw> [centre] [bw] [--force] and "
                              f"nothing after -- '{extra[0]}' would go nowhere")
            if station:
                evidence.session.mkdir(parents=True, exist_ok=True)
                evidence.session = Path(tempfile.mkdtemp(prefix=f'{modem}-', dir=evidence.session))
            self.pending('witness')
            with evidence.witness(self, dial, gateway, enabled=witness):
                if vara:
                    expected = self.expected_model()
                    data = Path(os.environ.get('HFMODEM_DATA_DIR', ROOT / 'operator-data'))
                    keying = (['--cat-ptt'] if cat_keyed else
                              ['--rigctld', f'127.0.0.1:{self.rigctld_port}',
                               '--ptt-device', self.ptt_device, '--line-ptt'])
                    command = [sys.executable, str(ROOT / 'tools/kestrel_connect.py'),
                        '--gateway', gateway, '--mycall', os.environ['MYCALL'], '--bw', bandwidth,
                        '--tx-device', self.audio_out, '--rx-device', self.audio_in,
                        '--freq', f'{dial // 1000}.{dial % 1000:03d}',
                        '--arm', '--expect-model', expected, *keying,
                        *extra, '--run-dir', str(self.destination or evidence.session),
                        '--gateways', str(data / 'cache/winlink-vara-gateways.csv')]
                    rc = (self.cat_worker if cat_keyed else self.worker)(verb, command=command)
                    if cat_keyed and self.cat_unkey_unconfirmed:
                        print('  rig may be keyed; unkey it at the rig now. '
                              'Kestrel did not confirm final CAT OFF and owner cleanup.', flush=True)
                        return CAT_UNKEY_UNCONFIRMED
                    label = 'kestrel_connect.py'
                elif station:
                    rc = self.station_mail(verb, gateway, centre, bandwidth, evidence, extra)
                    label = f'{title} mail'
                else:
                    from .roster import burst_known
                    burst_known()
                    command = [sys.executable, '-m', 'hfmodem.besra.host.run_server',
                        '--radio', self.name, '--rigctld', f'127.0.0.1:{self.rigctld_port}',
                        '--audio-in', self.audio_in, '--audio-out', self.audio_out,
                        '--channel', str(centre), '--bandwidth', bandwidth,
                        '--ptt-device', self.ptt_device, '--line-ptt',
                        '--run-dir', str(self.destination or evidence.session)]
                    if mail:
                        command += ['--mycall', os.environ['MYCALL'], '--call', gateway, '--transmit', *extra]
                        rc = self.key_worker(verb, command=command)
                        label = 'besra run_server'
                    else:
                        rc = self.ardop_call(command, gateway, bandwidth)
                        label = 'ardop_call.py'
                if rc == 2:
                    raise Failure(f'{label} refused its arguments (exit 2) -- NOTHING WAS TRANSMITTED. That is a\n'
                                  '   launcher bug; do not record it as an attempt.')
                cat_ready = True
                if vara and self.cat_port and self.cat_backend == 'serial':
                    try:
                        self.close_daemon()
                        self.stop_daemons()
                    except (Failure, hardware.ClaimError, OSError, subprocess.SubprocessError):
                        print('  VARA CAT cleanup failed -- skipping the contended power query', flush=True)
                        cat_ready, rc = False, rc or 1
                if cat_keyed:
                    # Receiver audio can include our own TX while the rig is keyed.
                    proof = self.prove_unkeyed()
                    rc = rc or proof
                else:
                    if cat_ready:
                        self.power(dial)
                    self.prove_unkeyed()
                return rc

    def expected_model(self):
        """The name the VARA and chat tools refuse to arm without: the profile's radio, or for the
        generic profile the identity the station file declares."""
        names = {'ft891': 'FT-891', 'ftdx10': 'FTDX-10', 'g90': 'G90', 'x6100': 'X6100'}
        if self.by_hand:
            return hamlib.DUMMY_NAME
        if self.relayed:
            return hamlib.NET_NAME
        identity = self.profile.get('identity', self.name)
        if identity in names:
            return names[identity]
        declared = self.cfg.rig.identity if self.cfg else ''
        if not declared and self.profile.get('model'):
            from . import radios
            declared = radios.facts(self.profile['model']).name
        if not declared:
            raise Failure('this keys only a radio it can name: set [rig] identity to the '
                          "model your rigctld reports, e.g. identity = \"IC-7300\"")
        return declared

    def ardop_call(self, command, gateway, bandwidth):
        result = []
        def call(modem, pump):
            for _ in range(40):
                pump()
                try:
                    with socket.create_connection(('127.0.0.1', 8515), timeout=.25):
                        break
                except OSError:
                    time.sleep(.25)
            else:
                raise Failure('besra did not serve on 8515 within 10 s')
            rc = self.worker('ardop client', internal=True, command=[sys.executable, '-u',
                str(ROOT / 'tools/ardop_call.py'), gateway, '90', '--bandwidth', bandwidth,
                '--launcher'], service=pump)
            result.append(rc)
            with unwind_bound(CHILD_STOP_S):
                if self.claim.end_child(modem) is False:
                    raise Failure('besra did not stop')
        self.worker('ardop', command=command, ready=call)
        time.sleep(2)
        return result[0]

    def station_mail(self, verb, gateway, centre, bandwidth, evidence, extra):
        import argparse
        import rpr_mail
        mail = station_arguments(verb, extra)
        parser = argparse.ArgumentParser()
        rpr_mail.mail_flags(parser)
        args = parser.parse_args(mail)
        # Choosing messages reads the same terminal, a line at a time.
        choosing = json.loads(args.mail_receive or '{}').get('choose')
        path = rpr_mail.prepare(os.environ.get('HFMODEM_STATION', str(ROOT / 'station.toml')),
            centre, evidence.session, port=self.rigctld_port, send=args.mail_send, to=args.mail_to, subject=args.mail_subject,
            mode=STATION_MAIL[verb][0])
        print(f'  captures: {evidence.session} (station.toml, capture-*/, mail/)', flush=True)
        bound = rpr_mail.stop_bound(path, cwid_optional=args.cwid_optional)
        if os.name == 'nt':
            from hfmodem.core import winproc
            winproc.declare_grace(UNWIND_GRACE_S + bound)
        control = MailControl(bound)
        # The station reads its stops from a pipe, so the key is read here.
        keys = nullcontext() if choosing else goodbye.keys(lambda: os.kill(os.getpid(), signal.SIGINT))
        with control.signals(), keys:
            rc = self.key_worker(verb, command=[sys.executable, '-u', str(ROOT / 'tools/rpr_mail.py'),
                'run', str(path), gateway, '--bandwidth', str(bandwidth), '--launcher-control', *mail], control=control)
        from hfmodem.station.capture import receive_lane
        if lane := receive_lane(evidence.session):
            evidence.witness_root, evidence.witness_stream = lane
        return rc

    def bench(self, words):
        self.started = time.monotonic()
        self.require_hardware(transmit=True)
        with self.possession('bench'):
            self.codecs()
            if not self.cat_keying:
                self.start_daemon()
            drive = '--find-drive' in words or '--low-power' in words
            say('Measuring drive at operating power' if drive else 'bench (keys into a dummy load)')
            rc = self.key_worker('bench', command=[sys.executable, '-u', str(ROOT / 'tools/rig_bench.py'),
                os.environ['HFMODEM_STATION'], *([] if drive else ['--dummy-load']), *words[1:]])
            proof = self.prove_unkeyed()
            return rc or proof

    def flight(self, words, evidence=None, witness=False):
        self.started = time.monotonic()
        verb = words[0]
        if verb == 'preflight':
            self.require_hardware(transmit=True)
            with self.possession(verb):
                self.codecs()
                if self.cat_backend == 'rigctld':
                    self.start_daemon()
                else:
                    # Native preflight owns CAT itself, exclusively on Windows.
                    self.stop_daemons()
                say('preflight (keys unmodulated; no RF)')
                rc = self.worker('preflight', command=[sys.executable, '-m', 'hfmodem', 'rig',
                    os.environ.get('HFMODEM_STATION', str(ROOT / 'station.toml')), '--preflight'])
                proof = self.prove_unkeyed()
                return rc or proof
        answer = verb == 'pactor-answer'
        if len(words) < 2:
            raise Failure('centre frequency' if answer else 'gateway callsign')
        centre = positional('centre', words[1] if answer else words[2] if len(words) > 2 else '7101500')
        seconds = words[2] if len(words) > 2 else '900'
        if answer:
            positional('seconds', seconds)
        dial, extra = centre - 1500, words[3:]
        self.require_hardware(transmit=True)
        with self.possession(verb):
            if not self.cat_keying and not hamlib.networked(self.cat_port):
                down.record_cat_backend(self.descriptor, 'serial')
            self.codecs()
            if answer:
                say(f'PACTOR-1 answer as {os.environ["MYCALL"]}, centre {centre} (dial {dial}), {seconds}s')
            else:
                say(f'PACTOR-1 {os.environ["MYCALL"]} -> {words[1]}, centre {centre} (dial {dial})')
            try:
                self.stop_daemons()
            except (hardware.ClaimError, OSError, subprocess.SubprocessError) as exc:
                print(f'NOT CONFIRMED: {exc}', file=sys.stderr, flush=True)
            if hamlib.networked(self.cat_port):
                self.start_daemon()
            self.power(dial)
            from .launch_capture import WITNESS_PLACE_S
            self.pending('witness')
            with evidence.witness(self, dial, words[1] if not answer else None, enabled=witness,
                                  place_s=WITNESS_PLACE_S):
                if not answer:
                    os.environ['DXCALL'] = words[1]
                    os.environ.pop('HOST_FREE_IDENT', None)
                    os.environ.pop('HOST_FREE_AT', None)
                    bandwidth = '1' if any(group[0] in {'--pactor1-only', '--pactor2-only', '--p2-mail'}
                                           for group in mail_words(extra)) else ''
                    extra = self.gate_channel(dial, bandwidth, extra)
                self.cat_free()
                command = [sys.executable, '-m', 'hfmodem.shrike.onair', '--transmit',
                    '--serial', self.cat_port, '--ptt-port', self.ptt_port,
                    '--audio-out', self.audio_out, '--audio-in', self.audio_in,
                    '--mycall', os.environ['MYCALL']]
                if not answer:
                    command += ['--dxcall', words[1]]
                command += ['--dial', str(dial)]
                if answer:
                    command += ['--answer', seconds]
                else:
                    hold = '0' if any(group[0] in {'--mail-fetch', '--mail-radiopost', '--mail-send'}
                                      or group[0].startswith('--mail-send=')
                                      for group in mail_words(extra)) else '12'
                    command += ['--retries', '20', '--max-cycles', '48', '--hold', hold]
                command += ['--outdir', str(evidence.session), *evidence.modem_args, *extra]
                # K0NTS-20 12-16 21:06/21:07/21:09Z: witness placement is optional;
                # waiting here after cat-free exhausts admission. No turn-table row applies.
                evidence.ready()
                try:
                    rc = self.worker('pactor', command=command)
                finally:
                    print(f'  captures: {evidence.session}', flush=True)
                if rc == 2:
                    raise Failure('shrike onair refused its arguments (exit 2) -- NOTHING WAS TRANSMITTED. That is a\n'
                                  '   launcher bug; do not record it as an attempt.')
                self.power(dial)
                self.prove_unkeyed()
                return rc

    def sabir(self, words, witness=False):
        from hfmodem.core import config
        from .launch_capture import LegacyEvidence
        if len(words) < 2 or not words[1]:
            raise Failure('authorized clear channel centre Hz required')
        centre = int(words[1])
        dial = centre - 1500
        self.started = time.monotonic()
        self.require_hardware(transmit=True)
        if os.name == 'nt' and not self.ptt_device:
            raise Failure('sabir requires a dedicated PTT port; CAT cannot key this flight')
        with self.possession('sabir'):
            self.codecs()
            say(f'sabir one-way transmission on centre {centre} (dial {dial}) — no reply expected')
            self.start_daemon()
            self.power(dial)
            extra = self.gate_channel(dial, '', words[2:], modem='sabir')
            _, force = key_arguments(words[2:])
            grid = os.environ.get('MYGRID') or config.grid(path=os.environ.get('HFMODEM_STATION'))
            grid_args = ['--grid', grid] if grid else []
            effective_grid, beacon = grid, 'presence'
            iterator = iter(extra)
            for group in mail_words(iterator):
                word = group[0]
                if word == '--grid':
                    effective_grid = next(iterator, effective_grid)
                elif word == '--beacon':
                    beacon = next(iterator, beacon)
                elif word.startswith('--grid='):
                    effective_grid = word.split('=', 1)[1]
                elif word.startswith('--beacon='):
                    beacon = word.split('=', 1)[1]
            fallback = []
            if not effective_grid and beacon == 'wspr':
                print('warning: no grid, so the wspr beacon is sent as the presence beacon', file=sys.stderr, flush=True)
                fallback = ['--beacon', 'presence']
            evidence = LegacyEvidence()
            self.pending('witness')
            with evidence.witness(self, dial, None, enabled=witness):
                evidence.session.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, '-m', 'hfmodem.sabir.onair', '--transmit',
                    '--radio', self.name, '--rigctld', f'127.0.0.1:{self.rigctld_port}',
                    '--ptt-device', self.ptt_device, '--line-ptt', '--channel', str(centre),
                    '--audio-in', self.audio_in, '--audio-out', self.audio_out,
                    '--mycall', os.environ['MYCALL'], *grid_args,
                    '--run-dir', str(self.destination or evidence.session),
                    *(['--force'] if force else []), *extra, *fallback]
                try:
                    rc = self.key_worker('sabir', command=command)
                finally:
                    print(f'  captures: {evidence.session}', flush=True)
                self.power(dial)
                self.prove_unkeyed()
                return rc

    def terminal_flight(self, words):
        verb = words[0]
        if len(words) < 2 or not words[1]:
            raise Failure('the calling frequency in Hz' if verb in CHATS
                          else 'a dial in Hz, or - to leave the rig where it is')
        self.require_hardware(transmit=True)
        if os.name == 'nt' and not self.ptt_device:
            raise Failure(f'{verb} requires a dedicated PTT port; CAT cannot key this flight')
        with self.possession(verb):
            self.codecs()
            if verb == 'rtty':
                say(f'RTTY terminal as {os.environ["MYCALL"]} -- nothing transmits until you key')
            self.start_daemon()
            warning = []
            if verb == 'rtty':
                mode = self.profile.get('mode', 'PKTUSB')
                try:
                    self.tcp(f'+\\set_mode {mode} {mode_passband(self.profile, 3000)}\nq\n')
                except OSError:
                    pass
                got = self.daemon_field('get_mode', 'Mode')
                if got != mode:
                    print(f'\n!! the rig reads mode {got or "unread"}, not {mode}: '
                          f'mark RF and the log assume {mode}', file=sys.stderr, flush=True)
                    warning = ['--warn', f'rig mode {got or "unread"}, not {mode}']
            dial = words[1]
            if dial == '-' and verb not in CHATS:
                dial = self.daemon_field('get_freq', 'Frequency')
                if verb == 'rtty':
                    if not dial.isdigit():
                        raise Failure('DIAL UNREAD -- the rig reported no frequency. Name the dial.')
                    print(f'  dial {dial}, as the rig sits', flush=True)
            dial = positional('dial', dial)
            if verb != 'rtty' or words[1] != '-':
                self.tune(dial)
            self.power(dial)
            handles = {}
            if verb in {'rtty', *CHATS}:
                owner = (hardware.extra('owner', optional=True) if os.name == 'nt' else
                         int(os.environ['HFMODEM_OWNER_FD']) if os.environ.get('HFMODEM_OWNER_FD') else None)
                if owner is not None:
                    handles['owner'] = owner
            # The console names these; a verb typed at a prompt gets the console's own defaults.
            given = {group[0].split('=', 1)[0] for group in mail_words(words[2:])}
            if verb == 'rtty':
                adif = [] if '--adif' in given else ['--adif', str(data_root() / 'working' / 'qso-log.adi')]
                command = [sys.executable, '-m', 'hfmodem.lanner.qso', '--dial', str(dial),
                    '--rig', self.name, '--ptt-device', self.ptt_device,
                    '--audio-in', self.audio_in, '--audio-out', self.audio_out,
                    '--mycall', os.environ['MYCALL'], '--launcher', str(os.getpid()), *adif, *warning, *words[2:]]
                label = 'lanner qso'
            else:
                expected = self.expected_model()
                script = CHATS.get(verb, ('vara_txcal.py',))[0]
                defaults, destination = [], []
                if verb == 'vara-txcal':
                    from .launch_capture import LegacyEvidence
                    # A --session among the console's own arguments comes later and wins.
                    directory = LegacyEvidence().session
                    directory.mkdir(parents=True, exist_ok=True)
                    defaults = ['--session', str(directory)]
                elif self.destination:
                    destination = ['--session', str(self.destination)]
                if verb in CHATS:
                    if not destination and '--session' not in given:
                        directory = mode_root('vara-chat') / 'sessions' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                        directory.mkdir(parents=True)
                        defaults = ['--session', str(directory)]
                    band = next((m for lo, hi, m in AMATEUR_HF_BANDS if lo * 1e6 <= dial <= hi * 1e6), None)
                    if '--band' not in given and band is not None:
                        defaults += ['--band', str(band), '--dial', str(dial)]
                command = [sys.executable, str(ROOT / 'tools' / script),
                    *CHATS.get(verb, ('', ()))[1],
                    '--mycall', os.environ['MYCALL'], '--expect-model', expected,
                    '--rigctld', f'127.0.0.1:{self.rigctld_port}',
                    '--ptt-device', self.ptt_device, '--tx-device', self.audio_out,
                    '--rx-device', self.audio_in, *defaults, *words[2:], *destination]
                label = ' '.join((script, *CHATS[verb][1])) if verb in CHATS else script
            self.after_down = dial
            rc = self.key_worker(verb, command=command, handles=handles)
            self.after_down = None
            if rc == 2:
                raise Failure(f'{label} refused its arguments (exit 2) -- NOTHING WAS TRANSMITTED. That is a\n'
                              '   launcher bug; do not record it as an attempt.')
            self.power(dial)
            self.prove_unkeyed()
            return rc

    def daemon_field(self, command, field):
        try:
            reply = self.tcp(f'+\\{command}\nq\n', 5)
        except OSError:
            return ''
        match = re.search(rf'^{field}: (.*)$', reply, re.M)
        return match[1] if match else ''

    def pounce(self, words, evidence=None, witness=False):
        if len(words) < 4:
            raise Failure(('vara-mail|ardop-mail|pactor', 'gateway callsign', 'channel centre Hz')[max(0, len(words) - 1)])
        cat_keyed = words[1] in {'vara', 'vara-mail'} and self.cat_keying
        centre = int(words[3])
        self.attempted = False
        with self.possession('pounce', parent=True):
            say(f'waiting for {centre // 1000}.{centre % 1000 // 100} kHz to clear, then {words[1]} -> {words[2]}')
            parent_args, handles, values = [], {}, {'POUNCE_WAIT': str(int(os.environ.get('POUNCE_WAIT') or '900'))}
            if evidence is not None:
                parent_args = ['--capture-parent-id', evidence.capture.capture_id,
                               '--capture-parent-kind', 'launch-group']
                handles['capture-group'] = evidence.children.fileno()
                values.update(HFMODEM_CAPTURE_GROUP_FD=str(evidence.children.fileno()),
                              HFMODEM_CAPTURE_GROUP_ROOT=str(evidence.session),
                              HFMODEM_CAPTURE_GROUP_ID=evidence.capture.capture_id)
            command = [sys.executable, str(ROOT / 'tools/onair.py'),
                       *(['--witness'] if witness else []), *words[1:]]
            if words[1] in MAIL_FLIGHTS and self.cat_backend == 'rigctld':
                self.require_hardware(transmit=True)
                self.start_daemon()
                values['ONAIR_CAT_DELEGATED'] = '1'
            acknowledge = pounce_acknowledge(values['POUNCE_WAIT'])
            with environment(values):
                for attempt in range(1, 6):
                    print(goodbye.WAITING, flush=True)
                    destination = []
                    if self.destination and evidence is not None:
                        destination = ['--run-dir', str(self.destination / f'{evidence.capture.capture_id}-attempt-{attempt}')]
                    elif self.destination:
                        destination = ['--run-dir', str(self.destination)]
                    try:
                        rc = (self.cat_worker if cat_keyed else self.worker)(
                            'pounce', command=[*command, *destination, *parent_args],
                            handles=handles, acknowledge=acknowledge, closes=words[1] in MAIL_FLIGHTS)
                    except Failure as exc:
                        rc = exc.code
                        if str(exc):
                            print(str(exc), flush=True)
                    if cat_keyed and self.cat_unkey_unconfirmed:
                        print('  rig may be keyed; unkey it at the rig now. '
                              'The child flight did not confirm CAT cleanup.', flush=True)
                        return CAT_UNKEY_UNCONFIRMED
                    if rc == 3:
                        raise Failure('channel never cleared')
                    if rc != 4:
                        return rc
                    print('  the channel was taken again before we keyed — back to waiting', flush=True)
            raise Failure('gave up after five attempts')

    def prove_unkeyed(self):
        try:
            return self.worker('proof', internal=True)
        except Failure as exc:
            print(str(exc), flush=True)
            return exc.code

    @phase('launcher run')
    def run(self, words):
        verb = words[0]
        if verb == 'check':
            say('hardware')
        if verb in {'check', 'listen'}:
            self.require_hardware()
        with self.possession(verb):
            if verb == 'power':
                self.require_cat()
                self.require_hamlib()
                hardware.inherited(self.descriptor)
                self.power(int(words[1] if len(words) > 1 else 7101500) - 1500)
                self.admit()
            else:
                self.codecs()
                if verb == 'check':
                    say("the host's sound cards — '>' and '<' mark the system defaults, not ours")
                    from hfmodem.cli import main
                    output = io.StringIO()
                    with redirect_stdout(output):
                        code = main(['devices'])
                    for line in output.getvalue().splitlines():
                        print('  ' + line, flush=True)
                    if code:
                        return code
                    say('receiver')
                    with phase('receiver proof'):
                        rc = self.worker('proof', internal=True)
                    if rc:
                        return rc
                    self.admit()
                    say('ready — nothing above has transmitted')
                else:
                    if len(words) < 2:
                        raise Failure('centre frequency in Hz, e.g. 7101500')
                    centre, seconds = int(words[1]), float(words[2] if len(words) > 2 else 300)
                    shown = words[2] if len(words) > 2 else '300'
                    cat = not self.cfg or self.cfg.rig.cat != 'none'
                    if cat:
                        self.start_daemon()
                    say(f'listening on centre {centre} (dial {centre - 1500}) for {shown}s — NO TX')
                    if cat:
                        self.tcp(f'+\\set_mode {self.profile.get("mode", "PKTUSB")} {mode_passband(self.profile, 3000)}\nq\n', 5)
                        self.tune(centre - 1500)
                    else:
                        print('  CAT none; dial unverified', flush=True)
                    with phase('receive monitor'):
                        self.worker('monitor', seconds=seconds)
                    with phase('receiver proof'):
                        return self.worker('proof', internal=True)
        return 0


def worker(verb, device):
    if verb == 'monitor':
        from creance.cli import main
        with phase('monitor CLI/source'):
            return main(['monitor', '--device', device])
    import numpy as np
    import sounddevice as sd
    from hfmodem.core.devices import find_device
    from hfmodem.core.levels import NO_AUDIO_CAUSE, is_digital_silence
    admission = hardware.received(launch=True)
    try:
        try:
            index = find_device(device, 'in', required=True)
        except SystemExit as exc:
            print(f"  {exc}\n  no '{device}' input — CANNOT PROVE PTT IS DOWN", flush=True)
            return 1
        with phase('receiver audio open/read'), sd.InputStream(samplerate=48000, channels=1, device=index) as stream:
            admission.opened()
            audio, overflow = stream.read(int(.7 * 48000))
        rms = float(np.sqrt(np.mean(audio.astype(float) ** 2)))
        if rms > .01:
            print(f'  receiver rms {rms:.5f} -> LIVE, not transmitting', flush=True)
        elif not is_digital_silence(audio):
            print(f'  receiver rms {rms:.5f} ({20 * np.log10(rms):.1f} dBFS) -> QUIET: the codec is delivering audio and '
                  'the band is not. Check the radio\'s AF gain, its VFO and its mode '
                  'before suspecting the keying line.', flush=True)
        else:
            print(f'  receiver rms {rms:.5f} -> NO AUDIO: {NO_AUDIO_CAUSE}', flush=True)
        return 0 if rms > .01 else 1
    finally:
        if admission.active:
            admission.failed()
            print('CLAIM NOT ADMITTED capture open failed', flush=True)


def main(argv=None):
    from .capability import check
    check()
    # Children and rpr_mail.derive_station read the run's exports (identity, recording policy,
    # rig, claim) from the environment, as onair.sh's did; scoped so an in-process caller does
    # not carry one run's exports into the next.
    with environment({}):
        return onair(argv)


def onair(argv):
    hardware.reserve()
    launch_io.initialize()
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] in (['--help'], ['-h']):
        header = (ROOT / 'tools' / 'onair.sh').read_text(encoding='utf-8').splitlines()[1:]
        for line in header:
            if not line.startswith('#'):
                break
            print(line)
        return 0
    if argv[:1] == ['down']:
        return run_main(argv)
    if argv[:1] == ['--worker']:
        return worker(*argv[1:])
    if argv[:1] == ['--readout']:
        launcher = Launcher()
        launcher.descriptor = hardware.received()
        try:
            launcher.power(int(argv[1]))
            return worker('proof', argv[2])
        finally:
            hardware.close(launcher.descriptor)
    try:
        argv, selection, destination = recording_selection(argv)
        parsed, _ = arguments(argv[1:] if argv[:1] == ['--capture-prepared'] else argv)
        parsed = [word for group in mail_words(parsed) if group[0] != '--witness' for word in group]
        recording = recording_line(parsed[0] if parsed else '', selection)
    except (Failure, OSError) as exc:
        print(f'\n!! {exc}', file=sys.stderr, flush=True)
        return exc.code if isinstance(exc, Failure) else 1
    # Said even when the run stops before run_main would print it.
    pending = [recording] if recording else []
    try:
        return dispatch(argv, parsed, pending, destination)
    finally:
        if pending:
            print(pending.pop(), flush=True)


def identity_exports(parsed):
    verb = parsed[0] if parsed else ''
    if verb not in MAIL_FLIGHTS | {'sabir', *CHATS, 'vara-txcal', 'rtty', 'pactor', 'pactor-answer'}:
        return {}
    from hfmodem.core import config, identification
    mycall = config.mycall(path=os.environ.get('HFMODEM_STATION'))
    if not mycall and verb != 'rtty':
        raise Failure('set MYCALL or [station] mycall before calling')
    if verb in {'sabir', 'vara-txcal', 'rtty'}:
        return {'MYCALL': mycall}
    effective = identification.options(parsed[1:], mycall=mycall)
    identity = identification.resolve(effective.mycall, effective.idcall)
    return {'MYCALL': identity.digital_call, 'IDCALL': identity.cw_call}


def dispatch(argv, parsed, recording, destination):
    try:
        identity = identity_exports(parsed)
    except ValueError as exc:
        print(f'identification: {exc}', file=sys.stderr, flush=True)
        return 2
    except Failure as exc:
        print(f'\n!! {exc}', file=sys.stderr, flush=True)
        return exc.code
    os.environ.update(identity)
    if parsed[:1] in (['pactor'], ['pactor-answer']) or parsed[:2] == ['pounce', 'pactor']:
        return pactor_flight(argv, recording, destination, pounce=parsed[0] == 'pounce')
    return run_main(argv, recording=recording, destination=destination)


def pactor_flight(argv, recording, destination, *, pounce):
    from .launch_capture import Evidence
    evidence, code = None, 1
    try:
        if destination and not pounce:
            # Bash appends the destination's --outdir before the capture is validated,
            # so it wins over an operator --outdir.
            argv = [*argv, '--outdir', destination]
        evidence = Evidence([*argv, '--run-dir', destination] if destination else argv)
        with evidence.transcript():
            code = run_main(recording_selection(evidence.words)[0], evidence=evidence,
                            recording=recording, destination=destination)
        return code
    except (OSError, ValueError) as exc:
        print(f'\n!! {exc}', file=sys.stderr, flush=True)
        return 1
    finally:
        if evidence is not None:
            evidence.finish(code)


def run_main(argv, *, evidence=None, recording=None, destination=None):
    # Bash dispatches cleanup before stripping globals. Trailing arguments are
    # ignored, including log/password flags; a prefixed flag misses this gate.
    try:
        words, log = (list(argv), None) if argv[:1] == ['down'] else arguments(argv)
    except (Failure, OSError) as exc:
        print(f'\n!! {exc}', file=sys.stderr, flush=True)
        return 1
    with transcript(log), goodbye.terminal_kept(), copies_ignored():
        launcher = None

        def run():
            nonlocal launcher, words
            try:
                if argv[:1] == ['down']:
                    return down.run(None, client)
                groups = list(mail_words(words))
                witness = any(group[0] == '--witness' for group in groups)
                words = [word for group in groups if group[0] != '--witness' for word in group]
                if not words or words[0] not in AVAILABLE:
                    raise Failure(f"{words[0] if words else 'launcher'} is not a Python launcher command", 2)
                if recording:
                    print(recording.pop(), flush=True)
                tree_line()
                if witness and words[0] not in {'pactor', 'sabir', 'pounce', *MAIL_FLIGHTS}:
                    raise Failure('--witness records a third-party receiver alongside a transmission, '
                                  f"and '{words[0]}' does not key")
                wait = os.environ.get('POUNCE_WAIT', '0')
                if wait and not re.fullmatch(r'[0-9]+', wait):
                    raise Failure(f"POUNCE_WAIT is whole seconds, and '{wait}' is not")
                if words[0] == 'down':
                    # There is no down case in bash's later verb dispatch: it
                    # prints usage successfully, without acquiring the hardware.
                    print('Usage: tools/onair.py VERB [ARGS] [--log NAME]\n'
                          '  down                       # stop everything, prove PTT is low')
                    return 0
                launcher = Launcher()
                launcher.destination = Path(destination) if destination else None
                if words[0] == 'sabir':
                    return launcher.sabir(words, witness)
                if words[0] == 'pounce':
                    return launcher.pounce(words, evidence, witness)
                if words[0] in {'rtty', *CHATS, 'vara-txcal'}:
                    return launcher.terminal_flight(words)
                if words[0] in MAIL_FLIGHTS:
                    return launcher.mail_flight(words, witness)
                if words[0] == 'bench':
                    return launcher.bench(words)
                if words[0] in {'pactor', 'pactor-answer', 'preflight'}:
                    return launcher.flight(words, evidence, witness)
                return launcher.run(words)
            except Interrupted as exc:
                return exc.code
            except KeyboardInterrupt:
                return 130
            except (Failure, hardware.ClaimError, OSError, ValueError, subprocess.SubprocessError) as exc:
                if str(exc):
                    print(f'\n!! {exc}', file=sys.stderr, flush=True)
                return exc.code if isinstance(exc, Failure) else 1

        def unconfirmed():
            # A parent pounce must retain the block even if launcher cleanup fails.
            return getattr(launcher, 'cat_unkey_unconfirmed', False)

        try:
            code = run()
        except BaseException:
            if not unconfirmed():
                raise
        return CAT_UNKEY_UNCONFIRMED if unconfirmed() else code


if __name__ == '__main__':
    raise SystemExit(main())
