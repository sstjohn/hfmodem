# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Another project's modem program, run as one of the station's modems.

The program gets the station's receive audio and hands back the audio it would
send, which goes out under a transmitter lease: the station keeps the radio, the
key limit and the identification. Applications see the same `attach()` as on a
modem of our own. The operator installs the program; nothing of it is shipped.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
import queue
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

from hfhost.client import ModemClient, ModemError
from hfhost.config import ConfigError, ModemConfig, spawn_argv
from hfhost.transcript import Transcript
from hfhost.waits import join
from hfhost.wire import NOTIFICATION, REPLY_OK
from hfmodem.core.audio import AudioError, BurstInvalidated
from hfmodem.core.hostio import one_listener
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.resample import FirDecimator
from hfmodem.core.rig import RigError
from .arbiter import Refused

RATE = 8000
#: What a program is given at a time: 20 ms.
BLOCK = 160
STEP = CARD_RATE_HZ // RATE
#: Silence ahead of an over, so the card never runs dry between the program's blocks.
AHEAD_S = .1
#: A longer gap in the received audio is passed over instead of filled with silence.
GAP = 2 * CARD_RATE_HZ
START_S = 30
#: A running program that takes this long over one block, or keys this long without a sound, has hung.
SILENT_S = 5
#: Longer than any transmission of these programs.
OVER_S = 35
END_S = 5
#: Where the programs' ports are, eight to a program.
PORTS = range(21500, 21580)
#: Ends a program's process group when the station is gone without a word: a hung program would stay.
WATCH = 'import os, sys\nif not sys.stdin.read(1):\n    os.killpg(int(sys.argv[1]), 9)'


def _receive(sock, count):
    data = b''
    while len(data) < count:
        more = sock.recv(count - len(data))
        if not more:
            raise EOFError('it closed its audio')
        data += more
    return data


class MercuryProgram:
    """Mercury with `-x sock`: one exchange per block, its key in every answer, and all of
    its timers on the clock the station sends."""

    name = 'Mercury'
    #: The largest sample it sends, which goes out at the station's drive.
    peak = .8
    widths = ('500', '2300', '2750')
    exposed = (f'this program accepts connections from other computers, on ports {PORTS[0]} to {PORTS[-1]}; '
               'block them in this computer\'s firewall if others share your network')

    def __init__(self, argv, home: Path, port: int) -> None:
        path = str(home / 'audio')
        settings = home / 'mercury.ini'
        settings.write_text('[main]\nui_enabled = false\n[crypto]\nmode = off\n[ptt]\nmethod = none\n')
        self.server = socket.socket(socket.AF_UNIX)
        self.sock, self.patience = None, START_S
        self.sent = 0
        try:
            self.server.bind(path)
            self.server.listen(1)
        except OSError:
            self.server.close()
            raise
        self.argv = [*argv, '-C', str(settings), '-x', 'sock', '-i', path, '-o', path,
                     '-p', str(port), '-b', str(port + 2)]
        self.environment = {'MERCURY_AUDIO_SOCK': path}

    def open(self, process) -> None:
        self.server.settimeout(.2)
        deadline = time.monotonic() + START_S
        while self.sock is None:
            try:
                self.sock = self.server.accept()[0]
            except TimeoutError:
                if process.poll() is not None:
                    raise ConnectionError(f'it ended with status {process.returncode}') from None
                if time.monotonic() > deadline:
                    raise ConnectionError('it did not take its audio from the station') from None

    def step(self, received):
        pcm = np.clip(received * 32768, -32768, 32767).astype('<i2').tobytes()
        self.sent += 1
        self.sock.settimeout(self.patience)
        self.sock.sendall(struct.pack('<IQQH', 18 + len(pcm), self.sent, self.sent * 1000 * BLOCK // RATE,
                                      BLOCK) + pcm)
        frame = _receive(self.sock, struct.unpack('<I', _receive(self.sock, 4))[0])
        return np.frombuffer(frame, '<i2', offset=11) / 32768, frame[8] == 1

    def ptt(self, on: bool) -> None:
        """Its host port's word on the key, which the audio has carried already."""

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close()
        self.server.close()


class Data2gProgram:
    """Data2G with `--audio-io pipe:`: the received audio is its clock, its own audio comes at
    real time, and its host port says when it keys."""

    name = 'Data2G'
    peak = 1.
    widths = ('500', '1200', '2300')
    AHEAD = 10
    exposed = ''

    def __init__(self, argv, home: Path, port: int) -> None:
        into, out = home / 'in', home / 'out'
        self.environment = {}
        self.keyed, self.patience = False, START_S
        #: Blocks to wait for its word on the key, and whether sound is left from an over it has ended.
        self.ahead, self.tail = 0, False
        self.pipes = []
        for pipe in into, out:
            os.mkfifo(pipe, 0o600)
            self.pipes.append(os.open(pipe, os.O_RDWR | os.O_NONBLOCK))
        self.argv = [*argv, '--config', str(home / 'data2g.ini'), '--audio-io', f'pipe:{into},{out}',
                     '--no-rig', '--no-record', '--listen', '127.0.0.1', '--command-port', str(port),
                     '--kiss-port', str(port + 2)]

    def open(self, process) -> None:
        pass

    def step(self, received):
        data = received.astype('<f4').tobytes()
        began = time.monotonic()
        while data:
            try:
                data = data[os.write(self.pipes[0], data):]
            except BlockingIOError:
                if time.monotonic() - began > self.patience:
                    raise TimeoutError from None
                time.sleep(.002)
        try:
            sent = os.read(self.pipes[1], 1 << 16)
        except BlockingIOError:
            sent = b''
        sent = np.frombuffer(sent[:len(sent) & ~3], '<f4')
        # Its word on the key and its sound come by different ways, in either order.
        sound = bool(sent.any())
        if sound and not self.keyed and not self.tail:
            self.ahead = self.AHEAD
        self.ahead, self.tail = max(0, self.ahead - 1), self.tail and sound
        return sent, self.keyed or sound or self.ahead > 0

    def ptt(self, on: bool) -> None:
        self.keyed, self.ahead, self.tail = on, 0, not on

    def close(self) -> None:
        while self.pipes:
            os.close(self.pipes.pop())


PROGRAMS = {'mercury': MercuryProgram, 'data2g': Data2gProgram}


def _ports():
    """The first of a program's ports, and a socket that keeps them from another station's program.

    They are the same at every start, and among `PORTS` even when several stations share
    the computer, so one firewall rule goes on matching.
    """
    for port in PORTS[::8]:
        guard = socket.socket()
        try:
            guard.bind(('127.0.0.1', port + 7))
            for n in range(port, port + 4):
                # On macOS each of the two misses a listener on the other; neither
                # minds a connection of the last program that is still closing.
                for address in '', '127.0.0.1':
                    with socket.socket() as probe:
                        one_listener(probe)
                        probe.bind((address, n))
        except OSError:
            guard.close()
            continue
        return port, guard
    raise OSError(f'ports {PORTS[0]} to {PORTS[-1]} are in use')


class _Interpolator:
    """8 kHz to the card's rate, its phase kept across blocks."""

    def __init__(self) -> None:
        from scipy.signal import firwin
        self.taps = STEP * firwin(24 * STEP + 1, 3700, fs=CARD_RATE_HZ)
        self.state = np.zeros(len(self.taps) - 1)

    def push(self, audio):
        from scipy.signal import lfilter
        spread = np.zeros(len(audio) * STEP)
        spread[::STEP] = audio
        out, self.state = lfilter(self.taps, 1, spread, zi=self.state)
        return out


class Arriving:
    """Whether a signal is coming in, which these programs do not tell their host: the
    level against the quietest lately heard. It outlasts the signal by the time a
    program takes to give up its data."""

    #: Amplitude over the noise's, and seconds.
    OVER, HOLD_S = 2., 1.5

    def __init__(self) -> None:
        self.level = self.floor = None
        self.left = 0.

    def hear(self, block) -> None:
        power = float(np.mean(block ** 2))
        if not power:
            return
        self.level = power if self.level is None else .9 * self.level + .1 * power
        self.floor = self.level if self.floor is None else min(self.level, self.floor * 1.002)
        self.left = self.HOLD_S if self.level > self.OVER ** 2 * self.floor else max(0., self.left - BLOCK / RATE)

    def __bool__(self) -> bool:
        return self.left > 0


class State:
    """What the program has said of itself."""

    def __init__(self) -> None:
        self.linked = self.calling = self.answering = False
        #: Bytes given to it and not yet sent
        self.pending = 0
        self.snr = None
        self.arriving = Arriving()


class ProgramRuntime:
    """One program, its audio and its transmissions, on a station lane."""

    def __init__(self, lane, mode: str, command, *, contact) -> None:
        if os.name == 'nt':
            raise ConfigError(f'[protocols.{mode}]: program is not available on Windows')
        self.lane, self.mode, self.contact = lane, mode, contact
        self.command = spawn_argv(
            [os.path.expanduser(word) for word in ([command] if isinstance(command, str) else command)],
            f'[protocols.{mode}] program')
        self.name, self.version = PROGRAMS[mode].name, None
        #: What the operator should know, said once to each application.
        self.advice: str | None = None
        self.attached: Attachment | None = None
        self.failure: str | None = None
        self.state = State()
        self.transmitting = False
        self._cut = threading.Event()
        self.ready = threading.Event()
        #: Whether its failure to start has been reported.
        self.told = False
        self._stopping = threading.Event()
        self._quiet = threading.Event()
        self._failing, self._ending, self._ended = threading.Lock(), threading.Lock(), False
        self._inbox: queue.Queue = queue.Queue()
        self._threads: list[threading.Thread] = []
        self._process = self._watcher = self._program = self.client = self._home = self._guard = None
        self._peak = PROGRAMS[mode].peak
        self._asked = 0

    # -- the program

    def start(self) -> None:
        """Start the program. One that cannot be started is a `failure`: the other modes go on."""
        kind = PROGRAMS[self.mode]
        # A socket's path must fit in 104 bytes, on Linux 108.
        roomy = len(os.fsencode(tempfile.gettempdir())) <= 80
        self._home = Path(tempfile.mkdtemp(prefix='hfm-', dir=None if roomy else '/tmp'))
        self._log = open(self._home / 'log', 'wb')
        try:
            port, self._guard = _ports()
            self._program = kind(self.command, self._home, port)
            self._process = subprocess.Popen(
                self._program.argv, cwd=self._home, env={**os.environ, **self._program.environment},
                stdin=subprocess.DEVNULL, stdout=self._log, stderr=subprocess.STDOUT, start_new_session=True)
            self._watcher = subprocess.Popen(
                [sys.executable, '-c', WATCH, str(self._process.pid)], stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError as error:
            return self._fail(str(error))
        if kind.exposed:
            self.advice = kind.exposed
            self.warn(self.advice)
        self.client = ModemClient(ModemConfig(name=self.mode, cmd_port=port, data_port=port + 1), '127.0.0.1',
                                  Transcript(str(self._home / 'session.jsonl'), self.mode),
                                  on_detach=self._detached)
        self._run('audio', self._audio)

    def _detached(self, client) -> None:
        if self.ready.is_set():
            self._fail('it closed its ports')

    def _run(self, name, target) -> None:
        thread = threading.Thread(target=target, name=f'{self.mode}-{name}', daemon=True)
        self._threads.append(thread)
        thread.start()

    def warn(self, text: str) -> None:
        logging.getLogger(__name__).warning('%s', text)

    def _fail(self, why: str) -> None:
        with self._failing:
            if self._stopping.is_set() or self.failure:
                return
            self.failure = why
        self._end(signal.SIGKILL)
        self.state = State()
        self.contact.close()
        self.warn(f'the {self.name} program stopped: {why}')
        if self.attached:
            self.attached.fault(why)

    def stop(self) -> None:
        self._stopping.set()
        if self.client is not None:
            self.client.close()
        self._end(signal.SIGTERM, signal.SIGKILL)
        if self._program is not None:
            self._program.patience = 0
        for thread in self._threads:
            if thread is not threading.current_thread() and not join(thread, time.monotonic() + 40):
                raise RuntimeError(f'{thread.name} did not stop')
        if self._program is not None:
            self._program.close()
        if self._guard is not None:
            self._guard.close()
        self.contact.close()
        if self._home is not None:
            self._log.close()
            shutil.rmtree(self._home, ignore_errors=True)
            self._home = None

    def _end(self, *signals) -> None:
        """End the program and all it started: the process group it leads."""
        process = self._process
        with self._ending:
            if process is None or self._ended:
                return
            for number in signals:
                deadline = time.monotonic() + END_S
                while not self._ended and time.monotonic() < deadline:
                    process.poll()
                    try:
                        os.killpg(process.pid, number)
                        number = 0
                    except ProcessLookupError:
                        self._ended = True
                    except PermissionError:
                        pass            # macOS, as the last of them exits
                    time.sleep(.01)
            if self._watcher is not None:
                self._watcher.communicate(b'.')
                self._watcher = None

    # -- audio

    def feed(self, at: int, samples: np.ndarray) -> None:
        if self._process is not None and not self.failure:
            self._inbox.put((at, np.asarray(samples, np.float32)))

    def lost(self, at: int) -> None:
        """A program cannot forget what it heard; the silence in its place is a fade to it."""

    def _audio(self) -> None:
        try:
            self._program.open(self._process)
            self._down, self._held, self._at, self._deaf = FirDecimator(CARD_RATE_HZ), np.zeros(0), None, 0
            self._run('attach', self._attach)
            # A program clocked by its audio answers nothing without some.
            while not (self.ready.is_set() or self._stopping.is_set() or self.failure):
                self._program.step(np.zeros(BLOCK))
                time.sleep(BLOCK / RATE)
            while not self._stopping.is_set():
                try:
                    at, samples = self._inbox.get(timeout=.05 if self._asked else .2)
                except queue.Empty:
                    # A command may come from the thread that feeds us, and a program
                    # clocked by its audio takes none without some.
                    for _ in range(5 if self._asked else 0):
                        self._program.step(np.zeros(BLOCK))
                    continue
                self._hear(at, samples)
        except TimeoutError:
            self._fail('it stopped answering')
        except (OSError, EOFError, ModemError) as error:
            self._fail(str(error))
        except Exception as error:      # noqa: BLE001  the station's other modes go on
            logging.getLogger(__name__).exception('%s audio', self.name)
            self._fail(str(error))

    def _attach(self) -> None:
        """Attach once its ports answer."""
        deadline = time.monotonic() + START_S
        self._replies = self.client.subscribe()
        while True:
            if self._process.poll() is not None:
                return self._fail(f'it ended with status {self._process.returncode}')
            try:
                self.client.attach()
                break
            except (OSError, ModemError) as error:
                if time.monotonic() > deadline:
                    return self._fail(f'it did not open its ports: {error}')
            if self._stopping.wait(.05):
                return
        self.version = self.client.version
        self._run('lines', self._lines)
        self._run('data', self._data)
        self.ready.set()
        self._program.patience = SILENT_S
        if not self.client.attached:
            self._fail('it closed its ports')

    def _hear(self, at, samples) -> None:
        if self._at is None or at - self._at > GAP:
            self._at, self._held = at, np.zeros(0)
        samples = np.array(samples, np.float64)
        if at < self._deaf:             # our own transmission, heard back
            samples[:self._deaf - at] = 0
        if at > self._at:
            samples = np.concatenate((np.zeros(at - self._at), samples))
        else:
            samples = samples[self._at - at:]
        self._at += len(samples)
        self._held = np.concatenate((self._held, self._down.push(samples)))
        while len(self._held) >= BLOCK and not self._stopping.is_set():
            block, self._held = self._held[:BLOCK], self._held[BLOCK:]
            self.state.arriving.hear(block)
            sent, keyed = self._program.step(block)
            if keyed:
                self._over(sent)

    def _over(self, first) -> None:
        """Carry one transmission, from the program's key down to its key up."""
        self.transmitting = True
        self._cut.clear()
        lease = None
        up = _Interpolator()
        audio = self.lane.station.audio
        # What was heard but not yet given to the program is behind it now.
        position = self._at - round(len(self._held) * STEP)
        try:
            try:
                lease = self._lease()
                stream = lease.stream()
                stream.write(np.zeros(round(AHEAD_S * CARD_RATE_HZ), np.float32))
            except (Refused, RigError, AudioError, BurstInvalidated) as error:
                lease = self._unsent(lease, error)
            sent, keyed = first, True
            began = heard = position
            while keyed and not self._stopping.is_set():
                if sent.any():
                    heard = position
                elif position - heard > SILENT_S * CARD_RATE_HZ:
                    raise ConnectionError('it keyed without sending anything')
                if position - began > OVER_S * CARD_RATE_HZ:
                    raise ConnectionError('it did not stop sending')
                self._peak = max(self._peak, float(np.abs(sent).max(initial=0)))
                if lease is not None and len(sent):
                    try:
                        stream.write_blocking(up.push(sent) * self.lane.station.arbiter.drive / self._peak)
                    except (Refused, RigError, AudioError, BurstInvalidated) as error:
                        lease = self._unsent(lease, error)
                while position + BLOCK * STEP > audio.samples and not self._stopping.is_set():
                    if lease is not None:
                        lease.touch()
                    time.sleep(.002)
                position += BLOCK * STEP
                if lease is not None and self._cut.is_set():
                    lease = self._finish(lease)
                sent, keyed = self._program.step(np.zeros(BLOCK))
            lease = self._finish(lease)
        finally:
            if lease is not None:
                lease.halt('stopped')
            self.transmitting = False
        self._at, self._held = max(self._at, position), np.zeros(0)
        self._settle()

    def _finish(self, lease) -> None:
        if lease is not None:
            try:
                self._deaf = lease.end()
            except (Refused, RigError, AudioError, BurstInvalidated) as error:
                self._unsent(lease, error)

    def _lease(self):
        if self.contact.token is None and not self._claim():
            raise Refused('another mode has the station')
        attached = self.attached
        return self.lane.lease(
            attached.bandwidth if attached else 2300,
            responding=self.state.linked or not self.state.calling,
            on_ptt=attached.observer.modem_ptt if attached and attached.observer else None,
            **(attached.binding if attached else {}))

    def _unsent(self, lease, error) -> None:
        if lease is not None:
            lease.halt(str(error))
        notice = self.attached.notice if self.attached else self.warn
        if str(error) == 'ceiling':
            return notice(f'cut off a transmission at the {lease.ceiling_s:g} s key limit')
        notice(f'not sent: {error}')

    # -- the contact

    @property
    def active(self) -> bool:
        return self.transmitting or self.state.linked or self.state.calling or self.state.answering

    def _claim(self) -> bool:
        return self.contact.admit(**(self.attached.binding if self.attached else {}))

    def _settle(self) -> None:
        self.contact.release_if(lambda: not self.active)

    def _lines(self) -> None:
        while not self._stopping.is_set():
            try:
                line = self._replies.get(timeout=.2)
            except queue.Empty:
                continue
            if getattr(line, 'kind', None) == NOTIFICATION:
                self._said(line.name, line.fields)

    def _said(self, name, fields) -> None:
        state, attached = self.state, self.attached
        observer = attached.observer if attached else None
        if name == 'PTT':
            self._program.ptt(fields['on'])
        elif name == 'CONNECTED' and 'src' in fields:
            state.linked, state.calling, state.answering = True, False, False
            if not self._claim():
                self.warn(f'{self.name}: a contact began while another mode has the station')
            if observer:
                attached.connected = True
                observer.modem_connected(fields['src'], fields['dst'], str(fields.get('bw') or attached.bandwidth))
        elif name == 'DISCONNECTED':
            # The last of the text has a connection of its own, and may be behind.
            for _ in range(2):
                self._quiet.clear()
                self._quiet.wait(1)
            state.linked = state.calling = state.answering = False
            state.pending = 0
            self._settle()
            if observer:
                attached.connected = False
                observer.modem_disconnected()
        elif name in ('PENDING', 'CANCELPENDING'):
            state.answering = name == 'PENDING' and not state.calling
            self._settle()
            if observer:
                observer.modem_pending(cancel=name == 'CANCELPENDING')
        elif name == 'BUFFER':
            state.pending = fields['n']
            if observer:
                observer.modem_buffer(fields['n'])
        elif observer and name == 'SN':
            state.snr = next(iter(fields.values()), None)
            observer.modem_snr(state.snr)
        elif observer and name == 'CQFRAME':
            observer.modem_cqframe(fields['src'], str(fields['bw']), state.snr)

    def _data(self) -> None:
        while not self._stopping.is_set():
            data = self.client.read_data(timeout=.05)
            if not data:
                self._quiet.set()
            elif self.attached and self.attached.observer:
                self.attached.observer.modem_data_received(data)

    def tell(self, command: str) -> None:
        """Give the program a command, which it must accept."""
        if self.failure or self._stopping.is_set():
            raise ConnectionAbortedError(f'the {self.name} program has stopped: {self.failure}')
        deadline = time.monotonic() + START_S
        while not self.ready.wait(.1) and not self.failure and time.monotonic() < deadline:
            pass
        if not self.ready.is_set():
            raise ConnectionAbortedError(f'the {self.name} program has not started')
        self._asked += 1
        try:
            reply = self.client.command(command)
        except (ModemError, TimeoutError, OSError) as error:
            raise ConnectionAbortedError(f'{self.name}: {error}') from error
        finally:
            self._asked -= 1
        if reply.kind != REPLY_OK:
            raise ValueError(f'the {self.name} program refused {command}')

    def attach(self, authority=None, fence=None) -> Attachment:
        if self.attached is not None:
            raise RuntimeError(f'an application already has the {self.name} modem')
        if self.failure:
            raise ConnectionAbortedError(f'the {self.name} program stopped: {self.failure}')
        self.attached = Attachment(self, authority, fence)
        return self.attached


class Attachment:
    """The program as one application's host session drives it."""

    default_compression = 'OFF'
    supports_frame_force = True

    def __init__(self, runtime: ProgramRuntime, authority, fence) -> None:
        self.runtime, self.observer = runtime, None
        self.widths = PROGRAMS[runtime.mode].widths
        self.binding = {} if authority is None and fence is None else dict(authority=authority, fence=fence)
        self.bandwidth = 2300
        self.connected = False
        self.notice = self.fault = runtime.warn
        self.on_idle = lambda: None

    def start(self, observer) -> None:
        self.observer = observer

    def stop(self) -> None:
        if self.runtime.attached is not self:
            return
        try:
            if self.runtime.active:
                self.abort()
            self.set_listen(False)
        except (ConnectionAbortedError, ValueError):
            pass
        self.runtime.attached = None

    def set_mycall(self, calls) -> None:
        self.runtime.tell('MYCALL ' + ' '.join(call.upper() for call in calls))

    def set_bandwidth(self, bandwidth: str) -> None:
        self.runtime.tell(f'BW{int(bandwidth)}')
        self.bandwidth = int(bandwidth)

    def set_listen(self, on: bool) -> None:
        self.runtime.tell('LISTEN ' + ('ON' if on else 'OFF'))

    def set_compression(self, mode: str) -> None:
        pass

    def set_session_mode(self, mode: str) -> None:
        pass

    def set_chat(self, on: bool) -> None:
        pass

    def request_heartbeat(self, reply) -> None:
        if self.runtime.failure is None:
            reply()

    def clean_tx_buffer(self) -> None:
        self.runtime.client._send_cmd('CLEANTXBUFFER')
        self.observer.modem_clean_tx_buffer('OK')

    def _begin(self, command) -> None:
        runtime = self.runtime
        if not runtime._claim():
            raise ValueError('another mode has the station')
        runtime.state.calling = True
        try:
            runtime.tell(command)
        except BaseException:
            runtime.state.calling = False
            runtime._settle()
            raise

    def connect(self, source: str, target: str, vias=None) -> None:
        if vias:
            raise ValueError(f'{self.runtime.name} has no digipeaters')
        self._begin(f'CONNECT {source.upper()} {target.upper()}')

    def send_cq(self, call: str, bandwidth: int = 0, *, force: bool = False) -> None:
        self.runtime.tell(f'CQFRAME {call.upper()} {bandwidth or self.bandwidth}')

    def defer_cq_rejection(self, reject) -> bool:
        return False

    def send_beacon(self, text: str, *, force: bool = False) -> None:
        raise NotImplementedError(f'{self.runtime.name} has no beacon; send a CQ')

    def transmit(self, data: bytes) -> None:
        self.runtime.state.pending += len(data)
        try:
            self.runtime.client.send_data(bytes(data))
        except ModemError as error:
            raise ConnectionAbortedError(str(error)) from error

    def reply(self, data: bytes) -> None:
        """`transmit` on the contact that is up. Bytes written after its end go nowhere."""
        if self.connected:
            self.transmit(data)

    @property
    def unacknowledged(self) -> int:
        return self.runtime.state.pending

    @property
    def room(self) -> int:
        """How many more bytes to give the program now."""
        return 65536 - self.unacknowledged

    def disconnect(self) -> None:
        self.runtime.tell('DISCONNECT')

    def abort(self) -> None:
        self.runtime._cut.set()
        self.runtime.tell('ABORT')
