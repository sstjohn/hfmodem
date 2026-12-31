# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Local listening from the existing receive stream."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager, suppress
import json
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

from hfmodem.core import am, claim, devices
from hfmodem.station.web_audio import Narrow

RETRY_S = 2.
#: A 9 ms output buffer dropped out thousands of times an hour on a laptop that was decoding as it played.
SPEAKER_LATENCY_S = .2
#: Each half-second of speech may be this late without a hole in the sound.
SPEAKER_LEAD_S = .4


def _identity(sd, index, kind):
    info = sd.query_devices(index, 'input' if kind == 'in' else 'output')
    keys = {index, ' '.join(info['name'].casefold().split())}
    # ALSA can list separate capture and playback devices on one card.
    for node in claim.audio_nodes(index, 'capture' if kind == 'in' else 'playback', sounddevice=sd):
        keys.add(node.partition('D')[0])
    return keys


def _server_card(name, kind="out"):
    """The card a sound server's alias plays on, or None for one that is not ALSA's."""
    if name not in ('default', 'pulse', 'pipewire'):
        raise ValueError(f'cannot identify the sound card behind {name}')

    def ask(*command):
        return subprocess.run(command, capture_output=True, text=True, check=True, timeout=2).stdout

    port = 'source' if kind == 'in' else 'sink'
    if shutil.which('pw-dump'):
        found = json.loads(ask('pw-dump'))
        default = next(entry['value']['name'] for item in found
                       if (item.get('props') or {}).get('metadata.name') == 'default'
                       for entry in item['metadata'] if entry['key'] == f'default.audio.{port}')
        nodes = [(item.get('info') or {}).get('props') or {} for item in found]
        card = next(node for node in nodes if node.get('node.name') == default).get('alsa.card')
    elif shutil.which('pactl'):
        default = ask('pactl', f'get-default-{port}').strip()
        sinks = {sink['name']: sink for sink in json.loads(ask('pactl', '--format=json', 'list', port + 's'))}
        card = sinks[default]['properties'].get('alsa.card')
    else:
        raise ValueError('needs pw-dump or pactl to tell local audio from the radio')
    return None if card is None else f'/dev/snd/pcmC{card}'


def _output(sd, name, inputs, output):
    return _local(sd, name, _radio(sd, inputs, output), 'out')


def _radio(sd, inputs, output):
    """What identifies the radio's sound cards. Ask in the process that opened them: ALSA hides an open card's inputs from any other."""
    outputs = output if isinstance(output, set) else {output}
    keys = set()
    for selector, kind in [(selector, 'in') for selector in inputs] + [(selector, 'out') for selector in outputs]:
        if selector is None or selector == '':
            raise ValueError('cannot identify the radio sound card')
        card = devices.find_device(selector, kind, required=True)
        if card < 0:
            raise ValueError('cannot identify the radio sound card')
        keys |= _identity(sd, card, kind)
    return keys


def _local(sd, name, radio, direction):
    port = 'input' if direction == 'in' else 'output'
    if name:
        if sys.platform == 'win32':
            from hfmodem.core.audio_endpoints import bind_endpoint
            name = bind_endpoint(name, direction, rate=None) if direction == 'in' else bind_endpoint(name, direction)
        index = devices.find_device(name, direction, required=True)
    elif sys.platform == 'win32':
        from hfmodem.core.audio_endpoints import HOSTAPI
        index = next((a[f'default_{port}_device'] for a in sd.query_hostapis() if a['name'] == HOSTAPI), -1)
    else:
        index = int(sd.default.device[0 if direction == 'in' else 1])
    if index < 0:
        raise ValueError(f'no {port} device')
    local = _identity(sd, index, direction)
    info = sd.query_devices(index, port)
    if sys.platform == 'linux' and not any(str(key).startswith('/dev/snd/') for key in local):
        local.add(_server_card(info['name'], direction))
    if local & radio:
        raise ValueError('refusing the radio sound card')
    return index, round(info['default_samplerate']), min(2, info[f'max_{port}_channels'])


def _play(name, inputs, output, frames, *, clean=False):
    import sounddevice as sd
    from scipy.signal import resample_poly

    index, rate, channels = _output(sd, name, inputs, output)
    expected, checked = None, time.monotonic()
    with sd.OutputStream(device=index, channels=channels, samplerate=rate,
                         dtype='float32', latency=.15) as stream:  # Rides out late 100 ms frames.
        for at, pcm in frames:
            if not stream.active:
                raise OSError('output disconnected')
            # A sound server moves an open stream when its sink goes, possibly to the radio.
            if sys.platform == 'linux' and time.monotonic() - checked >= RETRY_S:
                _output(sd, name, inputs, output)
                checked = time.monotonic()
            if at != expected:
                narrow = Narrow()
                receiver = am.CleanVoice() if clean else am.Receiver()
                history = np.zeros(am.RATE // 50, np.float32)
            samples = pcm if clean else np.frombuffer(pcm, '<i2').astype(np.float32) / 32768
            expected = at + len(samples)
            _, band = narrow(at, samples)
            # Keep 10 ms on each side of the rate converter's filter.
            joined = np.concatenate((history, receiver.push(band)))
            # Carry partial 10 ms intervals so 32 ms voice blocks stay in step at 44.1 kHz.
            step = am.RATE // 100
            count = len(joined) // step - 2
            history = joined[count * step:]
            voice = resample_poly(joined, rate, am.RATE)[rate // 100:(count + 1) * rate // 100]
            stream.write(np.repeat(voice[:, None], channels, axis=1))


@contextmanager
def listen(name, inputs, output, *, clean=False):
    """Only the worker touches PortAudio. Slow writes lose the oldest frames."""
    waiting = deque(maxlen=6 if clean else 2)
    stopped = threading.Event()
    ready = threading.Event()
    warned = False

    def tap(at, pcm):
        if stopped.is_set():
            return
        if pcm is None:
            waiting.clear()
        else:
            waiting.append((at, pcm))
            ready.set()

    def frames():
        nonlocal warned
        while True:
            ready.wait()
            ready.clear()
            while True:
                try:
                    item = waiting.popleft()
                except IndexError:
                    break
                yield item
                warned = False
            if stopped.is_set():
                return

    def work():
        nonlocal warned
        while True:
            try:
                _play(name, inputs, output, frames(), clean=clean)
                return
            except (Exception, SystemExit) as exc:
                if not warned:
                    reason = ' '.join(str(exc).split())
                    print(f"--hear: {reason}. Retrying. You can listen on the station page.", file=sys.stderr)
                    warned = True
                if stopped.wait(RETRY_S):
                    return

    worker = threading.Thread(target=work, name='Local listening', daemon=True)
    worker.start()
    try:
        yield tap
    finally:
        stopped.set()
        ready.set()
        worker.join(timeout=.3)


def _lower_priority():
    # Lower only the decoder thread. The console also owns keying and capture.
    if sys.platform == 'darwin':
        import ctypes
        ctypes.CDLL(None).pthread_set_qos_class_self_np(0x11, 0)  # QOS_CLASS_UTILITY
    elif sys.platform == 'win32':
        from hfmodem.core import winproc
        winproc.lower_thread_priority()
    elif sys.platform == 'linux':
        import os
        os.setpriority(os.PRIO_PROCESS, 0, 19)  # per thread on Linux


class _Source:
    """One uninterrupted stretch of reception, or one replay."""

    def __init__(self, replay=None):
        from hfmodem.contact.audio import BLOCK, RATE
        self.replay = replay
        self.blocks = deque(maxlen=7 * RATE // BLOCK)
        self.end = self.read = 0
        self.pcm = deque(maxlen=4)
        self.direct = deque()
        self.decoded = deque()
        self.context = None
        self.part = np.empty(0, np.float32)
        self.voice = self.through = None

    def capture(self, block):
        self.end += len(block)
        self.blocks.append((self.end, block))

    def _speech(self, block, rate):
        from hfmodem.contact.audio import resample
        # Keep 10 ms either side of each join for the rate converter.
        if self.context is None:
            if block is None:
                return
            self.pcm.clear()
            self.context = np.zeros(160, np.float32)
            self.direct.append(np.zeros(round(rate * SPEAKER_LEAD_S), np.float32))
        end = block is None
        joined = np.concatenate((self.context, np.zeros(160, np.float32) if end else block))
        edge = rate // 100
        self.direct.append(resample(joined, 16000, rate)[edge:-edge])
        self.context = None if end else joined[-320:]

    def _section(self, read, rate):
        from hfmodem.contact.digital_voice import Speech
        final = not callable(read)
        section = read if final else read()
        if section is None:
            return
        start, rows = section
        first = round(start * 100)
        # Leave a quarter second of future context for the reverse network.
        last = first + len(rows) - (1 if final else Speech.rows + 25)
        if last < first:
            return
        if self.through is None or self.through < first:
            self.voice = Speech(rate)
            self.direct.append(np.zeros(round(rate * SPEAKER_LEAD_S), np.float32))
            self.through = first
        while self.through <= last:
            block = self.voice.render(rows[self.through - first:])
            self.direct.append(block)
            self.through += Speech.rows

    def produce(self, receiver, rate):
        from hfmodem.contact.audio import RATE, resample
        from hfmodem.contact.digital_voice import ReceiveChain, Speech
        if self.replay is not None:
            if self.read >= len(self.replay):
                return not self.pcm and not len(self.part)
            if self.replay.ndim == 1:
                self.pcm.append(resample(self.replay, 16000, rate))
                self.read = len(self.replay)
            elif not self.pcm:
                if self.voice is None:
                    self.voice = Speech(rate)
                self.pcm.append(self.voice.render(self.replay[self.read:]))
                self.read += Speech.rows
            return False

        if self.decoded or receiver is None:
            while self.decoded:
                block = self.decoded.popleft()
                if block is None:
                    self.through = self.voice = None
                if callable(block) or isinstance(block, tuple):
                    self._section(block, rate)
                else:
                    self._speech(block, rate)
            return False
        step = RATE * Speech.rows // 100
        if not self.blocks or self.blocks[-1][0] < max(3 * step, self.read + step):
            return False
        # Snapshot just the block references. A slow read jumps straight to
        # the newest half-second without advancing the phase across the gap.
        blocks = list(self.blocks)
        now = blocks[-1][0]
        end = now // step * step
        fresh = end != self.read + step
        if fresh:
            self.voice = Speech(rate)
            self.pcm.clear()
        self.read = end
        audio = np.concatenate([x for _, x in blocks])
        stop = len(audio) - (now - end)
        samples = ReceiveChain().block(audio[max(0, stop - 6 * RATE):stop])
        rows = self.voice.window(receiver, samples)
        if self.blocks[-1][0] < end + 2 * step:
            voice = self.voice.render(rows)
            if fresh:
                self.pcm.append(np.zeros(round(rate * SPEAKER_LEAD_S), np.float32))
            self.pcm.append(voice)
        return False

    def fill(self, out):
        while len(out):
            if not len(self.part):
                try:
                    self.part = (self.direct or self.pcm).popleft()
                except IndexError:
                    return
            n = min(len(out), len(self.part))
            out[:n] = self.part[:n, None]
            self.part = self.part[n:]
            out = out[n:]


class Speakers:
    """Digital speech on a checked local output, independent of the transmit stream."""

    def __init__(self, session, name, inputs, outputs):
        self.session = session
        self.device = name, inputs, outputs
        self.enabled = False
        self.source = self.worker = None
        self.lock = threading.Lock()

    def _switch(self, replay=None):
        self.source = _Source(replay) if self.enabled or replay is not None else None
        if self.source is not None and self.worker is None:
            self.worker = threading.Thread(target=self._work, name='Digital voice speakers', daemon=True)
            self.worker.start()

    def toggle(self):
        with self.lock:
            self.enabled = not self.enabled
            self._switch()

    def replay(self, speech):
        with self.lock:
            self._switch(speech)

    def decoded(self, block):
        source = self.source
        if source is not None and source.replay is None:
            source.decoded.append(block)

    def discard(self, *, replay_only=False):
        with self.lock:
            if self.source is not None and (not replay_only or self.source.replay is not None):
                self._switch()

    def close(self):
        with self.lock:
            self.enabled = False
            self._switch()

    def capture(self, block, at):
        source = self.source
        if source is not None and source.replay is None and not self.session.waveform.modes and at >= self.session._tuned_at:
            source.capture(block)

    def _output(self, out, frames, times, status):
        source = self.source
        out.fill(0)
        if source is not None:
            source.fill(out)
            if self.source is not source:
                out.fill(0)

    def _work(self):
        opened = lost = False
        try:
            import sounddevice as sd
            _lower_priority()
            while True:
                try:
                    for _ in self._play(sd):
                        if lost:
                            self.session.events.put(dict(kind='notice', text='--hear: sound is back'))
                        opened, lost = True, False
                    return
                except (Exception, SystemExit) as exc:
                    # A Bluetooth headset drops its output while it changes to or from its microphone.
                    if not (opened and self.enabled):
                        raise
                    if not lost:
                        reason = ' '.join(str(exc).split()) or 'output disconnected'
                        self.session.events.put(dict(kind='notice', text=f'--hear: {reason}. Reconnecting.'))
                    lost = True
                until = time.monotonic() + RETRY_S / 4
                while self.enabled and time.monotonic() < until:
                    time.sleep(.02)
                with self.lock:
                    self._switch()
                    if not self.enabled:
                        return
        except (Exception, SystemExit) as exc:
            self.close()
            reason = ' '.join(str(exc).split())
            self.session.events.put(dict(kind='notice', text=f'--hear: {reason}'))
        finally:
            with self.lock:
                self.worker = None
                if self.source is not None:
                    self._switch(self.source.replay)

    def _play(self, sd):
        index, rate, channels = _output(sd, *self.device)
        checked = time.monotonic()
        with sd.OutputStream(device=index, samplerate=rate, channels=channels, dtype='float32',
                             latency=SPEAKER_LATENCY_S, callback=self._output) as stream:
            yield
            while (source := self.source) is not None:
                if not stream.active:
                    raise OSError('output disconnected')
                if sys.platform == 'linux' and time.monotonic() - checked >= RETRY_S:
                    _output(sd, *self.device)
                    checked = time.monotonic()
                wave = self.session.mode(self.session.speaker_mode)
                if source.produce(wave.receiver, rate):
                    with self.lock:
                        if source is self.source:
                            self._switch()
                time.sleep(.02)


def _capture_mic(pipe, name, radio):
    """PortAudio enumerates at initialization. Keep this lifetime separate from radio capture."""
    try:
        import sounddevice as sd
        cards = sd.query_devices()
        if name is None:
            names = ', '.join(card['name'] for card in cards if card['max_input_channels'])
            pipe.send('Use --mic or --mic NAME. Inputs: ' + (names or 'none'))
            return
        index, rate, _ = _local(sd, name, radio, 'in')
        checked = time.monotonic()
        with sd.InputStream(device=index, samplerate=rate, channels=1, dtype='float32',
                            blocksize=round(rate / 50), latency=.1) as stream:  # Bluetooth sound comes in bursts.
            while not pipe.poll():
                if not stream.active:
                    raise OSError('microphone disconnected')
                if sys.platform == 'linux' and time.monotonic() - checked >= RETRY_S:
                    _local(sd, name, radio, 'in')
                    checked = time.monotonic()
                samples, _ = stream.read(round(rate / 50))
                pipe.send((rate, samples[:, 0]))
    except BrokenPipeError:
        pass  # The over has ended.
    except (Exception, SystemExit) as exc:
        with suppress(OSError):
            pipe.send('Microphone: ' + ' '.join(str(exc).split()))
    finally:
        pipe.close()


def microphone(name, inputs, outputs, stop):
    import multiprocessing
    from hfmodem.contact.audio import resample
    radio = None
    if name is not None:
        import sounddevice as sd
        # A device index means nothing in another process.
        radio = {key for key in _radio(sd, inputs, outputs) if isinstance(key, str)}
    ctx = multiprocessing.get_context('spawn')
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=_capture_mic, args=(child, name, radio), daemon=True)
    worker.start()
    child.close()
    history = np.empty(0, np.float32)
    deadline = time.monotonic() + 8
    try:
        while not stop.is_set():
            if not parent.poll(.05):
                if time.monotonic() >= deadline:
                    raise OSError('Microphone stopped delivering audio')
                continue
            try:
                item = parent.recv()
            except EOFError:
                raise OSError('Microphone disconnected') from None
            if isinstance(item, str):
                raise OSError(item)
            rate, block = item
            deadline = time.monotonic() + 3
            # Keep 10 ms on either side of the rate converter.
            if not len(history):
                history = np.zeros(len(block), np.float32)
            joined = np.concatenate((history, block))
            yield resample(joined, rate, 16000)[160:480]
            history = block
        if len(history):
            yield resample(history, rate, 16000)[160:]
    finally:
        if worker.is_alive():
            try:
                parent.send(None)
            except OSError:
                pass
        parent.close()
        worker.join(.3)
        if worker.is_alive():
            worker.terminate()
            worker.join(1)
