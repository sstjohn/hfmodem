# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Local listening from the existing receive stream."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import json
import subprocess
import sys
import threading
import time

import numpy as np

from hfmodem.core import am, claim, devices
from hfmodem.station.web_audio import Narrow

RETRY_S = 2.


def _identity(sd, index, kind):
    info = sd.query_devices(index, 'input' if kind == 'in' else 'output')
    keys = {index, ' '.join(info['name'].casefold().split())}
    # ALSA can list separate capture and playback devices on one card.
    for node in claim.audio_nodes(index, 'capture' if kind == 'in' else 'playback', sounddevice=sd):
        keys.add(node.partition('D')[0])
    return keys


def _server_card(name):
    """The card a sound server's alias plays on, or None for one that is not ALSA's."""
    if name not in ('default', 'pulse', 'pipewire'):
        raise ValueError(f'cannot identify the sound card behind {name}')

    def pactl(*args):
        return subprocess.run(['pactl', *args], capture_output=True, text=True, check=True, timeout=2).stdout

    default = pactl('get-default-sink').strip()
    sinks = {sink['name']: sink for sink in json.loads(pactl('--format=json', 'list', 'sinks'))}
    card = sinks[default]['properties'].get('alsa.card')
    return None if card is None else f'/dev/snd/pcmC{card}'


def _output(sd, name, inputs, output):
    if name:
        if sys.platform == 'win32':
            from hfmodem.core.audio_endpoints import bind_endpoint
            name = bind_endpoint(name, 'out')
        index = devices.find_device(name, 'out', required=True)
    elif sys.platform == 'win32':
        # A mapper from another host API can alias a WASAPI radio endpoint.
        from hfmodem.core.audio_endpoints import HOSTAPI
        index = next((a['default_output_device'] for a in sd.query_hostapis() if a['name'] == HOSTAPI), -1)
    else:
        index = int(sd.default.device[1])
    if index < 0:
        raise ValueError('no output device')
    speaker = _identity(sd, index, 'out')
    # A desktop's default sink is often the radio's codec, behind a name of its own.
    if sys.platform == 'linux' and not any(str(key).startswith('/dev/snd/') for key in speaker):
        speaker.add(_server_card(sd.query_devices(index, 'output')['name']))
    outputs = output if isinstance(output, set) else {output}
    radio = [(selector, 'in') for selector in inputs] + [(selector, 'out') for selector in outputs]
    for selector, kind in radio:
        if selector is None or selector == '':
            raise ValueError('cannot identify the radio sound card')
        card = devices.find_device(selector, kind, required=True)
        if card < 0:
            raise ValueError('cannot identify the radio sound card')
        if speaker & _identity(sd, card, kind):
            raise ValueError('refusing the radio sound card')
    info = sd.query_devices(index, 'output')
    return index, round(info['default_samplerate']), min(2, info['max_output_channels'])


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
