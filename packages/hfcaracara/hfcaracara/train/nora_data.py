# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Pair 12 seconds of speech with clean and impaired readings of NORA V2, Mondrian and PACE transmissions."""
from __future__ import annotations

from contextlib import nullcontext
from functools import partial
import multiprocessing
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import zlib

import numpy as np
from scipy.io import wavfile
from scipy.signal import hilbert

from hfmodem.caracara import speech
from hfmodem.caracara.mondrian import waveform as mondrian
from hfmodem.caracara.mondrian.live import Listener as MondrianListener
from hfmodem.caracara.nora.live import Listener
from hfmodem.caracara.nora.nets import FEATURES, HOPS, VALUES, analysis
from hfmodem.caracara.nora.waveform import BAND, FRAME, RATE
from hfmodem.caracara.pace import waveform as pace
from hfmodem.caracara.pace.live import Listener as PaceListener

from . import recordings

ROWS = recordings.SAMPLES // (speech.HOP * HOPS)
FRAMES = ROWS // 4
BATCH = 25
LEAD = RATE // 2
CALL = 'W9SSJ', 'EN63'


def layout(values):
    return np.dtype([('said', 'f2', (ROWS, HOPS * FEATURES)), ('heard', 'f2', (ROWS, HOPS * FEATURES)),
                     ('spectrum', 'f2', (ROWS, HOPS * speech.MELS)), ('clean', 'f2', (ROWS, values * 2)),
                     ('came', 'f2', (ROWS, values * 2)), ('snr', 'f2', (ROWS, values)),
                     ('voice', '?', ROWS)])


OVER = layout(VALUES)
MONDRIAN = layout(mondrian.VALUES)
PACE = np.dtype(layout(pace.VALUES).descr + [('miss', 'u1', FRAMES)])
_NO_LOCK, _MISSING, _ID, _TIMING = range(1, 5)


def split(folder: Path, radio=None):
    """The original raw recordings were split by the name of each prepared .npz."""
    paths = sorted(folder.rglob('*.pcm'))
    if paths:
        lessons, held = [], []
        for path in paths:
            name = path.relative_to(folder).as_posix()
            spare = zlib.crc32(path.with_suffix('.npz').name.encode()) % 40 == 0
            spare |= 'bm_lewis' in name or 'af_sky' in name
            (held if spare else lessons).append(recordings.Recording(path, name, path.parent.name == 'kokoro'))
        if not held or not lessons:
            raise ValueError('raw speech needs both training and held-out recordings')
    else:
        lessons, held = recordings.recordings(folder)
    if radio:
        more, spare = recordings.recordings(radio, radio=True)
        lessons.extend(recordings.Recording(r.path, 'radio/' + r.name, True) for r in more)
        held.extend(spare)
    return lessons, held


class Peer:
    name, option = 'nora2', '--nora'

    def __init__(self, folder, work):
        self.program = folder / 'c' / self.name
        self.weights = folder / 'weights' / (self.name + '.bin')
        self.work = work
        for path in (self.program, self.weights):
            if not path.is_file():
                raise FileNotFoundError(f'{self.option} needs {path}')

    def command(self, direction, source, out, *args):
        return [self.program, direction, self.weights, source, out, *args]

    def _run(self, direction, samples, rate, *args):
        with TemporaryDirectory(dir=self.work) as folder:
            source, out = Path(folder) / 'in.wav', Path(folder) / 'out.wav'
            wavfile.write(source, rate, np.round(np.clip(samples * 32768, -32768, 32767)).astype(np.int16))
            done = subprocess.run(self.command(direction, source, out, *args),
                                  capture_output=True, text=True)
            if done.returncode:
                raise ValueError(f'{self.name} {direction} failed {done.stderr.strip()}')
            got, wave = wavfile.read(out)
            if got != (RATE if direction == 'tx' else speech.RATE) or wave.dtype != np.int16 or wave.ndim != 1:
                raise ValueError(f'unexpected {self.name} {direction} WAV format')
            return wave.astype(np.float32) / 32768

    def send(self, sound):
        # Skip one frame in both modems. NORA opens with a start frame.
        # Mondrian row i is centred on speech at 30i - 20 ms, so row 4
        # after 90 ms of padding belongs to the 0, 10 and 20 ms hops.
        return self._run('tx', np.pad(sound, (9 * speech.HOP, 3 * speech.HOP)), speech.RATE, *CALL)

    def receive(self, samples):
        return self._run('rx', samples * (.85 / max(abs(samples).max(), 1e-8)), RATE)


class Mondrian(Peer):
    name, option = 'mondrian', '--mondrian'

    def transmit(self, sound):
        return self._run('tx', sound, speech.RATE, *CALL)


class Pace(Peer):
    name, option = 'pace', '--pace'

    def command(self, direction, source, out, *args):
        return [self.program, direction, '-w', self.weights, *args, source, out]

    def transmit(self, sound):
        wave = self._run('tx', sound, speech.RATE, '-c', CALL[0])
        # Measure signal power between the chirps, excluding file padding.
        return wave[FRAME:-2 * FRAME]

    # With no station ID, the two start frames are the only time to catch up.
    # A loud onset and a long pause spend both skips before the first lesson.
    # Row i centres near 30i - 30 ms. Add 80 ms so the next frame centres
    # on the middle of the first three 10 ms hops.
    skip = 3 + 15 - 2 + 1       # file lead and start, shortened prefix, alignment

    def send(self, sound):
        onset = np.random.default_rng(13).normal(0, .08, 3 * 1920)
        padded = np.pad(sound, (12 * 1920 + 8 * speech.HOP, 4 * speech.HOP))
        return self._run('tx', np.r_[onset, padded], speech.RATE)


def carried(signal, db, fading, draw):
    """Average SNR in 3 kHz before fading. Spread in Hz, path separation in ms."""
    wave = signal
    if fading:
        spread, delay = fading if isinstance(fading, tuple) else (1., 2)
        echo = round(delay * RATE / 1000)
        time = np.arange(len(signal)) / RATE
        knots = np.arange(0, time[-1] + .02, .01)

        def path():
            hz = draw.normal(0, spread / 2, 32)
            waves = np.exp(2j * np.pi * (np.outer(knots, hz) + draw.random(32)))
            return np.interp(time, knots, waves.sum(1) / 8)

        analytic = hilbert(signal)
        wave = (path() * analytic + path() * np.pad(analytic, (echo, 0))[:-echo]).real
    sigma = np.sqrt(signal.var() * RATE / 6000 * 10 ** (-db / 10))
    wave = np.pad(wave, (LEAD, 2 * RATE))
    return wave + draw.normal(0, sigma, len(wave))


def _timed(listener, samples, count, lead, skip):
    """Put late locks and gaps on the transmitted clock. Never compact a missing frame."""
    for over in listener.feed(samples) + listener.finish():
        for row in over.frames:
            at = round((row.sample - lead) / FRAME) - skip
            if 0 <= at < count:
                yield at, row


def read(tables, samples, count, lead=0, skip=1):
    if tables is None:
        listener, width, band = MondrianListener(), mondrian.VALUES, mondrian.BAND
    else:
        listener, width, band = Listener(tables), VALUES, BAND
    values = np.zeros((count, 4, width), np.complex64)
    snr = np.full(values.shape, -2., np.float32)
    voice = np.zeros(count, bool)
    for at, row in _timed(listener, samples, count, lead + len(band) // 2, skip):
        values[at], snr[at] = row.values, row.log_snr
        voice[at] = row.present if tables is None else row.kind == 'voice'
    return values.reshape(-1, width).view(np.float32), snr.reshape(-1, width), voice.repeat(4)


def _features(over, samples):
    said, spectrum = analysis(samples)
    over['said'] = said.reshape(ROWS, -1)
    over['heard'] = recordings.heard(said).reshape(ROWS, -1)
    over['spectrum'] = spectrum.reshape(ROWS, -1)


def pace_read(wave, count, skip, lead=0):
    listener = PaceListener()
    values = np.zeros((count, 4, pace.VALUES), np.complex64)
    snr = np.full(values.shape, -2., np.float32)
    miss = np.full(count, _NO_LOCK, np.uint8)
    for at, row in _timed(listener, wave, count, lead, skip):
        if row.kind == 'voice' and row.present:
            values[at], snr[at], miss[at] = row.values, row.log_snr, 0
        else:
            miss[at] = _ID if row.kind == 'id' else _MISSING
    return values.reshape(-1, pace.VALUES), snr.reshape(-1, pace.VALUES), miss


def pace_made(sound, peer, draw):
    result = np.zeros(len(sound), PACE)
    wave = peer.send(sound.ravel())
    count = len(sound) * FRAMES
    # Two end chirps and two frames of file padding. Never guess which pause moved.
    if len(wave) != (peer.skip + count + 4) * FRAME:
        result['miss'] = _TIMING
        return result
    clean, _, miss = pace_read(wave, count, peer.skip)
    result['miss'] = miss.reshape(-1, FRAMES)
    result['voice'] = (miss == 0).repeat(4).reshape(-1, ROWS)
    result['clean'] = clean.view(np.float32).reshape(len(sound), ROWS, -1)
    for i, (over, samples) in enumerate(zip(result, sound)):
        _features(over, samples)
        at = peer.skip + i * FRAMES
        # Retain the pilot cycle when adding the start chirps to each piece.
        skip = 3 + (at - 3) % 6
        piece = np.r_[wave[:3 * FRAME], wave[(at - skip + 3) * FRAME:(at + FRAMES) * FRAME]]
        fading = draw.choice(3, p=[.54, .23, .23])
        path = (False, (.5, 1), (1., 2))[fading]
        if draw.random() < .16:
            db = draw.uniform(0, 18)
        else:
            db = draw.uniform(-8, 0) if fading else draw.uniform(-11, -5)
        noisy = carried(piece, db, path, draw)
        came, over['snr'], _ = pace_read(noisy, FRAMES, skip, LEAD)
        over['came'] = came.view(np.float32)
    return result


def made(sound, tables, peer, draw):
    if isinstance(peer, Pace):
        return pace_made(sound, peer, draw)
    result = np.empty(len(sound), MONDRIAN if tables is None else OVER)
    # One start and sign-off for the whole batch.
    wave = peer.send(sound.ravel())
    clean, _, voice = read(tables, wave, len(sound) * FRAMES)
    if tables is None and not voice.all():
        raise ValueError('missing Mondrian voice frames in the clean transmission')
    if not voice.any():
        raise ValueError('no NORA V2 voice frames in the clean transmission')
    result['clean'] = clean.reshape(len(sound), ROWS, -1)
    result['voice'] = voice.reshape(len(sound), ROWS)
    for i, (over, samples) in enumerate(zip(result, sound)):
        _features(over, samples)
        at = (1 + i * FRAMES) * FRAME
        piece = wave[at:at + (FRAMES + 1) * FRAME]
        if tables is None:
            db = draw.uniform(-6, 7) if draw.random() < .75 else draw.uniform(7, 26)
        else:
            # Each piece starts with the even start and resumes at odd pilot parity.
            piece = np.r_[wave[:FRAME], piece]
            db = draw.uniform(-9, 5) if draw.random() < .75 else draw.uniform(5, 23)
        noisy = carried(piece, db, draw.random() < .5, draw)
        over['came'], over['snr'], _ = read(tables, noisy, FRAMES, LEAD, skip=int(tables is not None))
    return result


def _prepare(recording, *, folder, tables, peer, seed):
    path = folder / (recording.label + '.npy')
    if not path.exists():
        if multiprocessing.parent_process() and hasattr(os, 'getpriority'):
            if os.getpriority(os.PRIO_PROCESS, 0) < 19:
                os.setpriority(os.PRIO_PROCESS, 0, 19)
        sound = recordings.overs(recording, seed)
        draw = np.random.default_rng([seed, recording.key])
        part = path.with_suffix('.part')
        with part.open('wb') as file:
            batches = [made(sound[j:j + BATCH], tables, peer, draw) for j in range(0, len(sound), BATCH)]
            empty = PACE if isinstance(peer, Pace) else MONDRIAN if tables is None else OVER
            np.save(file, np.concatenate(batches) if batches else np.empty(0, empty))
        part.replace(path)
    return path


def prepare(lessons, folder, tables, peer, seed, say):
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    missed = np.zeros(5, np.int64)
    began = shown = time.monotonic()
    prepare_one = partial(_prepare, folder=folder, tables=tables, peer=peer, seed=seed)
    workers = min(8, len(lessons), os.cpu_count() or 1)
    # Preserve lesson order regardless of which worker finishes first.
    context = multiprocessing.get_context('spawn')
    with context.Pool(workers) if workers > 1 else nullcontext() as pool:
        paths = pool.imap(prepare_one, lessons) if pool else map(prepare_one, lessons)
        for i, path in enumerate(paths, 1):
            data = np.load(path, mmap_mode='r')
            if isinstance(peer, Pace):
                missed += np.bincount(data['miss'].ravel(), minlength=5)
                keep = data['voice'].any(1)
                if not keep.all():
                    data = data[keep]
            if len(data):
                files.append(data)
            now = time.monotonic()
            if now - shown > 30 or i == len(lessons):
                say(f'  {i} of {len(lessons)} recordings in {now - began:.1f} s')
                shown = now
    if isinstance(peer, Pace):
        say(f'Clean PACE frames: {missed[0]} used, {missed[1:].sum()} skipped '
            f'({missed[_NO_LOCK]} outside lock, {missed[_MISSING]} missing, '
            f'{missed[_ID]} marked as ID, {missed[_TIMING]} uncertain timing)')
        if missed.sum() and not files:
            raise ValueError('no aligned PACE speech in the training recordings')
    if not files:
        raise ValueError('training needs recordings at least 12 seconds long')
    return files
