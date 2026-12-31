# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Held-out speech through both modems, with the local speech host when installed."""
from __future__ import annotations

from contextlib import closing, nullcontext
from pathlib import Path
import re
import time

import numpy as np

from hfmodem.caracara import speech
from hfmodem.caracara.mondrian import waveform
from hfmodem.caracara.mondrian.receiver import Receiver as MondrianReceiver
from hfmodem.caracara.mondrian.sender import Sender as MondrianSender
from hfmodem.caracara.nora.receiver import Receiver
from hfmodem.caracara.nora.sender import Sender
from hfmodem.caracara.nora.waveform import BAND, FRAME, RATE
from hfmodem.caracara.pace.receiver import Receiver as PaceReceiver
from hfmodem.caracara.pace.sender import Sender as PaceSender
from hfmodem.caracara.weights import load

from . import check, recordings
from .nora_data import CALL, LEAD, Pace, carried

CONDITIONS = [(False, db) for db in (0, -4, -6, -8)] + [(True, db) for db in (3, 0, -3)]
MONDRIAN = [(False, db) for db in (6, 0, -4, -6)] + [(True, db) for db in (6, 3, 0)]
PACE = ([(False, db) for db in (6, 0, -5, -8, -10)] +
        [(path, db) for path in ((.5, 1), (1., 2)) for db in (0, -3, -5)])


def pieces(lessons, held, seed, count):
    # A paused copy may have been assigned to the other set.
    used = {item.path.stem.removeprefix('gap_') for item in lessons}

    def eligible(item):
        return item.path.suffix != '.pcm' or (not item.path.stem.startswith('gap_') and item.path.stem not in used)

    plain = [item for item in held if eligible(item) and not item.radio]
    radio = [item for item in held if eligible(item) and item.radio]
    chosen = []
    take = count - count // 4
    for item in plain[:take] + radio + plain[take:]:
        overs = recordings.overs(item, seed)
        if len(overs):
            chosen.append(overs[0])
        if len(chosen) == count:
            break
    if not chosen:
        raise ValueError('need a separate held-out recording at least 12 seconds long')
    return chosen


def recognizer(work, say):
    home = Path.home() / '.cache' / 'hfmodem-speech'
    worker = home / 'venv' / 'bin' / 'python'
    model, synth = home / 'whisper-large-v3-turbo', home / 'kokoro-82m'
    if worker.is_file() and model.is_dir() and synth.is_dir():
        from hfmodem.core.config import Voice
        from hfmodem.macagua.speech import Speech
        settings = Voice(worker_python=str(worker), recognition_model=str(model), synthesis_model=str(synth))
        try:
            return closing(Speech(settings, work))
        except (RuntimeError, OSError) as error:
            say(str(error))
    say('Local speech host unavailable. Skipping word errors.')
    return nullcontext()


def words(host, samples):
    if not host or not len(samples):
        return []
    data = dict(spectrum=samples.tolist()) if samples.ndim == 2 else dict(audio=samples.tolist(), rate=speech.RATE)
    text = host.request('transcribe', **data)['text']
    return re.findall(r"[a-z0-9']+", text.lower())


def edits(reference, got):
    costs = list(range(len(got) + 1))
    for i, word in enumerate(reference, 1):
        row = [i]
        for j, other in enumerate(got, 1):
            row.append(min(row[-1] + 1, costs[j] + 1, costs[j - 1] + (word != other)))
        costs = row
    return costs[-1]


def received(receiver, samples, delay=FRAME + len(BAND) // 2):
    heard = receiver.hear(samples)
    if not heard:
        return np.empty(0, int), np.empty((0, 20)), np.empty((0, speech.MELS))

    def at(over):
        start = round((over.start * RATE - LEAD - delay) * 100 / RATE)
        return start + np.arange(len(over.features))

    return (np.concatenate([at(over) for over in heard]), np.concatenate([over.features for over in heard]),
            np.concatenate([over.spectrum for over in heard]))


def decoded(peer, samples, wanted, delay=9, tail=0):
    # The file receiver reports no timestamps. Each missed 120 ms frame shortens its output.
    sound = peer.receive(samples)
    features = recordings.heard(speech.frames(sound)).reshape(-1, 20)
    if not len(features):
        return np.empty(0, int), features, sound

    def error(start):
        a, b = features[max(-start, 0):], wanted[max(start, 0):]
        n = min(len(a), len(b))
        return np.mean((a[:n, 0] - b[:n, 0]) ** 2) if n else np.inf

    # A missed end marker can leave some of the trailing noise in the WAV.
    stop = max(1, len(wanted) - len(features) + 24 + tail)
    start = min(range(-delay, stop, 12), key=error)
    return start + np.arange(len(features)), features, sound


def aligned(peer, rx, samples, wanted, peer_tx, peer_rx, mondrian):
    # Mondrian's sender delays speech by 30 ms and its file receiver by another 90 ms.
    if peer_rx:
        delay = 12 if mondrian and peer_tx else 9
        return decoded(peer, samples, wanted, delay, 200 if mondrian else 0)
    if mondrian:
        delay = len(waveform.BAND) // 2 + (3 * RATE // 100 if peer_tx else 0)
        return received(rx, samples, delay)
    return received(rx, samples)


def level(power):
    if not power:
        return '     --'
    energy, samples = np.sum(power, axis=0)
    return f'{10 * np.log10(max(energy / samples, 1e-12)):7.1f}'


def benchmark(tx, rx, path, sound, say):
    now = time.perf_counter()
    signal = tx.send(sound, *CALL)
    sent = time.perf_counter()
    rx.hear(signal)
    received = time.perf_counter()
    scale = 1000 * speech.RATE / len(sound)
    say(f'{path.stat().st_size / 1e6:.2f} MB, sending {(sent - now) * scale:.1f} ms, '
        f'receiving {(received - sent) * scale:.1f} ms per second of speech')


def run(path, tables, peer, lessons, held, seed, count, say):
    nets = load(path)
    pace = isinstance(peer, Pace)
    mondrian = tables is None and not pace
    four_way = pace or mondrian
    if pace:
        tx, rx = PaceSender(nets), PaceReceiver(nets)
        conditions = PACE
    elif mondrian:
        tx, rx = MondrianSender(nets), MondrianReceiver(nets)
        conditions = MONDRIAN
    else:
        tx, rx = Sender(tables, nets), Receiver(tables, nets)
        conditions = CONDITIONS
    spoken = pieces(lessons, held, seed, count)
    say(f'Checking {len(spoken)} held-out overs of 12 s each')
    if four_way:
        benchmark(tx, rx, path, spoken[0], say)
        rms = level([(np.dot(x, x), len(x)) for x in spoken])
        say(f'Clean speech {rms.strip()} dBFS')
    with recognizer(peer.work, say) as host:
        tests = []
        for sound in spoken:
            wanted = None if pace else recordings.heard(speech.frames(sound)).reshape(-1, 20)
            theirs = peer.transmit(sound) if four_way else peer.send(sound)
            ours = tx.send(sound, CALL[0]) if pace else tx.send(sound, *CALL)
            tests.append((wanted, words(host, sound), theirs, ours))
        total = sum(len(t[1]) for t in tests)
        say(f'Word errors against {total} words read from clean speech' if total else 'No reference words')
        if pace:
            say('  Path                 SNR       words   dBFS')
        else:
            say('                       received    sound   pitch     words' + ('   dBFS' if mondrian else ''))
        routes = [(True, False), (False, True), (False, False)]
        if four_way:
            routes.append((True, True))
        for peer_tx, peer_rx in routes:
            say(f'{"peer" if peer_tx else "us"} to {"peer" if peer_rx else "us"}')
            for fading, db in conditions:
                parts, wrong, power = [], 0, []
                for i, (wanted, reference, theirs, ours) in enumerate(tests):
                    draw = np.random.default_rng([seed, i])
                    samples = carried(theirs if peer_tx else ours, db, fading, draw)
                    if pace:
                        # Pause shortening changes the speech clock within the over.
                        speech_or_mel = peer.receive(samples) if peer_rx else received(rx, samples, 0)[2]
                    else:
                        at, got, speech_or_mel = aligned(peer, rx, samples, wanted, peer_tx, peer_rx, mondrian)
                        keep = (at >= 0) & (at < len(wanted))
                        if keep.any():
                            parts.append((keep.sum(), *check.compared(got[keep], wanted[at[keep]]), np.nan))
                    wrong += edits(reference, words(host, speech_or_mel))
                    if four_way and len(speech_or_mel):
                        audio = speech_or_mel if peer_rx else speech.sound(speech_or_mel)
                        power.append((np.dot(audio, audio), len(audio)))
                wer = f'{wrong / total:8.1%}' if total else ('      --' if four_way else '')
                if pace:
                    path_name = f'{fading[0]:g} Hz {fading[1]} ms' if fading else 'steady'
                    say(f'  {path_name:18} {db:3} dB  {wer}{level(power)}')
                    continue
                score = check._total(parts, sum(len(t[0]) for t in tests))
                kind = 'fading' if fading else 'steady'
                rms = level(power) if mondrian else ''
                say(f'  {kind} {db:3} dB        {str(score).rstrip()} {wer}{rms}'.rstrip())
