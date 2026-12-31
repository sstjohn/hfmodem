# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline Mondrian measurements. Run with one numerical thread per worker."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time

import numpy as np
from scipy.signal import hilbert, welch

from hfmodem.caracara import live, nora, receiver, sender, weights
from hfmodem.caracara.mondrian.live import Listener
from hfmodem.caracara.mondrian.waveform import RATE, cells, modulate
from hfmodem.caracara.nora import live as nl, sender as ns

from .mondrian_channels import over


def noise():
    draw = np.random.default_rng(171)
    rx = Listener()
    start = process_time()
    count = sum(len(rx.feed(draw.normal(size=RATE))) for _ in range(3600))
    return count + len(rx.finish()), (process_time() - start) / 3.6


def signals():
    draw = np.random.default_rng(319)
    time = np.arange(16000 * 12) / 16000
    speech = (.1 * np.sin(2 * np.pi * 175 * time + 5 * np.sin(16 * time)) +
              .025 * draw.normal(size=len(time))) * np.sin(9 * time) ** 2
    values = draw.normal(size=(400, 44, 2)) @ [1, 1j]
    tables = nora.Tables()
    rade = weights.load(weights.place())
    waves = [sender.Sender(rade).send(speech).real,
             ns.Sender(tables, weights.nora_path()).send(speech, 'W9SSJ', 'EN63'),
             modulate(cells(values, 'W9SSJ', 'EN63'))]
    listeners = [lambda: live.Listener(receiver.Receiver(rade)), lambda: nl.Listener(tables), Listener]
    return waves, listeners


def run(index):
    waves, listeners = signals()
    result = []
    for i, x in enumerate(waves):
        if index != i and 2 not in (index, i):
            continue
        locks = ends = 0
        elapsed = duration = 0
        for at in np.linspace(0, 6 * RATE, 40, dtype=int):
            rx = listeners[index]()
            heard = False
            stream = x[at:]
            start = process_time()
            for offset in range(0, len(stream), 480):
                out = rx.feed(stream[offset:offset + 480])
                heard |= rx.sounding or bool(out)
                ends += len(out)
            out = rx.finish()
            elapsed += process_time() - start
            duration += len(stream) / RATE
            ends += len(out)
            locks += int(heard or bool(out))
        result.append((index, i, locks, ends, elapsed * 1000 / duration))
    return result


def bandwidth():
    v = np.random.default_rng(93).normal(size=(2000, 44, 2)) @ [1, 1j]
    x = modulate(cells(v, 'W9SSJ', 'EN63'))
    envelope = abs(hilbert(x)) ** 2
    papr = 10 * np.log10(np.quantile(envelope, .999) / envelope.mean())
    hz, power = welch(x, RATE, nperseg=8000)
    edges = hz[np.searchsorted(power.cumsum(), np.array([.005, .995]) * power.sum())]
    smooth = np.convolve(power, np.ones(50), mode='same')
    band = hz[smooth >= smooth.max() * 10 ** -2.6]
    return edges, band[[0, -1]], papr


def trial(args):
    db, delay, spread, seed = args
    rng = np.random.default_rng(163 + seed)
    tune = rng.uniform(-150, 150)
    lead = int(rng.integers(RATE, 2 * RATE))
    samples, ideal = over(200 + seed, db, delay, spread, tune=tune, count=125, lead=lead)
    rx = Listener()
    found = []
    read = np.nan
    for at in range(0, len(samples), 480):
        found.extend(rx.feed(samples[at:at + 480]))
        if rx.call and np.isnan(read):
            read = (at + 480 - lead) / RATE
    found.extend(rx.finish())
    if not found:
        return False, np.nan, False, np.nan, 0., 0, False, 0, False
    heard = max(found, key=lambda part: len(part.frames))
    errors, offsets = [], []
    for frame in heard.frames:
        i = round((frame.sample - lead - 35) / 960)
        if 0 <= i < len(ideal):
            errors.append(np.mean(abs(frame.values - ideal[i]) ** 2))
            offsets.append(abs(frame.offset - tune))
    locked = bool(offsets) and np.median(offsets) < 3
    correct = (heard.call, heard.grid) == ('W9SSJ', 'EN63')
    return (locked, heard.locked - lead / RATE if locked else np.nan, correct, read if correct else np.nan,
            sum(errors), len(errors), heard.ended, len(found), bool(heard.call and not correct))


def measure():
    edges, band, papr = bandwidth()
    print('99% edges (Hz)', edges, '-26 dB edges (Hz)', band, 'PAPR (dB)', round(papr, 3))
    names = ['RADE', 'NORA', 'Mondrian']
    with ProcessPoolExecutor(4) as pool:
        background = pool.submit(noise)
        print('Listener, signal, locks in 40 joins, overs returned, CPU ms/s')
        for rows in pool.map(run, range(3)):
            for listener, signal, locks, ends, cost in rows:
                print(names[listener], names[signal], locks, ends, round(cost, 2))
        count, cost = background.result()
        print('Noise locks in 3600 s', count, 'CPU ms/s', round(cost, 2))
        print('ms Hz dB found lock_s IDs read_s RMSE markers overs wrong_ID')
        for delay, spread in [(0, 0), (2, 1), (2, 2), (4, 2)]:
            for db in ([6, 0, -3, -6] if not delay else [6, 3, 0]):
                jobs = [(db, delay, spread, i) for i in range(24)]
                found, lock, calls, read, error, frames, ends, overs, wrong = np.array(list(pool.map(trial, jobs))).T
                rms = np.sqrt(error.sum() / frames.sum()) if frames.any() else np.nan
                print(delay, spread, db, int(found.sum()), round(np.nanmedian(lock), 3),
                      int(calls.sum()), round(np.nanmedian(read), 3), round(rms, 3),
                      int(ends.sum()), int(overs.sum()), int(wrong.sum()), flush=True)


if __name__ == '__main__':
    measure()
