#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Key the station's radio into a dummy load and time how it switches.

`console rig bench` explains the run, asks, and starts this. It keys the radio, so it
requires confirmation of a dummy load or, for drive setup, a clear frequency.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import signal
import sys
import time
from pathlib import Path

import numpy as np

from hfcapture import device_claim, device_opened
from hfmodem.core import band, config, keying, volume
from hfmodem.core.audio import AudioError, StationAudio, StreamLane
from hfmodem.core.cat import RigctldCat
from hfmodem.core.ptt import PttError
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.rig import RigError
from hfmodem.station.preflight import AUDIBLE, _device
from hfhost.waits import Timer
from rig_client import CAT_UNKEY_UNCONFIRMED

KEYINGS = 10
HOLD_S = .25
FLOOR_S = .3
RECOVER_S = .6
DEADMAN_S = 3.
TONE_HZ = 1500.
TONE_LEVEL = .1
#: Longer than the hold and the audio already on its way to the card.
TONE_S = 1.2
NOISE_S = 5.
LOWEST = .05


class StillKeyed(RigError):
    """An unkey nothing confirmed."""


@contextmanager
def after(step, say):
    """Run `step` at the end. What it raises never hides what ended the bench, except a
    transmitter that may still be on, which outranks everything."""
    try:
        yield
    except BaseException:
        try:
            step()
        except StillKeyed:
            raise
        except Exception as exc:
            say(f'and then: {exc}')
        raise
    step()


class Ear:
    """One receive stream, read as samples with their card index."""

    def __init__(self, audio):
        self.audio = audio
        self.lane = audio.subscribe(StreamLane(CARD_RATE_HZ))

    def read(self):
        got = self.lane.poll()
        return (got[0][1], got[0][0]) if got else (np.zeros(0, np.float32), 0)

    def listen(self, seconds):
        self.read()
        time.sleep(seconds)
        return self.read()[0]


def tone(seconds=TONE_S, level=TONE_LEVEL):
    return (level * np.sin(2 * np.pi * TONE_HZ / CARD_RATE_HZ
                           * np.arange(round(seconds * CARD_RATE_HZ)))).astype(np.float32)


def _level(samples, seconds):
    width = round(seconds * CARD_RATE_HZ)
    return np.sqrt(np.maximum(0, np.convolve(np.square(samples, dtype=float), np.ones(width) / width, 'same')))


def _first_ms(mask):
    hit = np.nonzero(mask)[0]
    return float(hit[0]) / CARD_RATE_HZ * 1e3 if hit.size else math.nan


def mute_edges(seg, at, keyed_at, unkeyed_at, floor):
    """(key-down to a muted receiver, unkey to a live one) in ms, or nan. `floor` is the rms
    of the receiver's noise before the key."""
    if floor <= AUDIBLE or not len(seg):
        return math.nan, math.nan
    level = _level(seg, .005)
    start, stop = (max(0, int(index - at)) for index in (keyed_at, unkeyed_at))
    muted = _first_ms(level[start:stop] <= floor / 4)
    return muted, _first_ms(level[stop:] >= floor / 2) if math.isfinite(muted) else math.nan


def tone_edges(seg, at, keyed_at, unkeyed_at):
    """(key-down to tone, unkey to its end) in ms as a receiver heard them, or nan.

    The tone may stand at any audio frequency, for the receiver may be on another dial."""
    start, stop = (int(index - at) for index in (keyed_at, unkeyed_at))
    middle = seg[(start + stop) // 2:max(stop, 0)]
    if start < CARD_RATE_HZ // 20 or len(middle) < CARD_RATE_HZ // 50:
        return math.nan, math.nan
    spectrum = np.abs(np.fft.rfft(middle * np.hanning(len(middle))))
    hz = np.fft.rfftfreq(len(middle), 1 / CARD_RATE_HZ)
    spectrum[hz < 200] = 0
    mixed = seg * np.exp(-2j * np.pi * hz[int(np.argmax(spectrum))] / CARD_RATE_HZ * np.arange(len(seg)))
    width = CARD_RATE_HZ // 500
    level = np.abs(np.convolve(mixed, np.ones(width) / width, 'same'))
    plateau = float(np.median(level[(start + stop) // 2:stop]))
    if plateau <= 4 * float(np.percentile(level[:start], 95)):
        return math.nan, math.nan
    return _first_ms(level[start:] >= plateau / 2), _first_ms(level[stop:] < plateau / 2)


def passband(noise, rate=CARD_RATE_HZ, step=50, drop_db=10.):
    """The audio band the receiver passes, from its own noise: [lo, hi] in Hz, or None."""
    size = rate // step
    blocks = noise[:len(noise) // size * size].reshape(-1, size)
    if len(blocks) < 20 or float(np.sqrt(np.mean(noise ** 2))) <= AUDIBLE:
        return None
    power = np.mean(np.abs(np.fft.rfft(blocks * np.hanning(size), axis=1)) ** 2, axis=0)
    middle = float(np.median(power[1000 // step:2000 // step + 1]))
    passed = power >= middle * 10 ** (-drop_db / 10)
    centre = round(TONE_HZ / step)
    if not passed[centre]:
        return None
    lo = hi = centre
    while lo > 1 and passed[lo - 1]:
        lo -= 1
    while hi + 1 < len(passed) and passed[hi + 1]:
        hi += 1
    return [lo * step, hi * step]


def spread(values):
    """Median, least and most of what could be measured, or None."""
    known = [float(value) for value in values if math.isfinite(value)]
    if len(known) < 3:
        return None
    return dict(median=round(float(np.median(known)), 1), least=round(min(known), 1),
                most=round(max(known), 1), count=len(known))


class Bench:
    def __init__(self, cfg, audio, keyer, radio, *, receiver=None, say=print):
        self.cfg, self.audio, self.keyer, self.radio, self.say = cfg, audio, keyer, radio, say
        self.ear = Ear(audio)
        self.receiver = Ear(receiver) if receiver is not None else None
        self.vox = cfg.rig.ptt.backend == 'vox'
        self.latency, self.stuck = [], False

    def press(self, level=0., during=lambda: None, *, hold=HOLD_S):
        """One key-down, with a tone where `level` says so. Returns the capture
        index of key-down and unkey on the station's stream and on the second receiver's."""
        ears = [ear.audio for ear in (self.ear, self.receiver) if ear is not None]
        deadman = Timer(DEADMAN_S, self.keyer.unkey)
        deadman.daemon = True
        deadman.start()
        with (after(self.audio.cancel_burst if level else lambda: None, self.say), after(deadman.cancel, self.say),
              after(self.release, self.say)):
            if level:
                if self.vox:
                    self.keyer.set_lead(level)
                self.audio.arm_burst(tone(max(TONE_S, hold + .3), level), int(self.audio.sample_now()) + CARD_RATE_HZ // 20)
                if not self.vox:
                    time.sleep(.15)
            keyed = [audio.sample_now() for audio in ears]
            began = time.monotonic()
            if not self.keyer.key(True, 'bench'):
                raise RigError('the radio did not take the key; nothing more was sent')
            self._latency(began)
            time.sleep(max(0., began + hold - time.monotonic()))
            during()
            if time.monotonic() - began >= DEADMAN_S:
                raise RigError('The key-down ran past its time limit.')
            unkeyed = [audio.sample_now() for audio in ears]
        return list(zip(keyed, unkeyed))

    def release(self):
        try:
            confirmed, why = self.keyer.unkey(), ''
        except (RigError, PttError, OSError) as exc:
            confirmed, why = False, f' ({exc})'
        if confirmed:
            return
        if not why and getattr(self.keyer, 'released_low', None) is True:
            raise RigError('the key-down was cut short')
        self.stuck = True
        raise StillKeyed(f'the unkey was not confirmed{why}; check that the radio is receiving')

    def _latency(self, began):
        core = getattr(self.keyer, 'core', None)
        if core is None:
            self.latency.append((time.monotonic() - began) * 1e3)
            return
        receipt = core.attempts[max(core.attempts)].on
        if receipt is not None and receipt.submitted is not None:
            receipt.add_done_callback(lambda done: self.latency.append((time.monotonic() - done.submitted) * 1e3))

    def switching(self):
        """Key-down to a muted receiver, and unkey to a live one."""
        muted, back = [], []
        for _ in range(KEYINGS):
            quiet = self.ear.listen(FLOOR_S)
            floor = float(np.sqrt(np.mean(quiet ** 2))) if len(quiet) else 0.
            (keyed, unkeyed), *_ = self.press(TONE_LEVEL if self.vox else 0.)
            time.sleep(RECOVER_S)
            down, up = mute_edges(*self.ear.read(), keyed, unkeyed, floor)
            muted.append(down)
            back.append(up)
        return muted, back

    def emission(self):
        """Key-down to RF and unkey to none, by a tone in a receiver that hears it."""
        ear = self.receiver or self.ear
        started, ended = [], []
        for _ in range(KEYINGS // 2):
            for each in (self.ear, ear):
                each.read()
            time.sleep(FLOOR_S)
            spans = self.press(TONE_LEVEL)
            time.sleep(RECOVER_S)
            up, down = tone_edges(*ear.read(), *spans[-1])
            started.append(up)
            ended.append(down)
        return started, ended

    def level(self, name):
        reply = self.radio.command(f'l {name}')
        values = [line.rpartition(':')[2].strip() for line in reply.splitlines()]
        return next(float(value) for value in reversed(values)
                    if value.replace('.', '', 1).replace('-', '', 1).isdigit())

    def find_drive(self, moved=None):
        """First ALC movement, bracketed by two steps at the same power."""
        if moved is None and self.cfg.rig.ptt.backend != 'rts':
            raise RigError('CAT readings need a separate keying line. Use the panel meter.')
        previous = None
        for step in range(-32, 1):
            drive = 10 ** (step * 1.5 / 20)
            self.say(f'Drive {drive:.4g}')
            readings = []

            def sample():
                if moved is None:
                    try:
                        alc = self.level('ALC')
                    except StopIteration:
                        raise RigError('ALC did not read.') from None
                    if not 0 <= alc <= 1:
                        raise RigError('Invalid ALC reading.')
                    readings.append(alc)

            self.press(drive, sample, hold=2.)
            active = moved(drive) if moved is not None else readings[0] > 0
            if active:
                return previous
            previous = drive
            time.sleep(1.5)
        return None

    def conditions(self):
        try:
            watts = self.level('RFPOWER') * self.cfg.full_scale_w
            dial = self.radio.freq()
        except (StopIteration, ValueError):
            raise RigError('Check the operating power and dial.') from None
        expected = self.cfg.declared_power_w
        if not 0 < watts <= self.cfg.full_scale_w or (
                expected is not None and abs(expected - watts) > .5):
            raise RigError(f'Check the operating power. The radio reads {watts:g} W.')
        metres = next((m for lo, hi, m in band.AMATEUR_HF_BANDS if lo * 1e6 <= dial <= hi * 1e6), None)
        db = volume.output_db(self.cfg.audio.output)
        if db is None:
            raise RigError(f'{volume.unread(self.cfg.audio.output)}. Drive unchanged.')
        if not metres:
            raise RigError('Check the HF band on the radio.')
        return watts, dial, metres, db

    def calibrate(self, by_cat):
        before = self.conditions()
        watts, dial, metres, db = before
        self.say(f'{dial} Hz, {watts:g} W, output {db:.1f} dB')

        def panel(drive):
            self.say('Did ALC move? Enter y or n, or stop to finish.')
            answer = input().strip().lower()
            if answer not in ('y', 'yes', 'n', 'no'):
                raise RigError('Drive unchanged.')
            return answer in ('y', 'yes')

        drive = self.find_drive(None if by_cat else panel)
        if drive is None:
            raise RigError('ALC needs a quiet step followed by movement. Drive unchanged.')
        if before != self.conditions():
            raise RigError('Power, dial or volume changed. Repeat the measurement.')
        return dict(tx_level_dbfs=db + 20 * math.log10(drive), tx_level_power_w=watts,
                    tx_level_band_m=metres, tx_level_volume_db=db)

    def put_back(self, power):
        try:
            if self.stuck:
                raise RigError('the radio may still be transmitting')
            self.radio.command(f'L RFPOWER {power:g}')
        except (RigError, OSError) as exc:
            self.say(f'the RF power setting is still lowered ({exc}); it was {power:.0%}')
        else:
            self.say(f'RF power setting back at {power:.0%}')

    def run(self):
        found = {}
        self.say('listening to the receiver')
        found['passband'] = passband(self.ear.listen(NOISE_S))
        power = None
        try:
            power = self.level('RFPOWER')
            self.radio.command(f'L RFPOWER {min(LOWEST, power):g}')
            self.say(f'RF power setting {power:.0%} lowered to {self.level("RFPOWER"):.0%} for the bench')
        except (RigError, StopIteration, OSError) as exc:
            self.say(f'the radio did not take a power setting ({exc}); the one on its panel stands')
        try:
            self.say(f'keying {KEYINGS} times to time the receiver')
            muted, back = self.switching()
            found.update(mute=spread(muted), receive=spread(back))
            self.say(f'keying {KEYINGS // 2} times with a tone to time the transmitter')
            up, down = self.emission()
            found.update(rf=spread(up), rf_end=spread(down), second_receiver=self.receiver is not None)
        finally:
            if power is not None:
                self.put_back(power)
        found['command'] = spread(self.latency)
        return found


def measure(cfg, *, receiver=None, claim_fd=None, say=print, find_drive=None):
    """Everything this radio can show, as `Bench.run` gives it."""
    if not cfg.station.transmit:
        raise RigError('this station file does not permit transmission: set [station] transmit = true')
    audio = StationAudio(input_device=_device(cfg.audio.input, 'in'), output_device=_device(cfg.audio.output, 'out'),
                         gain=cfg.audio.input_gain, blocksize=cfg.audio.blocksize, latency=cfg.audio.latency)
    second = None
    by_cat = cfg.rig.ptt.backend == 'cat'
    with after(audio.close, say), after(lambda: second and second.close(), say):
        # A VOX keyer first: no audio may pass before there is something to hold it back.
        keyer = keying.keyer(keying.device(cfg), say, say, claim_fd=claim_fd)
        with after(lambda: hand_back(keyer), say):
            audio.open()
            if receiver:
                second = StationAudio(input_device=_device(receiver, 'in'), output_device=None)
                second.open()
            device_opened()
            keyer.arm()
            tuner = RigctldCat(cfg.rig.host, cfg.rig.port)
            with after(tuner.close, say):
                if not by_cat:
                    tuner.open()
                bench = Bench(cfg, audio, keyer, keyer.driver if by_cat else tuner, receiver=second, say=say)
                return bench.run() if find_drive is None else bench.calibrate(find_drive == 'cat')


def hand_back(keyer):
    try:
        keyer.hand_back()
    except (RigError, PttError, OSError) as exc:
        raise StillKeyed(f'the last unkey was not confirmed ({exc}); check that the radio is receiving') from exc
    if keyer.released_low is False:
        raise StillKeyed('the last unkey was not confirmed; check that the radio is receiving')


def build_parser():
    ap = argparse.ArgumentParser(prog='rig_bench', description=__doc__.partition('\n')[0])
    ap.add_argument('station', type=Path)
    load = ap.add_mutually_exclusive_group(required=True)
    load.add_argument('--dummy-load', action='store_true')
    load.add_argument('--clear-frequency', action='store_true')
    ap.add_argument('--find-drive', choices=['panel', 'cat'])
    ap.add_argument('--receiver', help='audio input of a second receiver that hears the radio')
    ap.add_argument('--out', type=Path, required=True, help='where the measurements go, as JSON')
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.clear_frequency and not args.find_drive:
        raise ValueError('Timing the radio requires a dummy load.')
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    cfg = config.load(args.station)
    try:
        with device_claim('rig bench') as held:
            found = measure(cfg, receiver=args.receiver, claim_fd=held.claim, find_drive=args.find_drive)
    except (RigError, PttError, AudioError, OSError) as exc:
        print(f'bench stopped: {exc}', file=sys.stderr, flush=True)
        return CAT_UNKEY_UNCONFIRMED if isinstance(exc, StillKeyed) else 1
    args.out.write_text(json.dumps(found), encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
