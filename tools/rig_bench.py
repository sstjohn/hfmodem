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
from dataclasses import dataclass
import json
import math
import signal
import sys
import time
from pathlib import Path

import numpy as np

from hfcapture import device_claim, device_opened
from hfmodem.contact import watering
from hfmodem.core import band, busy, config, cwid, keying, volume
from hfmodem.core.audio import AudioError, StationAudio, StreamLane
from hfmodem.core.cat import RigctldCat, power_scale
from hfmodem.core.identification import identifies
from hfmodem.core.ptt import PttError
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.rig import RigError
from hfmodem.station import power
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
#: Low power: how long the meter settles before it is read, and how long the reading may take.
METER_S = 1.
READ_S = 1.5
#: Between tones where the meter shows something, and where it shows nothing yet.
STEP_DB = 1.
LEAP_DB = 6.
#: Where the audio starts when nothing is known of the radio.
QUIET_DBFS = -48.
MOST_TONES = 22
#: How long a frequency is listened to before the first tone.
LISTEN_S = 6.
#: The audio that the tones and the identification take up.
AUDIO_HZ = cwid.TONE_HZ - cwid.BANDWIDTH_HZ / 2, TONE_HZ + 50
#: A power meter's error: a share of the reading, and a share of full scale. Typed readings have only the first.
METER_SHARE = .12
METER_OF_FULL = .01
#: What stays unknown however many readings there are: the scale of the meter itself.
SCALE_DB = .7
#: Between ALC onset at one power setting and at another.
ONSET_DB = 1.5
#: A worse result than this could name the wrong WSPR power.
MOST_ERROR_DB = 3.
#: The least part of full power that lowered audio is relied on for. Carrier leakage and hum can be
#: as strong as 50 dB under full power, and this keeps the signal 20 dB over them.
CLEAN_SHARE = 1e-3
MOST_SWR = 3.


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


def db(ratio):
    return 10 * math.log10(ratio)


@dataclass(frozen=True)
class Tone:
    """The peak at the codec in dBFS, and what the meters showed. `alc` is whether the ALC moved, or None."""
    level: float
    watts: float
    alc: bool | None
    swr: float | None = None

    @property
    def gain(self):
        """dBW out for 0 dBFS in, if output follows the audio."""
        return db(self.watts) - self.level

    def __str__(self):
        return f'{self.level:.1f} dBFS, {config.spell_power(self.watts)}'


def meter_db(watts, floor_w):
    """The likely error of a reading in dB."""
    return db(1 + math.hypot(METER_SHARE, floor_w / watts))


def linear(tones, floor_w=0.):
    """`(gain, error in dB, tones left out)` for an output that rises 1 dB with each 1 dB of audio.

    The slope below ALC is known, so only the gain is sought. Up to two tones at the top may be
    squeezed by the ALC, and one anywhere may be misread. A RigError names what does not fit."""
    kept, out = sorted(tones, key=lambda t: t.level), []

    def fit(some):
        weight = np.array([meter_db(t.watts, floor_w) ** -2 for t in some])
        return float(np.average([t.gain for t in some], weights=weight)), weight

    def off(tone):
        return abs(tone.gain - fit([t for t in kept if t is not tone])[0]) / meter_db(tone.watts, floor_w)
    if len(kept) > 3 and off(worst := max(kept, key=off)) > 3:
        kept.remove(worst)
        out.append(worst)
    squeezed = 0
    while len(kept) > 3 and kept[-1].gain < fit(kept[:-1])[0] - max(.8, 2 * meter_db(kept[-1].watts, floor_w)):
        out.append(kept.pop())
        if (squeezed := squeezed + 1) > 2:
            raise RigError(f'the output falls behind the audio from {out[-1]} up, as if something compresses it. '
                           'Turn a speech processor off')
    gain, weight = fit(kept)
    left = np.array([t.gain for t in kept]) - gain
    worst = kept[int(np.argmax(np.abs(left)))]
    error = math.sqrt(SCALE_DB ** 2 + 1 / weight.sum() + np.average(left ** 2, weights=weight))
    levels = np.array([t.level for t in kept])
    levels -= np.average(levels, weights=weight)
    if spread := float((weight * levels ** 2).sum()):
        slope = float((weight * levels * left).sum()) / spread
        if abs(slope) > .1 + 1 / math.sqrt(spread):
            raise RigError(f'the output does not follow the audio dB for dB; the reading at {worst} is out of line')
    if error > MOST_ERROR_DB:
        raise RigError(f'the readings differ too much; the one at {worst} is out of line')
    return gain, error, out


class Bench:
    def __init__(self, cfg, audio, keyer, radio, *, receiver=None, say=print, dummy_load=False):
        self.cfg, self.audio, self.keyer, self.radio, self.say = cfg, audio, keyer, radio, say
        self.scale = power_scale(cfg.resolved_profile, radio.command, saved=cfg.rig.max_watts)
        if self.scale is None:
            raise RigError('The full power of this radio is unknown. Check CAT and [rig] max_watts.')
        self.ear = Ear(audio)
        self.receiver = Ear(receiver) if receiver is not None else None
        self.vox = cfg.rig.ptt.backend == 'vox'
        self.latency, self.stuck = [], False
        self.readings, self.volume_db, self.setting = [], None, None
        self.dummy_load = dummy_load
        #: The last tone sent that did not move the ALC, which an identification can go out at.
        self.quiet_drive = None

    def press(self, level=0., during=lambda: None, *, hold=HOLD_S, during_s=.3, wave=None):
        """One key-down, with a tone where `level` says so. Returns the capture
        index of key-down and unkey on the station's stream and on the second receiver's."""
        ears = [ear.audio for ear in (self.ear, self.receiver) if ear is not None]
        limit = max(DEADMAN_S, hold + during_s + .5)
        deadman = Timer(limit, self.keyer.unkey)
        deadman.daemon = True
        deadman.start()
        with (after(self.audio.cancel_burst if level else lambda: None, self.say), after(deadman.cancel, self.say),
              after(self.release, self.say)):
            if level:
                if self.vox:
                    self.keyer.set_lead(level)
                self.audio.arm_burst(tone(max(TONE_S, hold + during_s), level) if wave is None else wave, int(self.audio.sample_now()) + CARD_RATE_HZ // 20)
                if not self.vox:
                    time.sleep(.15)
            keyed = [audio.sample_now() for audio in ears]
            began = time.monotonic()
            if not self.keyer.key(True, 'bench'):
                raise RigError('the radio did not take the key; nothing more was sent')
            self._latency(began)
            time.sleep(max(0., began + hold - time.monotonic()))
            during()
            if time.monotonic() - began >= limit:
                raise RigError('The key-down ran past its time limit.')
            unkeyed = [audio.sample_now() for audio in ears]
        return list(zip(keyed, unkeyed))

    @contextmanager
    def placed(self, watts):
        """On a frequency where tones disturb nobody, and identified there; then back on the dial and mode found."""
        found, mode = self.radio.freq(), self.radio.mode()
        try:
            self._find_place(watts)
            try:
                yield
            except (KeyboardInterrupt, StillKeyed) as exc:
                if self.latency and not self.dummy_load:
                    cwid.unsent(self.cfg.station.mycall, type(exc).__name__, self.say)
                raise
            except BaseException:
                self.identify()
                raise
            self.identify()
        finally:
            if not self.stuck and abs(self.radio.freq() - found) > band.QSY_TOLERANCE_HZ:
                self._go(found, mode)
                self.say(f'Back on {found / 1e3:g} kHz')

    def _go(self, dial, mode):
        from hfmodem.core import dialcheck
        read, write = self.radio.freq, self.radio.set_freq
        got = dialcheck.point(dial, read, write)
        actual = dialcheck.mode(mode.mode, mode.passband_hz or 0, self.radio.mode, self.radio.set_mode,
                                after=lambda: dialcheck.hold_dial(dial, read, write))
        if abs(got - dial) > band.QSY_TOLERANCE_HZ or actual.mode != mode.mode:
            raise RigError(f'the radio did not go to {dial / 1e3:g} kHz in {mode.mode}')

    def _find_place(self, watts):
        mode, tried = self.radio.mode(), []
        while True:
            dial = self.radio.freq()
            tried.append(dial)
            why = watering.refusal(self.cfg, dial, AUDIO_HZ, watts)
            if why is None and self.dummy_load:
                return
            if why is None:
                self.say(f'Listening on {dial / 1e3:g} kHz')
                if not (taken := busy.is_busy(self.ear.listen(LISTEN_S), CARD_RATE_HZ))[0]:
                    return
                why = 'in use' if taken[2] else 'too quiet to tell whether it is in use'
            there = next((d for d in watering.elsewhere(self.cfg, dial, AUDIO_HZ, watts)
                          if all(abs(d - t) >= watering.PASSBAND_HZ for t in tried)), None)
            if there is None:
                raise RigError(f'{dial / 1e3:g} kHz is {why}, and nothing else in the band is free. Nothing was sent')
            self.say(f'{dial / 1e3:g} kHz is {why}. Move to {there / 1e3:g} kHz for the tones, and back afterwards? (y/n)')
            if input().strip().lower() not in ('y', 'yes'):
                raise RigError('Nothing was sent. Put the radio on a clear frequency in the band, away from the '
                               'weak-signal modes, and start again')
            self._go(there, mode)

    def identify(self):
        """The callsign in Morse, where tones went to an antenna and the station file does not rule it out."""
        if self.dummy_load or not self.latency:
            return
        call = self.cfg.station.mycall
        if not identifies(self.cfg.station.id_mode):
            self.say(f'No Morse identification: the station file says id_mode = "{self.cfg.station.id_mode}"')
            return
        self.say(f'Sending {call} in Morse')
        lead = np.zeros(CARD_RATE_HZ // 2, np.float32)
        wave = np.concatenate([lead, cwid.audio(call, fs=CARD_RATE_HZ, amplitude=self.quiet_drive or TONE_LEVEL / 100), lead])
        try:
            self.press(1., hold=len(wave) / CARD_RATE_HZ, during_s=0., wave=wave)
        except StillKeyed:
            raise
        except (RigError, AudioError) as exc:
            cwid.unsent(call, exc, self.say)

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
            previous = self.quiet_drive = drive
            time.sleep(1.5)
        return None

    def operating_power(self):
        try:
            watts = self.level('RFPOWER') * self.scale
        except (StopIteration, ValueError):
            raise RigError('Check the operating power.') from None
        if not 0 < watts <= self.scale:
            raise RigError(f'Check the operating power. The radio reads {watts:g} W.')
        clamp = self.cfg.rig.power_clamp_w
        if clamp and watts > clamp + .5:
            raise RigError(f'The radio reads {watts:g} W. Lower it to the station clamp of {clamp:g} W or less.')
        return watts

    def conditions(self):
        watts, dial = self.operating_power(), self.radio.freq()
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
        expected = self.cfg.declared_power_w
        if expected is not None and abs(expected - watts) > .5:
            self.say(f'The station file says {expected:g} W. Measuring drive at the {watts:g} W the radio reads.')
        self.say(f'{dial} Hz, {watts:g} W, output {db:.1f} dB')

        drive = self.find_drive(None if by_cat else lambda drive: panel_alc(self.say))
        if drive is None:
            raise RigError('ALC needs a quiet step followed by movement. Drive unchanged.')
        if before != self.conditions():
            raise RigError('Power, dial or volume changed. Repeat the measurement.')
        return dict(tx_level_dbfs=db + 20 * math.log10(drive), tx_level_power_w=watts,
                    tx_level_band_m=metres, tx_level_volume_db=db)

    def watts(self):
        """The radio's own power meter, in watts, or None where it has none."""
        for name, scale in (('RFPOWER_METER_WATTS', 1.), ('RFPOWER_METER', self.scale)):
            try:
                return max(0., self.level(name) * scale)
            except (RigError, StopIteration, ValueError):
                pass
        return None

    def _optional(self, name):
        try:
            return self.level(name)
        except (RigError, StopIteration, ValueError):
            return None

    def _tone(self, level, typed):
        """One tone, or none, and the watts, ALC and SWR during it. Typed watts are asked for once the key is up."""
        seen = dict(setting_w=self.setting, level_dbfs=None if level is None else round(level, 2))
        drive = 0. if level is None else 10 ** ((level - self.volume_db) / 20)

        def sample():
            began = time.monotonic()
            seen['alc'] = self._optional('ALC')
            readings = [self.watts() for _ in range(3)]
            if None in readings:
                raise RigError('this radio gives no power meter reading over CAT. Run it again and type the '
                               'readings of a wattmeter')
            seen['readings_w'], seen['watts'] = readings, float(np.median(readings))
            seen['swr'], seen['meter'] = self._optional('SWR'), self._optional('RFPOWER_METER')
            if time.monotonic() - began > READ_S - .3:
                raise RigError('CAT answers too slowly to read the meters during a tone')
        if self.readings:
            time.sleep(1.5)
        if typed is None:
            self.press(drive, sample, hold=METER_S, during_s=READ_S)
        else:
            self.press(drive, hold=METER_S + READ_S)
            seen['watts'] = typed()
        self.readings.append(seen)
        return seen

    def low_power(self, by_cat, typed=None):
        """How output follows the audio at the radio's lowest power setting.

        Below ALC an amplifier is linear, so one gain says it all. It is read at a higher setting,
        where the meter is good, and checked at the lowest."""
        if self.vox:
            raise RigError('VOX does not key on audio as quiet as low power needs')
        try:
            before = self.level('RFPOWER')
        except StopIteration:
            raise RigError('the radio does not read its power setting over CAT') from None
        try:
            return self._low_power(None if by_cat else typed)
        finally:
            self.put_back(before)

    def _set(self, watts):
        self.radio.command(f'L RFPOWER {watts / self.scale:g}')
        self.setting = self.level('RFPOWER') * self.scale
        if not power.near(self.setting, watts):
            raise RigError(f'the radio reads {config.spell_power(self.setting)} after being set to '
                           f'{config.spell_power(watts)}')
        self.say(f'Radio at {config.spell_power(self.setting)}')

    def _measure(self, level, typed):
        seen = self._tone(level, typed)
        watts, swr = seen['watts'], seen.get('swr')
        alc = seen.get('alc')
        moved = None if alc is None or self.quiet_alc is None else alc > self.quiet_alc + .01
        shown = watts > self.least_shown
        self.say(f'{level:7.1f} dBFS   {config.spell_power(watts) + ("" if shown or not self.idle_w else " or less"):13}'
                 + ('' if alc is None else f'   ALC {alc:.2f}') + ('' if swr is None or not shown else f'   SWR {swr:.1f}'))
        if shown and swr is not None and swr > MOST_SWR:
            raise RigError(f'SWR {swr:.1f}. Check the antenna or the dummy load')
        return Tone(level, watts, moved, swr)

    def _climb(self, level, typed, *, most, near=-math.inf):
        """Tones from `level` up to ALC onset, or to three quarters of the setting where no ALC is seen.

        Steps are small up to `near`. `(tones below ALC, the level between the last quiet one and the first that moved it, or None)`."""
        def ends(tone):
            return tone.alc or tone.alc is None and self.least_shown < tone.watts >= .75 * self.setting
        quiet, top, best, full = [], None, None, 0
        while len(self.readings) < MOST_TONES:
            tone = self._measure(level, typed)
            if ends(tone):
                top = tone
                if tone.alc is None and tone.watts < .95 * self.setting:
                    quiet.append(tone)
                    break
            else:
                quiet.append(tone)
                self.quiet_drive = 10 ** ((level - self.volume_db) / 20)
                full += self.least_shown < tone.watts >= .75 * self.setting
                if full > 4:        # an ALC meter that never moves
                    quiet = [t for t in quiet if t.watts < .75 * self.setting]
                    break
            best = max(quiet, key=lambda t: t.level, default=None)
            if best is None:        # began too loud
                level -= 2 * STEP_DB
                continue
            step = LEAP_DB if best.level >= near else STEP_DB
            if best.watts > self.least_shown:
                step = min(step, max(STEP_DB, db(.4 * self.setting / best.watts)))
            level = best.level + step
            if top is not None:
                if top.level - best.level <= 1.5 * STEP_DB:
                    break
                level = max(level, (best.level + top.level) / 2)
            level = round(level, 2)
            if level > min(most, self.volume_db):
                break
        onset = (best.level + top.level) / 2 if top is not None and top.alc and best is not None else None
        return quiet, onset

    def _low_power(self, typed):
        spell = config.spell_power
        self.volume_db = volume.output_db(self.cfg.audio.output)
        dial = self.radio.freq()
        place = dial, self.volume_db
        metres = next((m for lo, hi, m in band.AMATEUR_HF_BANDS if lo * 1e6 <= dial <= hi * 1e6), None)
        if self.volume_db is None:
            raise RigError(f'{volume.unread(self.cfg.audio.output)}, so low power cannot be set')
        if not metres:
            raise RigError('the dial is not on an HF amateur band')
        lowest, strong = self.cfg.lowest_power_w, power.strong_w(self.cfg)
        self.say(f'{dial / 1e3:g} kHz, output {self.volume_db:.1f} dB')
        self._set(strong)
        if typed is not None:
            self.say('Keying with no tone')
        silent = self._tone(None, typed)
        self.idle_w, self.quiet_alc = silent['watts'], silent.get('alc')
        #: A meter shows its lowest mark for everything under it, so a reading near that measures nothing.
        floor_w = 0. if typed else METER_OF_FULL * self.scale
        self.least_shown = max(1.8 * self.idle_w, 2 * floor_w)
        self.say(f'   no tone      {spell(self.idle_w)}')
        if self.idle_w > .1 * self.scale or typed and self.idle_w > .01 * strong:
            raise RigError(f'{spell(self.idle_w)} with no tone. Check that no other sound reaches the radio')
        known = self.cfg.tx_level
        start = self.volume_db + QUIET_DBFS if known is None else known.target(strong) - 4 * STEP_DB

        def shown(tones):
            return [t for t in tones if t.watts > self.least_shown]
        quiet, onset = self._climb(start, typed, most=self.volume_db)
        strongs = shown(quiet)
        while strongs and len(strongs) < 5 and len(self.readings) < MOST_TONES:
            tone = self._measure(min(t.level for t in strongs) - STEP_DB, typed)
            if not shown([tone]):
                break
            strongs.append(tone)
        if len(strongs) < 3:
            under = f"the radio's meter reads nothing below {spell(self.idle_w)}, and " if self.idle_w else ''
            raise RigError(f'{under}only {len(strongs)} tones at {spell(strong)} gave a reading above '
                           f'{spell(self.least_shown)}. Run it again and type the readings of a wattmeter')
        gain, error, out = linear(strongs, floor_w)
        for tone in out:
            self.say(f'left out: {tone}')
        if strong > lowest:
            # Where the ALC begins is not quite the power setting; the same difference holds at both.
            begins = 0. if onset is None else min(2., max(-4., onset + gain - db(strong)))
            gain, error = self._at_lowest(lowest, gain, error, begins, onset is not None, typed, shown, floor_w)
        if place != (self.radio.freq(), volume.output_db(self.cfg.audio.output)):
            raise RigError('Dial or volume changed. Repeat the measurement')
        if error > MOST_ERROR_DB:
            raise RigError(f'the result could be {error:.1f} dB out, too far to name a power by. Run it again and type '
                           'the readings of a wattmeter')
        least = self.scale * CLEAN_SHARE
        if typed is not None:
            least = min(.8 * lowest, self._further(max(least, 100 * self.idle_w), gain, typed))
        self.say(f'{spell(least)} is {db(least) - gain:.1f} dBFS, within {error:.1f} dB')
        return dict(band_m=metres, setting_w=round(self.setting, 2), one_watt_dbfs=round(-gain, 2),
                    most_w=round(.8 * lowest, 4), least_w=round(least, 6), volume_db=round(self.volume_db, 2),
                    output=self.cfg.audio.output, meter='typed' if typed else 'radio', error_db=round(error, 1))

    def _at_lowest(self, lowest, gain, error, begins, by_alc, typed, shown, floor_w):
        """The gain at the lowest setting and its error: the one found above if a check bears it out, else the check's."""
        self._set(lowest)
        level = db(lowest) - gain + begins
        quiet, onset = self._climb(level - 2 * STEP_DB, typed, near=level + STEP_DB,
                                   most=level + (30. if by_alc else 2 * STEP_DB))
        if read := shown(quiet):
            here, doubt, _ = linear(read, floor_w)
        elif onset is not None:
            here, doubt = db(lowest) + begins - onset, math.hypot(SCALE_DB, ONSET_DB)
        else:
            under = f"the radio's meter reads nothing below {config.spell_power(self.idle_w)}" if self.idle_w else (
                f'the meter shows too little at {config.spell_power(lowest)}')
            raise RigError(f'{under}, and no ALC reading shows that the radio amplifies the same at its lowest setting. '
                           'Run it again and type the readings of a wattmeter')
        if abs(here - gain) <= max(2.5, 1.5 * doubt):
            return gain, math.hypot(error, (here - gain) / 2)
        self.say(f'the radio amplifies {abs(here - gain):.1f} dB {"more" if here > gain else "less"} at its lowest setting')
        return here, math.hypot(error, doubt)

    def _further(self, least, gain, typed):
        """How low a wattmeter bears the calculation out, if that is lower than `least`."""
        watts = self.setting / 5
        while watts > least / 30 and len(self.readings) < MOST_TONES:
            tone = self._measure(db(watts) - gain, typed)
            if tone.watts <= 100 * self.idle_w or abs(tone.gain - gain) > 1.5:
                break
            least = min(least, tone.watts)
            watts /= 5
        return least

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
        before = None
        try:
            try:
                before = self.level('RFPOWER')
                lowest = self.cfg.lowest_power_w / self.scale
                target = min(lowest, before) if before else lowest
                self.radio.command(f'L RFPOWER {target:g}')
                now = self.level('RFPOWER')
            except (RigError, StopIteration, OSError) as exc:
                if before == 0:
                    raise RigError('The radio was at zero power. Set a low power and try again.') from exc
                self.say(f'the radio did not take a power setting ({exc}); the one on its panel stands')
            else:
                if not now > 0:
                    raise RigError('The radio is at zero power. Set a low power and try again.')
                self.say(f'RF power was {config.spell_power(before * self.scale)}. '
                         f'Using {config.spell_power(now * self.scale)} for the bench.')
            self.say(f'keying {KEYINGS} times to time the receiver')
            muted, back = self.switching()
            found.update(mute=spread(muted), receive=spread(back))
            self.say(f'keying {KEYINGS // 2} times with a tone to time the transmitter')
            up, down = self.emission()
            found.update(rf=spread(up), rf_end=spread(down), second_receiver=self.receiver is not None)
        finally:
            if before is not None:
                self.put_back(before)
        found['command'] = spread(self.latency)
        return found


def typed_watts(say):
    while True:
        say('Watts on the wattmeter? (Enter if it shows nothing, stop to finish)')
        answer = input().strip().lower().removesuffix('w').strip()
        if answer in ('stop', 's', 'q', 'quit'):
            raise RigError('stopped; nothing was changed')
        try:
            watts = float(answer or 0)
        except ValueError:
            watts = -1.
        if 0 <= watts < math.inf:
            return watts
        say('Type a number such as 0.35.')


def panel_alc(say):
    say('Did ALC move? Enter y or n, or stop to finish.')
    answer = input().strip().lower()
    if answer not in ('y', 'yes', 'n', 'no'):
        raise RigError('Drive unchanged.')
    return answer in ('y', 'yes')


def measure(cfg, *, receiver=None, claim_fd=None, say=print, find_drive=None, low_power=None, readings=None,
            dummy_load=True):
    """Everything this radio can show, as `Bench.run` gives it."""
    if not cfg.station.transmit:
        raise RigError('this station file does not permit transmission: set [station] transmit = true')
    audio = StationAudio(input_device=_device(cfg.audio.input, 'in'), output_device=_device(cfg.audio.output, 'out'),
                         gain=cfg.audio.input_gain, blocksize=cfg.audio.blocksize, latency=cfg.audio.latency,
                         wasapi_mode=cfg.audio.wasapi_mode, wasapi_auto_convert=cfg.audio.wasapi_auto_convert)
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
                radio = keyer.driver if by_cat else tuner
                bench = Bench(cfg, audio, keyer, radio, receiver=second, say=say,
                              dummy_load=dummy_load)
                if low_power is not None:
                    with bench.placed(power.strong_w(cfg)):
                        return kept_low_power(bench, low_power, readings, say)
                if find_drive is not None:
                    with bench.placed(bench.operating_power()):
                        return bench.calibrate(find_drive == 'cat')
                return bench.run()


def kept_low_power(bench, method, path, say):
    """The measurement, with every reading and how it ended in the file at `path`."""
    ended = dict(ended='stopped')
    try:
        found = bench.low_power(method == 'cat', lambda: typed_watts(say))
        ended = dict(found=found)
        return found
    except RigError as exc:
        ended = dict(ended=str(exc))
        raise
    finally:
        if path is not None and bench.readings:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(dict(volume_db=bench.volume_db, readings=bench.readings, **ended), indent=1) + '\n',
                            encoding='utf-8')
            say(f'Every reading is in {path}')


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
    drive = ap.add_mutually_exclusive_group()
    drive.add_argument('--find-drive', choices=['panel', 'cat'])
    drive.add_argument('--low-power', choices=['typed', 'cat'], help='measure power below the lowest setting')
    ap.add_argument('--receiver', help='audio input of a second receiver that hears the radio')
    ap.add_argument('--readings', type=Path, help='with --low-power: a file to keep every reading in')
    ap.add_argument('--out', type=Path, required=True, help='where the measurements go, as JSON')
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.clear_frequency and not (args.find_drive or args.low_power):
        raise ValueError('Timing the radio requires a dummy load.')
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    cfg = config.load(args.station)
    try:
        with device_claim('rig bench') as held:
            found = measure(cfg, receiver=args.receiver, claim_fd=held.claim, find_drive=args.find_drive,
                            low_power=args.low_power, readings=args.readings, dummy_load=args.dummy_load)
    except (RigError, PttError, AudioError, OSError) as exc:
        print(f'bench stopped: {exc}', file=sys.stderr, flush=True)
        return CAT_UNKEY_UNCONFIRMED if isinstance(exc, StillKeyed) else 1
    args.out.write_text(json.dumps(found), encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
