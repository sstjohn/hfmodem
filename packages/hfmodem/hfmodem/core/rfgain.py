# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Receiver gain under the station's radio lease."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
import math
import time
import uuid

from . import levels
from .band import AMATEUR_HF_BANDS
from .contactlog import atomic_json
from .public_data import data_root
from .rig import RigError

STEP = .1
STEPS = 4
IDLE_SECONDS = 180
PERSIST_SECONDS = 30
CLIP = "Lower the sound card input gain or the rig's DATA OUT level."
QUIET = "The band may be closed. Check the antenna."
ERRORS = (RigError, OSError, ValueError, TypeError, RuntimeError)


def add_choice(parser):
    parser.add_argument('--rf-gain', action=argparse.BooleanOptionalAction, default=None,
                        help="adjust the rig's RF gain while receiving and put it back on exit")


def enabled(cfg, choice):
    return choice if choice is not None else getattr(getattr(cfg, 'rig', None), 'auto_rf_gain', False)


def band(dial):
    return next((str(m) for lo, hi, m in AMATEUR_HF_BANDS if lo * 1e6 <= dial <= hi * 1e6),
                f'{dial // 100000}00kHz')


def journal(model, port):
    key = hashlib.sha256(f'{model}/{port}'.encode()).hexdigest()[:24]
    return data_root() / 'rf-gain' / f'{key}.json'


def fraction(value):
    value = float(value)
    if not 0 <= value <= 1:
        raise ValueError('RF gain outside its range')
    return value


class Deferred(Exception):
    """The next CAT exchange belongs to the modem."""


class Control:
    """Raw Yaesu main receiver registers and Hamlib's normalized RF level."""

    def __init__(self, cat, profile, exchange=nullcontext):
        self.exchange = exchange
        self.cat = cat
        self.maximum = profile.get('rf_gain_raw_max')

    def read(self):
        with self.exchange():
            if self.maximum:
                return fraction(int(self.cat.read('RG0;', 'RG0')) / self.maximum)
            if not hasattr(self.cat, 'command'):
                raise ValueError('no RF control')
            return fraction(self.cat._reading(self.cat.command('l RF'), 'Level Value'))

    def agc(self):
        with self.exchange():
            if self.maximum:
                return int(self.cat.read('GT0;', 'GT0'))
            return int(self.cat._reading(self.cat.command('l AGC'), 'Level Value'))

    def nearest(self, value):
        return round(value * self.maximum) / self.maximum if self.maximum else round(value, 6)

    def write(self, value):
        with self.exchange():
            if self.maximum:
                self.cat.write(f'RG0{round(value * self.maximum):03d};')
            else:
                self.cat.command(f'L RF {value:g}')


@dataclass(frozen=True)
class Reading:
    db: float
    peak: float
    clipped: bool = False

    @property
    def move(self):
        if self.clipped or self.peak > levels.RX_IDLE_PEAK_DBFS:
            return -1
        return int(self.db < levels.RX_FLOOR_DBFS)


def measure(audio, rate):
    import numpy as np
    from .busy import occupancy_db

    a = np.asarray(audio, dtype=float).ravel()
    if not np.isfinite(a).all() or levels.is_digital_silence(a):
        return None
    # Short receive turns still need a full FFT window.
    db = occupancy_db(a if len(a) >= rate else np.resize(a, rate), rate)
    peak = float(np.abs(a).max())
    # A squared-off DATA output may reach the converter well below its rails.
    flat = peak >= .01 and np.count_nonzero(np.abs(a) == peak) > .06 * len(a) and np.any(
        (a[1:] == a[:-1]) & (np.abs(a[1:]) == peak))
    return Reading(float(db.max()), float(levels.peak_dbfs(a)),
                   bool(peak >= levels.RAIL or flat or np.mean(a*a) > levels.RX_HOT_RMS**2))


class Contact:
    """Only the loudest receive turn can establish that a whole contact was buried."""

    def __init__(self):
        self.db = self.peak = -math.inf
        self.clipped = False

    def add(self, reading):
        if reading:
            self.db = max(reading.db, self.db)
            self.peak = max(reading.peak, self.peak)
            self.clipped |= reading.clipped

    def move(self):
        if self.clipped or self.peak > levels.PEAK_LIMIT_DBFS:
            return -1
        return int(-math.inf < self.db < levels.RX_FLOOR_DBFS)


def _validate(data):
    def number(value, low, high):
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError('invalid level in RF gain history')

    if not isinstance(data, dict) or not isinstance(data.get('bands'), dict):
        raise ValueError('invalid RF gain history')
    for key in ('last', 'wanted', 'was', 'reference'):
        if key in data:
            number(data[key], 0, 1)
    if 'was' in data and 'last' not in data or 'wanted' in data and 'was' not in data:
        raise ValueError('incomplete RF gain recovery')
    for key in ('stopped', 'released', 'warned'):
        if key in data and type(data[key]) is not bool:
            raise ValueError('invalid RF gain status')
    for key in ('run', 'band'):
        if key in data and not isinstance(data[key], str):
            raise ValueError('invalid owner or band')
    for row in data['bands'].values():
        if not isinstance(row, dict):
            raise ValueError('invalid band history')
        if 'target' in row:
            number(row['target'], -STEP, 1 + STEP)
        if 'floor' in row:
            number(row['floor'], -350, 0)
        if 'floor_gain' in row:
            number(row['floor_gain'], 0, 1)
        if 'unmoved' in row:
            number(row['unmoved'], -350, 0)
        if 'probe' in row:
            if not isinstance(row['probe'], list):
                raise ValueError('invalid gain comparison')
            direction, db, clipped, agc = row['probe']
            number(db, -350, 0)
            if direction not in (-1, 1) or type(clipped) is not bool or not isinstance(agc, (int, type(None))):
                raise ValueError('invalid gain comparison')
        for key in ('blocked_up', 'blocked_down', 'reversed'):
            if key in row and type(row[key]) is not bool:
                raise ValueError('invalid hold')
        if row.get('direction', 0) not in (0, -1, 1):
            raise ValueError('invalid step direction')


def _same(radio, a, b):
    # Raw registers have an exact integer readback. Hamlib exposes a rounded
    # fraction of a 255-count register, including on the G90.
    tolerance = 1e-6 if radio.maximum else 1/255 + 1e-6
    return abs(a - b) <= tolerance


def retry(read):
    try:
        return read()
    except (RigError, OSError, ValueError, TypeError):
        return read()


def _reset_steps(row):
    for key in ('probe', 'unmoved', 'blocked_up', 'blocked_down', 'direction', 'reversed'):
        row.pop(key, None)


class Gain:
    """One owner at a time. A launcher and its parent share a run ID and journal.

    The gain is held once `patience` steps in a row leave the level where it was.
    """

    def __init__(self, path, *, run=None, say=print, patience=1):
        self.path, self.say, self.patience = path, say, patience
        self.input_warned = False
        self.run = run or uuid.uuid4().hex
        self.reload()

    def reload(self):
        self.relative = {}
        self.unscaled = {}
        self.damaged = False
        try:
            data = json.loads(self.path.read_text(encoding='utf-8'))
            _validate(data)
        except FileNotFoundError:
            data = {'bands': {}}
        except (ValueError, OSError, TypeError, RecursionError) as error:
            self.damaged = True
            self.say(f'RF gain left alone. Check {self.path} ({error}).')
            data = {'bands': {}, 'stopped': True}
        self.data = data

    def save(self):
        if self.damaged:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(self.path, self.data, durable=True)

    @property
    def pending(self):
        return 'was' in self.data

    @property
    def stopped(self):
        return self.data.get('stopped', False)

    def start(self, radio=None):
        if self.data.get('run') != self.run:
            if self.pending and (radio is None or not self.restore(radio)):
                self.data['stopped'] = True
                return
            if not self.stopped or 'run' in self.data:
                reference = self.data.get('reference', self.data.get('last'))
                self.data = {'bands': self.data['bands'], 'run': self.run}
                if reference is not None:
                    self.data['reference'] = reference
                for row in self.data['bands'].values():
                    _reset_steps(row)

    def _read(self, radio):
        return self.observe(radio, retry(radio.read))

    def observe(self, radio, value):
        now = fraction(value)
        if 'last' not in self.data and not _same(radio, now, self.data.get('reference', now)):
            self.data['bands'].clear()
        last = self.data.get('last', now)
        wanted = self.data.get('wanted')
        if not _same(radio, now, last) and (wanted is None or not _same(radio, now, wanted)):
            # A front-panel change also cancels a pending crash recovery.
            self.data = {'bands': {}, 'run': self.run, 'stopped': True, 'last': now}
            self.save()
            return None
        if not self.pending:
            self.data['reference'] = now
        if wanted is not None:
            self.data.pop('wanted')
        self.data['last'] = now
        # The first read fixes the gain for all bands heard before the first step.
        for key, db in self.unscaled.items():
            self.data['bands'].setdefault(key, {}).update(floor=db, floor_gain=now)
        for key, move in self.relative.items():
            self.data['bands'].setdefault(key, {})['target'] = now + STEP * move
        self.unscaled.clear()
        self.relative.clear()
        return now

    def _set(self, radio, now, wanted, safe=lambda: True):
        self.data.setdefault('was', now)
        self.data['wanted'] = wanted
        self.save()
        if not safe():
            self.data.pop('wanted')
            self.save()
            return now
        try:
            radio.write(wanted)
        except (RigError, OSError):
            # A setter may have taken even if its acknowledgment was lost.
            got = fraction(retry(radio.read))
            if not _same(radio, got, wanted):
                raise
        else:
            got = fraction(retry(radio.read))
        if not _same(radio, got, wanted):
            raise ValueError(f'RF gain requested {wanted:g}, read {got:g}')
        self.data.update(last=got)
        self.data.pop('wanted')
        self.save()
        return got

    def unrestored(self, reason, now=None):
        if self.pending:
            self.say(f"RF GAIN NOT PUT BACK ({reason}). It was {self.data['was']}"
                     + (f' and read {now:g} just now.' if now is not None else '.'))

    def restore(self, radio):
        if not self.pending:
            return True
        now = None
        try:
            was = fraction(self.data['was'])
            now = self._read(radio)
            if now is None:
                return False
            if not _same(radio, now, was):
                got = self._set(radio, now, was)
                self.say(f'RF gain put back from {now:.3g} to {got:.3g}')
            for row in self.data['bands'].values():
                _reset_steps(row)
            self.data = {'bands': self.data['bands'], 'reference': was}
            self.save()
            return True
        except ERRORS as error:
            self.unrestored(error, now)
            return False

    def tune(self, dial):
        key = band(dial)
        row = self.data['bands'].setdefault(key, {})
        if self.data.get('band') != key:
            _reset_steps(row)
            self.data['band'] = key
        return row

    def contact(self, dial, heard):
        if self.stopped or heard.peak == -math.inf:
            return
        row = self.tune(dial)
        _reset_steps(row)
        move = heard.move()
        if 'last' in self.data and 'wanted' not in self.data:
            row['target'] = self.data['last'] + STEP * move
        else:
            # A listener that has needed no change has made no CAT reads.
            row.pop('target', None)
            self.relative[band(dial)] = move
        try:
            self.save()
        except OSError as error:
            self.say(f'RF gain history unavailable ({error}).')

    def movement(self, dial, reading):
        if self.stopped or not reading:
            return 0
        row = self.tune(dial)
        direction = reading.move
        if reading.clipped or reading.peak > levels.PEAK_LIMIT_DBFS:
            direction = -1
        elif band(dial) in self.relative:
            direction = self.relative[band(dial)]
        elif 'target' in row:
            now = self.data.get('last', self.data.get('reference'))
            if now is not None:
                delta = row['target'] - now
                direction = 0 if abs(delta) <= STEP / 2 else (1 if delta > 0 else -1)
        if row.get('blocked_up' if direction > 0 else 'blocked_down'):
            return 0
        if row.get('reversed'):
            return 0
        return direction

    def needed(self, dial, reading):
        """Remember a quiet floor without querying a receiver that is already in range."""
        if self.stopped or reading is None:
            return False
        if self.movement(dial, reading):
            return True
        if reading.move and 'last' not in self.data and 'target' in self.tune(dial):
            return True
        if not reading.move:
            if 'last' in self.data and 'wanted' not in self.data:
                self.tune(dial).update(floor=reading.db, floor_gain=self.data['last'])
                self.save()
            else:
                self.unscaled[band(dial)] = reading.db
        return False

    def adjust(self, radio, dial, reading, *, again=None, deadline=math.inf, safe=lambda: True):
        """One step while listening, or a bounded series with fresh pre-call readings."""
        found = now = None
        try:
            if not safe() or time.monotonic() >= deadline or not self.needed(dial, reading):
                return
            found = now = self._read(radio)
            if now is None:
                return
            row = self.tune(dial)
            if self.check(dial, reading):
                return
            direction = self.movement(dial, reading)
            if not direction:
                if not reading.move:
                    row.update(floor=reading.db, floor_gain=now)
                self.save()
                return
            if (direction > 0 and 'floor_gain' in row and _same(radio, now, row['floor_gain'])
                    and reading.db < row.get('floor', -math.inf) - 12):
                return self._block(row, direction, QUIET)
            if not safe() or time.monotonic() >= deadline:
                return
            try:
                agc = retry(radio.agc)
            except ERRORS:
                agc = None
            for _ in range(STEPS):
                limit = .9 if direction > 0 else 0.
                if direction * (limit - now) <= .005:
                    if direction > 0 or reading.clipped:
                        self._block(row, direction, QUIET if direction > 0 else CLIP)
                    break
                wanted = radio.nearest(min(limit, now + STEP) if direction > 0 else max(0., now - STEP))
                if not safe() or time.monotonic() >= deadline or self._read(radio) is None:
                    return
                previous = now
                now = self._set(radio, now, wanted, lambda: safe() and time.monotonic() < deadline)
                if now == previous:
                    break
                if row.get('direction') == -direction:
                    row['reversed'] = True
                row['direction'] = direction
                row['probe'] = [direction, row.get('unmoved', reading.db), reading.clipped, agc]
                if again is None or time.monotonic() + 1.2 >= deadline:
                    break
                reading = again()
                if not reading or self.check(dial, reading) or self.movement(dial, reading) != direction:
                    break
            self.save()
        except ERRORS as error:
            if not self.pending or self.data.get('last') == self.data.get('was'):
                self.data['stopped'] = True
            if not self.data.get('warned'):
                self.say(f'RF gain control unavailable ({error}).')
                self.data['warned'] = True
            try:
                self.save()
            except OSError:
                pass
        finally:
            if now is not None and now != found:
                self.say(f'RF gain {found:.3g} -> {now:.3g}')

    def check(self, dial, reading):
        """Compare the same band on both sides of a step before taking another."""
        row = self.tune(dial)
        probe = row.pop('probe', None)
        if not probe or not reading:
            return False
        direction, before, clipped, agc = probe
        if reading.move == direction and (direction * (reading.db - before) < 1
                                          or clipped and reading.clipped):
            if self.patience > 1 and 'unmoved' not in row:
                row['unmoved'] = before
                return False
            row.pop('unmoved', None)
            advice = QUIET if direction > 0 else CLIP if reading.clipped else 'Check the receiver level.'
            from .busy import DEAF_DBFS
            prefix = f'AGC {agc} may mask the change. ' if agc else ''
            if direction > 0 and before < DEAF_DBFS:
                row['blocked_up'] = True
                self.warn_input(prefix + 'The level did not rise with RF gain.')
                self.save()
            else:
                self._block(row, direction, prefix + advice)
            return True
        row.pop('unmoved', None)
        return False

    def warn_input(self, reason):
        if not self.input_warned:
            self.input_warned = True
            self.say(f'RF gain held. {reason} Check the receiver input.')

    def _block(self, row, direction, message):
        row['blocked_up' if direction > 0 else 'blocked_down'] = True
        self.say(f'RF gain held. {message}')
        self.save()


class Listener:
    """Measure one second at a time outside the capture callback."""

    def __init__(self, gain, rate, adjust, *, require_clear=False):
        self.require_clear = require_clear
        self.gain, self.rate, self.adjust = gain, rate, adjust
        self.contact = None
        self.band = self.dial = None
        self.next_at = self.elapsed = 0.
        self.reset()

    def reset(self):
        self.recent = []
        self.clipping = 0
        self.parts, self.count = [], 0
        self.direction = self.streak = 0

    def partial(self):
        if self.contact is not None and self.count >= self.rate // 10:
            import numpy as np
            self.contact.add(measure(np.concatenate(self.parts), self.rate))

    def finish(self):
        if self.contact is not None:
            self.partial()
            self.gain.contact(self.dial, self.contact)
            self.contact = None
            self.reset()

    def _clear(self):
        import numpy as np
        from .busy import dominant, scores, TONE_DB

        # Only the gain check can judge occupancy below the transmit guard's
        # absolute floor. Keep the relative level of every frame, including gaps.
        window = np.concatenate(self.recent).astype(float)
        window -= window.mean()
        result = scores(window / np.max(np.abs(window)), self.rate)
        return result is not None and (dominant(result)[1] < 0 or
                                       self.clipping >= 3 and result['tone'] >= TONE_DB)

    def feed(self, dial, samples, *, busy=False, linked=False):
        import numpy as np

        if not dial or self.gain.stopped:
            self.reset()
            return
        if self.band != band(dial):
            self.finish()
            self.gain.tune(dial)
            self.band, self.dial = band(dial), dial
            self.initial = True
            self.reset()
        if linked and self.contact is None:
            self.reset()
            self.contact = Contact()
        elif not linked and self.contact is not None:
            self.finish()
            self.initial = True
        self.elapsed += len(samples) / self.rate
        if busy:
            self.partial()
            self.reset()
            return
        self.parts.append(samples)
        self.count += len(samples)
        if self.count < self.rate:
            return
        audio = np.concatenate(self.parts)
        while len(audio) >= self.rate:
            if self.require_clear and not linked:
                self.recent = self.recent[-2:] + [audio[:self.rate]]
            reading = measure(audio[:self.rate], self.rate)
            audio = audio[self.rate:]
            if linked:
                self.contact.add(reading)
                continue
            if not reading:
                self.gain.warn_input('No variation in the input samples.')
                self.reset()
                return
            if self.gain.check(dial, reading):
                self.reset()
                return
            self.clipping = self.clipping + 1 if reading.clipped else 0
            direction = self.gain.movement(dial, reading)
            self.streak = self.streak + 1 if direction == self.direction else 1
            self.direction = direction
            if self.initial and self.streak >= 2 or (
                    direction and self.streak >= PERSIST_SECONDS and self.elapsed >= self.next_at):
                if direction and self.require_clear:
                    if len(self.recent) < 3:
                        continue
                    if not self._clear():
                        self.reset()
                        return
                if self.adjust(dial, reading):
                    self.initial = False
                    self.next_at = self.elapsed + IDLE_SECONDS
                self.reset()
                return
        self.parts, self.count = [audio], len(audio)
