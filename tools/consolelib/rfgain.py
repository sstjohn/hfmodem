# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RF gain at the launcher's receiver check and the arm's confirmed teardown."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
import json
import os
from pathlib import Path
import re
import subprocess
import time
import uuid
import wave

from hfmodem.core import hamlib, levels, rfgain
from hfmodem.core.cat import RigctldCat
from . import claim, station

REQUEST = 'HFMODEM_RF_GAIN'
TROUBLE = (*rfgain.ERRORS, subprocess.SubprocessError, claim.station_client.ClientError)


def path(selection):
    return rfgain.journal(selection.RIG_NAME, selection.CAT_PORT)


@contextmanager
def control(selection, descriptor, *, daemon=False):
    profile = selection.RIG_PROFILE
    cfg = selection._STATION_CONFIG
    if cfg and cfg.rig.cat == 'none':
        raise ValueError('CAT is off')
    if station.cat_ptt(profile):
        with station.driver_session(selection, descriptor=descriptor) as cat:
            yield rfgain.Control(cat, profile)
    elif daemon:
        address = daemon if isinstance(daemon, tuple) else ('127.0.0.1', hamlib.rigctld_port())
        cat = RigctldCat(*address, profile=profile)
        try:
            cat.open()
            yield rfgain.Control(cat, profile)
        finally:
            cat.close()
    elif profile.get('rf_gain_raw_max') and (cfg.rig.cat if cfg else profile.get('cat', 'rigctld')) == 'rigctld':
        yield rfgain.Control(Raw(selection, descriptor), profile)
    elif profile.get('rf_gain_raw_max'):
        with station.driver_session(selection, descriptor=descriptor) as cat:
            yield rfgain.Control(cat, profile)
    else:
        yield Native(selection, descriptor)


class Raw:
    """The rig's own CAT words through Hamlib, while no daemon holds the serial port."""

    def __init__(self, selection, descriptor):
        self.selection, self.descriptor = selection, descriptor

    def write(self, word):
        return station.cat('send_raw', '0', word, joined=True, selection=self.selection, descriptor=self.descriptor)

    def read(self, word, prefix):
        reply = station.cat('w', word, joined=True, selection=self.selection, descriptor=self.descriptor)
        answer = re.search(rf'{prefix}(\d+);', reply or '')
        if not answer:
            raise ValueError(f'no answer to {word}')
        return answer[1]


class Native(rfgain.Control):
    """Hamlib when the console holds the serial port without a daemon."""

    def __init__(self, selection, descriptor):
        super().__init__(None, selection.RIG_PROFILE)
        self.selection, self.descriptor = selection, descriptor

    def level(self, name):
        return station.cat('l', name, selection=self.selection, descriptor=self.descriptor)

    def read(self):
        return rfgain.fraction(self.level('RF'))

    def agc(self):
        return int(self.level('AGC'))

    def write(self, value):
        refused = station.write_level('RF', value, self.selection, descriptor=self.descriptor)
        if refused:
            raise ValueError(refused)


def restore(gain, selection, descriptor):
    if gain.pending:
        try:
            with control(selection, descriptor) as radio:
                gain.restore(radio)
        except TROUBLE as error:
            gain.unrestored(error)


class RfGain:
    """Keep the same owner between calls of a plan or campaign."""

    def __init__(self):
        self.run = uuid.uuid4().hex
        self.rigs = {}

    def for_arm(self, selection, env):
        self.rigs[path(selection)] = selection, dict(env)
        return self.run

    def restore(self):
        for file, (selection, env) in self.rigs.items():
            gain = rfgain.Gain(file, run=self.run)
            if not gain.pending or gain.data.get('run') != self.run or not gain.data.get('released'):
                continue
            try:
                with claim.uninterrupted(), claim.lease('rf-gain', env=env) as descriptor:
                    gain.reload()
                    if gain.data.get('run') == self.run and gain.data.get('released'):
                        restore(gain, selection, descriptor)
            except TROUBLE as error:
                gain.unrestored(error)


def prepare(plan, mode, descriptor):
    # A station in the child must leave ownership to this arm, including on opt-out.
    plan['env'][REQUEST] = 'off'
    selection = station.selection_for_plan(plan)
    chosen = plan['adjustments'].get('auto_rf_gain')
    group = plan.get('rf_gain_run')
    file = path(selection)
    if not chosen and not file.exists():
        return
    gain = rfgain.Gain(file, run=group)
    if gain.pending and gain.data.get('run') != group:
        plan.pop('_prepared', None)
        restore(gain, selection, descriptor)
        if gain.pending or gain.stopped:
            return
    if not chosen:
        return
    gain.start()
    if group and gain.pending:
        gain.data['released'] = False
        gain.save()
    if not gain.stopped:
        plan['env'][REQUEST] = json.dumps(dict(run=gain.run, dial=plan['dial_hz'], daemon=mode != 'pactor'))
    return gain


def preflight(plan):
    rig = plan.get('readings', {}).get('rig') or {}
    raw = (rig.get('raw') or {}).get('RF GAIN')
    maximum = station.selection_for_plan(plan).RIG_PROFILE.get('rf_gain_raw_max')
    if maximum and str(raw).isdigit():
        return int(raw) / maximum
    return (rig.get('levels') or {}).get('RF')


def remember(plan):
    request = plan['env'].get(REQUEST)
    if request and request != 'off':
        plan['env'][REQUEST] = json.dumps(dict(json.loads(request), gain=preflight(plan)))


def requested():
    return os.environ.get(REQUEST, 'off') != 'off'


def _own(request, selection):
    """The arm's gain, continued in this process."""
    gain = rfgain.Gain(path(selection), run=request['run'], patience=2)
    gain.start()
    if not gain.stopped and request.get('gain') is not None:
        gain.observe(rfgain.Control(None, selection.RIG_PROFILE), request['gain'])
    return gain


def _leave_alone(gain, error):
    print(f'RF gain control unavailable ({error}).', flush=True)
    if gain is None or gain.stopped:
        return
    gain.data.update(run=gain.run, stopped=True)
    try:
        gain.save()
    except OSError:
        pass


class Waiting:
    """One step at a time between the windows of a pounce, where nothing is keyed."""

    def __init__(self, descriptor=None):
        self.request, self.descriptor = json.loads(os.environ[REQUEST]), descriptor
        self.selection = station.resolve_selection(allow_missing=True)
        self.gain = None

    def heard(self, audio, busy):
        """Whether the gain moved after this window, and the samples queued since are of two gains."""
        try:
            self.gain = self.gain or _own(self.request, self.selection)
            dial, reading = self.request['dial'], rfgain.measure(audio, 48000)
            if busy and reading and reading.move <= 0 and not (
                    reading.clipped or reading.peak > levels.PEAK_LIMIT_DBFS):
                return False        # A station at a good level says nothing of the empty channel.
            if not self.gain.needed(dial, reading):
                return False
            before = self.gain.data.get('last')
            with control(self.selection, self.descriptor, daemon=self.request['daemon']) as radio:
                self.gain.adjust(radio, dial, reading, deadline=time.monotonic() + 2)
            return self.gain.data.get('last') != before
        except TROUBLE as error:
            _leave_alone(self.gain, error)
            return False


def before_call(audio, stream, descriptor):
    """The existing receiver window is the first measurement in either launcher."""
    request = json.loads(os.environ[REQUEST])
    if os.environ.get('HOST_FREE_IDENT'):
        return audio
    selection, gain = station.resolve_selection(allow_missing=True), None
    dial = request['dial']

    def again():
        nonlocal audio
        # Discard samples queued before the setter and allow the receiver to settle.
        stream.read(getattr(stream, 'read_available', 0) + 9600)
        audio, overflow = stream.read(48000)
        return None if overflow else rfgain.measure(audio, 48000)

    try:
        gain = _own(request, selection)
        reading = rfgain.measure(audio, 48000)
        if not gain.needed(dial, reading):
            return audio
        with control(selection, descriptor, daemon=request['daemon']) as radio:
            gain.adjust(radio, dial, reading, again=again, deadline=time.monotonic() + 7)
    except TROUBLE as error:
        _leave_alone(gain, error)
    return audio


def finish(gain, plan, descriptor):
    gain.reload()
    selection = station.selection_for_plan(plan)
    used = gain.data.get('last') if gain.data.get('run') == gain.run else None
    plan.setdefault('readings', {})['rf_gain'] = preflight(plan) if used is None else used
    if not plan['cleanup']['complete']:
        if gain.pending and gain.data.get('run') == gain.run:
            gain.unrestored('cleanup incomplete')
            gain.data['released'] = False
            gain.save()
        return
    if gain.data.get('run') != gain.run:
        if gain.pending:
            restore(gain, selection, descriptor)
            return
        gain.start()
    try:
        if gain.stopped:
            return
        if 'last' not in gain.data:
            try:
                gain.observe(rfgain.Control(None, selection.RIG_PROFILE), plan['readings']['rf_gain'])
            except (TypeError, ValueError):
                return
        heard = recorded(plan)
        if heard:
            gain.contact(plan['dial_hz'], heard)
    finally:
        if plan.get('rf_gain_run'):
            gain.data['released'] = True
            gain.save()
        else:
            restore(gain, selection, descriptor)


def recorded(plan):
    """Measure only the receive turns inside this arm's contact boundaries."""
    from hfmodem.core.rates import CARD_RATE_HZ
    from hfmodem.core.tx_monitor import aligned
    import numpy as np

    deadline = time.monotonic() + 2
    heard = rfgain.Contact()
    block = CARD_RATE_HZ // 4
    for root in dict.fromkeys((plan['directory'], plan.get('capture_root'))):
        if not root:
            continue
        for path in Path(root).rglob('recording.json'):
            if time.monotonic() >= deadline:
                return heard
            try:
                index = json.loads(path.read_text(encoding='utf-8'))
                rows = []
                for contact in index.get('contacts', {}).values():
                    lanes = dict(index.get('lanes', {}))
                    for name, ref in contact.get('lanes', {}).items():
                        if ref.get('source'):
                            lanes[name] = ref
                    if lanes.get('rx', {}).get('clock') in contact.get('positions', {}):
                        rows.append(dict(contact, lanes=lanes))
                with ExitStack() as stack:
                    for tx, rx, first, lo, _, start, stop in aligned(path.parent.resolve(), rows, stack, deadline):
                        tx.setpos(start - first)
                        rx.setpos(start - lo)
                        for at in range(start, stop - block + 1, block):
                            if time.monotonic() >= deadline:
                                return heard
                            sent = np.frombuffer(tx.readframes(block), '<i2')
                            samples = np.frombuffer(rx.readframes(block), '<i2')
                            if len(sent) == len(samples) == block and not np.any(sent):
                                heard.add(rfgain.measure(samples / 32768., CARD_RATE_HZ))
            except (KeyError, OSError, TypeError, ValueError, EOFError, wave.Error):
                continue
    return heard


class Monitor:
    """The dial reader and gain control share one CAT port. Capture only appends."""

    def __init__(self, selection, descriptor, dial, *, session=None, record=None, say=print):
        from collections import deque
        import threading
        from hfmodem.core.rates import CARD_RATE_HZ
        self.selection, self.descriptor, self.dial = selection, descriptor, dial
        self.session, self.record = session, record
        self.rig = session.rig if session else None
        self.next_dial = 0.
        self.ready = threading.Event()
        self.gain = rfgain.Gain(path(selection), say=say)
        self.listener = rfgain.Listener(self.gain, CARD_RATE_HZ, self.adjust)
        self.blocks = deque(maxlen=2048)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.measure, name='monitor-gain', daemon=True)

    def start(self, held, enabled):
        if self.gain.pending:
            self.restore()
            if self.gain.pending or self.gain.stopped:
                return
        self.gain.start()
        if enabled and not self.gain.stopped:
            self.thread.start()
            held.callback(self.close)
            return self

    def __call__(self, t0, pcm):
        self.blocks.append((self.dial.hz, pcm, False, False))

    def voice(self, samples, own, contact):
        self.blocks.append((self.dial.hz, samples, own, contact))

    def gap(self, count):
        self.blocks.append((None, (), True, False))

    def measure(self):
        try:
            self.consume()
        except TROUBLE as error:
            self.gain.say(f'RF gain control unavailable ({error}).')
            self.ready.set()

    def consume(self):
        import numpy as np
        while not self.stop.wait(.1):
            if self.session and not self.rig and time.monotonic() >= self.next_dial:
                self.next_dial = time.monotonic() + 10
                self.dial()
            while self.blocks and not self.stop.is_set():
                dial, samples, busy, linked = self.blocks.popleft()
                if isinstance(samples, bytes):
                    samples = np.frombuffer(samples, '<i2') / 32768.
                self.listener.feed(dial, samples, busy=busy, linked=linked)

    def adjust(self, dial, reading):
        try:
            if not self.gain.needed(dial, reading):
                self.ready.set()
                return True
            if self.rig is not None:
                def safe():
                    return (self.rig.receiver_free and self.session.playing is None
                            and self.session._candidate is None)
                if not safe():
                    return False
                if not self.rig.cat:
                    raise ValueError('CAT is off')
                @contextmanager
                def exchange():
                    with self.rig.hold(self.rig.cat.clock() + self.listener.rate) as ready:
                        if not ready or not safe():
                            raise rfgain.Deferred
                        yield

                radio = rfgain.Control(self.rig.cat, self.selection.RIG_PROFILE, exchange)
                self.gain.adjust(radio, dial, reading, safe=safe)
            else:
                with self.dial.lock, control(self.selection, self.descriptor) as radio:
                    if dial != self.dial.hz:
                        return False
                    self.gain.adjust(radio, dial, reading)
            if self.record is not None:
                self.record['rf_gain'] = self.gain.data.get('last')
        except rfgain.Deferred:
            return False
        except TROUBLE as error:
            print(f'RF gain control unavailable ({error}).', flush=True)
            self.stop.set()
        self.ready.set()
        return True

    def restore(self):
        if self.rig is not None:
            if self.rig.receiver_free and self.rig.cat:
                self.gain.restore(rfgain.Control(self.rig.cat, self.selection.RIG_PROFILE))
            else:
                self.gain.unrestored('receiver busy')
        else:
            with self.dial.lock:
                restore(self.gain, self.selection, self.descriptor)

    def close(self):
        self.stop.set()
        self.thread.join()
        try:
            self.listener.finish()
        finally:
            self.restore()


class Chat(Monitor):
    """The VARA host can resume stepping between any two commands."""

    def __init__(self, selection, host, flow, engaged, say):
        super().__init__(selection, None, flow, say=say)
        self.host, self.engaged = host, engaged
        self.keyer = host.transport.rig
        self.listener.require_clear = True

    def __call__(self, samples):
        self.blocks.append((self.dial.dial, samples, self.keyer.keyed, self.engaged()))

    def radio(self):
        if self.keyer.cat is not None:
            return nullcontext(rfgain.Control(self.keyer.cat, self.selection.RIG_PROFILE))
        return control(self.selection, None, daemon=self.keyer.addr)

    def adjust(self, dial, reading):
        def safe():
            return (self.host.idle() and not self.engaged() and not self.keyer.armed
                    and not self.keyer.retired and self.dial.dial == dial
                    and not getattr(self.host.transport, 'receiving', False)
                    and not getattr(self.host.transport, 'kiss_receiving', False))

        @contextmanager
        def exchange():
            with self.host.lock:
                if not safe():
                    raise rfgain.Deferred
                yield

        if not safe():
            return False
        if not self.gain.needed(dial, reading):
            return True
        try:
            with self.radio() as radio:
                radio.exchange = exchange
                self.gain.adjust(radio, dial, reading, safe=safe)
        except rfgain.Deferred:
            return False
        except TROUBLE as error:
            self.gain.say(f'RF gain control unavailable ({error}).')
            self.stop.set()
        return True

    def restore(self):
        if self.keyer.keyed or self.keyer.retired:
            self.gain.unrestored('receiver busy')
        elif self.gain.pending:
            try:
                with self.radio() as radio:
                    self.gain.restore(radio)
            except TROUBLE as error:
                self.gain.unrestored(error)
