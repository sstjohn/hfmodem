# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Station capture owner and Mercury host attachment."""
from collections import deque
import math
import threading

import numpy as np

from hfmodem.core.levels import Overload
from hfmodem.core.rates import CARD_RATE_HZ as CARD
from hfmodem.core.resample import FirDecimator

from . import words
from .coding import prepare_graphs
from .frames import Data, encode_call
from .link import Burst, Session
from .modem import WAVEFORMS
from .profile import CONTROL, KEYDOWN, LADDERS, MODES, RATE
from .receiver import detect_pattern
from .sequences import patterns


class MercuryRuntime:
    failure = attached = None
    told = transmitting = False

    def __init__(self, emit, *, contact, limit=KEYDOWN, advice=None, waves=WAVEFORMS, marked=False):
        self.marked, self.opening = marked, None
        self.emit, self.contact, self.advice = emit, contact, advice
        self.state = Session(waves, limit=limit)
        # A burst is recognized only once it is complete, and energy alone may be noise.
        self.state.arriving = False
        self.ready = threading.Event()
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self._chunks = deque(maxlen=512)
        self._thread = None
        self._epoch = None
        self._position = 0
        self._overload = Overload()
        self._incoming = words.Reception()
        self._asked = None      # what we sent that wants an answer, and when we last heard the peer
        self._linked = self._closed = False
        self._reset()

    @property
    def active(self):
        return self.state.active or self.transmitting

    @property
    def now(self):
        return self._position/CARD

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stopping.clear()
        self._thread = threading.Thread(target=self._run, name="Mercury", daemon=True)
        self._thread.start()

    def stop(self):
        self._stopping.set()
        self._wake.set()
        if self._thread:
            self._thread.join(KEYDOWN+5)
            if self._thread.is_alive():
                raise TimeoutError("Mercury is still transmitting")
        with self._lock:
            self.state.finish()
            self._release()
            self.contact.close()
            self.ready.clear()

    def attach(self, authority=None, fence=None):
        with self._lock:
            if self.attached:
                raise RuntimeError("Mercury already has a host")
            if self.failure:
                raise ConnectionAbortedError(self.failure)
            self.attached = Attachment(self, authority, fence)
            return self.attached

    def feed(self, at, samples):
        self._chunks.append((at, np.asarray(samples).copy()))
        self._wake.set()

    def lost(self, at):
        self._chunks.append((at, None))
        self._wake.set()

    def _reset(self):
        self._decimator = FirDecimator(CARD, RATE)
        self._samples = np.empty(0)
        self._scan = 0

    def _run(self):
        try:
            prepare_graphs(self.state.waves.values(), self._stopping)
            self.state.prepare(self._stopping)
            if self._stopping.is_set():
                return
            self.ready.set()
            while not self._stopping.is_set():
                self._wake.wait(.2)
                self._wake.clear()
                while self._chunks and not self._stopping.is_set():
                    self.step(*self._chunks.popleft())
        except Exception as exc:
            self.failure = str(exc) or type(exc).__name__
            with self._lock:
                self.state.finish(self.failure)
                self._release()
                if self.attached:
                    self.attached.fault(self.failure)

    def _link(self, action, *args):
        try:
            return action(*args)
        except ValueError as exc:
            self.state.finish(str(exc) or type(exc).__name__)

    def step(self, at, samples):
        state = self.state
        epoch, first = self.contact.receive_boundary
        hole = at-self._position
        if epoch != self._epoch or samples is None or not 0 <= hole <= CARD:
            self._reset()
            self._epoch = epoch
            hole = 0
        self._position = at
        if samples is None:
            return
        self._position += len(samples)
        cut = max(first, round(state.muted*CARD) if state.muted > 0 else 0)
        if at < cut:
            self._reset()
            samples = samples[cut-at:]
            hole = 0
        if state.recent and self.now > state.recent[0]:
            state.recent = None
        if state.expired and self.now > state.expired:
            state.expired = None
        if state.state in ("calling", "linked", "closing") and self._overload.push(samples):
            self._tell("warn", self._overload.ADVICE)
        if samples.size and (state.listening or state.active or state.expired):
            down = self._decimator.push(np.pad(samples, (hole, 0)) if hole else samples)
            self._samples = np.concatenate((self._samples, down))[-28*RATE:]
            if self.now >= self._scan:
                self._scan = self.now+.23
                self._receive(epoch)
        with self._lock:
            self._publish()
            burst = self._link(state.due, self.now)
            host = self.attached
            if burst is None:
                self._publish()
                return
            if not host or not self.contact.admit(**host.binding):
                state.finish("Mercury contact refused")
                self._publish()
                return
            self.transmitting = True
            self._turn(burst)
            self._publish()
        try:
            audio = burst.render(state.waves, marked=self.marked)
            latest = None if math.isinf(burst.latest) else round(burst.latest*CARD)
            width = getattr(state, "bandwidth", state.width) if state.seed else state.width
            if state.state == "cq":
                width = state.cq_width
            from hfmodem.station.bursts import carrying
            about = carrying(burst.source, 'parity') if burst.source is not None else None
            end, reason = self.emit(audio, width, latest, not state.caller, self._ptt, about=about,
                                    **host.binding)
        finally:
            self.transmitting = False
        with self._lock:
            self._reset()
            if end is not None:
                if state.active and host is self.attached:
                    self._link(state.sent, burst, end/CARD)
                    asked = words.asks(state, burst)
                    if asked and state.caller and end/CARD+2 < state.when < math.inf:
                        self._asked = asked, state.last
                state.muted = end/CARD
            else:
                state.finish(reason or "Mercury transmission refused")
            self._publish()

    def _receive(self, epoch):
        state = self.state
        x = self._samples
        if not np.any(x[-RATE:]):
            return
        if state.opened <= self.now <= state.closes+.4 and state.seed:
            length = MODES[state.pattern_mode].carriers
            pair = patterns(state.seed, state.waves[CONTROL].tables)
            window = x[-20*length-2400:]
            hit = detect_pattern(window, length, pair)
            if hit:
                with self._lock:
                    before, waiting, at = state.last, state.state == "closing", len(state.events)
                    self._link(state.pattern, self.now-(len(window)-hit[0])/RATE, hit[1])
                    if waiting and not state.active:
                        self._tell("rx", words.tones(state.pattern_mode, True), at)
                    elif state.last != before:
                        self._tell("rx", words.tones(state.pattern_mode, False), at)
        for name in state.targets():
            n = MODES[name].samples
            if len(x) < n-60:
                continue
            window = x[-n-3200:]
            seed = state.recent[1] if state.recent and not state.active else state.seed
            result = state.waves[name].receive(window, seed)
            if not result:
                continue
            end = self.now-(len(window)-result.end)/RATE
            with self._lock:
                host = self.attached
                if not host or epoch != self.contact.receive_boundary[0]:
                    return
                if not state.active and result.payload[0] >> 5 == 6:
                    if not self.contact.admit(receive_epoch=epoch, **host.binding):
                        return
                self._hear(name, result, end+.2)
                self._samples = x[-max(1, len(window)-result.end):]
            return

    @property
    def _peer(self):
        return self.state.target if self.state.caller else self.state.source

    def _tell(self, way, text, at=None):
        """A line about the contact, ahead of the link events from `at` on."""
        state = self.state
        events = state.events
        if state.active and text.startswith(('answer,', 'data,')):
            if way == 'rx' and state.tx and (state.tx.window or state.tx.confirmed):
                if 'still to arrive' in text or 'has all we sent' in text or 'carry on with new data' in text:
                    text += f' ack={state.tx.confirmed + state.tx.pending - state.tx.left}'
            elif way == 'tx' and state.rx and (state.rx.window or state.rx.delivered):
                if (text.startswith('answer,') or 'after an answer' in text) and 'confirms the close' not in text:
                    held = sum(len(b.data) if b.data is not None else len(b.have)*state.size
                               for b in state.rx.window.values())
                    text += f' ack={state.rx.delivered}+{held}'
        events.insert(len(events) if at is None else at, ("told", way, text))

    def _turn(self, burst):
        """We are about to send: say how the peer's turn went, then what we send."""
        self._overload.turn()
        if left := self._incoming.take():
            self._tell("rx", left)
        elif self._asked and self._asked[1] == self.state.last:
            self._tell("rx", f"no answer to our {self._asked[0]}")
        self._asked = None
        self._tell("tx", words.sent(self.state, burst))

    def _hear(self, name, result, end):
        state, raw, db = self.state, result.payload, result.snr
        at, was = len(state.events), (state.state, state.last)
        sent = bool(state.tx and state.tx.window)
        left = state.tx.left if sent else 0
        self._link(state.heard, name, result, end, self.now)
        if sent and state.tx and state.tx.left != left:
            # Deliver the receipt before data from the same frame. Its callback
            # can queue a reply, changing the total this remainder belongs to.
            state.events.insert(at, ("arrived", state.tx.left))
        if (state.state, state.last) == was:
            return
        if not result.seed:
            if self.marked and raw[0] >> 5 == 6 and state.state in ("answering", "linked"):
                # The long tone call alone outlasts the console's receive history.
                self.opening = self._samples[-MODES[name].samples-3200:], Burst(name, (raw,))
            closed = words.disconnects(raw)
            what = "disconnect" if closed else words.accepts(state) if raw[1] & 128 else f"call from {state.source}"
            self._tell("rx", words.heard(name, what, db), at)
            if closed and was[0] == "linked":
                self._closed = True
                self._tell("link", f"closed by {self._peer}", at+1)
            return
        if not state.active:
            return
        if words.controls(name, raw):
            msg = words.control(raw, state.ladder)
            said = words.report(state, msg, sent)
            line = words.heard(name, "poll" if msg.kind == 1 else "answer", db)
            self._tell("rx", line+(f": {said}" if said else ""), at)
            return
        data = Data.read(raw, state.size, state.ladder, state.ladder.index(name))
        self._incoming.add(name, data, db, sum(len(e[1]) for e in list(state.events)[at:] if e[0] == "data_received"))
        if data.control:
            self._incoming.said = words.report(state, data.control, sent)
        if not data.following:
            self._tell("rx", self._incoming.take(), at)

    def _ptt(self, on):
        host = self.attached
        if host and host.observer:
            host.observer.modem_ptt(on)

    def _release(self):
        if self.active:
            return
        self.opening = None
        self.contact.release_if(lambda: not self.active, peer_closed=self.state.peer_closed)
        self.state.peer_closed = None

    def _publish(self):
        host = self.attached
        self._release()
        while self.state.events:
            event, *args = self.state.events.popleft()
            if event == "connected":
                self._linked, self._closed = True, False
            elif event == "over" and self._linked:
                self._linked = False
                if not self._closed:
                    self.state.events.extendleft(((event, *args), ("told", "link", "closed by us" if args[0] else
                                                  f"ended without a close from {self._peer}")))
                    continue
            if not host or not host.observer:
                continue
            callback = getattr(host.observer, "modem_"+event, None)
            if callback:
                callback(*args)
            if event == "peer_idle":
                host.on_idle()


class Attachment:
    widths = tuple(map(str, LADDERS))
    default_compression = "OFF"
    supports_frame_force = True

    def __init__(self, runtime, authority, fence):
        self.runtime = runtime
        self.binding = {} if authority is None and fence is None else dict(authority=authority, fence=fence)
        self.observer = None
        self.notice = self.fault = lambda text: None
        self.on_idle = lambda: None

    def start(self, observer):
        self.observer = observer

    def stop(self):
        with self.runtime._lock:
            if self.runtime.attached is self:
                if self.runtime.failure is None:
                    self.set_listen(False)
                    self.abort()
                self.runtime.attached = self.observer = None

    @property
    def state(self):
        if self.runtime.attached is not self or self.runtime.failure:
            raise ConnectionAbortedError(self.runtime.failure or "Mercury host detached")
        return self.runtime.state

    @property
    def connected(self):
        return self.state.state == "linked"

    @property
    def bandwidth(self):
        return self.state.width

    def set_listen(self, enabled):
        with self.runtime._lock:
            self.state.listening = enabled

    def set_mycall(self, calls):
        for call in calls:
            encode_call(call)
        self.state.calls = tuple(call.upper() for call in calls)

    def set_bandwidth(self, width):
        if str(width) not in self.widths:
            raise ValueError("unsupported Mercury width")
        self.state.width = int(width)

    def set_session_mode(self, mode):
        pass

    def set_chat(self, enabled):
        pass

    def set_compression(self, mode):
        pass

    def request_heartbeat(self, reply):
        if self.runtime.failure is None:
            reply()

    def _begin(self, action, *args):
        owner = self.runtime
        if not owner.ready.wait(15):
            raise ConnectionAbortedError(owner.failure or "Mercury startup timed out")
        with owner._lock:
            if owner.active or not owner.contact.admit(**self.binding):
                raise ValueError("another contact has the station")
            try:
                action(*args, owner.now)
            except Exception:
                owner._release()
                raise

    def connect(self, src, dst, vias=None):
        if vias:
            raise ValueError("Mercury has no digipeaters")
        self._begin(self.state.dial, src, dst)

    def send_cq(self, call, bandwidth=0, *, force=False):
        self._begin(self.state.send_cq, call, bandwidth or self.bandwidth)

    def defer_cq_rejection(self, reject):
        return False

    def send_beacon(self, text, *, force=False):
        raise NotImplementedError("Mercury supports CQ")

    @property
    def unacknowledged(self):
        return self.state.pending

    @property
    def room(self):
        return 65536-self.unacknowledged

    def transmit(self, data):
        with self.runtime._lock:
            if not self.connected or self.state.closing:
                raise ValueError("Mercury is disconnected")
            if len(data) > self.room:
                raise BufferError("Mercury transmit buffer full")
            self.state.tx.queue.extend(data)
            self.state.events.append(("buffer", self.state.pending))
            self.runtime._publish()

    def reply(self, data):
        with self.runtime._lock:
            if self.connected:
                self.transmit(data)

    def clean_tx_buffer(self):
        with self.runtime._lock:
            if self.state.tx:
                self.state.tx.queue.clear()
                self.state.events.append(("buffer", self.state.pending))
            self.state.events.append(("clean_tx_buffer", "OK"))
            self.runtime._publish()

    def disconnect(self):
        with self.runtime._lock:
            self.state.close()
            self.runtime._publish()

    def sign_off(self):
        """Give the last bytes one turn and listen for their answer."""
        with self.runtime._lock:
            self.state.close(sign_off=True)
            self.runtime._publish()

    def hang_up(self):
        """Close now, leaving behind any bytes the peer has not confirmed."""
        with self.runtime._lock:
            self.state.hang_up(self.runtime.now)
            self.runtime._publish()

    def abort(self):
        with self.runtime._lock:
            self.state.finish()
            self.runtime._publish()
