# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Sample-admitted, device-free owner for the native Kestrel station.

Only the caller advances time or admits work. A pending native operation owns
explicit completion callbacks; it owns no thread, coroutine, or Python stack.
"""
from collections import deque
from dataclasses import dataclass, replace
from fractions import Fraction
import math

import numpy as np

from .audio_runtime import AudioHostRuntime
from .vara_modem import VaraHostModem
from .ui_channel import UIChannel
from ..monitor import Segmenter
from ..rx.receive_context import ReceiveContext
from ..vara.completion import Completion, then
from ..vara.vara_arq import VaraIO, VaraState
from ..vara.vara_mfsk import FS


@dataclass(frozen=True, eq=False)
class TransmissionToken:
    sequence: int


@dataclass(frozen=True)
class Transmission:
    token: TransmissionToken
    pcm: np.ndarray
    start_sample: int
    end_sample: int


@dataclass(frozen=True, order=True)
class Event:
    sample: int
    timer_id: str
    stage: str


@dataclass(frozen=True)
class Acknowledgement:
    sample: int
    stage: str
    transmissions: tuple
    callbacks: tuple
    delivery: bytes
    due: tuple


#: How long a timer the station declined waits for more audio, in samples.
DECLINED_RETRY = 480


class _Observer:
    def __init__(self, owner):
        self.owner = owner

    def __getattr__(self, name):
        if not name.startswith('modem_'):
            raise AttributeError(name)

        def report(*args, **kwargs):
            if name == 'modem_payload_boundary':
                boundary, = args
                epochs = self.owner._epochs
                epoch = epochs.setdefault(boundary.epoch, f'ledger:{len(epochs)}')
                args = (replace(boundary, epoch=epoch),)
            if name == 'modem_data_received':
                self.owner._delivery.extend(args[0])
            self.owner._callbacks.append((self.owner.sample, name, args, tuple(sorted(kwargs.items()))))
        return report


class _Transport(VaraIO):
    station_ptt = False

    def __init__(self, owner):
        self.owner = owner
        self.input_clock = 0
        self.tune_epoch = 0
        self.receive_context = ReceiveContext(sample_start=0)
        self._sent = False

    @property
    def receiving(self):
        return bool(self.owner._segmenter.inb)

    @property
    def kiss_receiving(self):
        return self.receiving

    def key(self, on):
        if on:
            self._sent = False
            self.owner._reset_receive(self.owner.sample)
        else:
            self.owner._skip_before = self.owner.sample + self.owner.echo_guard_samples

    def tx(self, samples):
        return self.owner._submit(samples)

    def tx_went_out(self):
        return self._sent

    def log(self, message):
        self.owner._callbacks.append((self.owner.sample, 'log', (message,), ()))


class StagedHostRuntime:
    """One sample clock and six explicitly admitted stages.

    Host sequences start at zero and increase by one. While TX owns a native
    continuation, later host commands remain in the HOST queue. Call
    ``dispatch_host`` in a later HOST stage to apply them. ``barrier`` only
    reports work; it never services that queue or a timer.

    RX and HOST continuations publish their own results after TX completion.
    Deferred close attempts belong to TIMERS, ahead of connected keepalives.
    """
    stages = ('COMPLETE', 'TX-COMPLETE', 'RX', 'HOST', 'TIMERS', 'BARRIER')

    def __init__(self, *, mycall, bandwidth='2300', high_speed=True,
                 compression='OFF', chat=False, ptt_tail_samples=0,
                 echo_guard_samples=4800):
        self.sample = 0
        self._stage = 0
        self.ptt_tail_samples = self._integer(ptt_tail_samples)
        self.echo_guard_samples = self._integer(echo_guard_samples)
        self._callbacks, self._transmissions = [], []
        self._epochs = {}
        self._delivery = bytearray()
        self._host = deque()
        self._host_sequence = self._tx_sequence = 0
        self._operation = self._tx = self._tail = None
        self._generation = 0
        self._rx_end = self._skip_before = 0
        self._declined = {}
        self._segmenter = Segmenter()
        self.transport = _Transport(self)
        self._ui = UIChannel(self._segmenter, self.transport.receive_context)
        self._segment_start = 0
        self._stream_end = None
        self.modem = VaraHostModem(self.transport, bandwidth=str(bandwidth),
            high_speed=high_speed, clock=self.clock,
            station_options=dict(clock=self.clock, unkey_completion=self._unkey,
                                 timer_admission=lambda: self.stages[self._stage] == 'TIMERS'))
        self.modem.start(_Observer(self))
        self.modem.set_mycall([mycall])
        self.modem.set_compression(compression)
        self.modem.set_chat(chat)
        self.modem._poll(timers=False)
        self.modem.report_channel_activity(False)
        self._cadence = AudioHostRuntime(self.transport, high_speed=high_speed, clock=self.clock)
        self._cadence.modem = self.modem
        self._cadence._station = self.station
        self._cadence._state = self.station.state
        self._cadence._idle_at = 10
        self._callbacks.clear()

    @staticmethod
    def _integer(value):
        if type(value) is not int or value < 0:
            raise ValueError('sample coordinates must be nonnegative integers')
        return value

    @property
    def station(self):
        return self.modem.station

    def clock(self):
        return self.sample / FS

    @staticmethod
    def _deadline_sample(deadline):
        """Round up to a sample whose native clock reaches the deadline."""
        deadline = Fraction(deadline)
        sample = math.ceil(deadline * FS)
        # Reconcile the exact ceil with native float-clock rounding. At large
        # coordinates one native clock step can span several samples.
        if sample > 0 and (sample - 1) / FS >= deadline:
            sample -= 1
        while sample / FS < deadline:
            sample += 1
        return sample

    def _delay_sample(self, delay):
        # Native queries return float seconds. Preserve both operands exactly:
        # adding them as floats can erase a remainder before the sample ceil.
        # Already runnable work belongs to this admission, even if its float
        # clock is slightly above the rational sample coordinate.
        if delay <= 0:
            return self.sample
        return self._deadline_sample(Fraction(self.clock()) + Fraction(delay))

    def _admit(self, sample, stage):
        self._integer(sample)
        if sample != self.sample:
            raise ValueError('admit COMPLETE before work at a new sample')
        rank = self.stages.index(stage)
        if rank < self._stage:
            raise ValueError('stage order must be COMPLETE, TX-COMPLETE, RX, HOST, TIMERS, BARRIER')
        self._stage = rank

    def _ack(self, stage):
        answer = Acknowledgement(self.sample, stage, tuple(self._transmissions),
            tuple(self._callbacks), bytes(self._delivery),
            tuple(event for event in self.events() if event.sample <= self.sample))
        self._transmissions.clear()
        self._callbacks.clear()
        self._delivery.clear()
        return answer

    def _track(self, operation):
        if isinstance(operation, Completion):
            self._operation = operation
        self._check_operation()

    def _check_operation(self):
        if self._operation is not None and self._operation.done:
            operation, self._operation = self._operation, None
            operation.result()
        if self._tx is not None and self._operation is None:
            raise RuntimeError('native TX lost its completion continuation')

    def _reset_receive(self, sample):
        self._generation += 1
        self._segmenter = Segmenter()
        self._segment_start = sample
        self._segmenter.capture_start = sample
        self._stream_end = None
        self._ui = UIChannel(self._segmenter, self.transport.receive_context)
        self.transport.receive_context.gap(sample)

    def _submit(self, samples):
        if self._tx is not None:
            raise RuntimeError('a native transmission already awaits completion')
        pcm = np.frombuffer(np.asarray(samples, dtype=np.float64).tobytes(), dtype=np.float64)
        if not len(pcm):
            raise ValueError('native TX must contain PCM')
        token = TransmissionToken(self._tx_sequence)
        self._tx_sequence += 1
        transmission = Transmission(token, pcm, self.sample, self.sample + len(pcm))
        completion = Completion()
        self._tx = transmission, completion
        self._transmissions.append(transmission)
        return completion

    def _unkey(self, callback):
        if not self.ptt_tail_samples or not self.transport._sent:
            return callback()
        completion = Completion()
        self._tail = self.sample + self.ptt_tail_samples, completion
        return then(completion, lambda _: callback())

    def complete_interval(self, sample):
        self._integer(sample)
        if sample < self.sample:
            raise ValueError('sample clock cannot regress')
        if self._tx is not None and sample > self._tx[0].end_sample:
            raise ValueError('complete the pending TX token before advancing beyond its end')
        if self._tail is not None and sample > self._tail[0]:
            raise ValueError('dispatch the unkey deadline before advancing beyond it')
        self.sample, self._stage = sample, 0
        self._declined = {name: at for name, at in self._declined.items() if at > sample}
        return self._ack('COMPLETE')

    def complete_tx(self, token, sample, outcome):
        self._admit(sample, 'TX-COMPLETE')
        if self._tx is None or self._tx[0].token is not token:
            raise ValueError('unknown or already consumed TX token')
        tx, completion = self._tx
        if outcome not in ('sent', 'refused', 'cancelled') and not isinstance(outcome, BaseException):
            raise ValueError('TX outcome must be sent, refused, cancelled, or an exception')
        if sample < tx.start_sample or sample > tx.end_sample or (outcome == 'sent' and sample != tx.end_sample):
            raise ValueError('completion must identify the actual consumed end sample')
        self._tx = None
        self.transport._sent = outcome == 'sent'
        completion.resolve(error=outcome if isinstance(outcome, BaseException) else None)
        self._check_operation()
        return self._ack('TX-COMPLETE')

    def admit_host(self, sample, sequence, command, *arguments):
        self._admit(sample, 'HOST')
        if type(sequence) is not int or sequence != self._host_sequence:
            raise ValueError('host sequence must be the next unused sequence')
        operations = {'connect': lambda dst: self.modem.connect(self.modem._mycall[0], dst),
                      'listen': self.modem.set_listen, 'send': self.modem.transmit,
                      'disconnect': self.modem.disconnect, 'abort': self.modem.abort,
                      'chat': self.modem.set_chat, 'compression': self.modem.set_compression}
        if command not in operations:
            raise ValueError('unknown staged host command')
        self._host.append((operations[command], arguments))
        self._host_sequence += 1
        return self.dispatch_host(sample)

    def dispatch_host(self, sample):
        self._admit(sample, 'HOST')
        while self._host and self._operation is None:
            command, arguments = self._host.popleft()
            command(*arguments)
            self._track(self.modem._poll(timers=False, close=False))
        return self._ack('HOST')

    def receive(self, sample, samples, *, sample_start):
        self._admit(sample, 'RX')
        pcm = np.asarray(samples, dtype=float)
        if pcm.ndim != 1 or sample_start < self._rx_end or sample_start + len(pcm) > sample:
            raise ValueError('RX must be ordered PCM from an admitted interval')
        self._rx_end = sample_start + len(pcm)
        self.transport.input_clock = self._rx_end
        if self._operation is not None or self.modem._ptt_active:
            return self._ack('RX')
        skip = max(0, self._skip_before - sample_start)
        pcm, sample_start = pcm[skip:], sample_start + skip
        if not len(pcm):
            return self._ack('RX')
        if self._stream_end != sample_start:
            self._reset_receive(sample_start)
        self._stream_end = sample_start + len(pcm)
        generation = self._generation
        context = self.transport.receive_context
        context.feed(pcm, sample_start, sink=self.station.io.cq_sink)

        def after_stream(_):
            if generation != self._generation:
                return
            bursts = iter(self._ui.push(pcm, sink=self.station.io.cq_sink, ui=True))

            def drain(_=None):
                for start, burst in bursts:
                    if generation != self._generation:
                        return
                    result = self.station.on_rx_audio(burst, sample_start=self._segment_start + start)
                    if isinstance(result, Completion):
                        return then(result, drain)
                self.modem.report_channel_activity(self.transport.receiving, timers=False)
            return drain()

        operation = then(self.station.on_rx_stream(pcm, sample_start=sample_start), after_stream)
        self._track(then(operation, lambda _: self.modem._poll(
            timers=False, commands=False, close=False)))
        return self._ack('RX')

    def events(self):
        events = []
        if self._tx is not None:
            tx = self._tx[0]
            events.append(Event(tx.end_sample, f'tx:{tx.token.sequence}:end', 'TX-COMPLETE'))
        if self._tail is not None:
            events.append(Event(self._tail[0], 'tx:unkey', 'TIMERS'))
        busy = self.modem.channel_activity_due_in()
        if busy is not None:
            events.append(Event(self._delay_sample(busy), 'host:busy', 'TIMERS'))
        due = self.modem._registration_due
        if due is not None:
            events.append(Event(self._deadline_sample(due), 'host:registration', 'TIMERS'))
        if self._operation is not None:
            return self._ordered(events)
        if self._host:
            events.append(Event(self.sample, 'host:queue', 'HOST'))
        hs, cadence = self.station, self._cadence
        if (self.modem._closing and (self.modem._close_discards or not hs.data_pending)
                or hs._close_owed_at is not None or hs._close_asked_at is not None):
            delay = hs.disconnect_due_in()
            if delay is not None:
                events.append(Event(self._delay_sample(delay),
                                    'protocol:0-close', 'TIMERS'))
        if hs is not cadence._station or hs.state != cadence._state or (
                hs.state == VaraState.CONNECTED and
                (cadence._progress != (hs.progress, hs.idle_keyed) or
                 cadence._idle_unkey != self.modem.unkey_sequence)) or (
                hs.state == VaraState.CONNECTING and cadence._unkey_sequence != self.modem.unkey_sequence):
            events.append(Event(self.sample, 'runtime:observe', 'TIMERS'))
        if hs.state == VaraState.CONNECTING:
            events.append(Event(self._deadline_sample(max(cadence._attempt_end, cadence._request_listen_end)),
                                'connect:deadline', 'TIMERS'))
            if not self.transport.receiving:
                events.append(Event(self._deadline_sample(cadence._retry_at), 'connect:retry', 'TIMERS'))
        elif hs.state == VaraState.CONNECTED:
            queries = [('protocol:1-final', hs.final_request_due_in)]
            # These native timers are gated by the receive activity predicate.
            # The next RX admission re-evaluates that predicate; a busy channel
            # does not create a runnable transmit deadline.
            if not self.transport.receiving:
                queries.extend((('protocol:2-intermediate', hs.intermediate_query_due_in),
                                ('protocol:3-retry', hs.data_retry_due_in),
                                ('protocol:4-poll', hs.idle_poll_due_in)))
                events.append(Event(self._deadline_sample(cadence._idle_at), 'runtime:idle', 'TIMERS'))
            for timer_id, query in queries:
                delay = query()
                if delay is not None:
                    events.append(Event(self._delay_sample(delay), timer_id, 'TIMERS'))
        return self._ordered(events)

    def _ordered(self, events):
        events = [replace(event, sample=max(event.sample, self._declined.get(event.timer_id, 0)))
                  for event in events]
        return tuple(sorted(events, key=lambda event: (
            event.sample, self.stages.index(event.stage), event.timer_id)))

    def next_event_sample(self):
        events = self.events()
        return max(self.sample, events[0].sample) if events else None

    def dispatch_timers(self, sample):
        self._admit(sample, 'TIMERS')
        busy = self.modem.channel_activity_due_in()
        if busy is not None and busy <= 0:
            self.modem.report_channel_activity(self.modem._activity)
        self.modem.poll_registration()
        if self._tail is not None and self._tail[0] <= sample:
            _, completion = self._tail
            self._tail = None
            completion.resolve()
            self._check_operation()
        for _ in range(1024):
            due = tuple(event for event in self.events()
                        if event.stage == 'TIMERS' and event.sample <= sample)
            if self._operation is not None or not due:
                break
            if any(event.timer_id == 'protocol:0-close' for event in due):
                self._track(then(self.station.disconnect(acquire=True),
                    lambda _: self.modem._poll(timers=False, commands=False, close=False)))
            else:
                # Cadence can enqueue its own abort on connect expiry. Drain
                # that native result; unadmitted commands remain in _host.
                self._track(then(self._cadence._service_timers(self.station),
                                 lambda _: self.modem._poll(timers=False, close=False)))
            if self._operation is None and due == tuple(event for event in self.events()
                    if event.stage == 'TIMERS' and event.sample <= sample):
                self._declined.update((event.timer_id, sample + DECLINED_RETRY) for event in due)
        else:
            raise RuntimeError('native timer dispatch exceeded its quiescence bound')
        return self._ack('TIMERS')

    def barrier(self, sample):
        self._admit(sample, 'BARRIER')
        return self._ack('BARRIER')
