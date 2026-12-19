# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace

import numpy as np
import pytest

from hfmodem.shrike.arq import State
from hfmodem.shrike.p4observation import Kind, Registered
from hfmodem.shrike.staged_runtime import FS
from hfmodem.tests.shrike.ledger import equal
from hfmodem.tests.shrike.p4_channel_1215 import Channel, payload
from hfmodem.tests.shrike.test_p4_integrity_ede2a637_1216 import keyed_pair
from hfmodem.tests.shrike.test_p4_self_pair_1215 import InteropP4Pair
from hfmodem.tests.shrike.test_p4turn import machine, word


class ChannelPair(InteropP4Pair):
    def __init__(self, model, snr):
        super().__init__()
        self.channels = [Channel(model, snr, d) for d in ('B->A', 'A->B')]
        self.feeding = False
        self.framed = self.offered = 0

    def feed(self):
        station = self.stations[1]
        flow = station.flow()
        ledger = station.ptc.arq.payload_ledger
        wire = ledger.wire_pending-flow.queued_wire
        framed = 0
        for span in ledger.spans:
            take = min(wire, span.remaining)
            if take:
                framed += len(span.original) if span.atomic else take
                wire -= take
        assert wire == 0
        self.framed = max(self.framed, ledger.confirmed+ledger.discarded+framed)
        native = min(ledger.pending, max(0, self.framed-ledger.confirmed-ledger.discarded))
        pending = flow.host_pending_original+ledger.pending-native
        while pending <= 16384-256:
            blob = payload(self.offered, 256)
            self.record(1, station.host(self.sample, self.sequences[1], 'data', blob))
            self.sequences[1] += 1
            self.sources[1].extend(blob)
            self.offered += len(blob)
            pending += len(blob)

    def step(self):
        nexts = [s.next_event_sample() for s in self.stations]
        stop = min([self.sample+self.block] + [n for n in nexts if n is not None])
        pcm = [np.zeros(stop-self.sample) for _ in self.stations]
        for i in range(2):
            for tx in self.transmissions[i]:
                lo, hi = max(self.sample, tx.start_sample), min(stop, tx.end_sample)
                if lo < hi:
                    pcm[i][lo-self.sample:hi-self.sample] += tx.pcm[lo-tx.start_sample:hi-tx.start_sample]
        heard = [self.channels[i].process(pcm[1-i]) for i in range(2)]
        self.sample = stop
        for i, station in enumerate(self.stations):
            self.record(i, station.complete(stop))
        for i, station in enumerate(self.stations):
            if station._pending is not None:
                tx = station._pending[0]
                if station._pending[3] is None or tx.end_sample == stop:
                    self.record(i, station.complete_tx(tx.token, stop,
                        'refused' if station._pending[3] is None else 'sent'))
        for i, station in enumerate(self.stations):
            try:
                self.record(i, station.receive(stop, heard[i]))
            except ValueError:
                print('CELL_DEADLINE', i, stop, station.p4.last, station.p4._next)
                raise
            try:
                equal(bytes(self.sources[1-i]), bytes(self.received[i]),
                      direction=('B->A', 'A->B')[i], partial=True)
            except AssertionError:
                print('CELL_BYTES', stop, bytes(self.received[i]).hex())
                print('CELL_SENT', [(p.stream_sample, p.kind, p.status, p.payload.hex())
                    for p in self.stations[1-i].p4._emissions.values() if p.payload][-8:])
                print('CELL_RX', [(o.stream_sample, o.kind, o.frame.status.byte, o.frame.data.hex())
                    for o in station.p4rx.observations if o.frame is not None][-8:])
                raise
        for i, station in enumerate(self.stations):
            if i == 1 and self.feeding and stop < 120*FS:
                self.feed()
            self.record(i, station.dispatch_host(stop))
        for i, station in enumerate(self.stations):
            self.record(i, station.timers(stop))
        for i, station in enumerate(self.stations):
            self.record(i, station.barrier(stop))

    def run_to(self, sample):
        while self.sample < sample:
            self.block = min(480, sample-self.sample)
            self.step()


@pytest.mark.parametrize('cell,model,snr', [
    ('ede2a637', 'good', 0), ('28dbd24e', 'moderate', 0),
    ('2b249479', 'flutter', 10), ('949ba5b8', 'flutter', 15),
    ('53606b56', 'poor-midlat', 10),
])
def test_channel_cell_preserves_source_and_key_deadlines(cell, model, snr, record_property):
    # Rule 1 / ede2a637, 28dbd24e, 2b249479, 949ba5b8, 53606b56:
    # the keyed waveform owns its cycle; no stock tape covers late rollback.
    pair = ChannelPair('watterson-' + model + '/1', snr)
    pair.run_to(FS)
    pair.command(0, 'connect', 'N1CALL')
    while not all(s.ptc.arq.state == State.CONNECTED for s in pair.stations):
        assert pair.sample < 31*FS
        pair.step()
    pair.run_to(pair.sample+1)
    pair.command(0, 'over')
    pair.feeding = True
    pair.run_to(120*FS)
    assert pair.received[0] and not pair.received[1]
    assert all(s.ptc.arq.state == State.CONNECTED for s in pair.stations)
    equal(bytes(pair.sources[1]), bytes(pair.received[0]), direction='B->A', partial=True)
    record_property('cell', cell)
    record_property('delivered', len(pair.received[0]))
    for i, station in enumerate(pair.stations):
        assert station.ptc.arq.payload_ledger.discarded == 0
        flow = station.flow()
        assert flow.accepted_original == len(pair.sources[i])
        assert flow.confirmed_original <= len(pair.received[1-i])
        assert flow.accepted_original == (
            flow.confirmed_original+flow.host_pending_original+flow.native_pending_original)


@pytest.mark.parametrize('late_cycles', [0, 3])
@pytest.mark.parametrize('weak', [False, True])
def test_flutter_whole_confirmation_keeps_the_keyed_long_raster(late_cycles, weak):
    # Rule 1 / rows 6-7: 2b249479's 994779/1174779 keys own the
    # 180000-sample raster. No stock tape covers multi-cycle late confirmation.
    turn, arq = machine(data='long', long_level=2, prekey_lead=0, response_late_s=.130)
    arq.on_host_data(payload(0, 240))
    turn.counter, turn._first_data, turn._heard = 2, False, 'X27'
    turn._data(994779)
    predecessor = turn.keyed()
    partial = word('V27', 1163907, partial=True, responds_to=predecessor.stream_sample)
    turn.observe(partial, now=1174299)
    successor = turn.keyed()
    assert (successor.stream_sample, successor.status, successor.payload) == (
        1174779, 0x63, payload(40, 40))
    whole = word('V27', 1163918, outcome=Registered.CONFIRMED,
                 replaced=partial.observation, answered=successor.stream_sample,
                 responds_to=predecessor.stream_sample)
    now = 1332317+late_cycles*180000
    turn.observe(replace(whole, observation=replace(whole.observation, weak=weak)), now=now)
    if weak:
        retry = turn._next
        assert (retry.stream_sample, retry.kind, retry.status, retry.payload, retry.repeat) == (
            1354779+late_cycles*180000, Kind.LONG, successor.status, successor.payload, True)
        assert retry.stream_sample >= now+turn.lead
        assert arq.tx_acked_bytes == 0 and turn.outbox.inflight == predecessor.payload
        assert turn._data_ahead is not None and turn._data_ahead.expired
    else:
        assert turn._data_ahead is None and turn._data_packet is successor
        assert arq.tx_acked_bytes == 40 and turn.outbox.inflight == successor.payload


@pytest.mark.parametrize('late_cycles', [0, 3])
def test_normal_weak_confirmation_keeps_the_short_class_raster(late_cycles):
    # Rule 1 / ede2a637's 2434774/2494774 normal keys: short-class
    # rollback stays on 60000 samples. Class B / audit 5 and coordinator
    # FAILDOWN: retry the keyed successor while the predecessor stays lent.
    # No stock multi-cycle late-word tape.
    turn, arq, first, partial, successor = keyed_pair()
    whole = word('V27', 2483902, outcome=Registered.CONFIRMED,
                 replaced=partial.observation, answered=successor.stream_sample,
                 responds_to=first.stream_sample)
    now = 2533273+late_cycles*60000
    turn.observe(replace(whole, observation=replace(whole.observation, weak=True)), now=now)
    retry = turn._next
    assert (retry.stream_sample, retry.kind, retry.status, retry.payload, retry.repeat) == (
        2554774+late_cycles*60000, Kind.NORMAL, successor.status, successor.payload, True)
    assert retry.stream_sample >= now+turn.lead
    assert arq.tx_acked_bytes == 0 and turn.outbox.inflight == first.payload
    assert turn._data_ahead is not None and turn._data_ahead.expired
