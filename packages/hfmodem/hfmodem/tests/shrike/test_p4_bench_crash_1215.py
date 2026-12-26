# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from collections import deque
import gzip
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike.arq import IRS, ISS
from hfmodem.shrike.staged_runtime import FS
from hfmodem.tests.shrike.p4_channel_rng_1215 import canonical
from hfmodem.tests.shrike.p4_channel_1215 import Channel
from hfmodem.tests.shrike.ledger import check_pair
from hfmodem.tests.shrike.test_p4_self_pair_1215 import InteropP4Pair

FIXTURE = Path(__file__).with_name('fixtures') / 'p4-bench-cells-1215.json.gz'
CASES = json.loads(gzip.decompress(FIXTURE.read_bytes()))


def payload(side, offset, count):
    """hfinterop.payload/1; integer source bytes, independent of DSP outputs."""
    out = bytearray()
    while count:
        if offset < 256:
            block = bytes(range(256)) if side == 'A' else bytes(reversed(range(256)))
            skip, n = offset, min(count, 256-offset)
        else:
            counter, skip = divmod(offset-256, 32)
            block = hashlib.sha256(canonical(dict(generator='hfinterop.payload/1',
                direction=side, generation=0, counter=counter))).digest()
            n = min(count, 32-skip)
        out.extend(block[skip:skip+n])
        count, offset = count-n, offset+n
    return bytes(out)


class _Transmissions(list):
    def remove(self, emission):
        # Calibrated PCM is a copy; a refused native token still identifies
        # that copy without comparing NumPy arrays in dataclass equality.
        index = next(i for i, tx in enumerate(self) if tx.token is emission.token)
        del self[index]


class MatrixPair(InteropP4Pair):
    def __init__(self, case):
        self.schedule = [deque(), deque()]
        self.blocked = []
        self.held_states = []
        self.p1_confirmed = [None, None]
        self.p1_received = [None, None]
        self.seen_connected = [False, False]
        self.drops = []
        self.case = case
        super().__init__()
        self.transmissions = [_Transmissions(txs) for txs in self.transmissions]
        self.path_offsets = [-self.delay, -self.delay]
        sender = case['direction'][0]
        commands = [(at, side, command, None) for at, side, command in case['commands']]
        commands += [(at, sender, 'data', payload(sender, offset, n))
                     for at, offset, n in case['offers']]
        for at, side, command, argument in sorted(commands, key=lambda c: c[0]):
            if command == 'connect':
                argument = self.stations[1-'AB'.index(side)].ptc.mycall
            self.schedule['AB'.index(side)].append((at, command, argument))
        for dst, direction in enumerate(('B->A', 'A->B')):
            channel = Channel(case['model'], case['snr'], direction,
                              seed=case['seed'], noise=case['noise'])
            receive = self.stations[dst].receive
            def heard(sample, pcm, _channel=channel, _receive=receive):
                return _receive(sample, _channel.process(pcm).astype(np.float32))
            self.stations[dst].receive = heard

    def step(self):
        due = [q[0][0] for q in self.schedule if q]
        self.block = min([480] + [at-self.sample for at in due])
        super().step()

    def record(self, i, ack):
        s = self.stations[i]
        if s._pending is not None and s.p4 is not None and s._pending[3]:
            p = s.p4.last
            # Class B / rule 3 and row 34: a confirmed Y27 now makes
            # the held opening word explicitly IRS. Record that actual key
            # as well as the legacy state-less hold; keep the role/ledger pins.
            if p is not None and (p.state is None or p.kind == 'word'
                    and p.purpose == 'repeat-request' and not p.current_slot_accepted
                    and p.ack_identity is None):
                self.held_states.append((i, s.p4.state, s.ptc.arq.role))
        super().record(i, ack)
        if s.ptc.arq.state.name == 'CONNECTED':
            self.seen_connected[i] = True
        elif self.seen_connected[i] and s.ptc.arq.state.name in ('DISCONNECTED', 'LISTENING'):
            self.drops.append(dict(sample=ack.sample, endpoint='AB'[i]))
            self.seen_connected[i] = False
        if s.p4 is not None and self.p1_confirmed[i] is None:
            self.p1_confirmed[i] = s.flow().confirmed_original
            self.p1_received[i] = len(self.received[i])
        if ack.stage == 'HOST':
            while self.schedule[i] and self.schedule[i][0][0] == ack.sample:
                at, command, arg = self.schedule[i].popleft()
                flow = s.flow()
                # The archived adapter reserves *storage*, including deferred
                # host offers, independently of immediate ARQ admission.
                free = s.native_capacity-flow.host_pending_original-flow.native_pending_original
                if command == 'data' and len(arg) > free:
                    self.blocked.append((i, at, len(arg)))
                    continue
                if command == 'data':
                    self.sources[i].extend(arg)
                sequence = self.sequences[i]
                self.sequences[i] += 1
                try:
                    self.record(i, s.host(at, sequence, command, arg))
                except AssertionError:
                    print('NATIVE_ADMISSION', s.ptc.arq.state, s.ptc.arq._qrt_pending,
                          s.ptc.arq._entry_p1_close, s.ptc.log_lines[-20:])
                    raise

    def check_ledger(self):
        # The matrix offers host data before the caller has entered P4: its
        # first 12 original bytes can be confirmed/delivered in P1. Keep the
        # P4 ledger scoped to its actual source epoch, and check the complete
        # original stream independently in the close test.
        check_pair(SimpleNamespace(stations=self.stations, delay=self.delay,
            sources=[b[c or 0:] for b,c in zip(self.sources, self.p1_confirmed)],
            received=[b[c or 0:] for b,c in zip(self.received, self.p1_received)]))


@pytest.mark.parametrize('case', [c for c in CASES if 'crash' in c],
                         ids=lambda c: c['crash']+'-'+c['cell'][:10])
def test_matrix_crash(case, record_property):
    # Rule 3 / noisy-8b37f60: reserved bytes remain owned through native
    # teardown; row 34's held opening answer keeps the effective IRS role.
    # No stock tape covers staged host admission or wrapper state.
    if os.name == 'posix':
        record_property('nice', os.getpriority(os.PRIO_PROCESS, 0))
    pair = MatrixPair(case)
    while pair.sample <= case['stop']:
        pair.block = min(480, case['stop']+1-pair.sample)
        pair.step()
    if case['crash'] == 'state':
        assert pair.held_states, 'the opening held answer must actually key'
        assert all(role == (IRS if state.name.startswith('IRS') else ISS)
                   for _, state, role in pair.held_states)
        assert not pair.blocked
    else:
        assert not pair.blocked
        s = pair.stations['AB'.index(case['endpoint'])]
        # Class B / stock reference facts (12-12) §7 and standing rule, N5TW
        # 21:20Z: this local retry close had no stock tape or operator command.
        assert not s.ptc.arq._qrt_pending and s.ptc.arq.state.name == 'CONNECTED'
        # The last 256 bytes arrive at the stop. They wait only while a key is out.
        keying = s._pending is not None or s._unkey is not None
        assert s.flow().host_pending_original == (256 if keying else 0)
        assert not any(e.event_id == 'host:queue' for e in s.events())
        flow = s.flow()
        assert flow.native_pending_original == (
            len(pair.sources['AB'.index(case['endpoint'])])
            - flow.host_pending_original - flow.confirmed_original)
    pair.check_ledger()


@pytest.mark.parametrize('active_p4', [False, True])
def test_reserved_host_bytes_wait_when_native_goodbye_is_owed(active_p4):
    # Rule 3 / noisy-8b37f60 admission cells: a reservation grants no
    # acceptance during QRT. No stock host-admission tape applies.
    from hfmodem.shrike.arq import State
    from hfmodem.shrike.staged_runtime import StagedPactorRuntime

    runtime = StagedPactorRuntime(mycall='N0CALL', level=4)
    runtime.ptc.arq.state = State.CONNECTED
    if active_p4:
        runtime._enter_p4(False)
    runtime.ptc.arq._qrt_pending = True
    runtime.complete(0)
    ack = runtime.host(0, 0, 'data', b'reserved before native admission')
    assert not any(e[0] == 'admission' for e in ack.observations)
    assert runtime.flow().accepted_original == 0
    assert runtime.flow().host_pending_original == 32
    assert not any(e.event_id == 'host:queue' for e in runtime.events())


@pytest.mark.parametrize('case', [c for c in CASES if 'crash' not in c
                                 and c['direction'] == 'A->B'],
                         ids=lambda c: c['direction'])
def test_identity_matrix_drains_then_acknowledges_goodbye(case, record_property):
    from hfmodem.shrike.arq import State
    from hfmodem.shrike.p4turn import Kind

    # Rows 39/9, VE3KPG 15:45Z: two SL3s and two SF8s carry 420 wire bytes.
    # This cell's first 4096 original bytes quote to 4144: at SL5 the
    # remaining 3724 bytes need 19*3.750 s, plus the 15 s lower-form run.
    # That leaves 93.75 s of the 180 s window for setup and rows 47–51.
    case = dict(case, offers=[(at, offset, min(count, 4096-offset))
                             for at, offset, count in case['offers'] if offset < 4096])
    pair = MatrixPair(case)
    closer = 'AB'.index(case['direction'][0])
    while pair.sample < 180*FS:
        pair.step()
        if all(s.ptc.arq.state == State.DISCONNECTED for s in pair.stations):
            break
    sent = list(pair.stations[closer].p4._emissions.values())
    assert all(s.ptc.arq.state == State.DISCONNECTED for s in pair.stations), [
        (s.ptc.arq.state, s.p4.state, s.p4.reason, s.flow(),
         [(p.stream_sample, p.kind, p.status, p.word, p.value, len(p.payload))
          for p in list(s.p4._emissions.values())[-10:]]) for s in pair.stations]
    assert pair.stations[closer].ptc.arq.goodbye_acked
    close = next(p for p in sent if p.kind == Kind.BODY and p.status & 0x60 == 0x20)
    terminal = next(p for p in sent if p.kind == Kind.SHORT and p.value == 37)
    assert terminal.stream_sample == close.stream_sample+round(1.25*FS)
    answers = list(pair.stations[1-closer].p4._emissions.values())
    assert next(p for p in answers if p.stream_sample > close.stream_sample).word == 'X27'
    assert next(p for p in answers if p.stream_sample > terminal.stream_sample).word == 'V27'
    assert bytes(pair.received[1-closer]) == bytes(pair.sources[closer])
    assert pair.stations[closer].flow().confirmed_original == len(pair.sources[closer])
    record_property('close', dict(body=close.stream_sample, terminal=terminal.stream_sample,
                                 acknowledged=pair.sample, bytes=len(pair.sources[closer])))
    pair.check_ledger()


@pytest.mark.parametrize('register', ['V27', 'X27', 'T27', 'U27', 'W27', 'Z27'])
@pytest.mark.parametrize('caller', [False, True])
def test_close_words_ignore_the_data_register(register, caller):
    # Rows 48/51, k0003 1540.140/1541.387: close replies are X27/V27,
    # independent of the preceding data word.
    from hfmodem.shrike import p4frame
    from hfmodem.shrike.arq import State
    from hfmodem.shrike.p4observation import Observation, Registered, RegisteredObservation
    from hfmodem.shrike.p4turn import Kind, State as TurnState
    from hfmodem.shrike.staged_runtime import StagedPactorRuntime

    runtime = StagedPactorRuntime(mycall='N0CALL', level=4, settle_samples=0)
    runtime.ptc.arq.state = State.CONNECTED
    runtime._enter_p4(caller)
    turn = runtime.p4
    turn._next = None
    turn._opening = False
    turn.state = TurnState.IRS_ANSWER
    turn._register = register
    at = FS
    field = p4frame.encode_field(b'\x1e'*31, p4frame.Status.from_byte(0x20))
    obs = Observation(Kind.BODY, FS, 0, at, at, .796, 0., .99,
                      frame=p4frame.decode_field(field, data_bytes=31))
    turn.observe(RegisteredObservation(obs, Registered.NEW), now=at+round(.84*FS))
    answer = turn.decide(at+round(.925*FS))
    assert (answer.word, answer.state) == ('X27', TurnState.IRS_CLOSE)
    turn.keyed()
    at += round(1.25*FS)
    obs = Observation(Kind.SHORT, FS, 0, at, at, .76, 0., .99, value=37, header='A')
    turn.observe(RegisteredObservation(obs, Registered.NEW), now=at+round(.84*FS))
    answer = turn.decide(at+round(.925*FS))
    assert (answer.word, answer.state) == ('V27', TurnState.IRS_CLOSE)
