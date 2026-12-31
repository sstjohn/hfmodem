# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Clock two native sessions through the private sample pipe."""
from io import BytesIO
from itertools import product
import struct
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.core.staged_pipe import V1, V2
from hfmodem.kite import staged_pipe as kite
from hfmodem.goshawk import modes, staged_pipe as goshawk
from hfmodem.goshawk.messages import Control
from hfmodem.osprey import staged_pipe as osprey

PIPES = [osprey, goshawk, kite]
WIDTHS = {osprey: (500, 2300, 2750), goshawk: (500, 1200, 2300), kite: (500, 2300)}
BULK = bytes(range(256))*256


def parse_modes(reply):
    catalog, windows = {}, {}
    *rows, compression = reply.decode().splitlines()
    assert compression in ('compression yes', 'compression none')
    for line in rows:
        name, role, *window = line.split()
        assert name != 'compression' and name not in catalog
        catalog[name] = role
        if role == 'data':
            size, = window
            windows[name] = int(size)
            assert windows[name] > 0
        else:
            assert role == 'control' and not window
    return catalog, windows, compression


class Fragmented(BytesIO):
    def read(self, size):
        return super().read(min(size, 37))


class End:
    check_pending = False

    def __init__(self, module, width, call, remote, fragmented=False, compression='OFF',
                 protocol=V1, hold_mode=None):
        self.pipe = module.PipeOwner(str(width), call, remote, not fragmented, compression,
                                     protocol=protocol, hold_mode=hold_mode)
        self.stream = Fragmented if fragmented else BytesIO
        self.events, self.wave, self.ptt = [], [], []
        self.at = self.seq = self.admitted = self.buffer = self.acked = 0
        self.data = bytearray()
        self.connected = False
        self.storage_in_flight = None
        self.rounds = []
        self.taken = 0
        self.drop = self.dropped = False

    def modes(self, width):
        reply, pcm = self.pipe.request(f'MODES {width}', BytesIO())
        assert not pcm
        catalog, self.windows, _ = parse_modes(reply)
        return catalog

    def keying(self, events):
        rows = {}
        for line in events:
            if not line.startswith('ROUND '):
                break
            _, sample, mode, taken, size = line.split()
            assert int(sample) == self.ptt[-1] and mode not in rows
            assert int(taken) >= 0 and int(size) >= 0
            if self.catalog[mode] == 'control':
                assert int(taken) == 0
            else:
                assert int(size) > 0
            rows[mode] = int(taken), int(size)
        assert rows and sum(n > 0 for n, _ in rows.values()) <= 1
        total = self.taken+sum(n for n, _ in rows.values())
        if not self.check_pending:
            assert total == max(self.taken, self.admitted-self.flow()[0])
        self.taken = total
        self.rounds.append(rows)

    def data_modes(self):
        return [name for rows in self.rounds for name in rows if self.catalog[name] == 'data']

    def request(self, line, pcm=b''):
        reply, output = self.pipe.request(line, self.stream(pcm))
        if line.startswith('TX '):
            assert not reply
            assert len(output) == 8*int(line.split()[-1])
            if len(self.ptt) % 2:
                self.wave.append(output)
            else:
                assert output == bytes(len(output))
            if self.check_pending and self.connected:
                self.flow()
            return output
        assert not output
        *events, last = reply.decode().splitlines()
        for event in events:
            self.events.append(event)
            if event.startswith('CONNECTED '):
                self.connected = True
            elif event == 'DISCONNECTED':
                self.connected = False
            elif event.startswith('PTT '):
                assert event == ('PTT OFF' if len(self.ptt) % 2 else 'PTT ON')
                self.ptt.append(self.at)
            elif event.startswith('DATA:'):
                self.data += bytes.fromhex(event[5:])
            elif event.startswith('BUFFER '):
                remaining = int(event.split()[1])
                self.acked += max(0, self.buffer-remaining)
                self.buffer = remaining
        if self.pipe.protocol == V2 and 'PTT ON' in events:
            self.keying(events[events.index('PTT ON')+1:])
            assert sum(e.startswith('ROUND ') for e in events) == len(self.rounds[-1])
        elif events:
            assert not any(e.startswith('ROUND ') for e in events)
        if self.check_pending and self.connected and not line.startswith('FLOW '):
            self.flow()
        return last

    def stage(self, name, pcm=b''):
        assert self.request(f'STAGE {self.at} {name} {len(pcm)//8}', pcm) == f'STAGE-ACK {self.at} {name}'

    def host(self, command):
        assert self.request(f'HOST {self.at} {self.seq} {command}') == f'HOST-ACK {self.at} {self.seq}'
        self.seq += 1

    def send(self, data):
        self.admitted += len(data)
        self.host('SEND '+data.hex())

    def flow(self):
        word, sample, *counts = self.request(f'FLOW {self.at}').split()
        assert (word, int(sample)) == ('FLOW', self.at)
        pending, arq, free, admitted, stored = map(int, counts)
        assert min(pending, arq, free, stored) >= 0
        assert self.admitted == admitted
        if self.check_pending and self.connected:
            assert admitted-pending == self.taken, 'FLOW disagrees with ROUND'
        assert pending+arq+self.acked == admitted
        if arq:
            self.storage_in_flight = stored
        if self.connected and free:
            assert free == 65536-self.buffer
        return pending, arq, free, stored

    def barrier(self):
        reply = self.request(f'BARRIER {self.at}')
        assert reply.startswith(f'BARRIER-ACK {self.at} ')
        when = reply.split()[-1]
        return int(when) if when != 'none' else None


def contact(module, left, right, step=480, compression='OFF', bulk=False, *, protocol=V1,
            hold_mode=None, payloads=(b'hi', b'ok'), loss=False, rounds=0):
    if rounds:
        rng = np.random.default_rng(7)
    a, b = ends = [End(module, w, src, dst, step != 480, compression, protocol,
                      hold_mode if w == max(left, right) else None)
                   for w, src, dst in ((left, 'W9SSJ', 'W1AW'), (right, 'W1AW', 'W9SSJ'))]
    if protocol == V2:
        for end in ends:
            end.catalog = end.modes(min(left, right))
    at, pcm = 0, [b'', b'']
    closing = False
    while at < (600 if loss or hold_mode else 120)*48000:
        for end, samples in zip(ends, pcm):
            end.at = at
            end.stage('COMPLETE')
            end.stage('TX-COMPLETE')
            end.stage('RX', samples)
            end.stage('HOST')
        if not at:
            a.host('CONNECT')
        if rounds and a.connected and b.connected:
            if len(a.data_modes()) >= rounds:
                return ends
            free = a.flow()[2]
            if free:
                a.send(rng.bytes(free))
        elif a.connected and b.connected and not a.admitted:
            if bulk:
                return a, b
            for end, data in zip(ends, payloads):
                end.send(data)
                assert end.flow()[:3] == (len(data), 0, 65536-len(data))
        if not rounds and not closing and all(end.acked == len(data) for end, data in zip(ends, payloads)):
            a.host('DISCONNECT')
            closing = True
        deadlines = [at+step]
        for end in ends:
            end.stage('TIMERS')
            if loss and end.ptt and end.ptt[-1] == at:
                end.drop = bool(end.taken and not end.dropped)
                end.dropped |= end.drop
            when = end.barrier()
            end.flow()
            if when is not None:
                deadlines.append(when)
        if hold_mode and left == right and not loss and a.taken and b.taken:
            return ends
        if closing and not a.connected and not b.connected:
            break
        stop = min(deadlines)
        assert stop > at
        pcm = [end.request(f'TX {at} {stop-at}') for end in (b, a)]
        if loss:
            pcm = [bytes(len(x)) if end.drop else x for x, end in zip(pcm, (b, a))]
        at = stop
    else:
        pytest.fail(str([end.events for end in ends]))
    assert (b.data, a.data) == payloads
    for end, data in zip(ends, payloads):
        assert [e for e in end.events if e.startswith('CONNECTED ')] == [f'CONNECTED W9SSJ W1AW {min(left, right)}']
        assert end.storage_in_flight is not None and end.acked == len(data)
        if protocol == V2:
            assert end.taken == len(data) and end.dropped == loss
            assert len(end.rounds) == len(end.ptt)//2
        encoded = module is goshawk or (module is kite and compression != 'OFF')
        assert bool(end.storage_in_flight) == encoded
        assert 'EVENT ["modem_over", [true, 0], []]' in end.events
        assert end.events.count('DISCONNECTED') == 1
        assert len(end.ptt) % 2 == 0
        assert sum(map(len, end.wave)) == 8*sum(y-x for x, y in zip(end.ptt[::2], end.ptt[1::2]))
    return ends


@pytest.mark.parametrize('module,left,right', [
    pytest.param(m, x, y, id=f'{m.__name__.split(".")[1]}-{x}-{y}')
    for m in PIPES for x, y in product(WIDTHS[m], repeat=2) if m != kite or x <= y])
def test_contact(module, left, right):
    contact(module, left, right)


@pytest.mark.parametrize('module,compression,hold', [
    (osprey, 'OFF', None), (goshawk, 'OFF', None), (kite, 'OFF', None),
    (goshawk, 'TEXT', None), (kite, 'TEXT', None),
    (osprey, 'OFF', 'QAM64C2'), (goshawk, 'OFF', 'rec-26'), (kite, 'OFF', 'QAM64-5/6')])
def test_rounds(module, compression, hold):
    rng = np.random.default_rng(7)
    payloads = tuple(rng.bytes(n).replace(b'\xff', b'.')+b'abc'*500 for n in (6500, 5200))
    ends = contact(module, 2300, 2300, compression=compression, protocol=V2, hold_mode=hold,
                   payloads=payloads, loss=True)
    if hold:
        for end in ends:
            assert set(end.data_modes()) == {hold}
            if module is osprey:
                assert any(rows.get(hold, (0, 0))[1] == 2*osprey.MODES[hold].payload for rows in end.rounds)
    if module is not goshawk or hold:
        assert any(not taken for end in ends for rows in end.rounds
                   for mode, (taken, _) in rows.items() if end.catalog[mode] == 'data')
    else:
        # The first data keying was lost. Its data goes again in the same mode, with new data when a
        # control came first, and an answer to it permits the change.
        first, second, third, *_ = ends[0].data_modes()
        assert first == second != third


@pytest.mark.parametrize('module,hold,rounds', [
    (osprey, 'PSK3', 8), (osprey, 'MFSK_N32', 1), (goshawk, 'rec-26', 8),
    (goshawk, 'rec-52', 2), (goshawk, 'rec-49', 11), (kite, 'QAM64-5/6', 8)])
def test_window(module, hold, rounds):
    caller, _ = contact(module, 2300, 2300, protocol=V2, hold_mode=hold, rounds=rounds)
    assert caller.data_modes() == [hold]*rounds
    assert max(rows[hold][0] for rows in caller.rounds if hold in rows) == caller.windows[hold]


@pytest.mark.parametrize('width', WIDTHS[goshawk])
def test_every_data2g_window(width):
    rng = np.random.default_rng(7)
    for name, role in goshawk.PipeOwner.modes[width].items():
        if role != 'data':
            continue
        link = goshawk.Transfer(0, 0, modes.WIDTHS.index(width), np.inf)
        link.duration = link.size
        most = 0
        for _ in range(64):
            # Whole records only: a short one adds a length byte.
            link.write(rng.bytes((65536-link.waiting)//255*255))
            link.speed = int(name.removeprefix('rec-'))
            link.burst()
            most = max(most, link.pending_payload()[0])
            link._ack(Control(acts=link.sent % 8, expect=(link.base+len(link.pending)) % 128))
        assert most == goshawk.PipeOwner.window_bytes(width, name), name


@pytest.mark.parametrize('module,hold', [
    (osprey, 'QAM64C2'), (goshawk, 'rec-26'), (kite, 'QAM64-5/6')])
def test_pending_at_keying(module, hold, monkeypatch):
    monkeypatch.setattr(End, 'check_pending', True)
    rng = np.random.default_rng(7)
    payloads = tuple(rng.bytes(n).replace(b'\xff', b'.') for n in (6500, 5200))
    for end in contact(module, 2300, 2300, protocol=V2, hold_mode=hold, payloads=payloads, loss=True):
        assert set(end.data_modes()) == {hold}
        first, *later = [rows[hold][0] for rows in end.rounds if hold in rows]
        assert first > 0 and 0 in later

    flow = module.PipeOwner.flow

    def late(owner):
        pending, arq, free, stored = flow(owner)
        if owner.taken:
            monkeypatch.setattr(module.PipeOwner, 'flow', flow)
            return pending+arq, 0, free, stored
        return pending, arq, free, stored

    monkeypatch.setattr(module.PipeOwner, 'flow', late)
    with pytest.raises(AssertionError, match='FLOW disagrees with ROUND'):
        contact(module, 2300, 2300, protocol=V2, hold_mode=hold)


def test_smaller_recut():
    end, _ = contact(goshawk, 2300, 2300, protocol=V2, bulk=True)
    end.send(BULK[:4000])
    pipe = end.pipe
    link = pipe.session.link

    def cut(rec):
        link.speed = rec
        pipe.bursts = (link.burst(),)
        row, = pipe.rounds()
        return int(row.split()[3])

    first = cut(29)
    assert first == end.admitted-end.flow()[0] > 0
    link._ack(Control(acts=link.sent % 8, expect=link.base % 128))
    assert cut(40) == 0
    assert end.admitted-end.flow()[0] < first
    link._ack(Control(acts=link.sent))
    link.duration = 3
    assert cut(29) == end.admitted-first


@pytest.mark.parametrize('module,mode', [(osprey, 'PSK3'), (goshawk, 'rec-26'), (kite, 'BPSK-1/3')])
def test_narrower_agreement(module, mode):
    widths = (500, 2300) if module is kite else (2300, 500)
    for end in contact(module, *widths, protocol=V2, hold_mode=mode):
        assert mode not in end.catalog


@pytest.mark.parametrize('module,width,mode', [
    pytest.param(m, w, name, id=f'{m.__name__.split(".")[1]}-{w}-{name}')
    for m in PIPES for w in WIDTHS[m] for name, role in m.PipeOwner.modes[w].items() if role == 'data'])
def test_hold(module, width, mode):
    for end in contact(module, width, width, protocol=V2, hold_mode=mode):
        assert set(end.data_modes()) == {mode}
        taken, capacity = next(rows[mode] for rows in end.rounds if mode in rows)
        assert taken == 2
        if module is osprey:
            assert capacity == osprey.MODES[mode].payload
        elif module is kite:
            kind = next(k for k, _ in kite.draft.LADDERS[width] if k.name == mode)
            assert capacity == kind.payload
        else:
            m = modes.MODES[int(mode.removeprefix('rec-'))]
            if m.frames:
                assert capacity >= 2*m.size and capacity % m.size == 0
            else:
                assert capacity == modes.CONTROL.size+m.size


@pytest.mark.parametrize('module', PIPES)
@pytest.mark.parametrize('compression', ['OFF', 'TEXT', 'FILES'])
def test_modes(module, compression, capsys, monkeypatch):
    args = ['500', 'W9SSJ', 'W1AW', 'true', compression]
    pipe = module.PipeOwner('500', 'W9SSJ', 'W1AW', True, compression)
    pipe.request('HOST 0 0 CONNECT', BytesIO())
    deadline = pipe.next_event_sample()
    for width in WIDTHS[module]:
        reply, pcm = pipe.request(f'MODES {width}', BytesIO())
        assert not pcm and module.main(['--modes', str(width)]) == 0
        assert capsys.readouterr().out.encode() == reply
        catalog, _, capability = parse_modes(reply)
        assert capability == ('compression none' if module is osprey else 'compression yes')
        assert catalog == pipe.modes[width]
        assert set(catalog.values()) == {'data', 'control'}
        for name, role in catalog.items():
            assert name.startswith('control:') == (role == 'control')
    assert pipe.next_event_sample() == deadline
    with pytest.raises(ValueError):
        pipe.request('MODES 777', BytesIO())
    old = End(module, 500, 'W9SSJ', 'W1AW')
    with pytest.raises(ValueError, match='unknown staged pipe request'):
        old.modes(500)
    control = next(name for name, role in pipe.modes[500].items() if role == 'control')
    wide = next(name for name, role in catalog.items() if role == 'data' and name not in pipe.modes[500])
    for argv in (['--modes', '777'], args+['--hold-mode', 'bad'], args+['--hold-mode', control],
                 args+['--hold-mode', wide], args+['--protocol', 'bad']):
        with pytest.raises(SystemExit) as error:
            module.main(argv)
        assert error.value.code == 2

    def held(*args, **kwargs):
        owner = module.PipeOwner(*args, **kwargs)
        assert owner.hold_mode == wide and owner.protocol == V2
        return owner

    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(buffer=BytesIO()))
    args[0] = str(WIDTHS[module][-1])
    assert module.main(['--hold-mode', wide, *args], owner_factory=held) == 0


@pytest.mark.parametrize('module', PIPES)
def test_fragmentation(module):
    whole = contact(module, 2300, 2300, compression='TEXT')
    split = contact(module, 2300, 2300, step=317, compression='TEXT')
    for a, b in zip(whole, split):
        assert a.events == b.events
        assert a.ptt == b.ptt
        np.testing.assert_array_equal(np.frombuffer(b''.join(a.wave), '<f8'), np.frombuffer(b''.join(b.wave), '<f8'))


@pytest.mark.parametrize('module', PIPES)
def test_capacity(module, monkeypatch):
    end, _ = contact(module, 500, 500, bulk=True)
    packet = f'HOST {end.at} 1 SEND {BULK.hex()}\nFLOW {end.at}\nHOST {end.at} 2 SEND 21\n'.encode()
    source, sink = BytesIO(packet), BytesIO()
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(buffer=source))
    monkeypatch.setattr(sys, 'stdout', SimpleNamespace(buffer=sink))
    with pytest.raises(ValueError, match='free'):
        module.main(['500', 'W9SSJ', 'W1AW', 'true', 'OFF', '--protocol', V1],
                    owner_factory=lambda *args, **kwargs: end.pipe)
    reply = f'BUFFER 65536\nHOST-ACK {end.at} 1\n'.encode()
    flow, pcm = end.pipe.request(f'FLOW {end.at}', BytesIO())
    assert not pcm and flow.startswith(f'FLOW {end.at} 65536 0 0 65536 '.encode())
    assert sink.getvalue() == b''.join(struct.pack('<I', len(line))+line for line in (reply, flow))


@pytest.mark.parametrize('module', PIPES)
def test_clock_and_abort(module):
    end = End(module, 500, 'W9SSJ', 'W1AW')
    end.host('CONNECT')
    stop = end.barrier()
    assert stop > 0 and end.ptt == [0]
    with pytest.raises(ValueError, match='current sample'):
        end.request('FLOW 1')
    while end.at < stop:
        count = min(stop-end.at, 479)
        if stop-end.at < 480:
            with pytest.raises(ValueError, match='crosses'):
                end.request(f'TX {end.at} {count+1}')
        pcm = end.request(f'TX {end.at} {count}')
        end.at += count
        end.stage('COMPLETE')
        end.stage('TX-COMPLETE')
        end.stage('RX', pcm)
        if end.at < stop:
            assert end.barrier() == stop
    assert end.ptt == [0, stop]
    retry = end.barrier()
    assert retry > stop
    while end.at < retry:
        count = min(retry-end.at, 479)
        if retry-end.at < 480:
            with pytest.raises(ValueError, match='crosses'):
                end.request(f'TX {end.at} {count+1}')
        end.request(f'TX {end.at} {count}')
        end.at += count
        end.stage('COMPLETE')
    assert end.barrier() == retry
    end.stage('COMPLETE')
    end.host('ABORT')
    assert 'DISCONNECTED' in end.events
    assert end.barrier() is None


def test_host_width_and_compression():
    end = End(goshawk, 2300, 'W9SSJ', 'W1AW')
    s = end.pipe.session
    assert s.limit == 2 and modes.WIDTHS[2] == 2300
    assert modes.MODES[11].band == 2400 and modes.MODES[11].width == 2300
    end.host('CONNECT')
    assert end.ptt == [0]
    for module in (goshawk, kite):
        for mode in ('OFF', 'TEXT', 'FILES'):
            s = End(module, 500, 'W9SSJ', 'W1AW', compression=mode).pipe.session
            assert s.compress == (mode != 'OFF')
    assert s.lead_s == 0


def transcript(*options):
    packet = b'STAGE 0 COMPLETE 0\nTX 0 7\nSTAGE 7 COMPLETE 0\nSTAGE 7 RX 7\n'+bytes(56)
    packet += b'HOST 7 0 CONNECT\nBARRIER 7\nTX 7 480\n'
    result = subprocess.run([sys.executable, '-m', kite.__name__, '500', 'W9SSJ', 'W1AW', 'false', 'OFF', *options],
                            input=packet, capture_output=True, timeout=30, check=True)
    output = BytesIO(result.stdout)

    def reply():
        return output.read(struct.unpack('<I', output.read(4))[0])

    assert reply() == b'STAGE-ACK 0 COMPLETE\n'
    assert reply() == b'' and output.read(56) == bytes(56)
    assert reply() == b'STAGE-ACK 7 COMPLETE\n'
    assert reply() == b'STAGE-ACK 7 RX\n'
    connect, barrier = reply(), reply()
    assert barrier.startswith(b'BARRIER-ACK 7 ')
    assert reply() == b''
    samples = np.frombuffer(output.read(), '<f8')
    assert len(samples) == 480 and np.any(samples)
    return connect, barrier, samples


def test_real_pipe():
    old, barrier, pcm = transcript('--protocol', V1)
    new, current, samples = transcript()
    assert old == b'PTT ON\nHOST-ACK 7 0\n'
    assert new == (b'PTT ON\nROUND 7 control:QPSK-1/2 0 25\n'
                   b'ROUND 7 control:tone-24 0 24\nHOST-ACK 7 0\n')
    assert old == b''.join(line for line in new.splitlines(True) if not line.startswith(b'ROUND '))
    assert barrier == current
    assert pcm.tobytes() == samples.tobytes()
