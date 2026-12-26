# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Robust answer entry 3 starts the P2 bridge at level 1.

Entry 3 is CS4's position, and a call answered with CS4 runs its PACTOR-2 from
level 1: the callee repeats its accept until a level-1 packet reads. Every
entry-3 arm on file (12-05 to 12-19, seven gateways) keyed our level-2
callsign packet ten times and drew only P2 CS1, never entry 6; VE3KPG on 80 m
answered entry 0 at 07:05Z and granted that same packet, and entry 3 at
02:16Z, and held CS1 through all ten. NC3Z's level-1 announcement (7120 kHz,
2026-12-11 00:33Z) is two IDLEs and `nc3` in ASCII at counter 2, and `z\\r`
at the next.
"""
import random
import string

import numpy as np
import pytest

from hfmodem.shrike import compress, onair, p1rx, pactor2, placement, robust, session, spec
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.shrike.p3_arq_support import Keyed
from hfmodem.tests.shrike.test_robust_answer_0923 import _air, _burst, _keyed
from hfmodem.tests.shrike.test_robust_bridge_0927 import _bridge_keys, _marker

FS = 48000
SLOT = 60000
NC3Z_DATA = bytes.fromhex('1e1e6e6333')
"""NC3Z's counter-2 level-1 field, status 0x02, CRC 323b, marker k=0
(watch na-7120 d9c8a23f392d-000036, 28.46 s, CRC valid, six copies)."""


def test_entry_3_announces_the_call_in_nc3zs_level_1_form():
    nc3z = robust.Bridge('NC3Z', 0, fsk_entry=3, counter=2)
    assert nc3z.path is pactor2.PATHS[0] and nc3z.payload == NC3Z_DATA
    assert nc3z.tail == b'z\r'
    assert (nc3z.status, nc3z.marker) == (0x02, 0)


@pytest.mark.parametrize('call,counter,payload,tail', [
    ('W9SSJ', 1, b'\x1ew9ss', b'j\r'),
    ('W9SSJ', 2, b'\x1e\x1ew9s', b'sj\r'),
    ('W9A', 1, b'\x1ew9a\r', b''),
    ('W9A', 2, b'\x1e\x1ew9a', b'\r'),
    ('NC3Z', 1, b'\x1enc3z', b'\r'),
])
def test_level_1_splits_the_callsign_line_after_the_idles(call, counter, payload, tail):
    bridge = robust.Bridge(call, 0, fsk_entry=3, counter=counter)
    assert (bridge.payload, bridge.tail, bridge.status, bridge.marker) == (payload, tail, counter, 0)


def test_entry_0_keeps_k4mcks_level_2_packet():
    bridge = robust.Bridge('W9SSJ', 0)
    assert bridge.path is pactor2.PATHS[1] and bridge.tail == b''
    assert (bridge.status, bridge.marker) == (0x19, 2)


@pytest.mark.parametrize('call', ['XN4BLJ-3', 'PA3GJX/P'])
def test_long_p4_call_fits_in_plain_level_2_text(call):
    bridge = robust.Bridge(call, 0, counter=2)
    plain = b'\x1e\x1e' + call.lower().encode() + b'\r'
    assert (bridge.status, bridge.payload, bridge.tail) == (2, plain, b'')
    field = pactor2.build_field(plain + b'\x1e' * 3 + b'\x02', pactor2.PATHS[1])
    bridge.prepare()
    for _, what in _bridge_keys(bridge, 2):
        assert f'field={field.hex()} ' in what


def _callsigns():
    rng = random.Random(1224)
    for length in range(3, 9):
        for _ in range(100):
            for suffix in ('', '/P', f'-{rng.randint(1, 9)}', f'-{rng.randint(10, 15)}'):
                base = length - len(suffix)
                if base < 3:
                    continue
                prefix = rng.randint(1, min(2, base - 2))
                letters = rng.choices(string.ascii_uppercase, k=base - 1)
                letters.insert(prefix, rng.choice(string.digits))
                yield ''.join(letters) + suffix


@pytest.mark.parametrize('counter', [1, 2])
@pytest.mark.parametrize('text', ['pmc', 'ascii'])
def test_callsign_fields_preserve_the_request_and_the_whole_line(counter, text):
    for call in _callsigns():
        line = call.lower() + '\r'
        plain = b'\x1e' * counter + line.encode()
        bridge = robust.Bridge(call, 0, counter=counter, text=text)
        if text == 'pmc' and len(compress.pmc(line, leading_idles=counter)) <= 14:
            coded = compress.pmc(line, field_bytes=14, leading_idles=counter)
            assert (bridge.payload, bridge.status) == (coded, 0x18 | counter), call
        else:
            assert (bridge.payload, bridge.status) == (plain, counter), call
        field = placement.field_info(bridge.payload, 14, bridge.status)
        assert robust.leading_idles(field[:-1], field[-1]) == counter
        assert compress.decompress(field[:-1], field[-1] >> 2, spec.Protocol.PACTOR2) == line.encode(), call
        assert bridge.tail == b''
        assert bridge.drop()
        assert (bridge.payload, bridge.status, bridge.tail) == (plain[:5], counter, plain[5:]), call


@pytest.mark.parametrize('entry,text,counter,field,tail', [
    (0, 'pmc', 1, '0f0f0c4ae46fa0ccc3e3e1f1f078192260', b''),
    (0, 'pmc', 2, '0f8f87070625f23750e6e1f1f0781a9873', b''),
    (0, 'ascii', 1, '1e773973736a0d' + '1e' * 7 + '01356f', b''),
    (0, 'ascii', 2, '1e1e773973736a0d' + '1e' * 6 + '025b98', b''),
    (3, 'pmc', 1, '1e7739737301bab8', b'j\r'),
    (3, 'pmc', 2, '1e1e773973020fb7', b'sj\r'),
])
def test_callsign_repeats_the_same_field_in_both_arrangements(entry, text, counter, field, tail):
    bridge = robust.Bridge('W9SSJ', 0, text=text, fsk_entry=entry, counter=counter)
    assert bridge.tail == tail
    assert robust.leading_idles(bridge.payload, bridge.status) == counter
    keys = _bridge_keys(bridge, 2)
    bridge.prepare()
    for i, (audio, what) in enumerate(_bridge_keys(bridge, 4)):
        assert f'field={field} ' in what
        assert what == keys[i % 2][1] and what.endswith(f'swap={i % 2}')
        np.testing.assert_allclose(audio, keys[i % 2][0], atol=1e-7, rtol=1e-6)


def test_the_level_1_packet_reads_back_as_a_level_1_callsign():
    (audio, what), = _bridge_keys(robust.Bridge('W9SSJ', 0, opening='none', fsk_entry=3), 1)
    assert what.startswith('P2 ROBUST BRIDGE counter=1 (inverted)') and 'marker=0' in what
    assert _marker(audio)[0] == 0
    pad = np.r_[np.zeros(SLOT), audio, np.zeros(SLOT)]
    heard = robust.hear_caller(pad, 0, SLOT + onair.P2_PHASE_DELAY_N, reach=round(.05 * FS))
    assert heard is not None and heard.kind == 'packet'
    assert (heard.sl, heard.status, heard.payload) == (1, 0x01, b'\x1ew9ss')


def _host(entry):
    host = PtcHost(peer=Keyed(), mycall='W9SSJ')
    host.arq.on_host_connect('W9SSJ', '%VE3KPG')
    host.arq.on_rx_robust_answer(entry)
    assert host.enter_robust_bridge()
    return host


@pytest.mark.parametrize('entry,level', [(0, 2), (3, 1)])
def test_the_bridge_level_follows_the_answer(entry, level):
    host = _host(entry)
    assert host.arq.speed_level == level
    assert host.log_lines[-1] == (f'robust answer entry {entry} -> PACTOR-2 bridge '
                                  f'at counter 1, level {level}')


def test_an_acknowledged_level_1_packet_sends_the_rest_of_the_line_first():
    host = _host(3)
    host._admit_terminal(b'HELLO')
    host.service_host_output()
    assert host.take_bridge_ack(1, tail=b'j\r')
    assert host.arq.speed_level == 1
    assert bytes(host.arq._inflight.payload).startswith(b'j\rHEL')


@pytest.mark.parametrize('counter', range(4))
def test_a_granted_level_1_packet_sends_the_rest_of_the_line_behind_the_entry(counter):
    host = _host(3)
    assert host.take_bridge_grant(tail=b'j\r', counter=counter)
    assert host.protocol is spec.Protocol.PACTOR3 and host.arq.entry_pending
    assert host.arq.tx_seq == (counter + 1) % 4
    assert bytes(host.arq._outbuf).startswith(b'j\r')


def _entry3_peer(tmp_path, entries):
    """The gateway's FSK entry 3 to the first call, then P2 words a slot apart."""
    x = np.zeros((len(entries) + 12) * SLOT)
    answer = _burst(p1rx.ROBUST_CS_WORDS[3], bits=20)
    at = round(.991 * FS)
    x[at:at + len(answer)] = answer
    for slot, entry in enumerate(entries, 1):
        wave = pactor2.control_signal(entry, swapped=bool((slot - 1) % 2))
        at = slot * SLOT + round(.971 * FS) - pactor2.pulse_lead()
        x[at:at + len(wave)] = wave * .15
    session.write_wav(str(tmp_path / 'peer.wav'), x)


def test_entry_3_keys_the_bridge_at_level_1_and_enters_on_entry_6(tmp_path, monkeypatch):
    _entry3_peer(tmp_path, [0, 6])
    keyed = _keyed(monkeypatch)
    log = _air(tmp_path, '--after-robust', 'p2', '--robust-p2-max', '4',
               '--robust-p2-opening', 'none')
    assert 'robust answer: 3 (095AC5)' in log, log
    assert '[host] robust answer entry 3 -> PACTOR-2 bridge at counter 1, level 1' in log, log
    bridge = [w for _, w, _ in keyed if 'ROBUST BRIDGE' in w]
    field = pactor2.build_field(bytes.fromhex('1e77397373') + b'\x01', pactor2.PATHS[0])
    assert bridge and all(f'field={field.hex()} marker=0' in w for w in bridge), bridge
    assert any('ENTRY' in w for _, w, _ in keyed), log
