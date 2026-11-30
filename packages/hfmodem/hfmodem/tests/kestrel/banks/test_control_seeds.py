# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace

import numpy as np
import pytest

from hfmodem.kestrel import banks
from hfmodem.kestrel.rx import beacon, broadcast, cq
from hfmodem.kestrel.vara import vara_frames as vf
from .control_callsigns import CALLSIGNS
from .helpers import copy

KINDS = tuple(sorted({k for k in vars(vf).values() if isinstance(k, vf.BurstKind)}, key=lambda k: k.name))
#: Where a bank's whole-seed carry differs from the built-in fixed +50 at D = 0:
#: (callsign, family) whose CRC plus the family's offset crosses 32768 differently.
CARRY_DEVIATIONS = {
    ('N5YYF', 'session-confirm'), ('N5YYF', 'session-connected-ack-short'),
    ('N5YYF', 'session-keepalive-a'), ('N5YYF', 'session-turn-idle'),
    ('N5YYF', 'session-turn-idle-responder'), ('N5YYF', 'session-turn-request'),
    ('N5YYF', 'session-turn-request-responder'), ('N5YYF', 'session-turn-request-responder-short'),
    ('N5YYF', 'session-turn-request-short'), ('VK3XYZ', 'connect-response-2750'),
    ('VK3XYZ', 'session-confirm'), ('VK3XYZ', 'session-connected-ack-short'),
    ('VK3XYZ', 'session-disconnect-final'), ('VK3XYZ', 'session-keepalive-a'),
    ('VK3XYZ', 'session-turn-idle'), ('VK3XYZ', 'session-turn-idle-responder'),
    ('VK3XYZ', 'session-turn-request'), ('VK3XYZ', 'session-turn-request-responder'),
    ('VK3XYZ', 'session-turn-request-responder-short'), ('VK3XYZ', 'session-turn-request-short'),
    ('W9XYZ', 'session-confirm'), ('W9XYZ', 'session-keepalive-a'),
}
LEAD_DEVIATIONS = {'500': set(), '2300': {('N5YYF', 852), ('N5YYF', 1080)},
                   '2750': {('N5YYF', 852), ('VK3XYZ', 1080)}}
ANSWER_DEVIATIONS = {'500': {('VK3XYZ', 1080)},
                     '2300': {('N5YYF', 852), ('N5YYF', 1080), ('VK3XYZ', 1080)},
                     '2750': {('N5YYF', 852), ('VK3XYZ', 1080)}}
CARRY_COUNTS = {50: 0, 57: 14, 58: 16, 60: 20, 61: 22, 62: 24, 288: 476, 289: 478, 290: 480,
                351: 602, 579: 1058, 850: 1600, 851: 1602, 852: 1604, 1078: 2056, 1079: 2058,
                1080: 2060, 1550: 3000, 1551: 3002}


def test_crc_carry_counts():
    crc = np.arange(65536)
    for offset, count in CARRY_COUNTS.items():
        assert np.count_nonzero((crc + 50) // 32768 != (crc + offset) // 32768) == count
    assert set(CARRY_COUNTS) == {k.seed_off for k in KINDS} | set(vf._CONTROL_SEED) | set(vf._ANSWER_SEED)


def test_zero_offset_keys_as_builtin_but_for_the_carry():
    bank = copy()
    expected = {(cs, kind): vf._payload_bins_cached(cs, kind) for cs in CALLSIGNS for kind in KINDS}
    differences = set()
    with banks.using(bank):
        for (cs, kind), builtin in expected.items():
            actual = vf._payload_bins_cached(cs, kind)
            crc = vf.crc16_genibus(cs.encode('ascii'))
            assert (actual != builtin) == ((crc + kind.seed_off) // 32768 != (crc + 50) // 32768), (cs, kind.name)
            if actual != builtin:
                differences.add((cs, kind.name))
    assert differences == CARRY_DEVIATIONS


@pytest.mark.parametrize('bw', ('500', '2300', '2750'))
def test_zero_offset_answer_and_lead_deviations(bw):
    bank = copy()
    differences = set()
    for cs in CALLSIGNS:
        for offset in sorted(set(vf._CONTROL_SEED) | set(vf._ANSWER_SEED)):
            expected = next(vf._answer_draws(cs, offset, bw))
            with banks.using(bank):
                if next(vf._answer_draws(cs, offset, bw)) != expected:
                    differences.add((cs, offset))
        for responder in (False, True):
            builtin = vf.lead_state(cs, responder, bw)
            with banks.using(bank):
                assert (vf.lead_state(cs, responder, bw) != builtin) == (
                    (cs, vf._CONTROL_SEED[responder]) in LEAD_DEVIATIONS[bw])
    assert differences == ANSWER_DEVIATIONS[bw]


@pytest.mark.parametrize('offset', (1, 32767, 32768, 41327, 2**31 - 1))
def test_seed_state(offset):
    for seed in (0, 32767, 32768, 65535, 10735209):
        x = seed + offset
        assert vf.seed_state(x) == vf._lcg_advance(vf._start(x % 32768), x // 32768 + 1)


@pytest.mark.parametrize('bw', ('500', '2300', '2750'))
def test_offset_keys_every_family_through_the_whole_seed(bw):
    bank = copy(control_offset=41327)
    cs = 'W1AW-7'
    crc = vf.crc16_genibus(cs.encode())
    with banks.using(bank):
        for kind in (*[vf.for_bw(k, bw) for k in KINDS],
                     *[vf.connect_response(bw, level) for level in range(1, 5)],
                     *[vf.chat_setup_response(bw, level) for level in range(1, 5)]):
            x = crc + kind.seed_off + bank.control_offset
            s = vf._lcg_advance(vf._start(x % 32768), vf._g_hash(cs) + x // 32768 + kind.preadv)
            expected = []
            for j in range(kind.n_payload):
                s = vf._lcg(s)
                p = s * kind.tones.n_p >> 24
                s = vf._lcg(s)
                expected.append((kind.tones.base + kind.tones.parity(j, kind.par0) + 14 * p + 2 * (s * 7 >> 24)) & 255)
            assert vf.payload_bins(cs, kind) == expected
        for offset in (*vf._ANSWER_SEED, *vf._CONTROL_SEED):
            x = crc + offset + bank.control_offset
            state = vf._lcg_advance(vf._start(x % 32768), vf._g_hash(cs) + x // 32768 + 1)
            alpha = vf.ALPHABETS[bw]
            stream = vf._answer_draws(cs, offset, bw)
            pairs = []

            def draw(n):
                nonlocal state
                state = vf._lcg(state)
                return state * n >> 24
            for i in range(14):
                pa, pb = draw(alpha.n_p), draw(alpha.n_p)
                while pb == pa:
                    pb = draw(alpha.n_p)
                da, db = draw(7), draw(7)
                assert next(stream) == ((pa, pb, da, db), state)
                base = alpha.base + alpha.parity(i % 7, 1)
                pairs.append(tuple(sorted((base + 14 * pa + 2 * da, base + 14 * pb + 2 * db))))
            assert vf.answer_pairs(cs, offset, bw, 7) == tuple(pairs[7:])
            assert vf._answer_frame(cs, offset, bw, 1) == (tuple(pairs[7:]), state)
        assert vf.lead_state(cs, False, bw) == vf._answer_frame(cs, vf._CONTROL_SEED[False], bw, 1)[1]
        kind = replace(vf.for_bw(vf.SESSION_OVER_RESPONSE, bw), preadv=1)
        tones = vf.payload_bins(cs, kind)
        assert vf.payload_position(tones, cs, kind, span=2) == 0
    assert vf.payload_position(tones, cs, kind, span=2) is None


def test_suspended_answer_stream_keeps_its_bank():
    bank = copy(control_offset=41327)
    with banks.using(bank):
        expected = next(vf._answer_draws('W1AW', 852, '500'))
        suspended = vf._answer_draws('W1AW', 852, '500')
    assert next(suspended) == expected != next(vf._answer_draws('W1AW', 852, '500'))


#: Every header seed x below 2**26 whose state, ``seed_state(x)``, draws the
#: measured header, found by an exhaustive ascending search. Each literal fixes
#: the generator state but leaves several seeds, so none is re-derived, and a
#: bank keys only the headers it carries (vara_frames.broadcast_header).
HEADER_LIMIT = 2**26
HEADER_SEEDS = {
    'cq': (0x23D3FC, 0xA3CE69, 0x123CAA6, 0x1A3C6B3, 0x223C288, 0x323BDD9),
    'beacon (KISS level 2)': (0xCD80D6, 0x24D8BC2),
    'ui1 (KISS level 1)': (0x520911, 0x1D27F18, 0x2527995, 0x2D277E2, 0x35271FF, 0x3D26FE4),
    'ui4 (KISS level 4)': (0x49E762, 0xC9E2BF, 0x149DDE4, 0x1C9858E, 0x1C9D8E1, 0x249D7AE,
                           0x2C9D24B, 0x349CEB0, 0x3C9CAED),
}
HEADERS = {'cq': cq.HEADER, 'beacon (KISS level 2)': beacon.HEADER,
           'ui1 (KISS level 1)': broadcast.HEADERS[1], 'ui4 (KISS level 4)': broadcast.HEADERS[4]}


def header_seeds(limit):
    """Every seed below ``limit`` whose state draws each header, ascending."""
    found = {name: [] for name in HEADERS}
    starts = np.array([vf._start(lo) for lo in range(32768)], dtype=np.int64)
    states = starts
    for k in range(1, limit // 32768 + 1):
        states = (states * vf._LCG_MULT + vf._LCG_ADD) & vf._LCG_MASK
        head = vf.header_tones(states, 4)
        for name, header in HEADERS.items():
            for lo in np.flatnonzero((head == header[1:5]).all(axis=1)):
                if np.array_equal(vf.header_tones(states[lo]), header[1:]):
                    found[name].append((k - 1) * 32768 + int(lo))
    return {name: tuple(sorted(seeds)) for name, seeds in found.items()}


def test_header_seeds_are_not_derivable():
    assert all(header[0] == 74 for header in HEADERS.values())
    found = header_seeds(HEADER_LIMIT)
    assert found == HEADER_SEEDS
    for name, seeds in found.items():
        for x in seeds:
            np.testing.assert_array_equal(vf.header_tones(vf.seed_state(x)), HEADERS[name][1:])
        assert len(seeds) > 1, f'{name} is unique below 2**26 and could ship'
    with banks.using(copy(control_offset=0)), pytest.raises(ValueError, match='not known under this bank'):
        vf.broadcast_header('cq')
    assert vf.broadcast_header('cq') is cq.HEADER
