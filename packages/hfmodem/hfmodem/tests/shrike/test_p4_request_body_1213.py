# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from contextlib import ExitStack
from functools import cache
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike import onair, p4breakintx, p4robusttx
from hfmodem.shrike.p4turn import Kind
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import declared, preset
from hfmodem.tests.shrike.test_p4_flights_1912 import CAPTURES, flown
from hfmodem.tests.shrike.test_p4_owed_slots_1210 import BASE, CYCLE, FS


def n(seconds):
    return round(seconds * FS)


@pytest.mark.parametrize('cost', [.080, .120, .240])
def test_row22_rule1_a_postponed_read_cannot_key_over_the_request_body(cost):
    # K4MSU 15:12Z: Y27 31.010, our key 31.262 cut the greeting.
    # k0003 1460.011 -> 1460.937 and 1488.986 -> 1489.910 place
    # the answer after the body, not +0.325 behind its head.
    audio = np.zeros(7 * FS)
    request = p4breakintx.changeover_packet(b'hello', 0)
    for onset, wave in ((.935, p4robusttx.robust_word('X27', word_render='stock')),
                        (3.435, request), (4.685, request)):
        at = n(onset)
        audio[at:at + len(wave)] = wave
    stream = flights.Stream(audio)
    stream.pos = stream.wall = n(.758)
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.transmit, stream.key_notice = True, n(.045)
    stream.clamp_late = lambda at: max(0, stream.sample_now() + stream.key_notice - at)
    tx = flights.Tx(stream)
    for name, value in preset().items():
        setattr(tx.p4_link_options, name, value)
    tx.p4_link_options.p4_link_timeout = 5
    for name, charge in (('read_partial', cost), ('read_window', BASE)):
        read = getattr(tx.sessrx.p4, name)

        def timed(*args, _read=read, _cost=charge, **kwargs):
            result = _read(*args, **kwargs)
            stream.wall = stream.sample_now() + n(_cost)
            return result

        setattr(tx.sessrx.p4, name, timed)
    with ExitStack() as stack:
        declared(stack, stream)
        stack.enter_context(patch.object(onair, '_prekey_lead', lambda *args: n(.045)))
        onair._run_p4_link(tx, stream, onair._MasterGrid(
            0, CYCLE, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    sent = tx.p4_probe.emissions
    assert not [(e['audio_start'], at) for e in sent for at in (n(3.435), n(4.685))
                if e['audio_start'] < at + len(request) and at < e['audio_end']]
    first = next(e for e in sent if e['audio_start'] > n(3.435))
    assert first['kind'] == Kind.WORD
    assert abs(first['audio_start'] - n(4.360)) <= 48


NAME = 'k4msu-40-1213-1512'
CAPTURE = 'onair-20261213T151245347083Z-3984e006-ae2f-4be1-b017-77c7fb258963'


@cache
def greeting(cost):
    run = onair._run_p4_link

    def through_end(tx, stream, raster):
        result = run(tx, stream, raster)
        tx.p4_probe.replay_end_sample = stream.sample_now()
        return result

    with patch.dict(CAPTURES, {NAME: CAPTURE}), patch.object(onair, '_run_p4_link', through_end):
        return flown(NAME, 46.3, cost)


@pytest.mark.slow
@pytest.mark.parametrize('cost', [BASE, .083])
def test_row22_k4msu_1512_no_key_over_the_recorded_request_body(cost):
    probe = greeting(cost)
    # The witness recording aligns Y27 at 31.010, CRC-valid
    # 0x00/c0 "RMS Trimode 1.4.4.0 Welcome to ". The recorded receiver
    # lane loses the tail under PTT; use the witness's complete body span.
    start, end = n(31.010), n(31.010 + .805)
    assert any(h['kind'] == Kind.WORD and h.get('word') == 'Y27'
               and abs(h['onset_sample'] - start) < n(.003) for h in probe.heard)
    assert not [e for e in probe.emissions
                if e.get('keyed_at', e['audio_start']) < end and start < e['audio_end']]
    # Rows 34/46: the V27 run through 45.360 is a keying peer. Past the
    # first divergent key this open-loop tape establishes no packet replies.
    # Class B / rules 3/4: the new IRS raster changes decision times;
    # the actual replay clock must still traverse the same 46 s control.
    assert probe.replay_end_sample >= n(46)
    assert probe.reason in ('capture ended', 'session ceiling')
