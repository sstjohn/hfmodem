# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from functools import cache

import numpy as np
import pytest

from hfmodem.shrike import compress, onair, p4rx, p4sf8rx, p4waveforms
from hfmodem.shrike.p4host import source_payload
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, read_word, recording
from hfmodem.tests.shrike.test_p4_t27_flights_1213 import heard
from hfmodem.tests.shrike.test_p4turn import FS, machine


@cache
def transfer():
    probe, audio, submitted = recording('ve3kpg-1545')
    rows = [e for e in probe['emissions'] if e.get('kind') == Kind.LONG
            and n(95) < e['audio_start'] < n(104)]
    assert len(rows) == 3
    fields = []
    for row in rows:
        at = row['output_enqueue_sample'] - 46
        wave = submitted[at:at + row['audio_end'] - row['audio_start']]
        z = p4rx.audio_to_baseband(np.r_[np.zeros(n(.1)), wave, np.zeros(n(.1))], FS)
        recovered = p4rx.recover_robust(z, reference_start=8000, spread_factor=8,
            data_symbols=696, timing_offsets=range(-64, 65), cfo_hz=(0.,))
        assert recovered.coherence > .99
        decoded = p4sf8rx.decode_symbols(recovered.symbols)
        assert decoded is not None and decoded.frame is not None
        field = decoded.frame
        payload = source_payload(field.status, field.data)
        assert (field.status.byte, payload) == (row['status'], bytes.fromhex(row['payload']))
        fields.append(payload)
    assert [len(p) for p in fields] == [141, 141, 65]
    assert [r['status'] for r in rows] == [0x60, 0x61, 0x42]
    words = [read_word(audio, n(at), 0.) for at in (99.016, 102.766)]
    assert [w.word for w in words] == ['X27', 'T27']
    return rows, fields, words


@pytest.mark.parametrize('options,level', [((), 5), (('--no-p4-normal-long',), 4)])
@pytest.mark.parametrize('partial', [False, True])
def test_ve3kpg_1545_t27_to_sl4_keys_c2_in_the_default_normal_long(options, level, partial):
    # Row 9/rule 4 supports SL4 -> normal long, on by default so flights
    # test it. Stock acceptance of our constructed waveform is untested on air;
    # later gateway answers belong to the flown SL4.
    rows, fields, words = transfer()
    args = onair.build_parser().parse_args(options)
    turn, arq = machine(data='long', long_level=4, normal_long=args.p4_normal_long,
                        breakin='stock', answer_offset=.925, long_answer_offset=3.425)
    wire = b''.join(fields)
    raw = compress.Supervisor().feed(wire)
    assert compress.transparent(raw) == wire
    arq.on_host_data(raw)
    turn._first_data = False
    turn._heard = 'T27'
    turn._data(rows[0]['audio_start'])
    first = turn.keyed()
    assert (first.kind, first.level, first.status, first.payload) == (Kind.LONG, 4, 0x60, fields[0])

    neighbour = heard(turn, words[0], partial)
    assert (neighbour.kind, neighbour.level, neighbour.status, neighbour.payload) == (
        Kind.LONG, 4, 0x61, fields[1])
    assert neighbour.stream_sample == rows[1]['audio_start']
    assert arq.tx_acked_bytes == 141
    reachable = p4waveforms.reachable_keys(turn)

    following = heard(turn, words[1], partial)
    assert (following.kind, following.level, following.status, following.payload, following.repeat) == (
        Kind.LONG, level, 0x42, fields[2], False)
    assert following.stream_sample == rows[2]['audio_start'] == neighbour.stream_sample + n(3.75)
    assert arq.tx_acked_bytes == 282 and turn.outbox.inflight == fields[2]
    assert not arq._outbuf
    assert p4waveforms.cache_key(Kind.LONG, payload=fields[2], status=0x42, level=level) in reachable


@pytest.mark.parametrize('repeat', [False, True])
def test_ve3kpg_1545_normal_long_cache_renders_both_header_words(repeat):
    # Row 7 keeps bytes/status on a repeat; row 9/rule 4 supports SL4 -> normal
    # long, on by default. Stock acceptance of our
    # constructed waveform is untested on air.
    rows, fields, _ = transfer()
    turn, arq = machine(data='long', long_level=4, normal_long=onair.build_parser().parse_args([]).p4_normal_long,
                        breakin='stock', long_answer_offset=3.425)
    arq.on_host_data(compress.Supervisor().feed(b''.join(fields[1:])))
    turn._first_data = False
    turn.counter = 1
    turn._data(rows[1]['audio_start'])
    turn.keyed()
    key = p4waveforms.cache_key(Kind.LONG, payload=fields[2], status=0x42, level=5, repeat=repeat)
    assert key in p4waveforms.reachable_keys(turn)
    cache = p4waveforms.Waveforms('off')
    p4waveforms.render(cache, key, FS)
    wave = cache[key]
    assert len(wave) == 158249
    assert np.isfinite(wave).all()
    rx = P4Receiver(FS, admitted=True)
    rx.clock = Clock(Expect.PACKET, FS, .33, 3.75, 0.)
    decoded, _ = rx._normal_long(np.r_[np.zeros(n(.05)), wave, np.zeros(n(.1))], FS - n(.05))
    assert decoded is not None and decoded.frame is not None
    assert decoded.frame.data == fields[2].ljust(203, b'\x1e')
    assert decoded.frame.status.byte == 0x42
    header = next(e for e in rx.live_events if e['event'] == 'long-header')
    assert header['header'] == ('rq' if repeat else 'new')
    assert header['rq' if repeat else 'a'] > .98
