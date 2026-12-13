# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Actual offline driver sinks and captured production guards; no clock repair."""
from dataclasses import asdict
import hashlib
from itertools import takewhile
import json
from pathlib import Path
import time
from unittest.mock import patch
import numpy as np
import pytest
from scipy.io import wavfile
from hfmodem.tests.float_reference import fingerprint, assert_fingerprint
from hfmodem.core import wav
from hfmodem.shrike import onair, p4turn, p4robusttx
from hfmodem.shrike.p4receiver import Clock, Expect
from hfmodem.tests.shrike.test_p4_link_0927 import Tx, FS
from hfmodem.tests.shrike.test_p4_part_a_driver_1011 import AbsoluteStream
from hfmodem.tests.shrike.test_p4_part_a_1011 import AT, KEY, CYCLE
from hfmodem.tests.shrike.second_delta_support_1011 import freeze_guard, record
from hfmodem.tests.timing import within

# Required recording crop, pinned together with its metadata.
CLIP_SHA256 = 'd592597ec6569cd2d8489a07a67b1e644d28bd46c5a66088f10e1c121f7279ba'
SIDECAR_SHA256 = 'c7e39646c4452eed89b00c484b58d5d61e47dc9e1cd095d37fb2e51262ed9638'
CLIP_BITS = 16
FIXTURE = Path(__file__).with_name('fixtures') / 'p4-reader-owner-c-1020.flac'
SOURCE_SHA256 = '880a6ab6541fd0c22e0f747fa5a3f3270b2c82301c59eabe98b789d93056f47e'


def required_recording_c():
    """Required public PCM, never an optional private-input skip."""
    assert CLIP_BITS in (16, 24), 'unsupported recording-crop bit depth'
    side = FIXTURE.with_suffix('.json')
    assert FIXTURE.is_file() and side.is_file(), 'required reader-owner fixture absent'
    assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest() == CLIP_SHA256
    assert hashlib.sha256(side.read_bytes()).hexdigest() == SIDECAR_SHA256
    meta = json.loads(side.read_text())
    assert meta['source']['container_sha256'] == SOURCE_SHA256
    assert meta['source']['rate'] == 48000 and meta['source']['samples'] == 9524096
    assert meta['source']['bits'] == CLIP_BITS and meta['source']['channel'] == 0
    assert meta['crop'] == [8016000, 9504000] and meta['origin'] == 8016000
    assert meta['clip']['container_sha256'] == CLIP_SHA256
    rate, raw = wavfile.read(wav.source(FIXTURE))
    dtype = '<i2' if CLIP_BITS == 16 else '<i4'
    assert rate == FS == 48000 and raw.shape == (1488000,)
    assert raw.dtype.kind == 'i' and raw.dtype.itemsize == np.dtype(dtype).itemsize
    pcm = np.asarray(raw, dtype=dtype)
    if CLIP_BITS == 24:
        assert np.all((pcm & 255) == 0), '24-bit PCM must remain int32 left-aligned'
    assert meta['pcm'] == dict(dtype=dtype, shape=[1488000], endian='little',
                               sha256=hashlib.sha256(pcm.tobytes()).hexdigest())
    audio = pcm.astype(np.float64) / -np.iinfo(pcm.dtype).min
    assert meta['float64'] == dict(dtype='<f8', shape=[1488000], endian='little',
                                   fingerprint=fingerprint(audio))
    return audio, meta

PACKET = 8568325  # The peer's LONG at 178.5 s that recovery answers.
GRID = onair._MasterGrid(0,60000,0,packet_n=36000,cs_n=12000,d_max_n=4800)

def lifecycle(managed, recovery, engine=None):
    source, meta = required_recording_c()
    start, stop = 8016000, (10040000 if recovery == 'exhaustion' else 9504000)
    if recovery == 'exhaustion':
        # Explicit constructed input: genuine initial packet, then synthetic misses.
        audio = np.zeros(stop-start,np.float32)
        audio[:KEY-start] = source[:KEY-start]
    else:
        audio = source
    assert meta['inputs'][recovery] == dict(
        dtype='<f4' if recovery == 'exhaustion' else '<f8', shape=[stop-start],
        endian='little', fingerprint=fingerprint(audio))
    live = AbsoluteStream(audio,start)
    tx = Tx(live)
    tx.settle = .025
    tx.p4_probe.emissions, tx.p4_probe.peer_breakin = [], True
    tx.p4_link_options.p4_data = 'body'
    tx.p4_link_options.p4_link_timeout = (stop-start)/FS
    tx.p4_link_host.arq.on_host_data(b'TEST\r')
    rx = tx.sessrx.p4
    rx.clock = Clock(Expect.PACKET,AT,.330,3.75,-.19)
    rx.cfo_hz, rx.expected = -.19, True
    cls = p4turn.P4Turn
    machines, captures, keys, counts, feeds, reads, replays = [], [], [], [], [], [], []
    for name in ('read_partial','read_window','read_chirp'):
        method = getattr(rx,name)
        def read(audio, origin, _name=name, _method=method, **kw):
            owner, due = rx._watch_read_generation, rx.clock.next_due
            if rx.peer_watch is not None and not first_owner:
                m = machines[0]
                assert keys and m.peer_watch is not None
                assert m.peer_watch.generation == rx.peer_watch.generation
                first_owner.append(dict(proposal=keys[0], machine=m, watch=m.peer_watch,
                                        receiver=rx, receiver_watch=rx.peer_watch,
                                        generation=m.peer_watch.generation))
            result = _method(audio,origin,**kw)
            reads.append((_name,owner,due,origin,origin+len(audio),live.sample_now()))
            return result
        setattr(rx,name,read)
    if engine is not None:
        advance_long = rx._advance_long
        def advanced(entry, **kw):
            seen = len(rx.live_events)
            out = advance_long(entry, **kw)
            event = rx.live_events[-1] if len(rx.live_events) > seen else {}
            if event.get('event') == 'long-engine' and not event['relaxed']:
                # Budgets only shrink, so what is left just after the call
                # bounds what the publication check saw.
                limits, obs = entry['limits'], entry['obs']
                engine.append(dict(event, search=entry['search'], spent=entry['search'].elapsed,
                    work_left=limits.work.remaining() if limits else None,
                    publication_left=limits.publication.remaining() if limits else None,
                    sf8_left=rx.sf8_deadline(obs.stream_sample)-.005-time.monotonic()
                        if obs.sf8 and rx.sf8_deadline else None))
            return out
        rx._advance_long = advanced
    def factory(*args,**kw):
        kw.update(role='irs',managed_application=managed)
        m = cls(*args,**kw)
        machines.append(m)
        observe = m.observe
        def feed(reg,**kw):
            before = m._next
            prior = m.state
            count = m.peer_watch.attempts if m.peer_watch else None
            result = observe(reg,**kw)
            feeds.append((reg.observation.stream_sample,reg.peer_watch_generation,
                          before,m._next,count,m.peer_watch.attempts if m.peer_watch else None,prior,m.state))
            return result
        m.observe = feed
        return m
    first_owner = []  # Retain real objects without changing production state.
    emit = tx._tx
    def sink(audio,what):
        m = machines[0]
        guard = tx.p4_tx_admit
        assert guard is not None
        frozen, cells = freeze_guard(guard)
        captured = cells['proposal']
        assert cells['waveform'] is audio and cells['machine'] is m and cells['aimed'] is tx.raster
        if captured.word == 'Y27':
            if not keys:
                # The first request opens its watch only after actual keying.
                assert m.peer_watch is None and rx.peer_watch is None
                assert captured is m._next if managed else captured == m._next
                assert captured.peer_watch_generation is None
            assert m.can_key(captured)
            captures.append((captured,frozen,cells,audio))
        guard()
        current = m._next  # Must be sampled AFTER final admission.
        assert current is captured if managed else current == captured
        assert np.array_equal(audio,p4robusttx.robust_word(current.word, word_render='stock'))
        if current.word in ('X27', 'V27', 'T27') and captures and not replays:
            # Replay during the LIVE recovered answer's sink lifecycle, before
            # its genuine key. Terminal cleanup cannot be the rejection cause.
            assert m.peer_watch is None and m.state == p4turn.State.IRS_ANSWER
            stale,retained,oldcells,oldwave = captures[0]
            before=(len(tx.slots_used),m._next,m.breakins)
            assert oldcells['proposal'] is stale and oldcells['machine'] is m
            assert all(c.cell_contents is oldcells[n] for n,c in zip(retained.__code__.co_freevars,retained.__closure__))
            entered=[]
            def initial():
                if not m.can_key(stale): raise onair._MissedTxSlot('proposal no longer keyable')
            for boundary,admit in [('initial',initial),('final',retained)]:
                with pytest.raises(onair._MissedTxSlot,match='proposal no longer keyable'):
                    admit()  # Before physical expiry or sink entry.
                    entered.append(oldwave)
                assert not entered and before==(len(tx.slots_used),m._next,m.breakins)
                replays.append(boundary)
                record('captured_guard_replay',managed=managed,recovery=recovery,boundary=boundary,
                    captured=id(stale),prior_authorized_keys=sum(p is stale for p in keys),additional_keys=0,
                    freevars={n:id(v) for n,v in oldcells.items()},
                    code_sha256=hashlib.sha256(retained.__code__.co_code).hexdigest(),
                    waveform_fingerprint=fingerprint(oldwave),current=id(current),
                    count=m.breakins,state=m.state)
        emit(audio,what)
        keys.append(current)
        counts.append(m.breakins) # Actual request count before driver keyed.
    tx._tx = sink
    with patch.object(p4turn,'P4Turn',factory):
        onair._run_p4_link(tx,live,GRID)
    m = machines[0]
    record('driver_lifecycle',managed=managed,recovery=recovery,
           input_label='constructed initial valid PCM plus synthetic misses' if recovery=='exhaustion' else 'unchanged recording C',
           input_fingerprint=fingerprint(audio),
           keys=[asdict(p) for p in keys], counts_before_key=counts, reads=reads,
           first_owner=first_owner[0],
           feeds=[(a,b,asdict(c) if c else None,asdict(d) if d else None,e,f,g,h) for a,b,c,d,e,f,g,h in feeds],
           events=tx.p4_probe.link_events,emissions=tx.p4_probe.emissions)
    return m,rx,tx,live,captures,keys,counts,feeds,replays

def test_d1_actual_driver_empty_cooldown_slot():
    m,rx,tx,live,captures,keys,counts,feeds,replays = lifecycle(True,'exhaustion')
    assert [(p.stream_sample,p.word) for p in keys[:4]] == [(KEY+i*CYCLE,'Y27') for i in range(4)]
    # Nothing read after the requests keys the register, V27 (k0078b 1605.36).
    assert (keys[4].stream_sample,keys[4].word) == (8911870,'V27')
    assert (keys[5].stream_sample,keys[5].word) == (9091870,'V27'), 'empty cooldown slot must actually emit held answer'
    assert not any(p.word=='Y27' and 8731870<p.stream_sample<9811870 for p in keys)
    renewed = next(p for p in keys if p.word=='Y27' and p.stream_sample>8731870)
    assert renewed.stream_sample == 9811870
    assert counts[:5] == [0,1,2,3,4]
    assert tx.p4_link_host.arq.tx_acked_bytes == 0 and not m.outbox.inflight
    assert bytes(tx.p4_link_host.arq._outbuf) == b'TEST\r'

# The live link bounds LONG work by the wall clock, so a loaded host changes what it decides.
@pytest.mark.realtime
@pytest.mark.parametrize('managed',[False,True])
@pytest.mark.parametrize('recovery',['continuation','exhaustion'])
def test_c3_real_recovery_rejects_frozen_initial_and_final_guard(managed,recovery):
    engine = []
    m,rx,tx,live,captures,keys,counts,feeds,replays = lifecycle(managed,recovery,engine)
    assert captures and keys
    # Retain an actually authorized request. Exhaustion has four prior keys;
    # this replay is explicitly additional stale work, not a concurrent fifth.
    captured,guard,cells,waveform = captures[0]
    assert sum(p is captured for p in keys) == 1
    assert cells['proposal'] is captured and guard.__code__.co_freevars == tuple(cells)
    assert all(c.cell_contents is cells[n] for n,c in zip(guard.__code__.co_freevars,guard.__closure__))
    assert hashlib.sha256(guard.__code__.co_code).hexdigest()
    # Exhaustion reads nothing after its requests, so it keys the register.
    answer = 'V27' if recovery=='exhaustion' else 'X27'
    assert any(p.word==answer and p.state==p4turn.State.IRS_ANSWER for p in keys)
    if recovery=='exhaustion':
        assert counts[:5] == [0,1,2,3,4]
        assert all(p.word=='Y27' for p in keys[:4]) and keys[4].word=='V27'
        assert not any(p.word=='Y27' for p in keys[4:] if p.stream_sample<keys[3].stream_sample+960000)
    assert replays==['initial','final']
    emitted=[e for e in tx.p4_probe.link_events if e['event']=='Keyed']
    assert len(emitted)==len(keys)==len(tx.p4_probe.emissions)
    for p,e,em in zip(keys,emitted,tx.p4_probe.emissions):
        assert e['at']==p.stream_sample==em['audio_start'] and e['word']==p.word==em['word']
        assert e['accepted_target']==p.accepted_target and e['current_slot']==p.current_slot
    if recovery=='exhaustion':
        return
    here = [row for row in engine if abs(row['at']-PACKET) < FS//20]
    if any(row['crc_valid'] and row['timely'] for row in here):
        assert any(g is not None and prior==p4turn.State.IRS_BREAKIN and state==p4turn.State.IRS_ANSWER
                   for at,g,before,mstate,a,b,prior,state in feeds)
        return
    # The LONG at 178.5 s was not read in time, so the link must go on as if
    # unheard: never answer it, and key every slot on grid with the break-in
    # repeat or the acked-repeat of the earlier answer until a later packet is heard.
    assert not any(p.accepted_target is not None and abs(p.accepted_target-PACKET) < FS//20 for p in keys)
    unheard = list(takewhile(lambda p: p.accepted_target is None or p.accepted_target < PACKET, keys))
    assert len(unheard) > 3, 'the slot after the unheard packet went unkeyed'
    # The peer's next chirp, sweep read at 171.011, starts 146 samples inside
    # 3.75 s of the one at AT; the watch takes the raster of that heard burst
    # (12-03 7b21f1636), so every later key follows its onset.
    assert [p.stream_sample for p in unheard] == [KEY]+[KEY-146+i*CYCLE for i in range(1,len(unheard))]
    acked = {e['at'] for e in tx.p4_probe.link_events if e['event']=='acked-repeat'}
    for p in unheard:
        assert ((p.word,p.state)==('Y27',p4turn.State.IRS_BREAKIN) or
                (p.word,p.state)==('X27',p4turn.State.IRS_ANSWER) and p.accepted_target in acked), p
    assert all(b.stream_sample-a.stream_sample < CYCLE*3//2 for a,b in zip(keys,keys[1:])), \
        [p.stream_sample for p in keys]
    found = [row for row in here if row['crc_valid']]
    if found:
        left = min((found[0][n] for n in ('publication_left','sf8_left') if found[0][n] is not None), default=None)
        assert left is not None and left < 0, f'a CRC-valid LONG went unpublished with {left} s left'
        within(left, 'publication time left once the live engine held the LONG at 178.5 s', at_least=0)
    assert here, 'no LONG engine job ran live on the packet at 178.5 s'
    result = here[-1]['search'].advance()
    assert result.frame is not None, 'no LONG search reads the packet at 178.5 s even without a deadline'
    assert here[-1]['work_left'] <= .030, [row['work_left'] for row in here]
    within(result.elapsed_seconds, 'engine time the LONG at 178.5 s needed, against what its live grant allowed',
           at_most=here[-1]['spent'])


def test_input_reference_rejects_changed_block():
    # WHY: shared 1e-9 policy clears libm/SIMD last bits and detects signal changes.
    audio, _ = required_recording_c()
    reference = fingerprint(audio)
    at = int(np.argmax(np.abs(audio)))
    audio[max(0, at-24):at+24] *= 1.001
    with pytest.raises(AssertionError):
        assert_fingerprint(audio, reference)


def regenerate(*, overwrite=False):
    """Regenerate derived float pins from the exact integer PCM crop."""
    import sys
    if sys.platform != 'darwin':
        raise SystemExit('record references on macOS')
    side = FIXTURE.with_suffix('.json')
    if side.exists() and not overwrite:
        raise SystemExit(f'{side} exists; pass --overwrite explicitly')
    meta = json.loads(side.read_text())
    rate, raw = wavfile.read(wav.source(FIXTURE))
    assert rate == FS and raw.dtype == np.dtype('<i2')
    audio = raw.astype(np.float64) / 32768
    exhausted = np.zeros(10040000-8016000, np.float32)
    exhausted[:KEY-8016000] = audio[:KEY-8016000]
    for row, samples in ((meta['float64'], audio),
                         (meta['inputs']['continuation'], audio),
                         (meta['inputs']['exhaustion'], exhausted)):
        row.pop('sha256', None)
        row['fingerprint'] = fingerprint(samples)
    side.write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print('SIDECAR_SHA256 =', repr(hashlib.sha256(side.read_bytes()).hexdigest()))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Regenerate derived recording references')
    parser.add_argument('--overwrite', action='store_true')
    regenerate(overwrite=parser.parse_args().overwrite)
