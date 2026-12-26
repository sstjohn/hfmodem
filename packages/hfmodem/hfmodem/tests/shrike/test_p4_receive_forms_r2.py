# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Unit 1: strict evidence, original-input replay, and disjoint CPU charging.

Missing state is an explicit fixture failure; it is not a passed full-session
claim. Decoder-only evidence never becomes a receiver registration.
"""
from hfmodem.tests.evidence import optional_path as evidence_path
from copy import deepcopy
import hashlib
import importlib.util
import json
import shutil
from unittest.mock import patch

import pytest
import numpy as np

from hfmodem.tests.float_reference import (
    Fingerprint, RTOL, fingerprint, assert_fingerprint, assert_fingerprint_values,
)
from hfmodem.tests.evidence import CAPTURES, own_code
from hfmodem.tests.shrike import corpora
from hfmodem.tests.shrike.r2_replay import BoundaryError, FS

PATH = evidence_path('data/evidence/fde2041ccb2375244f9a86637297c9c9108c33a7702813d15d4e88f49916c9eb/receive_forms_replay.py')
SCRIPT = own_code(PATH)
if not SCRIPT.exists():
    pytest.skip('mapped replay input is unavailable', allow_module_level=True)
spec = importlib.util.spec_from_file_location('receive_forms_replay', SCRIPT)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


class WaveformReference(Fingerprint):
    def __init__(self, samples):
        super().__init__(fingerprint(samples))
        self.samples = np.asarray(samples, dtype=np.float64).copy()

    def __eq__(self, other):
        if not super().__eq__(other):
            return False
        return (not isinstance(other, WaveformReference)
                or np.all(np.abs(self.samples - other.samples) <= RTOL * self['l2']))

    def __ne__(self, other):
        return not self == other


def portable_replay(*args, **kwargs):
    # The private replay exports waveform IDs; retain portable numerical
    # output for the row-12 v8 pin and the immutable archive comparisons.
    from hfmodem.shrike.p4probe import EntryProbe
    # Live twins retain every sample; immutable archives supply only the
    # portable numerical references. Both use the same 1e-9/L2 bound.
    with patch.object(EntryProbe, 'waveform_identity', staticmethod(WaveformReference)):
        return replay.replay(*args, **kwargs)


def portable_baseline_result(result):
    normalized = replay.baseline_result(result)
    # The archive normalizer round-trips JSON, which would discard the live
    # samples needed for full waveform equality between replay variants.
    for row, source in zip(normalized['emissions'], result['emissions'], strict=True):
        row[5] = source[5]
    return normalized


def test_live_twins_compare_every_sample_even_when_projections_match():
    wave = np.ones(64)
    reference = WaveformReference(wave)
    changed = WaveformReference(wave)
    changed.samples[3] += .001
    assert dict(changed) == dict(reference)
    assert changed != reference
    def trace(wave):
        return portable_baseline_result(dict(registrations=[],
            emissions=[['word', 'X27', 0, 0, '', wave]]))
    assert trace(changed) != trace(reference)


def test_manifest_and_full_inputs(monkeypatch, tmp_path):
    m = replay.manifest()
    assert m['sets'] == replay.SETS
    assert len(m['fixtures']) == 20
    hashes = {
        '1001-1009': '3cd86b9d99ed28520598fc0cf889e04612ab3d6e940e89519c97f1d87f9a7d69',
        '1001-1027': 'e69a4adcbf8586d0ec10ce6911a07f145ed46582d736645ec5a0c4bbd394bc48',
        '1001-1045': '4106893e8e2486946d9efb7f00b13144182c6a697f5661ed5856c1deaf5d1f2c',
        '1001-1059': '531e5f314fd321d09adda22de30d60205c0e079700a96ff5d72d68cae1692ce5',
        '1001-1039': '2e51f278d339af33ac0fbb8074619d77f38b86ce30bdca53fcb256c4e9df68fc',
    }
    for arm, expected in hashes.items():
        c = m['fixtures'][arm]
        assert c['files'][c['stream']] == expected
    for arm in m['fixtures']:
        tape = replay.Tape(arm)
        assert tape.contract['options']
        assert tape.contract['opening']['values'] == [7,38]
        assert tape.contract['opening']['headers'] == ['A','A']
        assert tape.contract['source']['artifacts'] or arm.startswith('0927-')
        assert tape.contract['metadata']['first_stream_sample'] == 0
    assert m['fixtures']['1001-0336']['options']['p4-answer-offset'] == '0.908'
    assert m['fixtures']['1001-0336']['options']['tx-latency-ms'] == '0.0'
    assert m['fixtures']['1001-0336']['lead_samples'] == 2132
    # Required missing queued suffix must fail, without skip or invented bytes.
    with pytest.raises(BoundaryError, match='missing queued authentication bytes'):
        portable_replay('1001-0336')
    from hfmodem.shrike import p4robustrx
    decode = p4robustrx.decode_symbols
    decoded = []
    def record_identity(*args, **kwargs):
        result = decode(*args, **kwargs)
        decoded.append(result)
        return result
    with monkeypatch.context() as capture:
        capture.setattr(p4robustrx, 'decode_symbols', record_identity)
        evidence = replay.decoder_evidence()
    # Exact C2 recovers fixed copies 12 and 13 with the
    # same SL2 identity as their neighbours; the genuinely unread copy stays
    # pinned. Assert every identity, rather than only increasing a hit count.
    def identity(rec):
        return None if rec is None else (rec.speedlevel, rec.frame.status.byte,
            rec.frame.crc, hashlib.sha256(rec.frame.data).hexdigest())
    sl3 = (3, 0x61, 11032,
        'c5c6932c2dc89ccc3a6493df9e55dd2800321b6e7818faa5a25215f97bdf92c2')
    sl2 = (2, 0x61, 25059,
        'a1bf403c7ac939f983a04eed67d1ad2b4222eacb7f5da6d5d58c3639e88da58f')
    assert len(decoded) == 16
    assert [identity(rec) for rec in decoded[:15]] == [sl3]*6+[None]+[sl3]*2+[sl2]*6
    assert identity(decoded[15]) == sl2
    assert evidence['robust'] == [0x61]*6+[None]+[0x61]*8
    assert evidence['shifted_status'] == 0x61
    for arm, count in [('1001-1027',5),('1001-1059',12)]:
        rows = evidence[arm]
        assert len(rows) == count and all(r['status']==0x61 for r in rows)
        assert [r['marker'] for r in rows] == [8]+[9]*(count-1)
    assert evidence['1001-1027'][0]['start'] == 2148525
    assert evidence['1001-1059'][0]['start'] == 5328548
    assert evidence['negatives'] == [[189,0,4],[161,1,1],[392,5,2],[352,8,11]]
    rows = evidence['1039']
    assert len(rows)==16 and rows[0]['open']
    assert all(not r['header'] and .08 < r['spread'] < .12 for r in rows)
    assert [r['onset'] for r in rows] == [3107734+60000*k for k in range(16)]


    # The replay reads its two reference packets from a path it holds itself.
    primitive, = m['primitives']
    (tmp_path / primitive).parent.mkdir(parents=True)
    shutil.copy(corpora.FIXTURES / f'{corpora.LONGS}.npz', tmp_path / primitive)
    with monkeypatch.context() as moved:
        moved.setattr(replay, 'ROOT', tmp_path)
        normals,crcs = replay.normal_long_evidence()
    assert crcs == [0xa90c,0x66e1]
    assert [r['score'] for r in normals] == pytest.approx([.191,.252,.482,.475,.302],abs=.001)
    assert [r['status'] for r in normals] == [None,None,3,3,None]
    assert normals[-1]['score']>.30  # work gate cannot imply CRC acceptance
    payload=bytes.fromhex(normals[2]['payload'])
    assert len(payload)==203 and payload.startswith(b'aining with K4MSU (EM56UO)\r[WL2K-5.0-B2F')
    assert normals[2]['payload']==normals[3]['payload']
    first_chirp = replay.Tape('1001-1059')
    lo=round(110.501*FS)
    for end in (111.811,111.851):
        audio=first_chirp.audio[lo:round(end*FS)]
        assert not replay.open_prefix(audio,FS//2,len(audio))


def test_required_input_mutations_fail(tmp_path):
    m = replay.manifest()
    c = deepcopy(m['fixtures']['0930-0117'])
    for key, value in [('options', {}), ('source', {}), ('own_tx_masks', []), ('lead_samples', 1)]:
        bad = deepcopy(c)
        bad[key] = value
        with pytest.raises(BoundaryError, match='contract differs'):
            replay.Tape('0930-0117',contract=bad)
    # Missing recording is a failure, never pytest.skip.
    with pytest.raises(BoundaryError):
        replay.Tape('0930-0117',root=tmp_path)


def long_decisions():
    c = replay.manifest()['fixtures']['1001-1059']
    return [r for r in c['decisions'] if 54.7*FS < r['at'] < 107.3*FS]


def test_charge_advances_wall_not_audio():
    rows = long_decisions()
    for row in rows[:2]:
        c = replay.ChargedClock(sample=row['capture_end_sample'], wall=row['now_sample'],
                                lead=row['scheduled_at']-row['decision_at'])
        before = c.sample,c.wall
        c.charge('full-reader-failed-or-successful',480)
        assert c.sample==before[0] and c.wall==before[1]+480
        assert c.ledger[-1]['support']==before[0]
    c = replay.ChargedClock(sample=100,wall=100,lead=20)
    assert c.eligible(120)
    c.charge('postdecision',1)
    assert not c.eligible(120) and c.sample==100
    c.deliver(110,115)
    assert c.sample==110 and c.wall==115
    with c.stage('full-read',480):
        with c.stage('nested-CRC',240):
            pass
    assert c.wall==595 and len([r for r in c.ledger if r['stage']=='nested-CRC'])==0
    for bad in [-1, .5]:
        with pytest.raises(BoundaryError):c.charge('invalid',bad)


def test_baseline_timestamps():
    rows = long_decisions()
    assert len(rows)==15
    assert sum(r['reason']=='proposal' for r in rows)==11
    assert sum(r['reason']=='answer deferred' for r in rows)==2
    first = rows[0]
    assert [first[k] for k in ('at','scheduled_at','decision_at','capture_end_sample','now_sample')] == [2628029,2791229,2788953,2786796,2788848]
    assert replay.audit_decision(first)==dict(lead=2276,margin=105,lag=2052,stage_availability=None)
    deferred = [r for r in rows if r['reason']=='answer deferred']
    assert [replay.audit_decision(r)['margin'] for r in deferred] == [-427,-25]
    # Poison aggregate CPU data: the ledger audit must still use timestamps.
    bad = dict(first,work_ms={'read_window':1000000})
    assert replay.audit_decision(bad)==replay.audit_decision(first)
    p=json.loads((CAPTURES/'onair-1001-1059/p4-probe.json').read_text())
    assert len([h for h in p['heard'] if h['kind']=='long' and h.get('status') is not None])==13


def _check_saved_result(actual, expected):
    # Retain the original final-rounding tolerance and every field comparison.
    if isinstance(expected, dict):
        if set(expected) == {'length', 'projections', 'l2', 'peak'}:
            assert_fingerprint_values(actual, expected)
            if isinstance(actual, WaveformReference) and isinstance(expected, WaveformReference):
                assert actual == expected
            return
        assert actual.keys()==expected.keys()
        for key in expected:
            if key in ('score', 'coherence', 'lattice') and isinstance(expected[key], float):
                assert actual[key]==pytest.approx(expected[key], rel=0, abs=1e-12)
            else:
                _check_saved_result(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual)==len(expected)
        for got, want in zip(actual, expected):
            _check_saved_result(got, want)
    elif (isinstance(expected, str) and len(expected) == 64
          and isinstance(actual, dict) and 'projections' in actual):
        # Immutable private archives retain their historical waveform IDs;
        # only decimal numerical references participate in the comparison.
        from pathlib import Path
        references = json.loads((Path(__file__).parent / 'fixtures/receive_forms_waveforms.json').read_text())
        assert_fingerprint_values(actual, references[expected])
    else:
        assert actual==expected


def _without_cycle_prepare(result):
    """`result` without the golden's per-cycle `prepare` ledger rows.

    Each cycle once rendered its reachable waveforms in one `prepare` call
    ahead of its reads, charged nothing here. Since 446531163 they render in
    capture waits, and a decision renders a key the waits left alone; neither
    is that call, so the rows have no counterpart.
    """
    rows = [r for r in result['ledger'] if r['stage'] == 'prepare']
    assert all(r['end'] == r['start'] for r in rows)
    return dict(result, ledger=[r for r in result['ledger'] if r['stage'] != 'prepare'])


def _read_headers(expected):
    # Row 1: a new short carries A and its repeat B.
    last = None
    for row in expected['registrations']:
        if row['kind'] == 'normal':
            assert row['header'] is None
            packet = row.get('status'), row.get('data')
            row['header'] = 'B' if packet == last else 'A'
            last = packet


def _through_repeat(actual, expected, at):
    """Both results up to our answer to the first decoded repeat, keyed at `at`.

    Rule 3 / WS8EOC-80 12-17 14:14:47Z: the word that took the
    packet still takes its decoded repeat.
    """
    got, = [e for e in actual['emissions'] if e[2] == at]
    want, = [e for e in expected['emissions'] if e[2] == at]
    assert got[0] == want[0] == 'word' and got[1] == want[1]
    def cut(result):
        kept = {k: v for k, v in result.items() if k not in ('end_sample', 'wall', 'reason')}
        kept['emissions'] = [e for e in result['emissions'] if e[2] < at]
        kept['registrations'] = [r for r in result['registrations'] if r['onset_sample'] < at]
        kept['ledger'] = [r for r in result['ledger'] if r['support'] < at]
        return kept
    return cut(actual), cut(expected)


def _through_step_down(actual, expected):
    """Both results up to the golden's third copy of a normal short, keyed into Z27.

    The golden keyed that copy and closed. A stock sender keys v8 in that slot
    and goes on in SF8 longs (S1 93.350-95.849, VE3KPG), so the fixed tape from
    there answers keys we no longer send and nothing after it is compared.
    """
    from hfmodem.shrike.p4robusttx import robust_short
    kinds = {e[2]: e[0] for e in expected['emissions']}
    step = next(e for e in actual['emissions'] if e[0]=='short' and kinds.get(e[2])=='normal')
    assert_fingerprint_values(step[5], fingerprint(robust_short(8, 'A', fs=FS)))
    # The Z27 itself is read the same; what its registration records of our
    # next key is not.
    refusal = step[2] - round(.4*FS)
    # The golden's normal short lacks the header's first twenty chips, so
    # every read after ours ends starts 10.7 ms later than its ledger says.
    keyed = next(e[2] for e in expected['emissions'] if e[0]=='normal')
    def cut(result):
        kept = {k: v for k, v in result.items() if k not in ('end_sample', 'wall', 'reason')}
        kept['emissions'] = [e for e in result['emissions'] if e[2] < step[2]]
        kept['registrations'] = [r for r in result['registrations'] if r['onset_sample'] < refusal]
        kept['ledger'] = [r for r in result['ledger'] if r['support'] < keyed]
        return kept
    return cut(actual), cut(expected)


def _stock_repeat_headers(emissions):
    """The golden with header B on every normal copy after the first, as stock keys
    it (k0003 N9VC); a first copy keeps header A and its golden waveform."""
    from hfmodem.shrike.p4shorttx import short_packet
    result, last = [], None
    for row in emissions:
        if row[0]=='normal' and last is not None and last[0]=='normal' and last[3]==row[3]:
            wave = short_packet(bytes.fromhex(row[4]), row[3], header='B')
            row = [*row[:5], fingerprint(wave)]
        result.append(row)
        last = row
    return result


@pytest.mark.parametrize('arm',replay.SETS['G'])
def test_saved_legacy_baseline(arm):
    from hfmodem.tests.shrike.p4_nak_qam_support import neutral_keys
    baseline=json.loads((PATH.parent/'receive_forms_baseline.json').read_text())[arm]
    if 'fixture_failure' in baseline:
        with pytest.raises(BoundaryError,match='missing queued authentication bytes'):
            portable_replay(arm)
        return
    with neutral_keys() as neutral:
        actual=portable_baseline_result(portable_replay(arm))
    expected=deepcopy(baseline['result'])
    checked=actual
    if arm=='0930-0210':
        # Policy: the longer retry run reaches 0210's later unread bodies
        # at 2656517/2716528 (55.344/56.594 s), answer due 2700677/2760688;
        # the original two unread answers were 871861/931871.
        expected['unread'] = 4
        # The original golden is immutable. Exactly two approved neutral keys
        # extend it; every ordinary waveform/byte identity before its close remains required.
        pins=json.loads((PATH.parent/'receive_forms_nak_0210.json').read_text())
        assert neutral==[dict({k:row[k] for k in ('at','word','kind','state')},purpose='repeat-request')
                         for row in pins['neutral_keys']]
        expected['emissions']=sorted(expected['emissions']+pins['neutral_emissions'],
                                     key=lambda row:row[2])
        expected['ledger']=pins['ledger']
    if arm=='0930-0117':
        # The opening body is unread at its answer, so the slot keys the
        # register: V27 (w0913 493.5, k0054a 137.0).
        pins=json.loads((PATH.parent/'receive_forms_repeat_0117.json').read_text())
        assert neutral==[dict(row,kind='word',word='V27') for row in pins['neutral_keys']]
        v27=next(row[5] for row in expected['emissions'] if row[0]=='word' and row[1]=='V27')
        expected['emissions']=sorted(expected['emissions']+[[row[0],'V27',*row[2:5],v27]
                                                           for row in pins['neutral_emissions']],
                                     key=lambda row:row[2])
        expected['ledger']=pins['ledger']
    expected['emissions']=_stock_repeat_headers(expected['emissions'])
    expected=_without_cycle_prepare(expected)
    if arm in ('0930-0117', '0930-0127', '0930-0352', '0930-0210'):
        # The archive's None has no SCS form.
        _read_headers(expected)
    if arm in ('0930-0127', '0930-0352'):
        checked,expected=_through_step_down(actual,expected)
    if arm in ('0930-0210', '0930-0117'):
        repeat={'0930-0210':691858, '0930-0117':992024}[arm]
        # Every answer slot is keyed through to our turn's first body.
        turn=next(e[2] for e in actual['emissions'] if e[0]=='body' and e[2]>repeat)
        keyed=[e[2] for e in actual['emissions'] if repeat<=e[2]<=turn]
        assert all(abs(b-a-round(1.25*FS))<=round(.002*FS) for a,b in zip(keyed,keyed[1:]))
        checked,expected=_through_repeat(actual,expected,repeat)
    if arm=='0930-0117':
        # The reads after the neutral key follow from its word, which is no
        # longer the pinned U27: their ledger is not compared and their
        # estimates are compared to a tolerance.
        late=[]
        for result in (checked, expected):
            result['ledger']=[r for r in result['ledger'] if r['support']<752000]
            late.append([r for r in result['registrations'] if r['onset_sample']>=752000])
            result['registrations']=[r for r in result['registrations'] if r['onset_sample']<752000]
        assert len(late[0])==len(late[1])
        assert all(got==pytest.approx(want,rel=1e-6) for got,want in zip(*late))
    _check_saved_result(checked, expected)
    with neutral_keys() as traced_neutral:
        traced = portable_replay(arm, timing_trace=True)
    assert traced_neutral==neutral
    timing = traced.pop('timing_trace')
    assert timing
    if arm == '0930-0210':
        assert [r['due'] for r in timing if r['stage'] == 'decision'
                and r['reason'] == 'body unread at decision'] == [871861, 931871, 2700677, 2760688]
    assert portable_baseline_result(traced) == actual
    assert actual['emissions'] and actual['delivered']
    assert actual['end_sample']>replay.manifest()['fixtures'][arm]['handoff_window'][1]


def test_0210_without_neutral_requests_preserves_original_full_golden(monkeypatch):
    from hfmodem.shrike import onair,p4turn
    silence=p4turn.P4Turn.silence
    def no_request(self,*args,**kwargs):
        silence(self,*args,**kwargs)
        if self._next is not None and not self._next.current_slot_accepted:
            self._next=None
    monkeypatch.setattr(p4turn.P4Turn,'silence',no_request)
    monkeypatch.setattr(p4turn.P4Turn,'_answer_unresolved',lambda *a:None)
    monkeypatch.setattr(onair,'_p4_early_empty_answer',lambda *a:False)
    original=_without_cycle_prepare(json.loads((PATH.parent/'receive_forms_baseline.json').read_text())['0930-0210']['result'])
    # Policy: thirty copies reach unread bodies 2656517/2716528 (55.344/
    # 56.594 s), answered at 2700677/2760688, beyond the archived close.
    original['unread'] = 4
    _read_headers(original)
    _check_saved_result(*_through_repeat(portable_baseline_result(portable_replay('0930-0210')),original,691858))


def test_reader_log_1045_word(capsys, monkeypatch):
    from hfmodem.shrike import onair
    from hfmodem.shrike.p4receiver import Expect
    # The host suffix is unavailable: keep the full-session failure explicit.
    with pytest.raises(BoundaryError, match='missing queued authentication bytes'):
        portable_replay('1001-1045')
    tape, rx, covered = replay.recorded_reader_prefix('1001-1045', round(118.6*FS))
    decisions = tape.contract['decisions']
    assert covered[:-1] == sorted(d['capture_end_sample'] for d in decisions
                                 if d['capture_end_sample'] <= round(118.6*FS))
    assert any(o.word == 'Y27' and o.stream_sample == 5656523 for o in rx.observations)
    assert rx.clock.expects == Expect.WORD
    rx.finish_cycle(rx.clock.next_due)  # account for liveness consumed by the prefix
    rx.new_cycle(round(118.6*FS))
    onset = rx.clock.next_due
    from hfmodem.tests.shrike.test_p4_link_0927 import Stream, Tx
    from types import SimpleNamespace
    end = onset+round(1.25*FS)
    audio = tape.audio[:end].copy()
    for a, b in tape.contract['own_tx_masks'] + tape.contract['capture_gaps']:
        audio[a:b] = 0
    stream = Stream(audio)
    stream.pos = round(118.6*FS)
    tx = Tx(stream)
    tx.sessrx = SimpleNamespace(p4=rx)
    # The prefix has already consumed these registrations; retain its clock,
    # observations and emission associations without feeding historical work.
    rx.registrations.clear()
    tx.p4_probe.emissions = []
    origin = onset-FS//2
    tx.p4_probe.handoff_audio = (origin, audio[origin:stream.pos].copy())
    tx.p4_link_options.p4_link_timeout = (end-stream.pos)/FS
    finish = rx.finish_cycle
    def finish_cycle(at):
        silent = finish(at)
        rx.normal_coherence = .987  # expose any stale metric in the driver log
        return silent
    monkeypatch.setattr(rx, 'finish_cycle', finish_cycle)
    onair._run_p4_link(tx, stream, onair._MasterGrid(
        tape.contract['opening']['emissions'][0]['audio_start'] % 60000,
        60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    output = capsys.readouterr().out
    lines = [line for line in output.splitlines()
             if f'no live packet at {onset/FS:.3f};' in line]
    assert lines, output
    log = lines[0]
    assert 'expect=WORD' in log and 'read_partial' in log and 'read_window' in log
    assert "'registrations': 0" in log
    assert 'normal coherence' not in log


def test_reader_log_1009_packet(capsys):
    result = portable_replay('1001-1009')
    log = capsys.readouterr().out
    line = next(s for s in log.splitlines() if 'no live packet at 48.494;' in s)
    assert 'expect=PACKET' in line and 'read_window' in line
    assert "'expectation': 'packet'" in line
    assert 'normal coherence 0.194' in line
    assert 'timing_trace' not in result


@pytest.mark.parametrize('arm', replay.SETS['P'])
def test_timing_1059_ledger(arm, capsys, monkeypatch):
    from hfmodem.shrike import p4longdecode
    # This ledger owns its callback charges; it does not model decoder CPU.
    monkeypatch.setattr(p4longdecode, '_python_step_seconds', lambda *args: 0.)
    monkeypatch.setattr(p4longdecode, '_python_check_seconds', lambda _: 0.)
    plain = portable_replay(arm)
    traced = portable_replay(arm, timing_trace=True)
    rows = traced.pop('timing_trace')
    assert rows and rows[-1]['stage'] == 'stop'
    assert portable_baseline_result(traced) == portable_baseline_result(plain)
    assert all(a['end'] == b['start'] for a,b in zip(rows,rows[1:]))
    assert all(r['end'] >= r['start'] for r in rows)
    assert rows[-1]['end'] == traced['wall']
    assert sum(r['end']-r['start'] for r in rows) == traced['wall']-rows[0]['start']
    assert any(r['stage'] == 'read_window' and r['phase'] == 'postdecision' for r in rows)
    assert {'waveform_cache','prepare_idle','feed','read_partial','read_window','decide','capture','decision','emit'} <= {r['stage'] for r in rows}
    for row in rows:
        if row['stage'] == 'capture':
            assert row['requested_end'] >= row['support_start']
            assert row['available_at'] == row['end']
        if row['stage'] == 'decision':
            assert row['deadline'] == row['due']-row['lead']
    if arm != '1001-1059':
        return
    # Stress ONLY the first full-support long read; earlier prefix work is unchanged.
    def full_read_cost(audio, origin, **kw):
        return 5760 if origin+len(audio) == 2786796 else 0
    capsys.readouterr()
    late = portable_replay(arm, timing_trace=True, charges={'read_window': full_read_cost})
    late_log = capsys.readouterr().out
    decision = next(r for r in late['timing_trace'] if r['stage']=='decision'
                    and r['due']==2791229)
    # Design :98,170,203 makes this post-publication cost precede source
    # admission: the expired first copy cannot create deferred ACK credit.
    # The unresolved-slot rule still proposes a repeat request at that exact
    # answer, which the real driver's deadline gate must refuse.
    assert decision['reason'] == 'body unread at decision' and decision['proposed_at'] == 2791229
    assert decision['start'] > decision['deadline']
    assert '[p4 link] Refused deadline: word at 58.151' in late_log
    assert not any(e[2] == 2791229 for e in late['emissions'])
    assert not any(r['kind'] == 'long' and 'status' in r
                   and abs(r['onset_sample']-2628029) < FS//10
                   for r in late['registrations'])
    # Design :125-126 restores the later support needed by unresolved SF16
    # starts; :172 gives the first timely valid repeat its own onset/deadline,
    # rather than borrowing the expired copy's old raster. Pin that copy and
    # its exact source identity, not an arbitrary later successful frame.
    repeat = next(r for r in late['registrations'] if r['kind'] == 'long'
                  and not r['provisional'] and 'data' in r
                  and r['onset_sample'] > 2628029+FS//10)
    assert repeat['onset_sample'] == 2807941
    assert repeat['speedlevel'] == '3' and repeat['status'] == 0x61
    assert hashlib.sha256(bytes.fromhex(repeat['data'])).hexdigest() == (
        'c5c6932c2dc89ccc3a6493df9e55dd2800321b6e7818faa5a25215f97bdf92c2')
    due = repeat['onset_sample']+round(3.4*FS)
    fresh = next(r for r in late['timing_trace'] if r['stage'] == 'decision' and r['due'] == due)
    assert fresh['reason'] == 'proposal' and fresh['proposed_at'] == due
    assert repeat['received_at_sample'] == fresh['start'] <= fresh['deadline']
    answer, = [e for e in late['emissions'] if e[2] == due]
    # The v13/B at 53.501 keeps v13/A's V27 (row 35b), and the unread copy
    # leaves the register there, so the decoded repeat draws X27.
    _check_saved_result(answer, ['word', 'X27', 2971141, 0, '',
        '65ec8dcda8ce7f28eb29896977ad16ea1381d91d0ed85e65230affa7c6bff469'])
    assert not any(e[2] == 2791229+180000 for e in late['emissions'])
    charged = [r for r in late['ledger'] if r['stage']=='read_window' and r['end']-r['start']==5760]
    assert len(charged) == 1
    matching = next(r for r in late['timing_trace'] if r['stage']=='read_window'
                    and r['start']==charged[0]['start'] and r['end']==charged[0]['end'])
    assert matching['support_start'] == matching['support_end'] == charged[0]['support']
    assert all(a['end']==b['start'] for a,b in zip(late['timing_trace'],late['timing_trace'][1:]))


def test_reader_diagnostic_expansion_only_at_miss_log(monkeypatch, capsys):
    from hfmodem.shrike import onair
    from hfmodem.shrike.p4receiver import P4Receiver
    from hfmodem.shrike.p4turn import P4Turn
    import inspect
    import sys
    from types import CodeType

    expand, miss = onair._p4_reader_results, onair._p4_reader_miss
    run_link = inspect.unwrap(onair._run_p4_link)
    run_code = run_link.__code__
    nested = {code.co_name: code for code in run_code.co_consts
              if isinstance(code, CodeType)}
    # Exact nested code identities exclude unrelated functions named feed/read.
    hot_codes = {nested['feed'], nested['read']}
    lines, first_line = inspect.getsourcelines(run_link)
    cost_start, = [first_line+i for i, line in enumerate(lines)
                   if 'before_read = time.perf_counter()' in line]
    cost_end, = [first_line+i for i, line in enumerate(lines)
                 if 'read_cost = round((time.perf_counter()-before_read)*FS)' in line]

    for traced in (False, True):
        expansions, misses, successful = [], [], []
        coverage = dict(read_partial=0, read_window=0, decide=0, feed=0, read=0)
        depth = 0
        cycle_expansions = 0

        def guarded(name, call):
            def invoke(*a, **kw):
                nonlocal depth
                coverage[name] += 1
                before = len(expansions)
                depth += 1
                try:
                    return call(*a, **kw)
                finally:
                    depth -= 1
                    assert len(expansions) == before
            return invoke

        def profiled(frame, event, arg):
            nonlocal depth, cycle_expansions
            code = frame.f_code
            if code in hot_codes:
                if event == 'call':
                    coverage[code.co_name] += 1
                    depth += 1
                elif event == 'return':
                    depth -= 1
            if code is nested['over'] and event == 'call':
                if frame.f_locals['receiver'].silent_cycles == 0:
                    assert len(expansions) == cycle_expansions
                    successful.append(frame.f_locals['onset'])
                cycle_expansions = len(expansions)

        def expanded(calls):
            assert depth == 0
            frame = sys._getframe(1)
            driver = None
            while frame is not None:
                assert frame.f_code not in hot_codes
                if frame.f_code is run_code:
                    driver = frame
                    assert not cost_start <= frame.f_lineno <= cost_end
                frame = frame.f_back
            assert driver is not None
            assert len(expansions) == len(misses)
            rows = expand(calls)
            expansions.append(rows)
            return rows

        def missed(onset, silence, expectation, rows, coherence):
            assert not silence.startswith('0/') and depth == 0
            assert len(expansions) == len(misses)+1 and rows is expansions[-1]
            text = miss(onset, silence, expectation, rows, coherence)
            misses.append(text)
            return text

        def finished(self, *a, **kw):
            before = len(expansions)
            silent = finish(self, *a, **kw)
            if not silent:
                assert len(expansions) == before
            return silent

        finish = P4Receiver.finish_cycle
        previous_profile = sys.getprofile()
        with monkeypatch.context() as local:
            for name in ('read_partial', 'read_window'):
                local.setattr(P4Receiver, name, guarded(name, getattr(P4Receiver, name)))
            local.setattr(P4Turn, 'decide', guarded('decide', P4Turn.decide))
            local.setattr(P4Receiver, 'finish_cycle', finished)
            local.setattr(onair, '_p4_reader_results', expanded)
            local.setattr(onair, '_p4_reader_miss', missed)
            sys.setprofile(profiled)
            try:
                portable_replay('1001-1059', timing_trace=traced)
            finally:
                sys.setprofile(previous_profile)
        log = capsys.readouterr().out
        printed = [line for line in log.splitlines() if '[p4 link] no live packet at ' in line]
        assert printed == misses
        assert len(expansions) == len(misses) > 0
        assert successful and depth == 0 and all(coverage.values())


@pytest.fixture
def declared_time(monkeypatch):
    """An acquisition replay charges its stages itself: what the host computer
    does meanwhile is no part of it."""
    import time
    from hfmodem.shrike import p4receiver
    monkeypatch.setattr(p4receiver, 'monotonic', time.thread_time)


@pytest.mark.parametrize('arm,begin,end,cfo', [
    ('1001-1009',44,49,.9), ('1001-1027',44,49,.32),
    ('1001-1059',110,115,.93)])
def test_scan_duration_and_reuse(arm, begin, end, cfo, monkeypatch, declared_time):
    from hfmodem.shrike import p4oracle
    calls = []
    scan = p4oracle.word_scan
    def counted(audio, fs, *args, **kw):
        calls.append((len(audio), kw['origin'], kw['gaps']))
        return scan(audio, fs, *args, **kw)
    monkeypatch.setattr(p4oracle, 'word_scan', counted)
    rx, clocks = replay.acquisition_replay(arm, begin*FS, end*FS, cfo=cfo, cycle_s=3.75,
        charges={'read_window': round(.120*FS), 'scan_idle':round(.080*FS)})
    assert len(calls)>=3 and all(n == 60000 for n, _, _ in calls)
    assert all(b[1]-a[1] == 19200 for a,b in zip(calls,calls[1:]))
    assert 60000-19200 == 40800
    assert all(e['next_event']-e['wall_start'] >= round(.080*FS)
               for e in rx.live_events if e['event']=='word scan')
    assert not [e for e in rx.live_events if e['event']=='acquisition coverage lost']
    before = len(calls)
    tape = replay.Tape(arm)
    for _ in range(3):
        rx.read_window(tape.audio[begin*FS:end*FS],begin*FS,whole=True)
        rx.scan_idle(now=clocks.wall,next_event=clocks.wall+FS)
    assert len(calls)==before
    assert clocks.sample==end*FS and clocks.wall>=clocks.sample


@pytest.mark.parametrize('candidate',[False,True])
@pytest.mark.parametrize('arm,first', [('0929-1857',26.594),
    ('0929-2034',40.345),('0929-2253',24.100)])
def test_scan_actual_off_raster_words(arm, first, candidate, declared_time):
    from hfmodem.shrike.p4receiver import Registered
    begin,end = round((first-.9)*FS),round((first+13.6)*FS)
    legacy,_ = replay.acquisition_replay(arm,begin,end,scan='legacy')
    baseline = [(o.word,o.stream_sample) for o in legacy.observations
                if o.word=='V27' and not o.provisional and not o.weak]
    assert len(baseline)>=10
    prefix=None
    if candidate:
        qrm=replay.Tape('0927-1553').audio
        size=round(1.35*FS)
        prefix=next(qrm[a:a+size] for a in range(0,len(qrm)-size,FS//4)
                    if replay.open_prefix(qrm[a:a+size],FS//2,size))
    rx,_ = replay.acquisition_replay(arm,begin,end,pending_prefix=prefix)
    assert not [r for r in rx.registrations if r.observation.provisional
                and r.observation.kind.value=='normal' and r.outcome != Registered.EXPIRED]
    words=[(o.word,o.stream_sample) for o in rx.observations
           if o.word=='V27' and not o.provisional and not o.weak]
    assert all(any(w==v and abs(at-s)<=round(.005*FS) for v,s in words) for w,at in baseline)
    assert not [e for e in rx.live_events if e['event']=='acquisition coverage lost']


def test_scan_edge_horizon_generations_and_masks(monkeypatch):
    import numpy as np
    from hfmodem.shrike import p4oracle
    from hfmodem.shrike.p4receiver import P4Receiver
    from hfmodem.shrike.p4observation import Kind, Observation
    rx=P4Receiver(FS,admitted=True,scan='incremental')
    at=round(.9*FS)
    calls=[]
    def scan(audio,fs,cfo,**kw):
        calls.append((kw['origin'],len(audio),cfo,kw['gaps']))
        return [Observation(Kind.WORD,fs,kw['origin'],at-kw['origin'],at,
                            .240,0.,.9,word='Y27',score=.99)]
    monkeypatch.setattr(p4oracle,'word_scan',scan)
    monkeypatch.setattr(p4oracle,'_extent',lambda *a,**kw:.244)
    rx.read_window(np.zeros(60000),0)
    assert not rx.scan_idle(now=60000,next_event=63839)
    rx._scan_upper_s=.080001
    assert not rx.scan_idle(now=60000,next_event=63840)
    assert not calls  # measured allowance cannot round down to available slack
    rx._scan_upper_s=.080
    assert not rx.scan_idle(now=60000,next_event=64800,critical=True)
    assert not rx.scan_idle(now=60000,next_event=64800)
    assert len(calls)==1 and rx._scan_pending and not rx.observations
    rx.read_window(np.zeros(90000),0)
    regs=rx.scan_idle(now=90000,next_event=94800)
    assert len(regs)==1 and regs[0].observation.extent_s==.244
    assert len(rx.observations)==1
    # Edge resolution reacquired the clock. Re-arm fallback explicitly for
    # the independent carrier-generation and same-support checks below.
    rx.clock.misses=3
    rx.cfo_hz=3.
    rx.read_window(np.zeros(90000),0)
    rx.scan_idle(now=90000,next_event=94800)
    assert calls[-1][0]==19200 and calls[-1][2]==3.
    before=len(calls)
    rx.read_window(np.zeros(90000),0)
    rx.scan_idle(now=90000,next_event=94800)
    assert len(calls)==before  # unchanged support cannot repeat a complete block
    rx.new_call()
    assert rx._scan_cursor is None and not rx._scan_pending
    rx.note_gap(at,at+100)
    rx.read_window(np.zeros(90000),0)
    assert not rx.scan_idle(now=90000,next_event=94800)
    assert calls[-1][3] and not rx.observations


class ScanHost:
    """A receiver whose scans take the processor and wall time given here."""

    def __init__(self, monkeypatch, *, waits, cost_s=.02, hits=()):
        from hfmodem.shrike import p4oracle, p4receiver
        self.wall = self.cpu = 0.
        self.ran, self.late = [], 0
        waits = iter(waits)

        def scan(audio, fs, *a, **kw):
            self.cpu += cost_s
            self.wall += cost_s+next(waits, 0.)
            self.ran.append(kw['origin'])
            return list(hits) if len(self.ran) == 1 else []
        monkeypatch.setattr(p4oracle, 'word_scan', scan)
        monkeypatch.setattr(p4receiver, 'monotonic', lambda: self.wall)
        monkeypatch.setattr(p4receiver, 'thread_time', lambda: self.cpu)
        self.rx = p4receiver.P4Receiver(FS, admitted=True, scan='incremental')

    def run(self, seconds, slack_s):
        """Idle dispatches as audio arrives, each up to its next event."""
        step = FS//4
        for stop in range(step, round(seconds*FS)+1, step):
            self.rx.read_window(np.zeros(min(stop, 6*FS)), max(0, stop-6*FS))
            self.wall = max(self.wall, stop/FS)
            due = self.wall+slack_s
            self.rx.scan_idle(now=round(self.wall*FS), next_event=round(due*FS))
            self.late += self.wall > due+1e-6
        return [e for e in self.rx.live_events if e['event'] == 'acquisition coverage lost']


@pytest.mark.parametrize('pause_s', [.3, 1.])
def test_scan_resumes_after_a_pause_without_losing_audio(monkeypatch, pause_s):
    host = ScanHost(monkeypatch, waits=[0., pause_s])
    assert host.run(30, .25) == []
    assert host.late == 1
    assert host.ran == list(range(0, 19200*len(host.ran), 19200))
    assert host.ran[-1] > 27*FS


def test_scan_leaves_short_slots_alone_while_the_computer_stalls(monkeypatch):
    host = ScanHost(monkeypatch, waits=[.2]*1000)
    host.run(30, .1)
    # The first is unforeseen; it is asked again only once the wait has faded.
    assert 2 <= len(host.ran) <= 7 and host.late == len(host.ran)
    resumed = ScanHost(monkeypatch, waits=[.2]*2)
    resumed.run(30, .1)
    assert resumed.late == 2 and len(resumed.ran) > 30


def test_a_late_scan_leaves_its_words_for_the_next_dispatch(monkeypatch):
    from hfmodem.shrike import p4oracle
    from hfmodem.shrike.p4observation import Kind, Observation
    word = Observation(Kind.WORD, FS, 0, 4800, 4800, .240, 0., .9, word='Z27', score=.99)
    host = ScanHost(monkeypatch, waits=[.4], hits=[word])
    monkeypatch.setattr(p4oracle, '_extent', lambda *a, **kw: .244)
    rx = host.rx
    rx.read_window(np.zeros(2*FS), 0)
    assert rx.scan_idle(now=2*FS, next_event=2*FS+FS//4) == []
    assert rx._scan_pending and not rx.observations
    rx.scan_idle(now=8*FS, next_event=8*FS+FS//4)
    assert [o.word for o in rx.observations] == ['Z27'] and not rx._scan_pending


def test_scan_overrun_reports_exact_interval(monkeypatch):
    import numpy as np
    from hfmodem.shrike import p4oracle
    from hfmodem.shrike.p4receiver import P4Receiver
    monkeypatch.setattr(p4oracle,'word_scan',lambda *a,**kw:[])
    rx=P4Receiver(FS,admitted=True,scan='incremental')
    rx.read_window(np.zeros(FS),0)
    rx.read_window(np.zeros(7*FS),0)
    loss=[e for e in rx.live_events if e['event']=='acquisition coverage lost']
    assert loss==[dict(event='acquisition coverage lost',begin=0,end=FS)]
    assert len(rx._scan_audio)==6*FS
    rx.new_call()
    rx.read_window(np.zeros(FS),0)
    rx.read_window(np.zeros(FS),600*FS)
    assert len(rx._scan_audio)==6*FS and rx._scan_origin==595*FS
    loss=[e for e in rx.live_events if e['event']=='acquisition coverage lost']
    assert loss==[dict(event='acquisition coverage lost',begin=0,end=595*FS)]
    rx.new_call()
    rx.read_window(np.zeros(FS),0)
    rx.read_window(np.zeros(FS),2*FS)
    rx.scan_idle(now=3*FS,next_event=4*FS)
    assert rx._scan_cursor==19200  # a narrower new crop cannot discard queued audio
    assert rx.scan=='incremental'
    with pytest.raises(ValueError):
        P4Receiver(scan='surprise')


@pytest.mark.parametrize('onset', [.390,.400,.410,.790,.800,.810,.990])
def test_scan_boundary_words_are_physical_hits(onset, declared_time):
    import numpy as np
    from hfmodem.shrike.p4receiver import P4Receiver
    # In-memory placement of the recorded 2253 V27, crossing the .400 grid
    # and the first crop edge. This tests acquisition, not injected results.
    tape=replay.Tape('0929-2253')
    source_start=round(24.020*FS)
    piece=tape.audio[source_start:round(24.420*FS)]
    audio=np.zeros(3*FS,np.float32)
    start=round((onset-.080)*FS)
    audio[start:start+len(piece)]=piece
    rx=P4Receiver(FS,admitted=True,cfo_hz=1.,scan='incremental')
    clocks=replay.ChargedClock()
    for stop in range(FS//4,len(audio)+1,FS//4):
        clocks.deliver(stop,stop)
        rx.read_window(audio[:stop],0)
        with clocks.stage('scan_idle',3840):
            rx.scan_idle(now=clocks.wall,next_event=clocks.wall+FS//4)
    words=[o for o in rx.observations if o.word=='V27' and not o.weak]
    assert len(words)==1
    assert abs(words[0].stream_sample-round(onset*FS))<round(.005*FS)
    assert not [e for e in rx.live_events if e['event']=='acquisition coverage lost']


def test_scan_placed_alias_outcomes_are_unchanged(monkeypatch):
    from hfmodem.tests.shrike import test_p4_cfo_alias_0930 as alias
    from hfmodem.shrike.p4receiver import P4Receiver
    audio=[replay.Tape(arm).audio for arm in ('0930-2153','0930-2221')]
    monkeypatch.setattr(alias,'P4Receiver',lambda *a,**kw:P4Receiver(*a,**kw,scan='incremental'))
    alias.test_2153_carrier_step_registers_u27(audio)
    alias.test_2153_step_from_a_calibrated_body_carrier(audio)
    alias.test_2221_existing_alias_recovers_without_extra_trellis(audio,monkeypatch)


def test_scan_periodic_energy_does_not_suppress_acquisition(monkeypatch):
    import numpy as np
    from hfmodem.shrike import p4oracle
    from hfmodem.shrike.p4observation import Observation,Kind
    from hfmodem.shrike.p4receiver import P4Receiver,Clock,Expect
    # State-only pending classification, nominated by an actual 1553 prefix.
    # Candidate ownership/CRC transitions belong to unit 4, not this test.
    tape=replay.Tape('0927-1553')
    prefixes=[tape.audio[a:a+round(1.35*FS)]
              for a in range(0,len(tape.audio)-round(1.35*FS),FS//4)]
    prefix=next(p for p in prefixes if replay.open_prefix(p,FS//2,len(p)))
    rx=P4Receiver(FS,admitted=True,cfo_hz=1.,scan='incremental')
    rx.clock=Clock(Expect.PACKET,0,.330,1.25,1.)
    monkeypatch.setattr(rx,'_word',lambda *a,**kw:None)
    monkeypatch.setattr(rx,'_packet',lambda *a,**kw:None)
    monkeypatch.setattr(rx,'_classification',lambda at:Observation(
        Kind.NORMAL,FS,0,at,at,.85,0.,0.,provisional=True))
    calls=[]
    monkeypatch.setattr(p4oracle,'word_scan',lambda *a,**kw:calls.append(kw['origin']) or [])
    audio=np.tile(prefix,5)
    for k in range(3):
        end=round((k*1.25+.85)*FS)
        rx.read_window(audio[:end],0,whole=True)
        rx.new_cycle()
    assert rx.clock.misses==0 and rx._scan_eligible
    rx.scan_idle(now=end,next_event=end+FS//4)
    assert calls==[0]
    assert not rx.registrations


@pytest.mark.parametrize('packet', [False, True])
@pytest.mark.parametrize('pending', [False, True])
def test_scan_disarms_after_successful_placement(monkeypatch, packet, pending):
    import numpy as np
    from hfmodem.shrike import p4oracle
    from hfmodem.shrike.p4observation import Observation, Kind
    from hfmodem.shrike.p4receiver import P4Receiver, Clock, Expect
    rx = P4Receiver(FS, admitted=True, cfo_hz=0., scan='incremental')
    rx.clock = Clock(Expect.PACKET if packet else Expect.WORD, 0, .935, 1.25, 0., misses=3)
    monkeypatch.setattr(rx, '_word', lambda *a, **kw: None)
    monkeypatch.setattr(rx, '_packet', lambda *a, **kw: None)
    edge = Observation(Kind.WORD, FS, 0, round(.9*FS), round(.9*FS),
                       .240, 0., .9, word='Y27', score=.99)
    calls = []
    def scan(*args, **kw):
        calls.append(kw['origin'])
        return [edge] if pending else []
    monkeypatch.setattr(p4oracle, 'word_scan', scan)
    monkeypatch.setattr(p4oracle, '_extent', lambda *a, **kw: .244)
    rx.read_window(np.zeros(60000), 0, whole=True)
    rx.scan_idle(now=60000, next_event=72000)
    assert calls == [0] and rx._scan_eligible
    assert bool(rx._scan_pending) == pending

    # Placement must clear both the fallback misses and the armed flag in
    # this same read, even when a carrier refinement requests a recent rescan.
    rx.clock.next_due = 60000
    placed = Observation(Kind.SHORT if packet else Kind.WORD, FS, 0, 60000,
                         60000, .240, 3., .9, placed=True,
                         word=None if packet else 'V27', score=.99)
    monkeypatch.setattr(rx, '_packet' if packet else '_word', lambda *a, **kw: placed)
    rx.read_window(np.zeros(120000), 0, whole=True)
    assert rx.clock.misses == rx._scan_misses == 0
    assert not rx._scan_eligible
    rx.read_window(np.zeros(120000), 0, whole=True)
    assert rx._scan_rescan == 0
    cursor = rx._scan_cursor
    result = rx.scan_idle(now=120000, next_event=132000)
    assert calls == [0] and rx._scan_cursor == cursor
    assert not rx._scan_pending
    assert [r.observation.word for r in result] == (['Y27'] if pending else [])
    # While placed reception continues, unscanned older support is no longer
    # acquisition work. Aging it out must not report a coverage overrun.
    for end in (8*FS, 12*FS):
        rx.read_window(np.zeros(6*FS), end-6*FS, whole=True)
        rx.scan_idle(now=end, next_event=end+FS//4)
    assert calls == [0]
    assert not [e for e in rx.live_events if e['event'] == 'acquisition coverage lost']


def test_scan_0121_free_carrier_alias_matches_legacy(declared_time):
    begin,end=round(13.851*FS),round(20.251*FS)
    old,_=replay.acquisition_replay('0929-0121',begin,end,scan='legacy',cfo=115.6)
    rx,_=replay.acquisition_replay('0929-0121',begin,end,cfo=115.6)
    baseline=[o for o in old.observations if o.word=='T27' and not o.weak]
    words=[o for o in rx.observations if o.word=='T27' and not o.weak]
    assert len(baseline)>=4 and len(words)>=4
    assert all(any(abs(o.stream_sample-b.stream_sample)<=48 for o in words) for b in baseline)
    assert all(3 < o.cfo_hz < 4 for o in words)
    assert not [e for e in rx.live_events if e['event']=='acquisition coverage lost']


@pytest.mark.parametrize('arm',['0930-0117','0930-0127','0930-0210','0930-0352'])
def test_scan_driver_working_arms(arm):
    baseline=portable_baseline_result(portable_replay(arm))
    result=portable_replay(arm,scan='incremental',timing_trace=True,
                         charges={'scan_idle':3840})
    current=portable_baseline_result(result)
    # Diagnostic rows change with acquisition; protocol outputs remain exact.
    for key in ('emissions','delivered','reason','unread','deferred'):
        assert current[key]==baseline[key]
    assert not [e for e in result['scan_coverage'] if e['event']=='acquisition coverage lost']
    trace=result['timing_trace']
    assert all(b['start']>=a['end'] for a,b in zip(trace,trace[1:]))
    assert all(e['wall_start']+3840<=e['next_event'] for e in result['scan_coverage']
               if e['event']=='word scan')


def test_scan_unknown_driver_option_fails_before_session():
    import numpy as np
    from hfmodem.shrike import onair
    from hfmodem.tests.shrike.test_p4_link_0927 import Stream,Tx
    live=Stream(np.zeros(FS,np.float32))
    tx=Tx(live)
    session_rx=tx.sessrx
    tx.p4_link_options.p4_rx_scan='unknown'
    with pytest.raises(ValueError,match='scan mode'):
        onair._run_p4_link(tx,live,onair._MasterGrid(0,60000,0,
            packet_n=36000,cs_n=12000,d_max_n=4800))
    assert tx.sessrx is session_rx and live.pos==0


@pytest.mark.parametrize('delayed_work', ['normal_decode', 'long_read'])
def test_declared_replay_ignores_host_delay_with_exact_ledger(delayed_work, monkeypatch, capsys):
    """Host scheduling cannot spend undeclared samples in a virtual replay."""
    import time
    from hfmodem.shrike.p4hold import BreakinHold
    from hfmodem.shrike.p4receiver import P4Receiver
    original_clock = time.monotonic
    plain = portable_replay('1001-1009')
    delays = []
    if delayed_work == 'normal_decode':
        original = BreakinHold._decode_normal
        def decode(self, scores, *, iterations):
            result = original(self, scores, iterations=iterations)
            time.sleep(.025)
            delays.append(.025)
            return result
        monkeypatch.setattr(BreakinHold, '_decode_normal', decode)
    else:
        original = P4Receiver.read_window
        def read(self, audio, origin, **kw):
            result = original(self, audio, origin, **kw)
            if origin+len(audio) == 2486621:
                # Design :125-126 replaces the old optional 2487341 horizon
                # with 373-symbol support at 2487553. Host scheduling cannot
                # remove that extra capture/read from a declared-cost replay.
                time.sleep(.040)
                delays.append(.040)
            return result
        monkeypatch.setattr(P4Receiver, 'read_window', read)
    traced = portable_replay('1001-1009', timing_trace=True)
    rows = traced.pop('timing_trace')
    assert delays and rows
    assert portable_baseline_result(traced) == portable_baseline_result(plain)
    assert traced['ledger'] == plain['ledger']  # retain every call, including zero cost
    assert any(r.get('support') == 2487553 and r['stage'] == 'capture'
               for r in plain['ledger'])
    assert any(r.get('support') == 2487553 and r['stage'] == 'read_window'
               for r in plain['ledger'])
    assert time.monotonic is original_clock
    capsys.readouterr()


def test_declared_long_read_cost_controls_reread_and_exact_trace(capsys):
    """The same work becomes authoritative when declared in sample ticks."""
    def cost(audio, origin, **kw):
        return 1920 if origin+len(audio) == 2486621 else 0
    plain = portable_replay('1001-1009', charges={'read_window': cost})
    traced = portable_replay('1001-1009', charges={'read_window': cost}, timing_trace=True)
    rows = traced.pop('timing_trace')
    assert portable_baseline_result(traced) == portable_baseline_result(plain)
    charged = [r for r in plain['ledger'] if r['stage'] == 'read_window'
               and r['end']-r['start'] == 1920]
    assert len(charged) == 1
    assert charged[0]['support'] == 2486621
    assert charged[0]['start'] == 2486621 and charged[0]['end'] == 2488541
    # The same 40 ms becomes real admission cost when declared. It must
    # suppress the new full-support request as well as its reader, while the
    # exact first-read charge and disjoint trace remain authoritative.
    assert not any(r.get('support') == 2487553
                   and r['stage'] in ('capture', 'read_window')
                   for r in plain['ledger'])
    assert all(a['end'] == b['start'] for a,b in zip(rows,rows[1:]))
    assert rows[-1]['end'] == traced['wall']
    capsys.readouterr()


def test_declared_clock_keeps_deadlines_and_restores_all_bindings_on_failure():
    import time
    from hfmodem.shrike import p4hold, p4longnative, p4receiver, p4shortlevels, p4turn
    clock = replay.ChargedClock(wall=48000)
    original = (time.monotonic, time.perf_counter, p4hold.monotonic,
                p4receiver.monotonic, p4shortlevels.ShortDecode.__init__,
                p4turn.P4Turn.__init__, p4longnative.backend)
    with pytest.raises(RuntimeError, match='replay failed'):
        with replay.declared_time(clock):
            assert p4longnative.backend is None
            hold = p4hold.BreakinHold(FS)
            decoder = p4shortlevels.ShortDecode([], costs={}, events=[], at=0,
                                               status_ok=lambda frame: True)
            assert hold.now() == decoder.now() == time.monotonic() == 1.
            deadline = time.monotonic()+.020
            clock.charge('declared decode', 1440)
            assert hold.now() == decoder.now() == 1.030
            assert time.monotonic() > deadline
            raise RuntimeError('replay failed')
    assert (time.monotonic, time.perf_counter, p4hold.monotonic,
            p4receiver.monotonic, p4shortlevels.ShortDecode.__init__,
            p4turn.P4Turn.__init__, p4longnative.backend) == original


@pytest.mark.parametrize('arm,expected_end,keyed_at', [
    ('0930-0117', 1195784, 1112024),
    ('0930-0127', 1255702, 1171942),
    # The repeat 0210 once broke in on is acked again (WS8EOC 04:48Z); its one
    # break-in keys a slot later and reads on a first break-in's schedule.
    ('0930-0210', 1286591, 1231871),
    ('0930-0352', 1435765, 1352005),
])
def test_legacy_breakin_keeps_its_original_read_schedule(monkeypatch, arm, expected_end, keyed_at):
    from hfmodem.shrike import p4turn
    keyed, take = p4turn.P4Turn.keyed, replay.Capture.take_until
    owner, captures = [], []
    def key(self, *args, **kwargs):
        result = keyed(self, *args, **kwargs)
        owner[:] = [self]
        return result
    def capture(self, end):
        if end == expected_end and owner:
            m = owner[0]
            captures.append((m.state, m.last.state, m.last.stream_sample))
        return take(self, end)
    monkeypatch.setattr(p4turn.P4Turn, 'keyed', key)
    monkeypatch.setattr(replay.Capture, 'take_until', capture)
    portable_replay(arm)
    assert (p4turn.State.IRS_BREAKIN, p4turn.State.IRS_BREAKIN, keyed_at) in captures


def test_waveform_reference_rejects_changed_block():
    # WHY: shared 1e-9 policy clears libm/SIMD last bits and detects signal changes.
    import numpy as np
    from hfmodem.shrike import p4robusttx
    wave = p4robusttx.robust_word('X27').copy()
    reference = fingerprint(wave)
    start = max(0, int(np.argmax(np.abs(wave))) - 24)
    wave[start:start + 48] *= 1.001
    with pytest.raises(AssertionError):
        assert_fingerprint(wave, reference)
