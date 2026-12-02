# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The whole pipeline on rendered audio: transmit under a source bank,
``observe``, ``scan``, ``recover``, then link two ends that were given only the
recovered bank. The source bank's tables are compared only after that."""
import json

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.kestrel import banks
from hfmodem.kestrel.arq import phy
from hfmodem.kestrel.banks import observe, recover as r, scan
from hfmodem.kestrel.banks.bank import CQ_SLOT
from hfmodem.kestrel.vara import vara_arq as arq, vara_frames as vf, vara_mfsk as mk
from .bank_link import IMPLEMENTED, receive, render
from .helpers import IO, equal
from .strict import strict_sources

CALLS = ('W1AW', 'K0SI')


def source_bank(revision, heads=None, *, whitener=banks.bank.WHITENER_SEED, control_offset=0):
    """A bank drawn by the VB6 generator from the given chain heads, its cq
    record ``22315`` draws past the end of the BW500 chain, and its phase rows
    drawn whole."""
    generator = {k: v for k, v in banks.BUILTIN.generator.items() if k not in ('row_add', 'known')}
    if heads is not None:
        end = r.forward_chain(500, heads[500])['records'][-1]['end_state']
        generator.update(heads={str(bw): head for bw, head in heads.items()},
                         segments=[dict(part='cq', state=r.jump(end, 22315))])
    return banks.Bank.from_generator(revision, 'vb6-rnd', generator, whitener=whitener,
                                     control_offset=control_offset)


def write_audio(path, audio, rng):
    audio = np.r_[np.zeros(24000), audio, np.zeros(48000)]
    audio += rng.normal(0, .001, len(audio))
    wavfile.write(path, 48000, np.rint(np.clip(audio, -1, 1) * 32767).astype('<i2'))
    return path


def evidence(tmp_path, tx):
    rng = np.random.default_rng(1111)
    recordings, handshakes = [], []
    with banks.using(tx), strict_sources():
        # This bank carries no CQ or beacon header, so none is keyed.
        for index, call in enumerate(CALLS):
            for bw, level in ((500, 1), (500, 2), (500, 3), (2300, 1)):
                _, audio = render(bw, level, seed=index)
                path = write_audio(tmp_path / f'{bw}-{call}-{level}.wav', audio, rng)
                recordings.append((path, bw, bw, level - 1, call))
        # The offset is accepted only once a frame after two families and two
        # stations agree is predicted by it: three keyed bursts.
        for name, call, kind in (('cr-a', 'W1AW', vf.connect_request('2300')),
                                 ('response', 'K0SI', vf.connect_response('2300')),
                                 ('cr-b', 'K0SI', vf.connect_request('2300'))):
            handshakes.append((write_audio(tmp_path / f'key-{name}.wav', mk.synth_burst(call, kind), rng), call))

    observations, scans = [], []
    for path, bw, observed_bw, rec, call in recordings:
        audio = observe._read_audio(path, start=0, stop=observe._recording_info(path)[1])
        rows = []
        for start, stop, items in observe._frames(audio, bw, 5.0):
            for item in items:
                item['source'] = dict(path=str(path), start=start, stop=stop, rate=48000,
                                      remote=call, origin='synthetic-rx')
                rows.append(item)
        assert [(row['bw'], row['record']) for row in rows if row['kind'] == 'index'] == [(observed_bw, rec)]
        observations.extend(rows)
    for path, call in handshakes:
        rows = scan.scan([path], CALLS, bws=('2300',))
        assert len([row for row in rows if row['family'] == 'handshake']) == 1
        for row in rows:
            # The built-in tables cannot read a call keyed under another bank;
            # the receiving station's log names whom each burst addressed.
            row['remote'] = row['call'] = call
            # The capture's configured bandwidth is known even for an unkeyed call.
            row['bw'] = '2300'
        scans.extend(rows)
    obs, scanned = tmp_path / 'observations.jsonl', tmp_path / 'scan.jsonl'
    for path, rows in ((obs, observations), (scanned, scans)):
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return obs, scanned


def recovered(tmp_path, tx):
    obs, scanned = evidence(tmp_path, tx)
    out = tmp_path / 'recovered'
    result = r.fast([obs], [scanned], out=out)
    proof = json.loads((tmp_path / 'recovered.evidence.json').read_text())
    assert result['written'], (proof.get('reason'), proof.get('control'))
    return banks.load(out), proof


def links_and_refuses(tx, rx):
    covered = [(bw, slot) for bw, slot in IMPLEMENTED
               if (bw, slot) != (500, CQ_SLOT) and rx.records[bw][slot] is not None]
    assert {(500, 0), (500, 1), (500, 2), (2300, 0)} <= set(covered) and not rx.cq_readings
    for bw, slot in covered:
        with banks.using(tx), strict_sources():
            frame, audio = render(bw, slot + 1)
        with banks.using(rx), strict_sources():
            assert receive(audio, bw, slot + 1) == (frame,), (bw, slot)
    with banks.using(rx), strict_sources():
        for bw, slot in IMPLEMENTED:
            if (bw, slot) == (500, CQ_SLOT) or rx.records[bw][slot] is not None:
                continue
            with pytest.raises(ValueError, match=rf'{bw}/r{slot:02}.*absent'):
                rx.record(bw, slot)
            with pytest.raises(ValueError, match='TABLE_COVERAGE TX'):
                if slot < 4:
                    phy.render(b'', 0x82, str(bw), phy.level_key(bw, slot + 1))
                else:
                    phy.render_level([], str(bw), slot + 1, None)
            assert phy.decode_level(np.empty(0), str(bw), slot + 1) is None
        with pytest.raises(ValueError, match='header cq: not known under this bank'):
            render(500, CQ_SLOT + 1)
        # Index-only evidence cannot authorize BW500's PSK link setup.
        assert rx.records[500][3] is None
        io = IO()
        assert not arq.VaraStationHandshake(['W9SSJ'], io, bw='500').originate('W1AW')
        assert not io.keys and not io.sent


def same_tables(tx, rx):
    for bw, slot in IMPLEMENTED:
        if (bw, slot) != (500, CQ_SLOT) and rx.records[bw][slot] is not None:
            equal(rx.record(bw, slot), tx.record(bw, slot))
    for name in ('ofdm', 'psk'):
        known = getattr(rx, f'{name}_res') == 128
        for a, b, mask in zip(getattr(rx, f'{name}_phase'), getattr(tx, f'{name}_phase'), known):
            if mask.any():
                assert len(set((a[mask].astype(int) - b[mask]) % 128)) == 1
    assert rx.control_offset == tx.control_offset
    assert rx.whitener_state == tx.whitener_state


@pytest.mark.slow
def test_recovered_bank_links_where_it_covers_and_refuses_elsewhere(tmp_path):
    head, wide = r.randomize_state(62), r.randomize_state(81)
    tx = source_bank('source', {500: head, 2300: wide, 2750: wide},
                     whitener=r.randomize_state(71), control_offset=1901)
    rx, proof = recovered(tmp_path, tx)
    links_and_refuses(tx, rx)
    same_tables(tx, rx)
    assert proof['chain']['cq']['status'] == 'unconfirmed'
    assert proof['control']['prediction'] is not None
    for bw in ('500', '2300'):
        assert proof['chain']['bandwidths'][bw]['status'] == 'assumed'
        assert len(proof['chain']['bandwidths'][bw]['classes']) == 1


@pytest.mark.slow
def test_the_built_in_heads_are_recovered_blind(tmp_path):
    tx = source_bank('built-in heads')
    rx, proof = recovered(tmp_path, tx)
    links_and_refuses(tx, rx)
    same_tables(tx, rx)
    assert proof['control']['D'] == 0
