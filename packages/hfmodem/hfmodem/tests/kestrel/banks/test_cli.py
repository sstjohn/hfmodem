# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""``console vara tables``: each verb on synthetic recordings and banks in a
temporary directory, and what each refuses."""
import json

import numpy as np
import pytest

from hfmodem.kestrel import banks
from hfmodem.kestrel.banks import cli, fit, recover
from hfmodem.kestrel.vara import vara_frames as vf, vara_mfsk as mk
from . import synthetic
from .bank_link import render
from .helpers import copy
from .test_end_to_end import evidence, source_bank, write_audio

RECEIVER = json.dumps(dict(receiver='synthetic', utc_start='2026-11-01T00:00:00Z'))


def run(capsys, *argv):
    code = cli.main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def received(path, audio, seed=0):
    write_audio(path, audio, np.random.default_rng(seed))
    path.with_suffix('.json').write_text(RECEIVER)
    return path


@pytest.fixture
def bank_dir(tmp_path):
    return banks.write(synthetic.bank(), tmp_path / 'bank')


def test_help_is_one_line_per_verb_and_option(capsys):
    with pytest.raises(SystemExit) as done:
        cli.main(['--help'])
    assert done.value.code == 0
    verbs = cli.parser()._subparsers._group_actions[0]
    assert sorted(verbs.choices) == ['expand', 'inspect', 'observe', 'recover', 'scan']
    for action in [*verbs._choices_actions, *(a for p in verbs.choices.values() for a in p._actions)]:
        assert action.help and '\n' not in action.help


def test_observe_under_a_bank_then_inspect_against_it(tmp_path, bank_dir, capsys):
    bank = banks.load(bank_dir)
    recordings = []
    with banks.using(bank):
        for level in (1, 2, 3):
            _, audio = render(500, level)
            recordings.append(received(tmp_path / f'rx-{level}.wav', audio, level))
    obs = tmp_path / 'obs.jsonl'
    code, out, err = run(capsys, 'observe', *recordings, '--out', obs, '--bank', bank_dir)
    assert code == 0, err
    rows = [json.loads(line) for line in obs.read_text().splitlines()]
    assert sorted(row['record'] for row in rows if row['kind'] == 'index') == [0, 1, 2]
    assert json.loads(out)

    code, out, err = run(capsys, 'inspect', bank_dir, '--against', obs)
    assert code == 0, err
    report = json.loads(out)
    assert report['digest'] == bank.digest and report['coverage'] == dict(bank.coverage)
    assert '500/r00: chan, turbo, other' in report['differs']
    assert {'whitener', 'control'} <= set(report['differs'])
    assert report['cq_readings'] == [dict(builtin=False)] and 'cq_separation' not in report
    assert report['against']['clean_frames'] == 3 and report['against']['frames_blocked'] == 0


def test_inspect_lists_two_cq_readings_and_what_separates_them(tmp_path, capsys):
    from .test_bank import two_readings
    path = banks.write(synthetic.bank(cq=list(two_readings())), tmp_path / 'two')
    code, out, err = run(capsys, 'inspect', path)
    assert code == 0, err
    report = json.loads(out)
    assert report['coverage']['cq'] == 2 and len(report['cq_readings']) == 2
    assert report['cq_separation']['forms']


def test_inspect_lists_the_phase_candidates_beside_the_bank(tmp_path, bank_dir, capsys):
    code, out, err = run(capsys, 'inspect', bank_dir)
    assert code == 0 and 'candidates' not in json.loads(out)
    candidates = [dict(table='psk', row=4, family='vb6', mapping='int129-b64', stride=1, direction=1, xor=0,
                       state=1234, sign=1, origin_offset=0, margin=51.5, resolved=True, r=.99)]
    (tmp_path / 'bank.candidates.json').write_text(json.dumps(candidates))
    code, out, err = run(capsys, 'inspect', bank_dir)
    assert code == 0 and json.loads(out)['candidates'] == candidates


def test_inspect_lists_the_control_offset_witnesses(tmp_path, capsys):
    control = dict(source='measured', witnesses=['KF5NRU', 'WJ9H'], identity='inferred from addressees')
    path = banks.write(copy('kiwi', provenance=dict(control=control)), tmp_path / 'kiwi')
    code, out, err = run(capsys, 'inspect', path)
    assert code == 0, err
    assert json.loads(out)['control'] == dict(seed_offset=0, **control)
    with pytest.raises(ValueError, match='provenance'):
        copy('x', provenance=dict(control=dict(control, source='guessed')))


def test_inspect_of_the_built_in_tables_finds_nothing_different(tmp_path, capsys):
    path = banks.write(copy(control_carry='fixed-50'), tmp_path / 'same')
    code, out, err = run(capsys, 'inspect', path)
    assert code == 0, err
    assert json.loads(out)['differs'] == [] and json.loads(out)['cq_readings'] == [dict(builtin=True)]


def test_inspect_names_the_headers_a_bank_carries_and_those_that_differ(tmp_path, capsys):
    headers = dict(cq=banks.BUILTIN.header('cq'), ui4=[74, *banks.BUILTIN.header('ui4')[2:], 50])
    path = banks.write(copy(control_carry='fixed-50', headers=headers), tmp_path / 'headers')
    code, out, err = run(capsys, 'inspect', path)
    assert code == 0, err
    report = json.loads(out)
    assert report['headers'] == ['cq', 'ui4'] and report['differs'] == ['ui4 header']


def test_scan_writes_rows_and_a_summary(tmp_path, capsys):
    path = tmp_path / 'cr.wav'
    write_audio(path, mk.synth_burst('W1AW', vf.connect_request('2300')), np.random.default_rng(3))
    out_rows = tmp_path / 'scan.jsonl'
    code, out, err = run(capsys, 'scan', path, '--calls', 'W1AW', '--out', out_rows)
    assert code == 0, err
    rows = [json.loads(line) for line in out_rows.read_text().splitlines()]
    assert [(r['family'], r['call'], r['decode']) for r in rows if r['family'] == 'handshake'] == [
        ('handshake', 'W1AW', True)]
    assert 'BW2300 handshake' in out


def test_recover_splits_observe_and_scan_outputs_and_passes_heard_content(tmp_path, monkeypatch, capsys):
    obs, scanned, log = tmp_path / 'obs.jsonl', tmp_path / 'scan.jsonl', tmp_path / 'host.jsonl'
    obs.write_text(json.dumps(dict(kind='index', bw=500, record=0, source={})) + '\n')
    scanned.write_text('\n' + json.dumps(dict(family='handshake', kind='CR')) + '\n')
    log.write_text(''.join(json.dumps(dict(kind='kiss', utc=utc, raw=raw)) + '\n' for utc, raw in (
        ('2026-11-01T00:00:00Z', 'CQFRAME K0SI 500'), ('2026-12-01T00:00:00Z', 'CQFRAME W1AW 500'))))
    called = []
    monkeypatch.setattr(recover, 'fast', lambda *args, **kwargs: called.append((args, kwargs)) or dict(written=True))
    code, out, err = run(capsys, 'recover', scanned, obs, '--out', tmp_path / 'new', '--host-logs', log,
                         '--heard-before', '2026-11-15T00:00:00Z', '--threads', 3)
    assert code == 0, err
    (args, kwargs), = called
    assert args == ([obs], [scanned])
    assert kwargs['out'] == tmp_path / 'new' and kwargs['heard'] == ([], [('K0SI', 500)])
    assert kwargs['record_fit'] == dict(threads=3, top_tier=1)
    assert kwargs['phase_fit_options'] == dict(threads=3, top_tier=1, floor=fit.PHASE_FLOOR)
    assert json.loads(out) == dict(written=True)
    run(capsys, 'recover', obs, '--out', tmp_path / 'other')
    assert called[1][1]['heard'] is None and called[1][0] == ([obs], [])
    run(capsys, 'recover', obs, '--out', tmp_path / 'every-row', '--phase-floor', 0)
    assert called[2][1]['phase_fit_options']['floor'] == 0
    assert not called[2][1]['full_scan']
    run(capsys, 'recover', obs, '--out', tmp_path / 'certain', '--full-scan')
    assert called[3][1]['full_scan']


def test_inspect_says_plainly_when_a_head_was_assumed(tmp_path, capsys):
    path = banks.write(copy('assumed'), tmp_path / 'assumed')
    code, out, err = run(capsys, 'inspect', path)
    assert code == 0 and 'assumed' not in json.loads(out)
    chain = dict(assumes=dict(heads=['2300', '500'], what='randomize-class'))
    (tmp_path / 'assumed.evidence.json').write_text(json.dumps(dict(chain=chain)))
    code, out, err = run(capsys, 'inspect', path)
    said = json.loads(out)['assumed']
    assert '2300, 500 Hz' in said and 'can be flown' in said and '--full-scan' in said


@pytest.mark.slow
def test_recover_writes_the_bank_and_its_evidence(tmp_path, capsys):
    head, wide = recover.randomize_state(62), recover.randomize_state(81)
    tx = source_bank('source', {500: head, 2300: wide, 2750: wide},
                     whitener=recover.randomize_state(71), control_offset=1901)
    obs, scanned = evidence(tmp_path, tx)
    code, out, err = run(capsys, 'recover', obs, scanned, '--out', tmp_path / 'recovered')
    assert code == 0, err
    assert json.loads(out)['written']
    rx = banks.load(tmp_path / 'recovered')
    assert (rx.whitener_state, rx.control_offset) == (tx.whitener_state, 1901)
    assert json.loads((tmp_path / 'recovered.evidence.json').read_text())['written']
    code, out, err = run(capsys, 'inspect', tmp_path / 'recovered')
    assert code == 0 and json.loads(out)['digest'] == rx.digest


def test_observe_refuses_a_recording_not_shown_to_be_received(tmp_path, capsys):
    path = write_audio(tmp_path / 'unknown.wav', np.zeros(4800), np.random.default_rng(0))
    code, _, err = run(capsys, 'observe', path, '--out', tmp_path / 'obs.jsonl')
    assert code == 1 and err.startswith('console vara tables observe: ') and 'received audio' in err
    assert not (tmp_path / 'obs.jsonl').exists()


def test_wider_battery_tiers_refuse_without_the_kernel(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fit, 'backend', None)
    monkeypatch.setattr(recover, 'fast', lambda *a, **kw: pytest.fail('recovery ran'))
    obs = tmp_path / 'obs.jsonl'
    obs.write_text('')
    code, _, err = run(capsys, 'recover', obs, '--out', tmp_path / 'new', '--battery', 2)
    assert code == 1 and '--battery 2' in err and 'build-native.sh' in err


def test_host_logs_need_a_heard_before_time(tmp_path, capsys):
    with pytest.raises(SystemExit) as done:
        cli.main(['recover', 'obs.jsonl', '--out', str(tmp_path / 'new'), '--host-logs', 'host.jsonl'])
    assert done.value.code == 2 and '--host-logs needs --heard-before' in capsys.readouterr().err


@pytest.mark.parametrize('damage', ['missing', 'stray', 'digest'])
def test_inspect_refuses_a_bad_bank_directory(tmp_path, bank_dir, capsys, damage):
    if damage == 'missing':
        bank_dir = tmp_path / 'nowhere'
    elif damage == 'stray':
        (bank_dir / 'notes.txt').write_text('')
    else:
        raw = bytearray((bank_dir / 'psk-phase.bin').read_bytes())
        raw[0] ^= 1
        (bank_dir / 'psk-phase.bin').write_bytes(raw)
    code, _, err = run(capsys, 'inspect', bank_dir)
    assert code == 1 and err.startswith('console vara tables inspect: ')


@pytest.fixture
def descriptions(tmp_path):
    keygen = banks.Bank.from_generator('net-7', 'xara-keygen-v1', dict(name='NET-7', parts=['tables-500', 'psk', 'ofdm', 'seed-offset']),
                                       coverage={'500': '0-3', '2300': '', '2750': '', 'cq': 0})
    return {'tables': banks.write(synthetic.bank(), tmp_path / 'tables'),
            'vb6-rnd': banks.write(banks.BUILTIN, tmp_path / 'vb6-rnd'),
            'xara-keygen-v1': banks.write(keygen, tmp_path / 'keygen')}


@pytest.mark.parametrize('flavor', ('tables', 'vb6-rnd', 'xara-keygen-v1'))
def test_inspect_and_expand_each_flavor(tmp_path, capsys, descriptions, flavor):
    bank = banks.load(descriptions[flavor])
    code, out, err = run(capsys, 'inspect', descriptions[flavor])
    assert code == 0, err
    report = json.loads(out)
    assert (report['flavor'], report['digest'], report['vectors']) == (flavor, bank.digest, len(bank.vectors))
    assert report['unproven'] == list(bank.unproven)
    if flavor == 'vb6-rnd':
        assert report['differs'] == []
    code, out, err = run(capsys, 'expand', descriptions[flavor], '--out', tmp_path / 'out')
    assert code == 0, err
    assert json.loads(out)['digest'] == bank.digest
    expanded = banks.load(tmp_path / 'out')
    assert expanded == bank and expanded.flavor == 'tables' and expanded.vectors == bank.vectors
    code, out, err = run(capsys, 'expand', descriptions[flavor], '--out', tmp_path / 'out')
    assert code == 1 and 'must be empty' in err
