# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import json
import sys
from unittest.mock import patch

import pytest

from hfmodem.core import wav
from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import compress, onair, p4c2, p4c2generated, p4frame
from hfmodem.shrike import p4longrates, p4longtx, p4receiver, p4waveforms
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import LONG_BYTES, P4Turn
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_late_answer_1215 import CAPTURES, n, recording
from hfmodem.tests.shrike.test_p4_normal_long_1215 import transfer
from hfmodem.tests.shrike.test_p4turn import FS, machine


@pytest.fixture
def offline_only(monkeypatch, no_packaged_c2):
    def forbidden(*args, **kwargs):
        pytest.fail('C2 construction reached from a link/cache check')
    for name in ('compile_c', 'run_generator', 'generate'):
        monkeypatch.setattr(p4c2generated, name, forbidden)


def cache_entry(size):
    _, path = p4c2generated._entry(size)
    record = path.read_text()
    p4c2generated._validate(json.loads(record), size, p4c2generated._identity(size))
    return path.name, record


@pytest.mark.parametrize('warm', [False, True], ids=['cold', 'cached-sl6'])
@pytest.mark.parametrize('answer_index', [0, 1], ids=['x27-neighbour', 't27-step'])
def test_ve3kpg_1545_driver_uses_only_cached_next_profiles(
        warm, answer_index, tmp_path, monkeypatch, offline_only):
    # Row 9/rule 4, cache gate: these recorded SL4 answers exercise
    # the local SL5 decision; no tape establishes peer acceptance of SL5/6.
    name, record = cache_entry(4140)
    if warm:
        (tmp_path / name).write_text(record)
    monkeypatch.setenv('HFMODEM_C2_CACHE', str(tmp_path))
    recorded, audio, _ = recording('ve3kpg-1545')
    rows, fields, words = transfer()
    at = rows[answer_index]['audio_start']
    due = at + n(3.75)
    source = b''.join(fields[answer_index:])
    raw = compress.Supervisor().feed(source)
    assert compress.transparent(raw) == source
    run, init = onair._run_p4_link, P4Turn.__init__
    turns = []
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0,
        False, 30., n(.030), 'replay lead', '', '', 7.)

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:due + n(.3)]
        stream.pos = stream.wall = at + n(3.282)
        stream.key_notice = 1476
        tx.p4_probe.emissions = [rows[answer_index].copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        receiver = tx.sessrx.p4
        receiver.new_call()
        receiver.cfo_hz = words[answer_index].cfo_hz

        def seeded(turn, *args, **kwargs):
            init(turn, *args, **{**kwargs, 'data': 'long', 'long_level': 4,
                               'normal_long': True, 'speed_ladder': True})
            turns.append(turn)
            turn.long_level = 5
            turn.outbox.arq.on_host_data(raw)
            turn._first_data = False
            turn.counter = answer_index
            turn._heard = 'T27' if answer_index == 0 else 'X27'
            turn._data(at)
            packet = turn.keyed()
            assert packet.level == 5 and packet.payload == source[:203]
            receiver.note_emission(Emission(Kind.LONG, Role.ISS, at, 3.282))
            receiver.clock = Clock(Expect.WORD, at + n(3.425), 3.425, 3.75,
                                   words[answer_index].cfo_hz)

        with patch.object(P4Turn, '__init__', seeded):
            return run(tx, stream, raster)

    def own_spans(*args):
        return [(e['audio_start'] - 2532, e['audio_end']) for e in recorded['emissions']]

    with patch.dict(flights.CAPTURES, {'ve3kpg-1545': CAPTURES['ve3kpg-1545']}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', own_spans), \
            patch.object(onair, '_run_p4_link', suffix):
        probe = flights.replay('ve3kpg-1545', queue=(), p4_breakin='stock',
            p4_data='long', p4_long_level=4, p4_normal_long=True, p4_speed_ladder=True,
            p4_answer_offset=.925, p4_long_answer_offset=3.425, tx_timing_plan=plan)
    keys = [e for e in probe.link_events if e['event'] == 'Keyed' and e['at'] == due]
    assert len(keys) == 1
    expected = 6 if warm and answer_index == 1 else 5
    assert keys[0]['kind'] == Kind.LONG and keys[0]['level'] == expected
    assert bytes.fromhex(keys[0]['payload']) == source[203:203 + LONG_BYTES[expected]]
    assert keys[0]['status'] & 3 == answer_index + 1
    assert not turns[0].last.repeat
    assert turns[0].outbox.arq.tx_acked_bytes == 203
    assert not [e for e in probe.link_events if e['event'] == 'slot-fault']


def test_h03_peer_sl6_cold_receiver_skips_upper_members_once(tmp_path, monkeypatch, offline_only):
    # Rule 1 / cache gate: H03's SL6 body cannot authorize online
    # construction; SL5 remains in the neighbouring receive domain.
    monkeypatch.setenv('HFMODEM_C2_CACHE', str(tmp_path))
    p4receiver._warm_long.cache_clear()
    path = require_input(OPERATOR_DATA / 'captures' /
        'onair-20261128T155715670855Z-df472eb5-b6f7-4b7b-9afe-0c143123df12' /
        'stream-l7278-20261128T1557Z-s00000000000000000000.flac')
    at = 2_028_703
    audio = wav.read(path, FS, start=at-4800, stop=at+170000)
    receiver = P4Receiver(FS, admitted=True)
    build = p4longrates.member_groups
    domains = []

    def groups(observed):
        domains.append(set())
        for group in build(observed):
            domains[-1].update(m.geometry.speedlevel for m in group)
            yield group

    monkeypatch.setattr(p4longrates, 'member_groups', groups)
    for _ in range(2):
        receiver._long_cache.clear()
        receiver.clock = Clock(Expect.PACKET, at, .33, 3.75, 0.)
        observed, _ = receiver._normal_long(audio, at-4800)
        assert observed is None or observed.frame is None
    assert domains == [{5}]  # The second read finds the first one's job.
    header = next(e for e in receiver.live_events if e['event'] == 'long-header')
    assert header['header'] == 'rq' and header['rq'] > .8
    skipped = [e['speedlevel'] for e in receiver.live_events if e['event'] == 'long-profile-unavailable']
    assert skipped == [6, 7, 8, 9, 10]
    assert not list(tmp_path.iterdir())


def test_cold_downshift_preparation_and_direct_tx_never_construct(tmp_path, monkeypatch, offline_only):
    # Rule 1 / cache gate also covers a downshift from a peer profile;
    # this local resource limit has no stock tape.
    rows, fields, _ = transfer()
    monkeypatch.setenv('HFMODEM_C2_CACHE', str(tmp_path))
    turn, queue = machine(data='long', normal_long=True, breakin='stock')
    turn.long_level = 7
    queue.on_host_data(compress.Supervisor().feed(b''.join(fields)))
    turn._first_data = False
    turn._data(rows[0]['audio_start'])
    turn.keyed()
    keys = p4waveforms.reachable_keys(turn)
    assert not [k for k in keys if k[0] == Kind.LONG and k[6] > 5]
    candidate = p4waveforms.cache_key(Kind.LONG, payload=fields[0], status=0x60, level=6)
    cache = p4waveforms.Waveforms('off')
    assert p4waveforms.render(cache, candidate, FS) is None
    assert candidate not in cache
    field = p4frame.encode_field(fields[0].ljust(203, b'\x1e'), p4frame.Status.from_byte(0x60))
    with pytest.raises(ValueError, match='not cached; prewarm offline'):
        p4longtx.coded_bits(field, 6)
    assert p4longtx.coded_bits(field, 5).shape == (4968,)
    for size in p4c2generated.DEFAULT_SIZES:
        with pytest.raises(ValueError, match='not cached; prewarm offline'):
            p4c2.permutation(size)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('damage', [None, 'identity', 'sha256', 'stages', 'u16le'])
def test_cached_validates_without_construction_and_memoizes_positive(
        damage, tmp_path, monkeypatch, offline_only):
    name, text = cache_entry(4140)
    record = json.loads(text)
    if damage is not None:
        record[damage] = {} if damage == 'identity' else [] if damage == 'stages' else 'bad'
    (tmp_path / name).write_text(json.dumps(record))
    monkeypatch.setenv('HFMODEM_C2_CACHE', str(tmp_path))
    assert p4c2generated.cached(4140) is (damage is None)
    if damage is None:
        (tmp_path / name).unlink()
        assert p4c2generated.cached(4140)
        p4c2.validate(p4c2generated.permutation(4140), 4140)


def test_cli_check_lists_only_sl6_through_sl10_without_creating_cache(
        tmp_path, monkeypatch, capsys, offline_only):
    directory = tmp_path / 'absent'
    monkeypatch.setenv('HFMODEM_C2_CACHE', str(directory))
    monkeypatch.setattr(sys, 'argv', ['p4c2generated', '--check'])
    assert p4c2generated.main() == 1
    assert capsys.readouterr().out.splitlines() == [
        f'N={size} cached=no' for size in (4140, 8280, 12420, 16560, 20700)]
    assert not directory.exists()


def test_cli_check_accepts_valid_entry_and_explicit_2484(tmp_path, monkeypatch, capsys, offline_only):
    name, text = cache_entry(4140)
    (tmp_path / name).write_text(text)
    monkeypatch.setenv('HFMODEM_C2_CACHE', str(tmp_path))
    monkeypatch.setattr(sys, 'argv', ['p4c2generated', '--check', '4140'])
    assert p4c2generated.main() == 0
    assert capsys.readouterr().out == 'N=4140 cached=yes\n'
    monkeypatch.setattr(sys, 'argv', ['p4c2generated', '--check', '2484'])
    assert p4c2generated.main() == 1
    assert capsys.readouterr().out == 'N=2484 cached=no\n'


def test_cli_timeout_bounds_the_constructor_and_publishes_nothing(tmp_path, monkeypatch):
    import subprocess
    given = []

    def overrun(command, timeout=None, **kwargs):
        given.append(timeout)
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setenv('HFMODEM_C2_CACHE', str(tmp_path))
    monkeypatch.setattr(p4c2generated, 'compile_c', lambda *args: None)
    monkeypatch.setattr(subprocess, 'run', overrun)
    monkeypatch.setattr(sys, 'argv', ['p4c2generated', '4140', '--timeout', '30'])
    with pytest.raises(subprocess.TimeoutExpired):
        p4c2generated.main()
    assert len(given) == 1 and 0 < given[0] <= 30
    assert not list(tmp_path.glob('*.json'))


@pytest.mark.parametrize('argv, sizes', [
    ([], [4140, 8280, 12420, 16560, 20700]),
    (['--all'], [2484, 4140, 8280, 12420, 16560, 20700]),
])
def test_cli_generates_2484_only_on_request(monkeypatch, capsys, argv, sizes):
    called = []

    def generated(size, **kwargs):
        called.append(size)
        return range(size)

    monkeypatch.setattr(p4c2generated, 'generate', generated)
    monkeypatch.setattr(sys, 'argv', ['p4c2generated', *argv])
    assert not p4c2generated.main()
    assert called == sizes
    assert len(capsys.readouterr().out.splitlines()) == len(sizes)


def test_prepare_builds_only_missing_tables_and_says_so(tmp_path, monkeypatch, capsys, no_packaged_c2):
    built = []
    monkeypatch.setattr(p4c2generated, 'cached', lambda size: size == 4140 or size in built)
    monkeypatch.setattr(p4c2generated, 'generate', lambda size, **kwargs: built.append(size))
    p4c2generated.prepare()
    assert built == [8280, 12420, 16560, 20700]
    assert len(capsys.readouterr().err.splitlines()) == 1
    p4c2generated.prepare()
    assert not capsys.readouterr().err


def test_prepare_names_the_command_when_it_cannot_build(monkeypatch, capsys):
    def refused(size, **kwargs):
        raise p4c2generated.NoCompiler('no compiler')

    monkeypatch.setattr(p4c2generated, 'cached', lambda size: False)
    monkeypatch.setattr(p4c2generated, 'generate', refused)
    p4c2generated.prepare()
    said = capsys.readouterr().err
    assert 'limited to SL5: no compiler' in said
    assert f'{sys.executable} -m hfmodem.shrike.p4c2generated' in said
