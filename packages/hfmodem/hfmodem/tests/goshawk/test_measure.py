# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import json
from pathlib import Path

import numpy as np
import pytest

from hfmodem.core import paths
from hfmodem.goshawk import measure, tables
from hfmodem.goshawk.modes import MODES, points
from hfmodem.goshawk.wave import PILOT

FULL = Path(__file__).with_name('full-recordings.json')


def test_recordings():
    files = list(tables.RECORDINGS.glob('*.flac'))
    assert len(files) == 8
    assert sum(path.stat().st_size for path in files) < 400000
    full = json.loads(FULL.read_bytes())
    actual = measure.recover(tables.RECORDINGS)
    assert actual['phases'] == full['phases']
    assert sum(map(len, actual['phases'].values())) == 82
    for band, phases in full['phases'].items():
        np.testing.assert_allclose(PILOT[int(band)], np.exp(2j*np.pi*np.array(phases)/1024))
    x = measure.read(tables.RECORDINGS, 'pilot-1200', 2464)
    fitted = measure.fit_1200(x)
    assert np.max(abs(fitted-np.rint(fitted))) <= .05
    for name, (rec, count) in measure.BURSTS.items():
        mode = MODES[rec]
        x = measure.read(tables.RECORDINGS, name, mode.samples(count, controls=0)-2912)
        phase = measure.preamble(x, mode.band)
        assert np.max(abs(phase-np.rint(phase))) <= .1
        np.testing.assert_array_equal(np.rint(phase) % 1024, full['phases'][str(mode.band)])

    for name in 'abcde':
        xy = np.asarray(actual['points'][name])
        z = xy[:, 0] + 1j*xy[:, 1]
        np.testing.assert_allclose(z, points(name), rtol=0, atol=1e-4)
        np.testing.assert_allclose(xy*10000, np.rint(xy*10000), rtol=0, atol=1e-10)
        ref = np.asarray(full['points'][name])
        expected = ref[:, 0] + 1j*ref[:, 1]
        assert np.sqrt(np.mean((20*np.log10(abs(z/expected)))**2)) < .1
        assert np.sqrt(np.mean(abs(z-expected)**2)) < .002


def test_reject_bad_measurement():
    with pytest.raises(ValueError, match='pilot more than'):
        measure.whole('bad', np.array([4.11]))
    mode = MODES[23]
    obs = (None, None, np.arange(1 << mode.q).repeat(39), None)
    with pytest.raises(ValueError, match='fewer than 40'):
        measure.measure_points('short', mode, obs)
    with pytest.raises(ValueError, match='unreadable data frame 1'):
        measure.check_frames('bad', mode, np.arange(2).repeat(5*mode.carriers))


def test_damaged_recording(tmp_path):
    name = 'pilot-1200.flac'
    raw = bytearray((tables.RECORDINGS / name).read_bytes())
    raw[-10] ^= 1
    (tmp_path / name).write_bytes(raw)
    with pytest.raises(ValueError, match=r'pilot-1200.flac: damaged FLAC frame 1'):
        measure.recover(tmp_path)


def test_checkout_and_wheel(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, 'cache_dir', lambda: tmp_path)
    monkeypatch.setattr(tables, 'BUILT', tmp_path / 'built.json')
    calls = []
    original = measure.recover

    def tracked(folder):
        calls.append(folder)
        return original(folder)

    monkeypatch.setattr(measure, 'recover', tracked)
    first = tables.load.__wrapped__()
    assert tables.load.__wrapped__() == first
    assert len(calls) == 1
    target, = tmp_path.rglob('tables.json')
    corrupted = json.loads(target.read_bytes())
    corrupted['points']['e'][0][0] += 1
    target.write_text(json.dumps(corrupted), encoding='ascii')
    assert tables.load.__wrapped__() == first
    assert len(calls) == 2
    tables.BUILT.write_text(json.dumps(first), encoding='ascii')
    monkeypatch.setattr(tables, 'RECORDINGS', tmp_path / 'missing')
    assert tables.load.__wrapped__() == first
    assert len(calls) == 2
