# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import numpy as np
import pytest


@pytest.mark.parametrize('db, hot', [(-43, False), (-23, True)])
def test_recorded_monitor(db, hot):
    from hfmodem.core import tx_monitor
    sent = np.random.default_rng(2).uniform(-.5, .5, 48000)
    heard = np.roll(sent * 10 ** ((db + 17.8) / 20), 800)
    advice = tx_monitor.advice(sent, heard, -49, db)
    if hot:
        assert '0.050' in advice and 'ALC' in advice
    else:
        assert advice is None
    assert tx_monitor.advice(sent, np.zeros_like(sent), -49, db) is None
    assert tx_monitor.advice(sent, np.random.default_rng(1).normal(size=len(sent)), -49, db) is None


def test_one_line_from_paired_recordings(tmp_path):
    from hfmodem.core import tx_monitor
    from hfmodem.core.recording import RecordingSession

    sent = np.random.default_rng(2).uniform(-.6, .6, 48000)
    with_rx = np.roll(sent * .1, 700)
    session = RecordingSession('everything', tmp_path)
    try:
        rx = session.stream('rx', rate=48000, clock='card')
        tx = session.stream('submitted-tx', rate=48000, clock='dac')
        rx.push(0, with_rx)
        tx.push(0, sent)
    finally:
        session.close()
    line = tx_monitor.recorded(tmp_path, -49., -23.)
    assert len(line.splitlines()) == 1 and 'tx_drive = 0.050' in line


def test_later_overdrive_in_a_continuous_recording(tmp_path):
    from hfmodem.core import tx_monitor
    from hfmodem.core.recording import RecordingSession
    rng = np.random.default_rng(7)
    session = RecordingSession('everything', tmp_path)
    try:
        rx = session.stream('rx', rate=48000, clock='card', queue_s=10)
        tx = session.stream('submitted-tx', rate=48000, clock='dac', queue_s=10)
        for second in range(5):
            sent = np.zeros(48000) if second < 3 else rng.uniform(-.6, .6, 48000)
            rx.push(second * 48000, np.roll(sent, 2500) * .1)
            tx.push(second * 48000, sent)
    finally:
        session.close()
    assert '0.050' in tx_monitor.recorded(tmp_path, -49., -23.)


def recording(tmp_path, levels, *, sparse=False):
    from hfmodem.core.recording import RecordingSession
    rng = np.random.default_rng(13)
    session = RecordingSession('everything', tmp_path)
    try:
        rx = session.stream('rx', rate=48000, clock='card', queue_s=20)
        tx = session.stream('submitted-tx', rate=48000, clock='dac', queue_s=20)
        for second, db in enumerate(levels):
            sent = rng.uniform(-.5, .5, 48000)
            sent[35000:] = 0
            rx.push(second * 48000, np.roll(sent * 10 ** ((db + 17.8) / 20), 700))
            tx.push(second * 48000, sent[:35000] if sparse else sent)
    finally:
        session.close()


def test_an_outlier_does_not_set_the_contact_level(tmp_path):
    from hfmodem.core import tx_monitor
    recording(tmp_path, [-35, -44, -44, -44, -44])
    assert tx_monitor.recorded(tmp_path, -49., -23.) is None


def test_typical_peak_is_reported(tmp_path):
    from hfmodem.core import tx_monitor
    recording(tmp_path, [-35, -40, -40, -40, -44])
    line = tx_monitor.recorded(tmp_path, -49., -23.)
    assert '-46.0 dBFS' in line and 'tx_drive = 0.050' in line


@pytest.mark.parametrize('delta', [0., .49, .51])
def test_advice_compares_the_drive_in_use(tmp_path, delta):
    from hfmodem.core import tx_monitor
    recording(tmp_path, [-40, -40, -40])
    drive = 10 ** ((-6 + delta) / 20)
    line = tx_monitor.recorded(tmp_path, -49., -43., drive=drive, setting='p4_drive')
    assert len(line.splitlines()) == 1
    if delta < .5:
        assert 'rig drive' in line and 'calibration' in line and '=' not in line
    else:
        assert 'p4_drive = 0.501' in line


def test_shared_segment_decoded_once(tmp_path, monkeypatch):
    from hfmodem.core import tx_monitor, wav
    recording(tmp_path, [-44, -44, -44], sparse=True)
    opened = wav.opened_source
    seen = []
    def count(path, **kwargs):
        seen.append(path)
        return opened(path, **kwargs)
    monkeypatch.setattr(wav, 'opened_source', count)
    assert tx_monitor.recorded(tmp_path, -49., -43.) is None
    assert len(seen) == len(set(seen)) >= 3


def test_deadline_discards_partial_result(tmp_path, monkeypatch):
    from hfmodem.core import tx_monitor, wav
    recording(tmp_path, [-23] * 4)
    now = [0.]
    opened = wav.opened_source
    def slow(path, **kwargs):
        now[0] += 3.1
        return opened(path, **kwargs)
    monkeypatch.setattr(wav, 'opened_source', slow)
    monkeypatch.setattr(tx_monitor, 'monotonic', lambda: now[0], raising=False)
    assert tx_monitor.recorded(tmp_path, -49., -23.) is None
    assert now == [3.1]


@pytest.mark.parametrize('background', [0., .02])
def test_one_high_block_in_a_long_transmission_is_quiet(background):
    from hfmodem.core import tx_monitor
    sent = np.random.default_rng(7).uniform(-.5, .5, 48000 * 5)
    heard = sent * background
    heard[:24000] = sent[:24000] * .1
    assert tx_monitor.advice(sent, heard, -49., -23.) is None


def test_a_slow_decoder_is_stopped(monkeypatch):
    import subprocess
    from types import SimpleNamespace
    from hfmodem.core import wav

    killed = []
    class Decoder:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def communicate(self, timeout):
            assert timeout == pytest.approx(.25)
            raise subprocess.TimeoutExpired('flac', timeout)

        def kill(self):
            killed.append(True)

    monkeypatch.setattr(wav, '_flac_exe', lambda: 'flac')
    monkeypatch.setattr(wav.subprocess, 'Popen', lambda *a, **kw: Decoder())
    monkeypatch.setattr(wav, 'time', SimpleNamespace(monotonic=lambda: 2.75))
    with pytest.raises(TimeoutError):
        wav._flac('-d', deadline=3.)
    assert killed == [True]
