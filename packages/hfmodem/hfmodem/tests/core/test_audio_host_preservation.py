# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Compare synthetic CoreAudio/ALSA behavior against the slice's immutable base.

Requires development git history, which is not shipped in public exports.
No audio backend or hardware is imported.
Byte comparisons cover the callback's copy and mute paths on the same runtime.
Scheduling counts stay exact; there are no stored float references or hashes.
"""
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from hfmodem.core import audio, config
from hfmodem.station import arbiter
from hfmodem.tests import evidence

BASE = 'c9ba67b4c'
ROOT = Path(__file__).resolve().parents[5]


@pytest.fixture(scope='module')
def baseline():
    if not evidence.private_source_tree(ROOT):
        pytest.skip('base equivalence requires unshipped development git history')
    modules = {}
    for package, name in (('core', 'audio'), ('core', 'config_validation'), ('core', 'config'), ('station', 'arbiter')):
        source = subprocess.check_output(['git', 'show',
            f'{BASE}:packages/hfmodem/hfmodem/{package}/{name}.py'], cwd=ROOT, text=True)
        module = ModuleType(f'hfmodem.{package}._p4b_base_{name}')
        module.__package__ = f'hfmodem.{package}'
        sys.modules[module.__name__] = module
        exec(compile(source, f'<{BASE}/{name}.py>', 'exec'), module.__dict__)
        modules[name] = module
    # The base's settings are checked by the base's own rules, which know no later setting.
    modules['config'].check_station_rig = modules['config_validation'].check_station_rig
    yield SimpleNamespace(**modules)
    for module in modules.values():
        sys.modules.pop(module.__name__, None)


@pytest.mark.parametrize('blocksize', [0, 128, -1, True, 'bad'])
@pytest.mark.parametrize('latency', ['low', 'high', 'bad'])
@pytest.mark.parametrize('platform', ['darwin', 'linux'])
def test_non_windows_config_matches_base(baseline, monkeypatch, capsys, blocksize, latency, platform):
    # Replace only config's view of the platform, never pytest's sys.platform.
    monkeypatch.setattr(config, 'sys', SimpleNamespace(platform=platform, stderr=sys.stderr))
    raw = dict(schema=1, station=dict(mycall='K1ABC', control='local', transmit=False,
        regulatory='unregulated', because='offline test'), rig=dict(model='ftdx10'),
        audio=dict(blocksize=blocksize, latency=latency))
    before = baseline.config.parse(raw, environ={})
    warning = capsys.readouterr().err
    after = config.parse(raw, environ={})
    assert capsys.readouterr().err == warning
    assert (after.audio.blocksize, after.audio.latency) == (before.audio.blocksize, before.audio.latency)


def _known(kind, request):
    """The request as `kind`, which on the base has fewer fields."""
    return kind(**{name: getattr(request, name) for name in kind.__dataclass_fields__})


@pytest.mark.parametrize('host', ['Core Audio', 'ALSA'])
@pytest.mark.parametrize('blocksize', [0, 128, 256, 512])
def test_callbacks_and_tx_scheduling_match_base(baseline, monkeypatch, host, blocksize):
    now = [100.]
    monkeypatch.setattr(audio.time, 'monotonic', lambda: now[0])
    cards = [module.StationAudio(input_device=0, output_device=1, blocksize=blocksize)
             for module in (baseline.audio, audio)]
    captures, outputs, states = [], [], []
    for sa in cards:
        lane = sa.subscribe(audio.StreamLane(48000))
        sa.lat = 1152
        sa.timestamp_limitation = audio.timestamp_limitation(host)
        sa._input_delivery_s = .010
        sa.holdback = blocksize + 480
        sa._stream = SimpleNamespace(active=True, latency=(.010, .014))
        sa.gain = 1.
        emitted = []
        for i, frames in enumerate([128] * 12 + [256, 512, 128] + [128] * 24):
            now[0] = 100 + sa.samples / 48000
            stamp = SimpleNamespace(currentTime=now[0], inputBufferAdcTime=now[0]-.010,
                                    outputBufferDacTime=now[0]+.014)
            data = (np.arange(frames, dtype=np.float32) % 17 / 32).reshape(-1, 1)
            out = np.ones_like(data)
            if i == 8:
                sa.arm_burst(np.arange(64, dtype=np.float32) / 64,
                             at=sa.samples + 1152 + 3 * blocksize)
            sa._callback(data, out, frames, stamp, SimpleNamespace())
            assert sa.failure is None
            emitted.append(out.copy())
        assert any(out.any() for out in emitted)
        start = sa.arm_burst(np.ones(1024, np.float32), at=sa.samples)
        sa.cancel_burst()
        reserved = sa.reserve_burst(np.ones(1024, np.float32), sa.samples, sa.samples + 48000)
        sa.cancel_burst()
        stream = sa.arm_stream(sa.samples, 2048)
        states.append((sa.samples, sa.holdback, sa.lat, sa.lost, start, reserved, stream.at))
        captures.append(b''.join(chunk.samples.tobytes() for chunk in lane.poll()))
        outputs.append(b''.join(out.tobytes() for out in emitted))
    assert states[0] == states[1]
    assert captures[0] == captures[1]
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize('host', ['Core Audio', 'ALSA'])
def test_stop_mutes_before_blocking_unkey_matches_base(baseline, host):
    from hfmodem.tests.core.test_arbiter import Card, LineRig, background, joined, req
    muted_counts = []
    for audio_module, arbiter_module in ((baseline.audio, baseline.arbiter), (audio, arbiter)):
        sa = audio_module.StationAudio(input_device=0, output_device=1, blocksize=128)
        sa.lat = 1152
        sa.timestamp_limitation = audio_module.timestamp_limitation(host)
        sa._stream = SimpleNamespace(active=True, latency=(.010, .014))
        sa.wait_until_dac = lambda *a, **kw: None
        sa.gain = 1.
        rig = LineRig(Card())
        arb = arbiter_module.TxArbiter(sa, rig)
        marked, resume, unkey_entered, unkey_gate = (threading.Event() for _ in range(4))
        unkey = rig.unkey

        def blocked_unkey(token):
            unkey_entered.set()
            assert unkey_gate.wait(10)
            unkey(token)

        def mark(_):
            marked.set()
            assert resume.wait(10)

        def tick(frames):
            now = time.monotonic()
            stamp = SimpleNamespace(currentTime=now, inputBufferAdcTime=now-.010,
                                    outputBufferDacTime=now+.014)
            data = np.zeros((frames, 1), np.float32)
            out = np.ones_like(data)
            sa._callback(data, out, frames, stamp, SimpleNamespace())
            assert sa.failure is None
            return out

        rig.unkey = blocked_unkey
        tick(128)
        request = _known(arbiter_module.TxRequest, req(audio=np.ones(4800, np.float32),
                                                       marks=([0], mark)))
        thread, result = background(lambda: arb.submit_result(request))
        try:
            assert marked.wait(10)
            assert rig.keyed
            assert tick(2048).any(), 'waveform must be audible before STOP'
            arb.stop()
            assert unkey_entered.wait(10)
            assert rig.keyed and not unkey_gate.is_set()
            muted_counts.append(np.count_nonzero(tick(128)))
        finally:
            unkey_gate.set()
            resume.set()
            joined(thread)
            arb.close()
            sa._stream = None
        assert result[0].outcome == 'invalidated'
        assert not rig.keyed
    assert muted_counts == [0, 0], 'base and candidate must mute while unkey is blocked'


@pytest.mark.parametrize('host', ['Core Audio', 'ALSA'])
@pytest.mark.parametrize('trouble', ['callbacks stale', 'callback failed'])
def test_finite_tx_with_a_stalled_owner_is_left_to_its_owner_as_on_base(baseline, host, trouble):
    from hfmodem.tests.core.test_arbiter import Card, LineRig, background, joined, req
    observed = []
    for audio_module, arbiter_module in ((baseline.audio, baseline.arbiter), (audio, arbiter)):
        sa = audio_module.StationAudio(input_device=0, output_device=1, blocksize=128)
        sa.lat = 1152
        sa.timestamp_limitation = audio_module.timestamp_limitation(host)
        sa._stream = SimpleNamespace(active=True, latency=(.010, .014))
        sa.wait_until_dac = lambda *a, **kw: None
        rig = LineRig(Card())
        arb = arbiter_module.TxArbiter(sa, rig)
        marked, resume = threading.Event(), threading.Event()

        def mark(_):
            marked.set()
            assert resume.wait(10)

        now = time.monotonic()
        sa._callback(np.zeros((128, 1), np.float32), np.zeros((128, 1), np.float32), 128,
                     SimpleNamespace(currentTime=now, inputBufferAdcTime=now-.010,
                                     outputBufferDacTime=now+.014), SimpleNamespace())
        request = _known(arbiter_module.TxRequest, req(audio=np.ones(4800, np.float32),
                                                       marks=([0], mark)))
        thread, result = background(lambda: arb.submit_result(request))
        try:
            assert marked.wait(10) and rig.keyed
            flight = arb._flight
            if trouble == 'callback failed':
                sa.failure = RuntimeError('injected callback failure')
            # No further callback: far past the deadline check_callbacks allows.
            for _ in range(15):
                arb._wake.set()
                time.sleep(.02)
            with pytest.raises((audio_module.BurstInvalidated, audio_module.AudioError)):
                sa.check_callbacks()
            observed.append((rig.keyed, flight.stop.is_set(), flight.done.is_set()))
        finally:
            resume.set()
            joined(thread)
            arb.close()
            sa._stream = None
        assert not rig.keyed
    assert observed == [(True, False, False)] * 2, 'only the owner ends a finite TX off WASAPI'


def test_supervision_and_telemetry_exist_only_on_wasapi():
    sa = audio.StationAudio(input_device=0, output_device=1)
    sa.failure = RuntimeError('a callback failure off WASAPI is not a stream fault')
    sa._started_at = time.monotonic() - 60
    assert sa.fault() is None and sa.telemetry() is None
    assert sa.cut_now() == sa.sample_now()


@pytest.mark.parametrize('has_git', [False, True])
def test_public_tree_skips_unshipped_history(tmp_path, monkeypatch, has_git):
    if has_git:
        (tmp_path / '.git').mkdir()
    monkeypatch.setattr(sys.modules[__name__], 'ROOT', tmp_path)
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **kw: pytest.fail('public history read'))
    with pytest.raises(pytest.skip.Exception, match='unshipped development git history'):
        next(baseline.__wrapped__())


def test_development_tree_requires_base_history(tmp_path, monkeypatch):
    manifest = tmp_path / 'publish' / 'manifest.toml'
    manifest.parent.mkdir()
    manifest.touch()
    monkeypatch.setattr(sys.modules[__name__], 'ROOT', tmp_path)
    def missing(command, **kwargs):
        raise subprocess.CalledProcessError(128, command)
    monkeypatch.setattr(subprocess, 'check_output', missing)
    with pytest.raises(subprocess.CalledProcessError):
        next(baseline.__wrapped__())
