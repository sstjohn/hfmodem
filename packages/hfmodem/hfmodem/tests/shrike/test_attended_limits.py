# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Standalone attended limits with fake playback and keying."""
from types import SimpleNamespace
import threading

import numpy as np
import pytest

from hfmodem.shrike import onair, ota


@pytest.mark.parametrize("name,voice", [("ft891", 180), ("x6100", 180),
                                       ("x6100_stock", 180), ("x6100_relay", 60)])
def test_flags_default_and_resolve_independently_of_data_limit(name, voice):
    args = onair.build_parser().parse_args(["--rig", name])
    assert args.max_key == 40
    assert args.voice_max_key == 180 and args.tune_max_key == 20
    assert onair.attended_key_limits(args) == (voice, 20)
    args = onair.build_parser().parse_args(["--rig", name, "--voice-max-key", "9", "--tune-max-key", "4"])
    assert onair.attended_key_limits(args) == (9, 4)


@pytest.mark.parametrize("flag", ["--voice-max-key", "--tune-max-key"])
@pytest.mark.parametrize("value", ["0", "-1", "inf", "nan"])
def test_flags_reject_nonpositive_or_nonfinite_limits(flag, value):
    with pytest.raises(SystemExit):
        onair.build_parser().parse_args([flag, value])


@pytest.mark.parametrize("name,configured,effective", [("ft891", 7, 7), ("x6100_relay", 80, 60)])
def test_tune_flag_reaches_attended_playback(monkeypatch, name, configured, effective):
    args = onair.build_parser().parse_args(["--rig", name, "--tune", "10", "--tune-max-key", str(configured)])
    calls = []
    rig = SimpleNamespace(set_power=lambda power: None)
    monkeypatch.setattr(onair.config, "power_limits", lambda: SimpleNamespace(
        tune_carrier=True, clamp_w=None, tune_w=5, full_scale_w=10))
    monkeypatch.setattr(ota, "_play", lambda *a, **kw: calls.append(kw))
    _, cap = onair.attended_key_limits(args)
    onair.tune_carrier(rig, None, args.tune, .1, max_key_s=cap, rig_name=args.rig)
    assert calls[0]["attended_limit_s"] == effective
    assert calls[0]["attended_kind"] == "tune"


def test_tune_audio_is_truncated_once_and_another_key_works(monkeypatch, capsys):
    keys, lengths = [], []
    rig = SimpleNamespace(ptt=lambda on: keys.append(on))
    monkeypatch.setattr(ota, "_warm_output", lambda device: None)
    monkeypatch.setattr(ota, "play_drained", lambda audio, *a, **kw: lengths.append(len(audio)))
    ota._play(np.ones(ota.FS * 3), "fake", 40, rig, settle=0, attended_limit_s=1, attended_kind="tune")
    assert lengths == [ota.FS] and keys == [True, False]
    assert "attended tune key reached its 1 s limit; transmission truncated" in capsys.readouterr().out
    ota._play(np.ones(10), "fake", 40, rig, settle=0, attended_limit_s=1, attended_kind="tune")
    assert keys == [True, False, True, False]


def test_attended_expiry_cancels_audio_unkeys_once_and_does_not_stop_owner(monkeypatch, capsys):
    playing = threading.Event()
    keys, unkeyed = [], threading.Event()
    def ptt(on):
        keys.append(on)
        if not on:
            unkeyed.set()
    rig = SimpleNamespace(ptt=ptt, stop=lambda: pytest.fail("ended the owner"))
    monkeypatch.setattr(ota, "_warm_output", lambda device: None)
    def expiry(cancelled, deadline):
        assert playing.wait(10)
        return False
    monkeypatch.setattr(ota, "sleep_until", expiry)
    def play(audio, rate, device, *, cancelled):
        playing.set()
        assert unkeyed.wait(10)
        assert cancelled()
        raise InterruptedError("cancelled")
    monkeypatch.setattr(ota, "play_drained", play)
    ota._play(np.ones(10), "fake", 40, rig, settle=0, attended_limit_s=1, attended_kind="tune")
    assert keys == [True, False]
    assert "transmission truncated" in capsys.readouterr().out


def test_tune_startup_passes_the_parsed_cap_to_playback(tmp_path, monkeypatch):
    import subprocess
    from hfmodem.core import audio
    from hfmodem.tests import fakeclaim
    from hfmodem.tests.shrike.test_armdefaults import _parsed
    from hfmodem.tests.shrike.test_radio_startup_flow import FakeRig
    monkeypatch.chdir(tmp_path)
    args = _parsed("--rig", "ft891", "--transmit", "--serial", "/mock/CAT",
                   "--ptt-port", "/mock/PTT", "--dial", "3595000", "--tune", "10",
                   "--tune-max-key", "7", "--voice-max-key", "90",
                   "--outdir", str(tmp_path / "capture"))
    rig, calls = FakeRig(), []
    rig.arm = lambda: None
    rig.stop = lambda: calls.append("stop")
    rig.set_power = lambda value: None
    monkeypatch.setattr(ota, "Rig", lambda *a, **kw: rig)
    monkeypatch.setattr(ota, "find_rigctl", lambda: "fake-rigctl")
    monkeypatch.setattr(ota, "_play", lambda *a, **kw: calls.append(kw))
    monkeypatch.setattr(onair, "find_device", lambda *a, **kw: "fake-output")
    monkeypatch.setattr(audio, "warm_output", lambda *a: None)
    monkeypatch.setattr(onair.config, "tx_drive", lambda *a: .5)
    def forbidden(*a, **kw):
        pytest.fail("tune startup opened a device or child")
    fakeclaim.install(monkeypatch, spawner=forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    assert onair.run(args) == 0
    assert calls == [dict(settle=.10, attended_limit_s=7, attended_kind="tune"), "stop"]
