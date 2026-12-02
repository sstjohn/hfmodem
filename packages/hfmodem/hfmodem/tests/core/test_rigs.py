# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The rig table. What is asserted here is that it is complete, because the way
it went wrong was a copy that silently lacked a field its readers defaulted."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from hfmodem.core.rigs import RIGS


@pytest.mark.parametrize("name", sorted(RIGS))
def test_every_rig_carries_what_a_keying_path_reads(name):
    """A reader that has to `.get("settle", ...)` substitutes a value measured on
    another radio. The FT-891 spent a while keying on the X6100's 0.40 that way."""
    r = RIGS[name]
    assert {"model", "mode", "settle"} <= set(r)
    assert isinstance(r["model"], int) and r["settle"] > 0
    # The generic row delegates CAT to an operator-managed daemon and supplies
    # no keying line (§2.2). Its serial settings are not facts in this table.
    if name == "generic" and not r.get("ptt_port"):
        assert r["cat"] == "rigctld"
        return
    # The onboard X6100 has no serial CAT: the guard reads the base for it.
    if r.get("cat") == "x6100_base":
        assert r["ptt_backend"] == "i2c" and r["note"]
        return
    assert {"baud", "note"} <= set(r)
    assert r["baud"] > 0


def test_the_settle_values_are_per_rig():
    assert RIGS["ft891"]["settle"] == 0.04       # external dongle, no codec re-init
    assert RIGS["x6100"]["settle"] == 0.145


def test_only_a_rig_with_a_second_serial_interface_declares_one():
    for name, r in RIGS.items():
        if name == "generic":
            # This is optional line wiring, not a measured hardware assertion.
            assert r["ptt_backend"] == "cat" and r["ptt_iface"] == 1
        elif r.get("ptt_type") == "RTS":
            assert "ptt_iface" in r, name
        else:
            assert "ptt_iface" not in r, name


def test_the_shell_rig_lookup_runs_silently(tmp_path):
    env = {k: v for k, v in os.environ.items()
           if k not in {"HFMODEM_STATION", "HFMODEM_RIG", "CAT_PORT", "PTT_PORT"}}
    env.update(CAT_PORT=str(tmp_path / "cat"), PTT_PORT=str(tmp_path / "ptt"))
    run = subprocess.run([sys.executable, "-m", "hfmodem.core.rigs"], env=env,
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0 and run.stderr == "", run


def test_x6100_profile_facts():
    r = RIGS["x6100"]
    assert (r["model"], r["baud"], r["cat"]) == (3087, 19200, "x6100_pc")
    assert (r["max_watts"], r["min_watts"]) == (10, 1)
    assert not {"ptt_type", "ptt_iface", "ptt_port", "audio_device"} & r.keys()
    assert r["tx_latency_status"] == "UNMEASURED"


def test_g90_profile_facts():
    r = RIGS["g90"]
    assert (r["model"], r["baud"], r["cat"]) == (3088, 19200, "civ")
    assert (r["max_watts"], r["min_watts"]) == (20, 1)
    assert not {"ptt_type", "ptt_iface", "ptt_port", "audio_device"} & r.keys()
    assert r["tx_latency_status"] == "UNMEASURED"
    assert r["settle"] == 0.10 and r["tr_switch_s"] == 0.070
    assert "VOX" in r["note"] and "receive-only" in r["note"]


@pytest.mark.parametrize("name,settle,tr,ceiling", [
    ("x6100", .145, .110, None), ("x6100_stock", .145, .110, None),
    ("x6100_relay", .050, .065, 60.0),
])
def test_x6100_pc_profiles(name, settle, tr, ceiling):
    from hfmodem.core.rigs import resolve_profile
    assert RIGS["x6100"] is RIGS["x6100_stock"]
    _, profile, _ = resolve_profile(name, environ={})
    assert profile["identity"] == "x6100"
    assert (profile["model"], profile["baud"], profile["mode"]) == (3087, 19200, "PKTUSB")
    assert (profile["cat"], profile["ptt_backend"]) == ("x6100_pc", "cat")
    assert (profile["settle"], profile["tr_switch_s"], profile["tr_recovery_slack_s"]) == (settle, tr, .020)
    assert (profile["tx_latency_ms"], profile["tx_latency_status"]) == (0, "UNMEASURED")
    assert profile.get("key_ceiling_s") == ceiling
    assert profile["audio_chain"] == "x6100_usb" and profile["tune_carrier"]
    assert (profile["min_watts"], profile["max_watts"]) == (1, 10)
    assert profile["readback"] == RIGS["x6100"]["readback"]
    assert profile["readback"]["rig_levels"] == (
        "PREAMP", "ATT", "AF", "RF", "SQL", "AGC", "NR", "RFPOWER", "RAWSTR", "ALC", "SWR")
    assert profile["readback"]["rig_funcs"] == ("NB", "NR", "ANF", "MN", "COMP", "MON", "VOX")
    assert profile["readback"]["meters"] == ("RAWSTR", "ALC", "SWR")
    assert "provisional" in profile["note"] and "PC CAT keying observed with the R1CBU GUI" in profile["note"]
    assert "factory firmware unmeasured" in profile["note"]
