# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A PACTOR-1 sender keeps the phase its call train fixed.

KI0BK 0909-0855 and KB3PCY 1208-1450 answered every call with a CS4 in the
opposite sense. Adopting that sense put the first block on the other phase,
and neither gateway ever read it; KB3PCY 1207-2111 answered in the call's own
sense and granted after the fourth copy. `--p1-setup-phase reply`
keeps the adopting policy for comparison.

Exercise real event delivery, grid aiming and TX rendering. The fixed-sense
peer reader uses an independent bitwise CRC residue, with the opposite-sense
read as a negative control. No devices, realtime waits or full-frame scans.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.shrike import onair, p1rx, pactor1, ptc, rxfront, spec
from hfmodem.shrike.arq import IRS, ISS, State
from hfmodem.shrike.p4probe import EntryProbe
from hfmodem.tests.shrike.test_armdefaults import _armed, _parsed
from hfmodem.tests.shrike.test_p1peer import caller_grid, peer_read

KB3PCY = Path(__file__).parent / "fixtures" / "kb3pcy-1208"


def setup(tmp_path, phase="call", *, p1_only=True, p4=False):
    tx = onair.RadioTx(transmit=False, outdir=tmp_path)
    tx.p1_setup_phase = phase
    if p4:
        tx.p4_probe = EntryProbe(timeout=20.0, values=(7, 38), trigger_word="P1 ACK")
    emitted = []
    tx._tx = lambda audio, what, **kw: emitted.append((audio, what))
    host = ptc.PtcHost(peer=tx, mycall="W9SSJ")
    tx.attach(host)
    host.stay_in_pactor1 = p1_only
    if p4:
        # `--after-connect p1-robust`, the console's --p4-mail arm.
        host.p1_grant_only = host.p4_after_first_ack = True
    raster = caller_grid()
    tx.aim(raster, 14)
    host.arq.on_host_connect("W9SSJ", "KI0BK")
    rx = onair._SessionRx(host)
    return SimpleNamespace(tx=tx, host=host, raster=raster, rx=rx, emitted=emitted)


def answer(s, slot, cs=pactor1.CS_SPEED, *, opposite=True):
    # The observed phase is measured against the original coherent call train,
    # not recomputed from whichever phase the current implementation adopted.
    hear(s, slot, int(bool(slot & 1) ^ opposite), cs)


def hear(s, slot, sense, cs=pactor1.CS_SPEED):
    at = s.raster.rx_due(slot)
    # Like the live loop, aim the upcoming key before delivering RX events:
    # a request may render its retry immediately, before the following tick.
    s.tx.aim(s.raster, slot + 1)
    ev = rxfront.Event(at / onair.FS, "cs", "fixture codeword",
                       protocol="PACTOR-1", cs=cs, sense=sense)
    s.rx._on(ev, anchored=True)
    onair._align_shift(s.raster, s.rx, s.tx, slot + 1, at)


def send(s, slot):
    s.tx.aim(s.raster, slot)
    s.host.tick()
    audio, what = s.emitted[-1]
    assert what.startswith("P1 pkt#"), what
    # RadioTx's renderer supplies 50 ms silence at either end; the fixed-phase
    # reader begins at the first symbol, exactly as its existing peer tests do.
    return audio[round(.05 * onair.FS):]


@pytest.mark.parametrize("phase,opposite,expected", [
    ("reply", True, False), ("call", True, True),
    ("reply", False, True), ("call", False, True),
])
@pytest.mark.parametrize("arm", ["p1", "p4", "upgrade"])
def test_first_emission_phase_and_bytes(tmp_path, phase, opposite, expected, arm):
    s = setup(tmp_path, phase, p1_only=arm == "p1", p4=arm == "p4")
    answer(s, 14, opposite=opposite)
    audio = send(s, 15)
    good = peer_read(audio, shift=int(expected))
    bad = peer_read(audio, shift=int(not expected))
    assert good["ok"], good
    assert good["bytes"] == bytes.fromhex("aa31773973736a0d1e01cd12")
    assert not bad["ok"], bad
    assert s.tx.boundary == 15 * 60000


def kb3pcy_answers():
    meta = json.loads((KB3PCY / "clips.json").read_text())
    fs, pcm = wavfile.read(KB3PCY / "cs4-answers.wav")
    audio = pcm.astype(np.float32) / 32768
    for slot, clip in meta["clips"].items():
        cs = p1rx.cs_anchored(audio[clip["offset"]:clip["offset"] + meta["samples"]], .09, fs)
        yield int(slot), cs


def test_kb3pcy_opposite_answers_leave_the_first_block_on_the_call_phase(tmp_path, capsys):
    s = setup(tmp_path, p1_only=False)
    heard = []
    for slot, cs in kb3pcy_answers():
        assert cs is not None and cs.index == pactor1.CS_SPEED and cs.errors == 0
        # The recording's slots are the harness grid's: odd calls went inverted.
        assert cs.sense != slot & 1
        hear(s, slot, cs.sense)
        heard.append(slot)
    assert heard == [3, 4, 5]
    # Live, slot 6 went inverted to match the answers; KB3PCY never read it.
    audio = send(s, 6)
    assert peer_read(audio, shift=0)["ok"]
    assert not peer_read(audio, shift=1)["ok"]
    assert capsys.readouterr().out.count("we keep the call phase") == 1


def test_cs4_train_and_skipped_slot_keep_call_phase(tmp_path):
    s = setup(tmp_path, p1_only=False)
    for answered, keyed in [(14, 15), (15, 16), (17, 18), (18, 19)]:
        answer(s, answered)
        good = peer_read(send(s, keyed), shift=keyed & 1)
        assert good["ok"] and good["counter"] == 1, good
    assert s.tx.p1_packets == 1
    assert s.tx.p1_seq == [1] * 4


def test_the_first_ack_does_not_hand_the_phase_to_the_peer(tmp_path):
    s = setup(tmp_path)
    answer(s, 14)
    send(s, 15)
    before = s.host.arq._buffer_raw
    answer(s, 15, pactor1.CS_ACK_A)
    assert s.host.arq._buffer_raw < before
    assert s.raster.shift(15) is True
    assert s.tx.invert is False


def test_reply_phase_follows_every_answer(tmp_path):
    s = setup(tmp_path, "reply")
    answer(s, 14)
    assert s.raster.shift(14) is True
    assert s.tx.invert is False


def test_p4_arm_keeps_call_phase_through_the_ack_that_requests_the_probe(tmp_path):
    s = setup(tmp_path, p1_only=False, p4=True)
    answer(s, 14)
    send(s, 15)
    answer(s, 15, pactor1.CS_ACK_A)
    assert s.tx.p4_probe.requested
    assert s.raster.shift(15) is True
    assert s.tx.invert is False


def test_a_changeover_keeps_the_call_phase(tmp_path):
    s = setup(tmp_path)
    answer(s, 14)
    send(s, 15)
    answer(s, 15, pactor1.CS_CHANGEOVER)
    assert s.host.arq.role == IRS
    assert s.raster.shift(15) is True


def test_our_stint_after_a_changeover_keys_on_the_call_phase(tmp_path):
    s = setup(tmp_path)
    answer(s, 14)
    send(s, 15)
    answer(s, 15, pactor1.CS_CHANGEOVER)
    # The gateway hands the link back after its turn, still in its own sense.
    s.host.arq.role = ISS
    for slot in (16, 17):
        answer(s, slot)
    audio = send(s, 18)
    assert s.emitted[-1][1].startswith("P1 pkt#3 200Bd")
    assert peer_read(audio, shift=0, baud=200)["ok"]
    assert not peer_read(audio, shift=1, baud=200)["ok"]


def test_200_baud_repeated_answer_is_not_an_ack(tmp_path):
    s = setup(tmp_path)
    for slot in (14, 15, 16):
        answer(s, slot, pactor1.CS_ACK_A)
        send(s, slot + 1)
    assert s.tx.p1_packets == 1


def test_a_grant_during_entry_keeps_the_call_phase(tmp_path):
    s = setup(tmp_path, p1_only=False)
    s.host.protocol = spec.Protocol.PACTOR3
    s.host.arq.entry_pending = True
    s.host.arq.state = State.CONNECTED
    s.rx.cs_log.append(SimpleNamespace(sense=1, protocol=spec.Protocol.PACTOR1))
    onair._align_shift(s.raster, s.rx, s.tx, 15, s.raster.rx_due(14))
    assert s.raster.shift(14) is False


def test_reply_on_a_mail_arm_names_the_version_skew():
    with pytest.raises(SystemExit, match="console and modem versions differ"):
        onair._p3_mail_defaults(_parsed("--p3-mail", "--p1-setup-phase", "reply"))


@pytest.mark.parametrize("flags", [(), ("--mail-fetch",), ("--p1-grant-only",), ("--pactor1-only",)])
def test_cli_default_is_call(flags):
    assert _armed(*flags).p1_setup_phase == "call"


@pytest.mark.parametrize("flags", [("--p1-grant-only",), ("--pactor3-only",),
                                   ("--p3-uninvited", "--mail-fetch")])
def test_cli_reply_runs_on_any_arm(flags):
    assert _armed(*flags, "--p1-setup-phase", "reply").p1_setup_phase == "reply"


def _resolved(*argv):
    args = _parsed(*argv)
    onair._connect_defaults(args)
    onair._p4_entry_defaults(args)
    onair._arm_defaults(args)
    return args


@pytest.mark.parametrize("flags", [("--connect", "robust", "--after-robust", "p3"),
                                   ("--connect", "robust", "--after-robust", "p4-robust")])
def test_cli_call_phase_on_an_arm_that_leaves_p1_early(flags):
    assert _resolved(*flags).p1_setup_phase == "call"


def test_unmeasured_sense_does_not_move_grid(tmp_path):
    s = setup(tmp_path)
    s.rx.cs_log.append(SimpleNamespace(sense=None))
    onair._align_shift(s.raster, s.rx, s.tx, 15, s.raster.rx_due(14))
    assert s.raster.shift(15) is True
