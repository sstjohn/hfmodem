# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The per-modem confidence policy, tested on canned modem events.

``normalize`` is the whole adapter contract creance depends on, and it is pure —
no numpy, no modem import — so it is tested directly here. The audio ``main``
loops that call the real decoders need the off-air rf-corpus recordings, which
CI is not assumed to have, so they run behind a skip.
"""

import contextlib
import json
import os
from dataclasses import replace
import subprocess
import sys
from pathlib import Path

import pytest

from hfmodem.tests import evidence, piped
from creance.monitor import default_specs, device_source
from creance.monitor.activity import CONFIRMED, TENTATIVE
from creance.monitor.runners import besra_runner as besra
from creance.monitor.runners import capture_runner as capture
from creance.monitor.runners import kestrel_runner as kestrel
from creance.monitor.runners import p4_runner as p4
from creance.monitor.runners import shrike_runner as shrike


# -- shrike ------------------------------------------------------------------

def test_shrike_header_and_cs_and_connect_are_confirmed():
    assert shrike.normalize(1.0, "packet", "HEADER ...")["grade"] == CONFIRMED
    assert shrike.normalize(1.0, "cs", "ACK")["grade"] == CONFIRMED
    conn = shrike.normalize(1.0, "connect", "###CONNECT", station="W1AW")
    assert conn["grade"] == CONFIRMED
    assert conn["protocol"] == "PACTOR-1" and conn["station"] == "W1AW"


def test_shrike_connect_naming_no_callsign_is_tentative():
    """A track's instance read ``KO`` off a VARA session: the connect frame has
    no CRC, so only a callsign makes it a decode."""
    assert shrike.normalize(1.9, "connect", "###CONNECT", station="KO")["grade"] == TENTATIVE
    assert shrike.normalize(1.9, "connect", "###CONNECT", station="E")["grade"] == TENTATIVE
    assert shrike.normalize(0.1, "connect", "###CONNECT",
                            station="KE5YTA")["grade"] == CONFIRMED


def test_shrike_bare_pilot_and_fsk_are_tentative():
    assert shrike.normalize(1.0, "detect", "pilot")["grade"] == TENTATIVE
    assert shrike.normalize(1.0, "fsk", "FSK present")["grade"] == TENTATIVE


def test_shrike_cs_protocol_follows_the_modem_not_the_kind():
    """A control signal alone does not make a link PACTOR-3.

    Both protocols have control signals and they are different waveforms:
    PACTOR-1's are four 12-bit codewords in FSK, PACTOR-3's six 20-bit codewords
    in DBPSK on tones 5 and 12. Mapping the event KIND to a protocol made a
    PACTOR-1-only exchange with a real gateway report as "PACTOR-3 active (link
    decoded)" — a confident claim about a protocol that was never on the air.
    shrike says which one it read; the adapter must not overrule it.
    """
    # What the decoder reported wins over the kind, both ways.
    p1 = shrike.normalize(1.0, "cs", "REQ", protocol="PACTOR-1")
    assert p1["protocol"] == "PACTOR-1"
    assert p1["grade"] == CONFIRMED           # still a certain decode
    assert shrike.normalize(1.0, "cs", "ACK",
                            protocol="PACTOR-3")["protocol"] == "PACTOR-3"
    # Fallback for a shrike predating Event.protocol: sniff the text, which was
    # the only place the truth was ever written down.
    assert shrike.normalize(1.0, "cs",
                            "REQ  (0 bit errors, PACTOR-1)")["protocol"] == "PACTOR-1"
    assert shrike.normalize(1.0, "cs", "ACK")["protocol"] == "PACTOR-3"


def test_shrike_protocol_split_p3_vs_p1():
    assert shrike.normalize(1.0, "packet", "")["protocol"] == "PACTOR-3"
    assert shrike.normalize(1.0, "fsk", "")["protocol"] == "PACTOR-1"


def test_shrike_uses_human_tag_labels():
    assert shrike.normalize(1.0, "packet", "")["kind"] == "HEADER"
    # Two tags deliberately disagree with their kind, because the kinds are a
    # published interface and the tags are what an operator reads: `p1reply` is a
    # 1400/1600 burst that nothing decoded and nothing attributed, and `detect`'s
    # only emitter is a PACTOR-2 carrier pair.
    assert shrike.normalize(1.0, "p1reply", "")["kind"] == "P1-BURST"
    assert shrike.normalize(1.0, "detect", "")["kind"] == "P2-PAIR"


def test_shrike_names_a_pactor3_codeword_by_its_number():
    """PACTOR-1's control signals keep the `CS` tag and name themselves in the
    detail; a PACTOR-3 codeword carries its number, which is what an operator
    hunting for PACTOR-3 reads first."""
    assert shrike.normalize(1.0, "cs", "REQ", protocol="PACTOR-3", cs=1)["kind"] == "CS2"
    assert shrike.normalize(1.0, "cs", "CS1/ack", protocol="PACTOR-1", cs=0)["kind"] == "CS"
    assert shrike.normalize(1.0, "cs", "ACK", protocol="PACTOR-3", cs=0,
                            grade=TENTATIVE)["grade"] == TENTATIVE


def test_shrike_detect_takes_its_protocol_from_the_decoder():
    """`detect` is a PACTOR-2 carrier pair and used to be graded PACTOR-3 by a
    lookup default — a field nobody set reading as a confident wrong answer."""
    assert shrike.normalize(1.0, "detect", "",
                            protocol="PACTOR-2")["protocol"] == "PACTOR-2"
    assert shrike.normalize(1.0, "detect", "")["protocol"] == "UNKNOWN"


# -- kestrel -----------------------------------------------------------------

def test_kestrel_matched_gateway_is_confirmed_and_named():
    got = kestrel.normalize(2.0, "CR", "calling N1CALL", "12/13", gateway="N1CALL")
    assert got["grade"] == CONFIRMED
    assert got["station"] == "N1CALL" and got["role"] == "called"


def test_kestrel_resolved_caller_is_confirmed():
    got = kestrel.normalize(2.0, "link-setup", "from K1ABC", "CRC ok",
                            caller="K1ABC")
    assert got["grade"] == CONFIRMED
    assert got["role"] == "caller" and got["station"] == "K1ABC"


def test_kestrel_data_over_is_confirmed_link_activity():
    assert kestrel.normalize(2.0, "DATA over", "512 payload bytes",
                             "CRC ok")["grade"] == CONFIRMED


def test_kestrel_unattributed_handshake_is_tentative():
    got = kestrel.normalize(2.0, "CR", "calling (dest not in gateway list)",
                            "best 3/13")
    assert got["grade"] == TENTATIVE
    assert got["station"] == "" and got["protocol"] == "VARA"


def test_kestrel_unknown_burst_names_no_protocol():
    got = kestrel.normalize(2.0, "unknown", "", "0.4s")
    assert got["grade"] == TENTATIVE and got["protocol"] == "UNKNOWN"


def test_kestrel_one_hot_burst_names_no_protocol():
    """The shape a rec3 short frame has, and so does every other keyed narrowband
    carrier. Graded VARA by the fallback it put 30 VARA lines on five corpus
    recordings holding no VARA at all, the PACTOR-2 reference waveform among them."""
    got = kestrel.normalize(2.0, "one-hot burst", "one peak per column", "0.9s")
    assert got["grade"] == TENTATIVE and got["protocol"] == "UNKNOWN"


def test_kestrel_dbpsk_burst_names_no_protocol():
    """A differential-BPSK collapse on VARA control sub-bands with no token
    pattern resolved. It fires 45 times across seven regression-corpus recordings
    that hold no VARA — 80 m band noise, the PACTOR-1 captures, the PACTOR-3
    reference waveform — against 14 on the three VARA fixtures, so the shape may not carry the
    protocol any more than `one-hot burst` may."""
    got = kestrel.normalize(2.0, "DBPSK burst", "tokens unresolved — longer than "
                            "the 32-45 col token vocabulary", "2.97s, ~278col")
    assert got["grade"] == TENTATIVE and got["protocol"] == "UNKNOWN"


def test_kestrel_control_token_is_tentative_vara():
    got = kestrel.normalize(2.0, "connected-ack-token", "", "BW2300 h1 q0.9")
    assert got["grade"] == TENTATIVE and got["protocol"] == "VARA"


# -- besra -------------------------------------------------------------------

def test_besra_conreq_is_confirmed_and_names_the_caller():
    got = besra.normalize(1.2, "ConReq2000M", True, "> K4PAR-2", "KC3OWM")
    assert got["grade"] == CONFIRMED and got["protocol"] == "ARDOP"
    assert got["station"] == "KC3OWM" and got["role"] == "caller"


def test_besra_data_and_id_frames_are_confirmed():
    assert besra.normalize(3.0, "4PSK.500.100.E", True, "128 B")["grade"] == CONFIRMED
    ident = besra.normalize(3.0, "IDFrame", True, "IO91", "M7TFF")
    assert ident["grade"] == CONFIRMED and ident["role"] == ""


def test_besra_failed_integrity_is_not_a_detection():
    """A frame whose RS/CRC did not validate proved nothing, so it is dropped
    rather than downgraded. ARDOP names a frame with ten 4FSK symbols, which
    VARA and PACTOR energy reaches often enough that besra needs a per-frame-class
    quality floor to hold it off; a failed body check behind such a header is the
    signature of exactly that, not of a weak ARDOP station."""
    assert besra.normalize(1.0, "ConReq500M", False, "> GB7RDG-15", "M7TFF") is None
    assert besra.normalize(1.0, "4FSK.2000.600.E", False, "512 B") is None
    assert besra.normalize(1.0, "ConAck500", False) is None


def test_besra_bare_control_frames_are_tentative():
    """DATAACK/DATANAK/ConAck and friends carry no callsign and no payload CRC,
    so the frame-type header is their whole proof. They are real signal, unproven
    identity — never a confirmed ARDOP link."""
    for name in ("DATAACK", "DATANAK", "IDLE", "DISC", "ConRejBusy", "PingAck"):
        assert besra.normalize(1.0, name, True)["grade"] == TENTATIVE
    assert besra.normalize(1.0, "ConAck500", True,
                           "leader 240 ms")["grade"] == TENTATIVE


# -- every runner, started for real ------------------------------------------
#
# ``normalize`` is pure and every test above it runs without importing a modem,
# which is why they all passed while one of the three ``main`` loops could not
# start at all: the failing import is inside ``main``, and nothing here had ever
# executed one. These two do. They need no corpus — a runner handed immediate EOF
# still performs every import it owns and flushes what it holds — so they run
# everywhere rather than behind the corpus skip the audio tests sit behind.

def _starts(spec) -> subprocess.CompletedProcess:
    """Run one runner to completion on an empty stream, from the tree its spec
    names. ``cwd`` is load-bearing: it is what a runner resolves its own inputs
    against, and it is the difference between this checkout and an installed
    distribution."""
    return subprocess.run([spec.interpreter, spec.runner, *spec.args],
                          cwd=spec.cwd, input=b"", capture_output=True,
                          timeout=300)


@pytest.mark.parametrize("bare", [False, True], ids=["source-tree", "bare-tree"])
@pytest.mark.parametrize("name", ["kestrel", "shrike", "besra", "p4"])
def test_a_runner_reported_available_starts(tmp_path, name, bare):
    """The contract the whole aggregator rests on: a monitor creance says it can
    run must reach the point of reading audio. Where that breaks, a zero from
    this modem is indistinguishable from a quiet band.

    Held against both trees a runner is ever launched in. ``cwd`` is what a
    runner resolves its own inputs against, so the two are different questions:
    the source checkout has the field tools beside it, and an empty directory is
    the smallest honest model of an installed distribution, which does not.
    """
    spec = next(s for s in default_specs(tmp_path if bare else None)
                if s.name == name)
    if not spec.available():
        pytest.skip(f"{name} reports itself unavailable here, which is its own "
                    "honest answer — what it costs is recorded below")
    done = _starts(spec)
    assert done.returncode == 0, done.stderr.decode()[-2000:]


def test_bare_tree_has_the_shipped_runners(tmp_path, monkeypatch):
    """Kestrel, shrike, besra and lanner ship their decode paths.

    P4 requires the corpus collector from the source tree, so a PYTHONPATH that
    carries tools/ is no longer a bare tree.
    """
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if p and not (Path(p) / "corpuslib").is_dir()))
    can = {s.name for s in default_specs(tmp_path) if s.available()}
    assert can == {"kestrel", "shrike", "besra", "lanner"}


# -- besra over real audio ---------------------------------------------------

BESRA = next(s for s in default_specs() if s.name == "besra")
#: The off-air corpus is the one input that is genuinely outside the
#: distribution — a sibling checkout by default, CREANCE_CORPUS_DIR anywhere.
#: `BESRA.cwd` is the tree under test, which in a worktree holds the code and
#: none of the recordings — six tests skipped there for that reason alone.
CORPUS = Path(os.environ.get("CREANCE_CORPUS_DIR", evidence.CORPUS))
FIXTURES = CORPUS / "regress" / "fixtures"
# The full 40.708 s recording yields 31 fields; _055156 is a separate
# 12.118 s recording with nine fields. Both remain external corpus inputs.
P2_STREAM_RECORDING = FIXTURES / "pos_p2_sl3_hb9ak.wav"
p2_stream_live = pytest.mark.skipif(
    not P2_STREAM_RECORDING.is_file(),
    reason="rf-corpus recording regress/fixtures/pos_p2_sl3_hb9ak.wav is not here")

live = pytest.mark.skipif(
    not (BESRA.available() and Path(BESRA.interpreter).exists()
         and FIXTURES.is_dir()),
    reason="besra's interpreter or the rf-corpus fixtures are not here")


def _pcm(path: Path) -> bytes:
    from hfhost.audio import WavReplaySource

    return b"".join(p for _, p in WavReplaySource(path, realtime=False).frames())


def _run(spec, pcm: bytes) -> list[dict]:
    """Run the real runner over audio, driven exactly as ``ModemMonitor`` drives
    it: 48 kHz s16le on stdin, detection JSON out. A bare ``{"heard": s}`` says
    how far the runner has read, and is not a detection."""
    rows = [json.loads(ln) for ln in piped.output_lines(
        [spec.interpreter, spec.runner, *spec.args], pcm, cwd=spec.cwd, timeout=900)]
    return [r for r in rows if set(r) != {"heard"}]


def _detections(fixture: str, spec=BESRA) -> list[dict]:
    return _run(spec, _pcm(FIXTURES / fixture))


def _retuned(pcm: bytes, hz: float, pad_s: float = 0.5) -> bytes:
    """The recording as a sender ``hz`` off tune would have put it on the air:
    the whole passband slid, single-sideband, with quiet either side."""
    import numpy as np
    from scipy.signal import hilbert

    x = np.frombuffer(pcm, "<i2").astype(float)
    pad = np.zeros(int(pad_s * 48000))
    x = np.concatenate([pad, x, pad])
    x = (hilbert(x) * np.exp(2j * np.pi * hz * np.arange(x.size) / 48000)).real
    return np.clip(x, -32767, 32767).astype("<i2").tobytes()


@live
def test_besra_runner_decodes_the_ardop_oracle():
    """The ardopcf reference ConReq500M, whose content is known by construction.
    Both callsigns must survive the 48 kHz stream and the decimation back to the
    12 kHz besra decodes at."""
    got = _detections("oracle_ardop_conreq.wav")
    assert [d["kind"] for d in got] == ["ConReq500M"]
    assert got[0]["grade"] == CONFIRMED and got[0]["protocol"] == "ARDOP"
    assert got[0]["station"] == "M7TFF" and "GB7RDG-15" in got[0]["detail"]


@live
@pytest.mark.parametrize("fixture", ["pos_vara_session.wav",
                                     "oracle_pactor3_dl6maa.wav",
                                     "pos_p1cs_ws8eoc.wav",
                                     "neg_ft8_local.wav",
                                     "neg_noise_chatham.wav"])
def test_besra_runner_is_silent_on_non_ardop_audio(fixture):
    """The failure that matters. ARDOP's frame-type header is ten 4FSK symbols
    and VARA/PACTOR energy has minted phantom acks off it before, so a runner
    that cries ARDOP over another modem's traffic is worse than no runner."""
    assert _detections(fixture) == []


# -- p4 ----------------------------------------------------------------------

def test_p4_only_a_crc_valid_chirp_or_a_bank_word_is_confirmed():
    assert p4.normalize(1.0, "P4-CHIRP-CRC", "", 8.0)["grade"] == CONFIRMED
    assert p4.normalize(1.0, "P4-WORD", "", grade=CONFIRMED)["grade"] == CONFIRMED
    assert p4.normalize(1.0, "P4-ROBUST-CS", "")["grade"] == TENTATIVE
    assert p4.normalize(1.0, "P4-CHIRP-HEADER", "", 8.0)["grade"] == TENTATIVE
    spread = p4.normalize(1.0, "P4-SPREAD", "SF-16 spread 0.356")
    assert spread["grade"] == TENTATIVE and spread["offset_hz"] is None
    assert spread["protocol"] == "PACTOR-4"


# -- offsets over real audio -------------------------------------------------
#
# Each runner's offset is its own decoder's measurement, and each is held here
# against a recording that says what the answer is: a station the corpus already
# names as off tune, a fixture shifted onto the grid by its own construction, or
# the fixture slid by a known amount.

KESTREL = next(s for s in default_specs() if s.name == "kestrel")
SHRIKE = next(s for s in default_specs() if s.name == "shrike")
P4 = next(s for s in default_specs() if s.name == "p4")


def test_registry_track_runner_keeps_indexed_transport(monkeypatch):
    import queue
    from hfhost.audio import Window
    from creance.monitor.channelizer import Channelizer, _Track, tracker_spec
    from creance.monitor.driver import ModemMonitor

    monkeypatch.setattr(ModemMonitor, 'start', lambda self: None)
    window = Window(300, 2900, 'test', 7100000)
    tracker = tracker_spec(SHRIKE, window)
    assert not tracker.indexed
    fan = Channelizer(window, tracker, [SHRIKE], queue.Queue())
    track = _Track(7, 5.0, 1500.0, 600.0, -30.0, '500-wide')
    mon = fan._spawn('shrike', 'pair', track)
    assert mon.spec.name == 'shrike#7/pair'
    assert mon.spec.indexed and mon.indexed


def test_legacy_shrike_name_and_relative_runner_are_raw(tmp_path):
    import queue
    from creance.monitor.driver import ModemMonitor, MonitorSpec, RUNNERS

    legacy = tmp_path / 'shrike_runner.py'
    legacy.write_text('')
    relative_real_runner = os.path.relpath(RUNNERS / 'shrike_runner.py')
    for runner in (str(legacy), relative_real_runner):
        spec = MonitorSpec('shrike', sys.executable, runner, str(tmp_path))
        assert not ModemMonitor(spec, queue.Queue()).indexed
    assert not ModemMonitor(replace(spec, args=('--indexed-v1',)), queue.Queue()).indexed


#: 2026-07-26: our eight connect requests to KB9MMT, its answers, and a third
#: station calling somebody at BW500 two tone bins low at 100.81 s.
KB9MMT_0726 = CORPUS / "offair" / "kb9mmt_reply_20260726" / "rig_rx.wav"


def _live(spec, *paths: Path):
    missing = [p for p in paths if not p.exists()]
    return pytest.mark.skipif(
        not (spec.available() and FIXTURES.is_dir()) or bool(missing),
        reason=f"{spec.name} or its recordings are not here: {missing}")


@_live(KESTREL, KB9MMT_0726)
@pytest.mark.skipif(not (Path(KESTREL.cwd) / "winlink-vara-gateways.csv").exists(),
                    reason="no cached Winlink gateway list to attribute against")
def test_kestrel_reads_the_scanners_shift_onto_the_offset():
    """The handshake scanner finds a preamble at each of seven tone shifts, and the
    shift is the sender's tuning error to the 23.4 Hz tone grid."""
    crs = [d for d in _run(KESTREL, _pcm(KB9MMT_0726)) if d["kind"] == "CR"]
    ours = [d for d in crs if d["station"] == "KB9MMT"]
    third = [d for d in crs if abs(d["t"] - 100.81) < 0.05]
    assert len(ours) == 8 and all(d["offset_hz"] == 0.0 for d in ours)
    assert len(third) == 1 and third[0]["offset_hz"] == -46.9, third


@_live(BESRA)
@pytest.mark.parametrize("hz", [0.0, 37.0, -120.0])
def test_besra_reads_the_leader_offset(hz):
    """The ardopcf ConReq500M is on tune by construction; slid, it reads the slide
    to the leader estimate's own tolerance."""
    got = _run(BESRA, _retuned(_pcm(FIXTURES / "oracle_ardop_conreq.wav"), hz))
    assert [d["kind"] for d in got] == ["ConReq500M"]
    assert abs(got[0]["offset_hz"] - hz) <= 3.0, got[0]


def _pair_offset(x) -> float:
    """The PACTOR-1 pair's offset measured here, independently of the runner:
    each tone's peak within 100 Hz of 1400 and 1600 Hz, off a Hann-windowed
    spectrum zero-padded to 0.2 Hz bins, and the mean of the two deviations."""
    import numpy as np

    n = 1 << max(18, int(np.ceil(np.log2(len(x)))))
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), n))
    f = np.fft.rfftfreq(n, 1 / 48000)
    near = [(f > hz - 100) & (f < hz + 100) for hz in (1400.0, 1600.0)]
    return float(np.mean([f[m][np.argmax(spec[m])] - hz
                          for m, hz in zip(near, (1400.0, 1600.0))]))


@_live(SHRIKE)
def test_shrike_fits_the_pactor1_pair():
    """Each reading agrees with the pair measured here on the same audio, to the
    runner's 5 Hz fit grid: over the whole KE5YTA link, and over WS8EOC's CS1
    burst alone. Every PACTOR-1 line of the link carries one figure, because it
    is a property of the station and not of the frame."""
    import numpy as np

    pcm = _pcm(FIXTURES / "pos_pactor1_local.wav")
    local = [d for d in _run(SHRIKE, pcm) if d["protocol"] == "PACTOR-1"]
    assert any(d["kind"] == "CONNECT" and d["station"] == "KE5YTA" for d in local)
    [offset] = {d["offset_hz"] for d in local}
    assert abs(offset - _pair_offset(np.frombuffer(pcm, "<i2").astype(float))) <= 5.0

    pcm = _pcm(FIXTURES / "pos_p1cs_ws8eoc.wav")
    (cs1,) = [d for d in _run(SHRIKE, pcm) if d["kind"] == "CS"]
    burst = np.frombuffer(pcm, "<i2").astype(float)[
        int(cs1["t"] * 48000):int((cs1["t"] + shrike.FSK_SPAN_S["cs"]) * 48000)]
    assert cs1["protocol"] == "PACTOR-1"
    assert abs(cs1["offset_hz"] - _pair_offset(burst)) <= 5.0


@_live(SHRIKE)
def test_shrike_reads_the_pactor2_marker_pair_and_leaves_pactor3_unplaced():
    """HB9AK was shifted onto 1400/1600 Hz when the fixture was cut, so the truth is
    zero. The marker's bin is a 25 Hz grid and a marker can arm one bin over, so
    every reading is within a bin and most are on it."""
    p2 = [d["offset_hz"] for d in _detections("pos_p2_sl3_hb9ak_055156.wav", SHRIKE)
          if d["protocol"] == "PACTOR-2"]
    assert len(p2) >= 9 and all(abs(o) <= 25.0 for o in p2), p2
    assert p2.count(0.0) > len(p2) / 2, p2
    p3 = [d for d in _detections("pos_pactor3_sl6.wav", SHRIKE)
          if d["protocol"] == "PACTOR-3"]
    assert p3 and all(d["offset_hz"] is None for d in p3
                      if "acquisition RX" not in d["detail"])


#: 2026-09-23, W9SSJ and WS8EOC in PACTOR-3 at SL1 on 80 m, as a KiwiSDR near
#: WS8EOC heard both of them: 12 kHz USB audio, the link 16 Hz low.
WS8EOC_KIWI_0923 = Path(SHRIKE.cwd) / "captures" / "onair-0923-1918" / "witness.wav"


@_live(SHRIKE, WS8EOC_KIWI_0923)
def test_shrike_names_pactor3_control_signals_a_kiwi_heard():
    """rxfront's pilot-pointed read named one control signal and one header
    here. The acquisition names both stations' codewords on their cycle and
    says the two answer instants are one link."""
    got = [d for d in _run(SHRIKE, _pcm(WS8EOC_KIWI_0923)) if d["protocol"] == "PACTOR-3"]
    cs = [d for d in got if d["kind"].startswith("CS") and d["grade"] == CONFIRMED]
    assert len(cs) >= 20 and {"CS1", "CS3", "CS4"} <= {d["kind"] for d in cs}
    assert all(-18.0 <= d["offset_hz"] <= -14.0 for d in cs if d["offset_hz"] is not None)
    assert sum(d["kind"] == "HEADER" for d in got) >= 8
    assert [d["kind"] for d in got].count("SESSION") >= 1


@_live(SHRIKE, WS8EOC_KIWI_0923)
def test_shrike_reads_pactor3_headers_off_the_track_grid():
    """A track's channel is centred on a 100 Hz grid, so its link can sit 50 Hz
    off where the header search gives out at 30. Slid 56 Hz up, the link reads
    +40 Hz in the instance; the codewords place it and the headers follow."""
    track = replace(SHRIKE, args=("--centre", "1500", "--bw", "2800", "--shape", "wide"))
    got = [d for d in _run(track, _retuned(_pcm(WS8EOC_KIWI_0923), 56.0))
           if d.get("protocol") == "PACTOR-3"]
    assert sum(d["kind"] == "HEADER" for d in got) >= 8
    assert all(35.0 <= d["offset_hz"] <= 45.0 for d in got
               if d["kind"].startswith("CS") and d["offset_hz"] is not None)


@_live(SHRIKE)
@pytest.mark.parametrize("fixture", ["pos_vara_dbpsk.wav", "pos_vara_session.wav"])
def test_shrike_says_no_pactor3_codeword_over_vara(fixture):
    """VARA PSK spells control codewords, nine across these two, at +31 and
    +52 Hz. Their comb is flat and no three keep a cycle."""
    assert not [d for d in _detections(fixture, SHRIKE) if d["protocol"] == "PACTOR-3"]


def _dragon_chirp(index: int, hz: float) -> bytes:
    """One of the four recorded Dragon chirps, brought to centre and then moved
    by ``hz``, and set 6 s into a stream so it crosses a block boundary."""
    import numpy as np
    from hfmodem.tests.shrike import corpora
    from scipy.signal import hilbert, resample_poly

    fs, rows, _ = corpora.chirps()
    x = rows[index]
    x = (hilbert(x) * np.exp(2j * np.pi * (hz - corpora.CHIRPS_CFO) * np.arange(x.size) / fs)).real
    x = np.r_[np.zeros(6 * 48000), resample_poly(x, 48000, fs), np.zeros(4800)]
    return (x / np.abs(x).max() * 0.5 * 32767).astype("<i2").tobytes()


@_live(P4)
@pytest.mark.parametrize("index", range(4))
def test_p4_reads_the_chirp_offset(index):
    """Brought to centre, the chirp's truth is 0 Hz, and the dual-lane header search reads it within
    what its 150 ms header resolves, 1 / 0.15 s = 6.7 Hz, plus one step of its
    4 Hz grid. Slid by a known amount, the reading follows the slide to the
    grid."""
    base = _run(P4, _dragon_chirp(index, 0.0))
    assert [(d["kind"], d["grade"]) for d in base] == [("P4-CHIRP-CRC", CONFIRMED)]
    assert abs(base[0]["t"] - 6.0) < 0.01
    assert abs(base[0]["offset_hz"]) <= 1 / 0.15 + 4.0
    for hz in (20.0, -33.0):
        (got,) = _run(P4, _dragon_chirp(index, hz))
        assert abs(got["offset_hz"] - (base[0]["offset_hz"] + hz)) <= 4.0, (hz, got)


def _whole_band_chirps(pcm: bytes) -> list[dict]:
    return [d for d in _run(P4, pcm) if d["kind"].startswith("P4-CHIRP")]


@pytest.mark.skipif(not P4.available(), reason="p4 needs the corpus collector beside it")
def test_p4_reads_a_bpq_gateway_905_hz_up():
    """`pactor4 monitor` heard a BPQ gateway's entry chirps 905 Hz above the
    nominal carriers on 12-12 and read none: the header search mixed at 550 and
    1530 Hz and kept 600 Hz either side. Found in the passband first, both
    chirps of the recording read whole."""
    import numpy as np
    from hfmodem import tests
    from scipy.signal import resample_poly

    with np.load(Path(tests.__file__).parent / "shrike/fixtures/bpq-chirps-1212/excerpt.npz") as z:
        x = resample_poly(z["audio"].astype(float), 48000, int(z["fs"]))
    got = _whole_band_chirps(np.clip(np.rint(x), -32767, 32767).astype("<i2").tobytes())
    assert [(d["kind"], d["grade"]) for d in got] == [("P4-CHIRP-CRC", CONFIRMED)] * 2
    assert [round(d["t"], 1) for d in got] == [0.2, 3.9]
    assert all(abs(d["offset_hz"] - 905.0) <= 8.0 for d in got), got
    assert all("status=0x62" in d["detail"] for d in got)


@pytest.mark.skipif(not P4.available(), reason="p4 needs the corpus collector beside it")
def test_p4_finds_a_chirp_anywhere_in_the_passband():
    """A rendered chirp 640 Hz up, 6 dB over noise in 3 kHz, crossing a block
    boundary: the whole-band runner places and reads it."""
    import numpy as np
    from hfmodem.shrike import p4chirp
    from scipy.signal import hilbert

    chirp = p4chirp.entry_packet(b"[BPQ-6.0.25.1-B2FWIHJM", 0x62)
    chirp = (hilbert(chirp) * np.exp(2j * np.pi * 640.0 * np.arange(chirp.size) / 48000)).real
    # White noise at twice the chirp's power holds a quarter of it in 3 kHz.
    x = np.random.default_rng(1212).normal(0.0, np.sqrt(2 * np.mean(chirp**2)), 10 * 48000)
    x[5 * 48000:5 * 48000 + chirp.size] += chirp
    got = _whole_band_chirps((x / np.abs(x).max() * 0.5 * 32767).astype("<i2").tobytes())
    assert [(d["kind"], round(d["t"], 2)) for d in got] == [("P4-CHIRP-CRC", 5.0)]
    assert abs(got[0]["offset_hz"] - 640.0) <= 8.0


@pytest.mark.skipif(not P4.available(), reason="p4 needs the corpus collector beside it")
def test_p4_reads_a_chat_frame_504_hz_up_as_it_is_heard():
    """`pactor4 monitor` at 14117.0 kHz on 12-19 named NC3Z's link by its
    answer words alone: its SL8 frames sat 504 Hz above the centre, and only a
    recording's pass decoded frames at all."""
    import numpy as np
    from hfmodem import tests
    from hfmodem.tests.evidence import require_input
    from scipy.io import wavfile

    rate, pcm = wavfile.read(require_input(
        Path(tests.__file__).parent / "shrike/fixtures/nc3z-1219-sl8-normal-504hz.wav"))
    # The band's own noise either side, at the level the clip opens on.
    band = np.random.default_rng(1219).normal(0, pcm[:rate // 5].std(), 3 * rate).astype("<i2")
    heard = _run(P4, np.r_[band, pcm, band].tobytes())
    got = [d for d in heard if d["kind"] == "P4-FRAME"]
    assert [(d["grade"], round(d["t"], 1)) for d in got] == [(CONFIRMED, 3.3)]
    assert "SL8 normal short 128B status=0x12" in got[0]["detail"]
    assert abs(got[0]["offset_hz"] - 504.0) < 3
    assert got[0]["text_lines"][0].startswith("115 OK, going to disconnect")
    assert not any(d["kind"] == "P4-NORMAL" for d in heard)


@pytest.mark.skipif(not P4.available(), reason="p4 needs the corpus collector beside it")
@pytest.mark.parametrize("args", [(), ("--exhaustive",)])
def test_p4_prints_a_longpath_greeting(args):
    """K4MSU's link on 12-24 from its entry chirp: longs 4.2 s apart, some sent
    again, one under a carrier."""
    import dataclasses
    import numpy as np
    from hfmodem import tests
    from hfmodem.tests.evidence import require_input
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    rate, pcm = wavfile.read(require_input(
        Path(tests.__file__).parent / "shrike/fixtures/k4msu-1224-longpath-greeting.wav"))
    audio = np.clip(resample_poly(pcm.astype(float), 48000 // rate, 1), -32768, 32767)
    heard = _run(dataclasses.replace(P4, args=(*P4.args, *args)), audio.astype("<i2").tobytes())
    assert [d["kind"] for d in heard] == ["P4-CHIRP-CRC"] + ["P4-FRAME"] * 9
    assert all(d["grade"] == CONFIRMED and d["packet"][3] for d in heard)
    assert ["repeat" in d["detail"] for d in heard] == [
        False, False, True, False, True, True, True, False, False, False]
    assert [line for d in heard for line in d["text_lines"]] == [
        "lcome to K4MSU Winlink", " Gateway at Murray State University", "N5P",
        "Z has 120 daily minutes remaining with K", "4MSU (EM56UO)",
        "{SFI = 88 On 2026-12-23", " 23:00 UTC}", "[WL2K-5.0-B2FWIHJM$]", ";PQ: 1",
        "8982617", "CMS via K4MSU >"]


@pytest.mark.skipif(not P4.available(), reason="p4 needs the corpus collector beside it")
def test_p4_prints_both_of_two_stations_heard_at_once():
    """VE3KPG 400 Hz above K4MSU, 10 s into its greeting: one long of each starts
    within half a second of one of the other's."""
    import numpy as np
    from hfmodem import tests
    from hfmodem.tests.evidence import require_input
    from scipy.io import wavfile
    from scipy.signal import hilbert, resample_poly

    def audio(name):
        rate, pcm = wavfile.read(require_input(Path(tests.__file__).parent / "shrike/fixtures" / name))
        x = resample_poly(pcm / 32768, 48000 // rate, 1)
        return x / x.std()

    one, two = audio("k4msu-1224-longpath-greeting.wav"), audio("ve3kpg-0929-greeting-longs.wav")
    both, at = one.copy(), 10 * 48000
    size = min(len(two), len(one) - at)
    both[at:at + size] += (hilbert(two) * np.exp(
        2j * np.pi * 400 * np.arange(len(two)) / 48000)).real[:size]
    heard = [d for d in _run(P4, (both / abs(both).max() * 30000).astype("<i2").tobytes())
             if d["kind"] == "P4-FRAME"]
    up = [d for d in heard if abs(d["offset_hz"] - 401) < 10]
    assert any(abs(d["t"] - u["t"]) < p4.DEDUP_S for u in up for d in heard if d not in up)


@pytest.mark.parametrize("live", [False, True])
def test_p4_slow_clock_only_limits_live_searches(monkeypatch, capsys, live):
    import io
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[3] / 'tools')
    from corpuslib import detector
    from pchat_watch import p4stream

    searches, words = [], []
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(bytes(4 * 96000))))
    monkeypatch.setattr(p4.Pace, "lag_s", property(lambda self: 600.))
    monkeypatch.setattr(detector, "chirp_events", lambda *args: [])
    monkeypatch.setattr(detector, "chirp_carrier", lambda audio: (0., 0.))
    monkeypatch.setattr(p4stream.Reader, "push", lambda self, audio, *, last, link_only:
                        searches.append(link_only) or ([], []))
    monkeypatch.setattr(p4stream.Reader, "linked", lambda *args: True)
    monkeypatch.setattr(p4, "spreads", lambda *args: [])
    monkeypatch.setattr(p4, "bursts", lambda *args: words.append(True) or ([], []))
    assert p4.main([] if live else ["--recording"]) == 0
    assert searches == [live] * 3
    assert len(words) == (0 if live else 3)
    warnings = capsys.readouterr().err.splitlines()
    assert len(warnings) == int(live)
    if live:
        assert "PACTOR-4" in warnings[0]


def test_p4_pace_counts_audio_taken_in_without_a_wait():
    now = [0.0]
    pace = p4.Pace(lambda: now[0])

    class Stream:
        waits = 0.0

        def read(self, size):
            now[0] += self.waits
            return bytes(size)

    stream = Stream()
    now[0] = 4.0
    pace.read(stream, 96000)
    assert pace.lag_s == 3.0
    stream.waits = .1
    pace.read(stream, 9600)
    assert pace.lag_s == 0.0


PACTORIV_AUDIO1 = CORPUS / "sigidwiki" / "PACTORIVaudio1.mp3"


@_live(P4, PACTORIV_AUDIO1)
def test_p4_names_the_callers_word_and_the_answer():
    """The caller keys its robust short packet three times and the bank names
    each header CALLER20. The answerer's three bursts are the 27-symbol answer
    words the bank has held since cc8d67740 (X27) and 68c16261d (V27, U27)."""
    got = _run(P4, _pcm(PACTORIV_AUDIO1))
    words = [(round(d["t"]), d["detail"].split()[0]) for d in got
             if d["kind"] == "P4-WORD" and d["grade"] == CONFIRMED]
    assert words == [(5, "p4-word:CALLER20"), (6, "p4-word:CALLER20"),
                     (7, "p4-word:CALLER20"), (9, "p4-word:V27"),
                     (10, "p4-word:X27"), (12, "p4-word:U27")]
    assert not any(d["kind"] == "P4-SPREAD" for d in got)


@_live(P4)
@pytest.mark.parametrize("fixture", ["pos_vara_session.wav", "pos_pactor1_local.wav",
                                     "pos_pactor3_sl6.wav", "neg_noise_chatham.wav"])
def test_p4_is_silent_on_other_modes(fixture):
    assert _detections(fixture, P4) == []


# -- capture -----------------------------------------------------------------

_FAKE_SD = '''
import threading, time

BLOCK = 1200

def query_devices(index=None):
    devs = [{"name": "MacBook Pro Microphone", "max_input_channels": 1,
             "max_output_channels": 0},
            {"name": "USB Audio Device", "max_input_channels": 2,
             "max_output_channels": 2}]
    return devs if index is None else devs[index]

class RawInputStream:
    def __init__(self, device=None, channels=1, samplerate=None, dtype=None,
                 callback=None):
        self.device, self.callback = device, callback
        self.stop = threading.Event()

    def _run(self):
        n = 0
        while not self.stop.is_set():
            self.callback(bytes([n % 256]) * (2 * BLOCK), BLOCK, None, None)
            n += 1
            time.sleep(0.01)

    def __enter__(self):
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
'''


def _scripted_card(tmp_path):
    """The fake card's directory: the test guard lets it precede its startup
    only from this test's own HERMETIC_WORK."""
    scripted = Path(os.environ.get('HERMETIC_WORK', tmp_path)) / 'scripted-audio'
    scripted.mkdir(exist_ok=True)
    (scripted / 'sounddevice.py').write_text(_FAKE_SD)
    return scripted


@contextlib.contextmanager
def _capture(tmp_path, device, *, explicit_claim=False):
    if os.name != 'nt':
        proc = _capture_posix(tmp_path, device, explicit_claim=explicit_claim)
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=5)
            proc.stdout.close()
            proc.stderr.close()
        return

    from hfmodem.core import claim
    from hfmodem.core.native import NativeChild

    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(_scripted_card(tmp_path)), os.environ.get('PYTHONPATH', '')]))
    descriptor = claim.acquire('monitor', 'capture')
    admission = launched = child = None
    reader = writer = None
    try:
        admission = claim.inherited(descriptor, launch=True)
        reader, writer = os.pipe()
        launched = claim.spawn(admission, [sys.executable, str(Path(capture.__file__)), device],
                               role='python', handles={'capture_ack': writer}, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        proc = launched.process
        child = NativeChild(proc.pid, launched.child.started, None, proc.stdout, proc.stderr,
                            _process=proc, _win_entry=launched.child)
        os.close(writer)
        writer = None
        with os.fdopen(reader, 'rb') as acknowledgement:
            reader = None
            line = acknowledgement.readline()
        if device == 'USB Audio':
            assert line == b'CLAIM ADMITTED\n', proc.stderr.read()
        yield proc
    finally:
        if child is not None:
            child.terminate()
            assert child.wait_gone(5)
        if launched is not None:
            proc = launched.process
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)
            proc.stdout.close()
            proc.stderr.close()
            launched.child.close()
        if admission is not None:
            admission.failed()
        for fd in (reader, writer):
            if fd is not None:
                os.close(fd)
        claim.release(descriptor)


def _capture_posix(tmp_path, device, *, explicit_claim=False):
    """Supply the inherited claim and separate status pipe required by U7."""
    import fcntl

    (tmp_path / "sitecustomize.py").write_text(
        "from hfmodem.core import claim\n"
        "claim.process_started = lambda pid: 'Sat_Oct_17_12:00:00_2026'\n")
    state = tmp_path / 'state'
    state.mkdir()
    (state / 'rig.claim.cleanup').touch()
    fd = os.open(state / 'rig.claim', os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.pwrite(fd, f'{os.getpid()} Sat_Oct_17_12:00:00_2026 shell test 123 fixture\n'.encode(), 0)
    os.lseek(fd, 123, os.SEEK_SET)
    reader, writer = os.pipe()
    status = fcntl.fcntl(writer, fcntl.F_DUPFD_CLOEXEC, 10)
    os.close(writer)
    package = Path(capture.__file__).resolve().parents[4] / 'hfmodem'
    inherited = filter(None, [os.environ.get('PYTHONPATH')])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
                   map(str, (_scripted_card(tmp_path), *inherited, tmp_path, package))),
               HFMODEM_COEXIST_HARNESS='u7', HFMODEM_STATE_DIR=str(state),
               HFMODEM_CAPTURE_ACK_FD=str(status))
    env.pop('HFMODEM_CLAIM_EXTRAS', None)
    if explicit_claim:
        env['HFMODEM_CAPTURE_CLAIM_FD'] = str(fd)
    else:
        env.pop('HFMODEM_CAPTURE_CLAIM_FD', None)
    runner = str(Path(capture.__file__))
    wrapper = ('import os, runpy, sys; '
               'os.dup2(int(sys.argv[1]), int(os.environ.get("HFMODEM_CAPTURE_CLAIM_FD", "9"))); '
               'sys.argv=sys.argv[2:]; runpy.run_path(sys.argv[0], run_name="__main__")')
    try:
        proc = subprocess.Popen([sys.executable, '-c', wrapper, str(fd), runner, device], env=env,
                                pass_fds=(fd, status), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    finally:
        os.close(fd)
        os.close(status)
    with os.fdopen(reader, 'rb') as acknowledgement:
        line = acknowledgement.readline()
    if device == 'USB Audio':
        assert line == b'CLAIM ADMITTED\n', proc.stderr.read()
    return proc


@pytest.mark.parametrize('explicit_claim', [False, True] if os.name != 'nt' else [False])
def test_the_capture_runner_writes_the_card_straight_through(tmp_path, explicit_claim):
    with _capture(tmp_path, "USB Audio", explicit_claim=explicit_claim) as proc:
        got = proc.stdout.read(4800)

    assert len(got) == 4800
    assert set(got) < set(range(4))          # the fake's first blocks, in order


@pytest.mark.parametrize('explicit_claim', [False, True] if os.name != 'nt' else [False])
def test_the_capture_runner_refuses_a_device_it_cannot_name(tmp_path, explicit_claim):
    """`find_device` is what every transmit path resolves with, and it refuses an
    ambiguous or absent name rather than picking. A sense reading the wrong card
    is a channel verdict about a channel nobody is on."""
    with _capture(tmp_path, "Nothing Here", explicit_claim=explicit_claim) as proc:
        assert proc.wait(timeout=15) != 0
        assert b"no in audio device" in proc.stderr.read()


def test_the_device_source_spawns_that_runner_under_the_runners_interpreter():
    src = device_source("USB Audio Device")
    assert src.cmd[0] == sys.executable
    assert Path(src.cmd[1]).name == "capture_runner.py"
    assert src.cmd[2] == "USB Audio Device"


def test_indexed_transport_roundtrip_and_truncation():
    import io
    from creance.monitor.transport import Record, read_records
    records = [Record('pcm', 3, 480, 2, b'\x00\x01\x02\x03'),
               Record('gap', 3, 482, 19), Record('eof', 3, 501, 0)]
    wire = b''.join(r.encode() for r in records)
    assert list(read_records(io.BytesIO(wire))) == records
    with pytest.raises(ValueError):
        list(read_records(io.BytesIO(wire[:-1])))


@pytest.mark.parametrize('at_eof', [False, True])
def test_driver_overflow_transports_gap_before_audio_or_eof(at_eof, monkeypatch):
    import io
    import queue
    from types import SimpleNamespace
    from creance.monitor.driver import ModemMonitor
    from creance.monitor.transport import read_records
    class Sink(io.BytesIO):
        def close(self):
            pass
    sink = Sink()
    mon = ModemMonitor(replace(SHRIKE, args=('--indexed-v1',)), queue.Queue(), backlog_s=.01)
    mon.proc = SimpleNamespace(stdin=sink)
    mon.alive = True
    if at_eof:
        mon.feed(0, bytes(1920))
        mon.feed(960, b'')
    else:
        mon.feed(0, bytes(960))
        mon.feed(480, bytes(960))
    mon._closing = True
    mon._write()
    rows = list(read_records(io.BytesIO(sink.getvalue())))
    expected = ([('gap', 0, 960), ('eof', 960, 0)] if at_eof else
                [('gap', 0, 480), ('pcm', 480, 480), ('eof', 960, 0)])
    assert [(r.kind, r.t0, r.count) for r in rows] == expected
    lost = 960 if at_eof else 480
    assert mon.dropped_samples == mon.lost_samples == lost and mon.gaps == 1
    heard, calls = _runner_in_process(monkeypatch, rows)
    assert calls[0] == ('gap', 0, lost)
    assert heard[-1]['p2_stats']['lost_samples'] == lost


@p2_stream_live
@pytest.mark.wall_clock
@pytest.mark.parametrize('options', [(), ('--shape', 'pair', '--centre', '1500'),
                                     ('--shape', 'pair', '--centre', '1675')])
def test_p2_runner_replays_ordered_bytes_and_text(options):
    import hashlib
    from creance.monitor.transport import Record
    pcm = _pcm(P2_STREAM_RECORDING)
    if '1675' in options:
        pcm = _retuned(pcm, 175, pad_s=0)
    records = [Record('pcm', 0, i // 2, len(pcm[i:i+4096]) // 2, pcm[i:i+4096])
               for i in range(0, len(pcm), 4096)]
    records.append(Record('eof', 0, len(pcm)//2, 0))
    rows = _run(replace(SHRIKE, args=('--indexed-v1', *options)),
                b''.join(r.encode() for r in records))
    packets = [r for r in rows if r.get('protocol') == 'PACTOR-2' and r.get('kind') == 'HEADER']
    assert len(packets) == 31
    assert hashlib.sha256(b''.join(bytes.fromhex(r['monitor']['field']) for r in packets)).hexdigest() == '18cea0eb5c951d6bb0090e8fb3f81bfb9529835a6e2bc64f507f7b751527d96e'
    assert [r['t'] for r in packets] == sorted(r['t'] for r in packets)
    assert all('text_lines' in r and r['monitor']['ready'] - r['t'] - .72 <= 15.08 for r in packets)
    assert not [r for r in rows if r.get('kind') == 'GAP']
    costs = rows[-1]['p2_stats']['dispatch_seconds']
    assert len(costs) == 7 and max(costs) <= 6
    print('HB9AK runner dispatch seconds:', costs)


def _runner_in_process(monkeypatch, records, argv=('--indexed-v1', '--shape', 'pair', '--centre', '1500')):
    import io
    from hfmodem.shrike import rxfront
    from hfmodem.shrike.p2stream import P2Stream
    monkeypatch.setattr(shrike.sys, 'stdin', type('Input', (), {'buffer': io.BytesIO(b''.join(r.encode() for r in records))})())
    rows, calls = [], []
    monkeypatch.setattr(shrike, '_emit', rows.append)
    monkeypatch.setattr(rxfront, 'decode_events', lambda *a, **kw: iter(()))
    push, gap = P2Stream.push, P2Stream.gap
    def push_record(self, x, t0, **kw):
        calls.append(('pcm', t0, len(x)))
        return push(self, x, t0, **kw)
    def gap_record(self, t0, count=0, **kw):
        calls.append(('gap', t0, count))
        return gap(self, t0, count, **kw)
    monkeypatch.setattr(P2Stream, 'push', push_record)
    monkeypatch.setattr(P2Stream, 'gap', gap_record)
    assert shrike.main(list(argv)) == 0
    return rows, calls


@pytest.mark.parametrize('boundary', ['gap', 'missing', 'overlap', 'restart', 'eof'])
def test_runner_resets_before_later_audio(monkeypatch, boundary):
    from creance.monitor.transport import Record
    records = [Record('pcm', 0, 0, 4800, bytes(9600))]
    epoch, t0 = 0, 9600
    if boundary == 'gap':
        records.append(Record('gap', 0, 4800, 4800))
    elif boundary == 'overlap':
        t0 = 2400
    elif boundary == 'restart':
        epoch, t0 = 1, 0
    if boundary != 'eof':
        records.append(Record('pcm', epoch, t0, 4800, bytes(9600)))
        t0 += 4800
    records.append(Record('eof', epoch, t0, 0))
    rows, calls = _runner_in_process(monkeypatch, records)
    gaps = [r for r in rows if r.get('kind') == 'GAP']
    assert len(gaps) == 1
    at = next(i for i, c in enumerate(calls) if c[0] == 'gap')
    assert calls[0][0] == 'pcm'
    if boundary != 'eof':
        assert calls[at+1][0] == 'pcm' and calls[at+1][1] == t0-4800
    assert rows[-1]['p2_stats']['gaps'] == 1
    assert rows[-1]['p2_stats']['lost_samples'] == (0 if boundary == 'restart' else 2400 if boundary == 'overlap' else 4800)


def test_runner_lag_skip_resets_before_decoding(monkeypatch):
    from creance.monitor.transport import Record
    n = 31 * 48000
    rows, calls = _runner_in_process(monkeypatch, [Record('pcm', 0, 0, n, bytes(2*n)), Record('eof', 0, n, 0)])
    assert calls[0] == ('gap', 0, 25*48000)
    assert calls[1][0:2] == ('pcm', 25*48000)
    assert rows[-1]['p2_stats']['lost_samples'] == 25*48000
    assert rows[-1]['p2_stats']['gaps'] == 1


def test_p2_monitor_never_constructs_a_transmitter(monkeypatch):
    from hfmodem.shrike import onair, ptc, session
    from creance.monitor.transport import Record
    calls = []
    def forbidden(*a, **kw):
        calls.append((a, kw))
        raise AssertionError('monitor entered a session/transmit path')
    monkeypatch.setattr(onair, '_SessionRx', forbidden)
    monkeypatch.setattr(ptc, 'PtcHost', forbidden)
    for name in ('key', 'ptt', 'cat', 'transmit'):
        monkeypatch.setattr(session, name, forbidden, raising=False)
    _runner_in_process(monkeypatch, [Record('pcm', 0, 0, 48000, bytes(96000)), Record('eof', 0, 48000, 0)])
    assert calls == []


def test_dropped_ranges_survive_source_restart(monkeypatch):
    import io
    import queue
    from types import SimpleNamespace
    from creance.monitor.driver import ModemMonitor
    from creance.monitor.transport import read_records
    class Sink(io.BytesIO):
        def close(self):
            pass
    sink = Sink()
    mon = ModemMonitor(SHRIKE, queue.Queue(), backlog_s=.01)
    mon.proc = SimpleNamespace(stdin=sink)
    mon.alive = True
    mon.feed(0, bytes(960))
    mon.feed(480, bytes(960))
    mon.feed(0, bytes(960))
    mon._closing = True
    mon._write()
    rows = list(read_records(io.BytesIO(sink.getvalue())))
    assert [(r.kind, r.epoch, r.t0, r.count) for r in rows] == [
        ('gap', 0, 0, 960), ('gap', 1, 0, 0), ('pcm', 1, 0, 480), ('eof', 1, 480, 0)]
    assert mon.dropped_samples == mon.lost_samples == 960
    heard, calls = _runner_in_process(monkeypatch, rows)
    assert calls[:2] == [('gap', 0, 960), ('gap', 0, 0)]
    assert heard[-1]['p2_stats']['lost_samples'] == 960


def test_p2_serialization_consumes_bytes_before_normalization():
    from hfmodem.shrike.rxfront import Event
    from hfmodem.shrike.p2stream import Metadata
    calls = []
    class Text:
        def lines(self, ev):
            assert ev.packet[2] == b'\x00\xffabc' and ev.monitor.field == b'\x80\x01'
            calls.append(ev)
            return ['decoded text']
    event = Event(1.25, 'packet', 'P2 packet', protocol='PACTOR-2',
                  packet=(3, 17, b'\x00\xffabc', True),
                  monitor=Metadata(field=b'\x80\x01', ready=6.0))
    row = shrike.event_record(event, Text())
    assert calls == [event]
    assert event.packet[2] == b'\x00\xffabc'
    assert row['packet'] == [3, 17, '00ff616263', True]
    assert row['monitor']['field'] == '8001' and row['text_lines'] == ['decoded text']


def test_runner_measures_queue_age(monkeypatch):
    import time
    from creance.monitor.transport import Record
    rows, _ = _runner_in_process(monkeypatch, [
        Record('pcm', 0, 0, 4800, bytes(9600), time.time()-2), Record('eof', 0, 4800, 0)])
    assert rows[-1]['p2_stats']['queue_age_seconds'] >= 2
    assert rows[-1]['p2_stats']['gaps'] == 0


def test_long_p2_slot_holds_heard_watermark_and_merge(monkeypatch):
    import numpy as np
    from creance.monitor.aggregate import _Merge
    from creance.monitor.activity import Detection
    from creance.monitor.transport import Record
    from hfmodem.tests.shrike.test_p2_monitor_stream_1127 import plant
    x, _ = plant(level=0, long=True, count=2, first=.25)
    pcm = np.clip(x[:6*48000] * 32768, -32768, 32767).astype('<i2').tobytes()
    rows, _ = _runner_in_process(monkeypatch, [
        Record('pcm', 0, 0, 6*48000, pcm), Record('eof', 0, 6*48000, 0)])
    heard = [r['heard'] for r in rows if 'heard' in r]
    assert heard and heard[0] <= 4.0
    class Fanout:
        decoded_s = heard[0]
        def place(self, d):
            return d
    merge = _Merge(Fanout())
    marker = Detection(t=4.0, modem='shrike', kind='P2-PAIR',
                       protocol='PACTOR-2', grade=TENTATIVE)
    merge.held.append(marker)
    assert merge.release(False) == []


def test_runner_resets_text_on_p2_track_epoch_change(monkeypatch):
    from creance.monitor.transport import Record
    from hfmodem.shrike.p2stream import Metadata, P2Stream
    from hfmodem.shrike.rxfront import Event
    def packets_on_push(self, x, t0, **kw):
        seen = getattr(self, '_test_packets', 0)
        self._test_packets = seen + 1
        if seen >= 2:
            return []
        return [Event(t0 / 48000, 'packet', 'P2 packet', protocol='PACTOR-2',
                      packet=(3, 0, b'HELLO', True),
                      monitor=Metadata(epoch=seen, ready=(t0 + len(x))/48000))]
    monkeypatch.setattr(P2Stream, 'push', packets_on_push)
    rows, _ = _runner_in_process(monkeypatch, [
        Record('pcm', 0, 0, 4800, bytes(9600)),
        Record('pcm', 0, 4800, 4800, bytes(9600)),
        Record('eof', 0, 9600, 0)])
    packets = [r for r in rows if r.get('packet')]
    assert len(packets) == 2
    assert packets[0]['text_lines']
    assert packets[1]['text_lines'] == packets[0]['text_lines']


def test_runner_detect_from_old_epoch_does_not_reset_packet_text(monkeypatch):
    from creance.monitor.transport import Record
    from hfmodem.shrike.p2stream import Metadata, P2Stream
    from hfmodem.shrike.rxfront import Event

    def events_on_push(self, x, t0, **kw):
        seen = getattr(self, '_test_events', 0)
        self._test_events = seen + 1
        if seen == 0:
            return [Event(5.25, 'packet', 'P2 packet', protocol='PACTOR-2',
                          packet=(3, 0, b'HELLO', True),
                          monitor=Metadata(epoch=1, ready=6))]
        if seen == 1:
            return [Event(6.5, 'detect', 'P2 marker', protocol='PACTOR-2',
                          monitor=Metadata(epoch=0, ready=12)),
                    Event(6.5, 'packet', 'P2 packet', protocol='PACTOR-2',
                          packet=(3, 0, b'HELLO', True),
                          monitor=Metadata(epoch=1, ready=12))]
        return []

    monkeypatch.setattr(P2Stream, 'push', events_on_push)
    rows, _ = _runner_in_process(monkeypatch, [
        Record('pcm', 0, 0, 12*48000, bytes(2*12*48000)),
        Record('eof', 0, 12*48000, 0)])
    packets = [r for r in rows if r.get('packet')]
    assert len(packets) == 2
    assert packets[0]['text_lines']
    assert packets[1]['text_lines'] == []


def test_driver_keeps_indexed_time_and_packet_metadata():
    import io
    import queue
    from types import SimpleNamespace
    from creance.monitor.activity import Detection
    from creance.monitor.driver import ModemMonitor
    row = shrike.normalize(10.5, 'packet', 'P2 field', protocol='PACTOR-2')
    row.update(monitor={'field': '0001', 'epoch': 7, 'ready': 12},
               packet=[3, 1, 'ffff', True], text_lines=['text'])
    mon = ModemMonitor(SHRIKE, queue.Queue())
    mon._clock.mark(10*48000, 1000., 48000)
    mon.proc = SimpleNamespace(stdout=io.BytesIO((json.dumps(row)+'\n'+json.dumps({'heard': 12})+'\n').encode()))
    mon._read()
    got = mon.out.get_nowait()
    assert got.t == 10.5 and got.wall == 1000.5
    assert got.monitor == row['monitor'] and got.packet == row['packet']
    assert got.text_lines == ['text']
    assert Detection.from_json(got.to_json()) == got


def test_lag_skip_includes_channel_filter_delay(monkeypatch):
    from creance.monitor.transport import Record
    first, last = 4800, 31*48000
    rows, calls = _runner_in_process(monkeypatch, [
        Record('pcm', 0, 0, first, bytes(2*first)),
        Record('pcm', 0, first, last, bytes(2*last)),
        Record('eof', 0, first+last, 0)])
    lost = first + last - 6*48000
    assert calls[1] == ('gap', 0, lost)
    assert calls[2][0:2] == ('pcm', lost)
    assert rows[-1]['p2_stats']['lost_samples'] == lost


def test_indexed_writer_handles_short_pipe_writes():
    import io
    import queue
    from types import SimpleNamespace
    from creance.monitor.driver import ModemMonitor
    from creance.monitor.transport import read_records
    class Sink(io.BytesIO):
        def write(self, data):
            return super().write(data[:7])
        def close(self):
            pass
    sink = Sink()
    mon = ModemMonitor(SHRIKE, queue.Queue())
    mon.proc = SimpleNamespace(stdin=sink)
    mon.alive = True
    mon.feed(0, bytes(960))
    mon._closing = True
    mon._write()
    rows = list(read_records(io.BytesIO(sink.getvalue())))
    assert [(r.kind, r.count) for r in rows] == [('pcm', 480), ('eof', 0)]


@p2_stream_live
def test_monitor_driver_replays_p2_stream():
    import hashlib
    import queue
    from creance.monitor.driver import ModemMonitor
    pcm = _pcm(P2_STREAM_RECORDING)
    out = queue.Queue()
    mon = ModemMonitor(replace(SHRIKE, args=('--centre', '1500', '--shape', 'pair')), out, lossy=False)
    mon.start()
    try:
        for at in range(0, len(pcm), 9600):
            mon.feed(at // 2, pcm[at:at+9600])
    finally:
        assert mon.stop(grace=120)
    got = []
    while not out.empty():
        row = out.get_nowait()
        if row.protocol == 'PACTOR-2' and row.kind == 'HEADER':
            got.append(row)
    assert len(got) == 31
    assert hashlib.sha256(b''.join(bytes.fromhex(r.monitor['field']) for r in got)).hexdigest() == '18cea0eb5c951d6bb0090e8fb3f81bfb9529835a6e2bc64f507f7b751527d96e'
    assert [r.t for r in got] == sorted(r.t for r in got)
    assert mon.dropped_samples == mon.gaps == 0
    assert mon.runner_stats['trials'] == 287 and mon.runner_stats['gaps'] == 0


def test_other_runners_still_receive_raw_pcm():
    import io
    import queue
    from types import SimpleNamespace
    from creance.monitor.driver import ModemMonitor, MonitorSpec
    class Sink(io.BytesIO):
        def close(self):
            pass
    sink = Sink()
    mon = ModemMonitor(MonitorSpec('shrike', SHRIKE.interpreter,
                                   'legacy_runner.py', SHRIKE.cwd), queue.Queue())
    mon.proc = SimpleNamespace(stdin=sink)
    mon.alive = True
    mon.feed(48000, b'\x01\x02' * 480)
    mon._closing = True
    mon._write()
    assert sink.getvalue() == b'\x01\x02' * 480


def test_whole_band_runners_say_how_far_they_have_read(monkeypatch):
    """The console says detections in on-air order once every runner has read
    past them, so a whole-band runner says where it stands before its first
    block, where nothing it says later can sit earlier, and after every block."""
    import io
    from creance.monitor.transport import Record
    pcm = bytes(2 * 13 * 48000)
    rows, _ = _runner_in_process(monkeypatch, [Record('pcm', 0, 0, 13 * 48000, pcm),
                                               Record('eof', 0, 13 * 48000, 0)],
                                 argv=['--indexed-v1'])
    heard = [r['heard'] for r in rows if set(r) == {'heard'}]
    assert heard[0] == 0.0 and heard == sorted(heard) and len(heard) >= 3

    said = []
    monkeypatch.setattr(p4, '_emit', said.append)
    monkeypatch.setattr(p4.sys, 'stdin', type('Input', (), {'buffer': io.BytesIO(bytes(2 * 9 * 48000))})())
    assert p4.main([]) == 0
    heard = [r['heard'] for r in said if set(r) == {'heard'}]
    assert heard[0] == 0.0 and heard == sorted(heard) and len(heard) >= 3
