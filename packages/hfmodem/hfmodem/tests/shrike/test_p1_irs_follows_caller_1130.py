# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A called station re-locks to its caller's packets when the caller moves.

Bench 2026-11-30, S1, our PACTOR-1 at both ends: the caller's connect budget
ran out, it went quiet and re-placed its grid, and its data packets then
arrived 54-63 ms later in the cycle than its call frames had. The called grid
stayed where the call put it, so every hold window closed 18-27 ms before the
packet ended and no packet's CRC was ever read. The responder locks to the
master's bursts (pactor1-timing.md sec 8); these hold it to that.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.core import capture_identity, wav
from hfmodem.shrike import onair, p1rx, pactor1, ptc, spec
from hfmodem.tests.evidence import RECORD, require_input

FS = onair.FS
SLOT_N = round(spec.CYCLE_SHORT_S * FS)
PACKET_N = round(spec.P1_PACKET_S * FS)
SETTLE, HOLDBACK_N = 0.050, 660        # the X6100 arm's settle and holdback
PAYLOAD = b"1w9ssj-1\rFT-891 to X6100 S1"
FIELD = PAYLOAD[:pactor1.DATA_FIELD[200]]   # what one 200 Bd packet carries

# The X6100's receive stream from that arm. Our own transmissions at both ends
# on a bench, so it stays with the bench rather than in the fixtures.
S1_X6100 = (RECORD.parent / "bench-1130" / "runs" / "s1-x6100"
            / "stream-l7278-20261201T0407Z-s00000000000000000000.flac")
S1_CUT_S = (51.6, 96.0)     # the call, the caller's hush, and its moved packets


def _air(shift_s, cycles: int, seed: int = 7) -> tuple[np.ndarray, int]:
    """A call at `t0`, then one packet a cycle on its grid moved by `shift_s`,
    or by `shift_s(k)` in cycle `k`."""
    moved = shift_s if callable(shift_s) else (lambda k: shift_s)
    rng = np.random.default_rng(seed)
    t0 = FS
    air = rng.normal(0, 0.003, t0 + (cycles + 2) * SLOT_N).astype(np.float32)
    call = pactor1.connect_signal("W9SSJ", lead_s=0, tail_s=0)
    air[t0:t0 + call.size] += call
    packet = pactor1.packet_signal(PAYLOAD, 200, packet_count=1, bits45=3,
                                   lead_s=0, tail_s=0)
    for k in range(1, cycles + 1):
        at = t0 + k * SLOT_N + round(moved(k) * FS)
        air[at:at + packet.size] += packet
    return air, t0


def _hold(air: np.ndarray, t0: int, cycles: int) -> list[tuple[bool, str]]:
    """Each hold window's read, as the IRS loop takes it: up to its own key."""
    call = p1rx.decode_connect(air[t0 - FS // 10:t0 + PACKET_N + FS // 10])
    assert call is not None and call.callsign == "W9SSJ"
    grid = onair._called_grid(t0, call, SETTLE, offset_n=0)
    held = []
    for slot in range(1, cycles + 1):
        key = grid.boundary(slot)
        lo, hi = key - SLOT_N, key - round(SETTLE * FS) - HOLDBACK_N
        seg = air[lo:hi]
        bursts = onair._peer_bursts(seg, lo)
        read = any(p.payload == FIELD for p in p1rx.decode_p1_packets(seg))
        line = grid.update([at for at, _ in bursts], seg, lo, linked=True,
                           bursts=bursts)
        held.append((read, line or ""))
    return held


@pytest.mark.parametrize("shift_s", [0.054, 0.063])
def test_the_called_grid_follows_a_caller_that_moved(shift_s):
    held = _hold(*_air(shift_s, 8), 8)
    reads = [read for read, _ in held]
    assert not any(reads[:2]), "the window was never short to begin with"
    assert all(reads[2:]), [line for _, line in held]
    assert sum("FOLLOWED THE CALLER" in line for _, line in held) == 1


def test_a_caller_on_its_call_grid_moves_nothing():
    """The other half: a caller that never moved is read on the call's grid
    from the first packet, and the grid is re-placed by none of them."""
    held = _hold(*_air(0.0, 6), 6)
    assert all(read for read, _ in held)
    assert not any("FOLLOWED THE CALLER" in line for _, line in held)


def test_one_packet_off_the_grid_is_not_a_caller():
    """A single packet-length burst on a new phase is a reading, not a peer:
    two cycles have to agree before the grid moves."""
    held = _hold(*_air(lambda k: 0.054 if k == 3 else 0.0, 6), 6)
    assert [read for read, _ in held] == [True, True, False, True, True, True]
    assert not any("FOLLOWED THE CALLER" in line for _, line in held)


def test_the_bench_irs_reads_the_moved_callers_first_packet(monkeypatch, tmp_path):
    """The S1 arm itself, from the call to the caller's eighth moved packet,
    through the whole answer path: the grid follows the caller, the first
    packet is read, and its first line names the caller."""
    source = _bench_source(S1_X6100)
    lo, hi = (round(t * FS) for t in S1_CUT_S)
    cut = tmp_path / "s1-x6100.wav"
    wavfile.write(cut, FS, wav.read(source, start=lo, stop=hi).astype(np.float32))
    hosts = []

    class Host(ptc.PtcHost):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            hosts.append(self)

    monkeypatch.setattr(onair, "PtcHost", Host)
    monkeypatch.setattr(sys, "argv", [
        "shrike.onair", "--mycall", "W9SSJ", "--answer", "3", "--pactor1-only",
        "--hold", "40", "--replay", str(cut), "--outdir", str(tmp_path / "out")])
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        assert onair.main() == 0
    out = log.getvalue()
    assert f"20B {FIELD!r}  [CRC-VALID" in out, out[-3000:]
    host, = hosts
    assert host.arq.dxcall == "W9SSJ-1"
    assert out.count("FOLLOWED THE CALLER") == 1


def _bench_source(path):
    source = require_input(path)
    root = next((p for p in source.parents if (p / capture_identity.MANIFEST).exists()), None)
    if root is not None:
        try:
            capture_identity.load(root)
        except FileNotFoundError as exc:
            record = json.loads((root / capture_identity.MANIFEST).read_bytes())
            # Only an absent external registered root is optional. A missing
            # manifest inside a present root or an invalid identity still fails.
            if exc.filename not in {row['path'] for row in record['roots'].values()}:
                raise
            require_input(Path(exc.filename))
            raise
    return source


def test_bench_capture_requires_external_roots_but_validates_present_ones(tmp_path):
    import shutil
    root, transcript = tmp_path / 'capture', tmp_path / 'transcript'
    capture_identity.allocate({'capture': root, 'transcript': transcript}, {'modem': 'capture'})
    source = root / 'stream.wav'
    source.touch()
    assert _bench_source(source) == source
    manifest = transcript / capture_identity.MANIFEST
    manifest.write_text('{}')
    with pytest.raises(capture_identity.IdentityError):
        _bench_source(source)
    shutil.rmtree(transcript)
    with pytest.raises(pytest.skip.Exception, match='transcript'):
        _bench_source(source)
