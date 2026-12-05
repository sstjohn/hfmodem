# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The integration-033 fading realization that exposed late-frame turnaround.

Run with HFINTEROP_SOURCE pointing at the hfinterop checkout with its rolling
Besra adapter (verified with hfinterop 55bd0507899db506ac8a0f0662c1af54c12ce0dc).
The fixture pins integration-033's channel seed and frame-family input gains;
it contains no float output references or sample hashes.
This optional integration test uses only simulated audio, the
native host parser and the sample clock; no radio or sound devices are opened.
The ordinary turnaround tests also pin the failing acquisition timeline without
requiring the external harness.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.slow
def test_seeded_fading_reverse_has_no_duplicates_or_tx_overlap(monkeypatch):
    source = os.environ.get("HFINTEROP_SOURCE")
    if not source:
        pytest.skip("set HFINTEROP_SOURCE for the seeded sample-clock integration")
    monkeypatch.syspath_prepend(source)
    from ardop.besra import Besra
    from ardop.host import encode_data
    from ardop.worker import BoundaryWorker
    from interop_channel import Duplex, spec_from_dict
    from interop_sweep import payload
    from sweep_runner import SampleClock

    config = json.loads((Path(__file__).with_name("fixtures") /
                         "fading-turnaround.json").read_text())
    root = Path(__file__).resolve().parents[5]
    air = []

    class Endpoint:
        sample_quantum = 4
        host_pipe = False

        def __init__(self, side):
            self.side = side
            self.seq = 0
            self.next_event = None
            self.connected = False
            self.got = bytearray()
            station = self.station = Besra(root)
            station.levels = config["levels"]
            emit = station.modem.audio_out

            def transmit(samples):
                emit(samples)
                # Enqueued frames can start after the emission callback. Inspect
                # actual on-air intervals, including trailers, in bus samples.
                start, end, _, _ = station.tx.frames[-1]
                air.append((side, start, end))

            station.modem.audio_out = transmit
            self.worker = BoundaryWorker(station, "besra", station.levels)
            call = "N0CALL" if side == "A" else "N1CALL"
            self.initial_commands = (f"MYCALL {call}", "PROTOCOLMODE ARQ",
                                     "LISTEN TRUE", "ARQBW 500FORCED", "ARQTIMEOUT 120")

        def request(self, request, raw=b""):
            reply, pcm = self.worker.request(request, raw)
            self.next_event = reply.get("next_boundary")
            for event in reply["events"]:
                if event.startswith("CMD CONNECTED "):
                    self.connected = True
                if event.startswith("DATA ARQ "):
                    self.got.extend(bytes.fromhex(event.split()[2]))
            return pcm

        def stage(self, stage, at, heard=None):
            self.request(dict(op="stage", stage=stage, at=at,
                              n=0 if heard is None else len(heard)),
                         b"" if heard is None else np.asarray(heard, "<f8").tobytes())

        def command(self, command, at):
            if command.startswith("SEND "):
                kind, blob = "data", encode_data(bytes.fromhex(command[5:]), "to-modem")
            else:
                kind, blob = "command", (command + "\r").encode()
            self.request(dict(op="host", at=at, host=[dict(
                at=at, seq=self.seq, kind=kind, hex=blob.hex())]))
            self.seq += 1

        def barrier(self, at):
            self.request(dict(op="sync", at=at))

        def pull_tx(self, n, at):
            return np.frombuffer(self.request(dict(op="pull", n=n)), dtype="<f8")

    endpoints = {side: Endpoint(side) for side in ("A", "B")}
    clock = SampleClock(endpoints, Duplex(spec_from_dict(config["channel"]), staged=True))

    def wait(predicate, seconds):
        end = clock.now + seconds * 48000
        while not predicate() and clock.now < end:
            clock.step(end)
        return predicate()

    clock.command("A", "ARQCALL N1CALL 5", 48000)
    assert wait(lambda: all(e.connected for e in endpoints.values()), 31)
    for sender, receiver in [("A", "B"), ("B", "A")]:
        blob = payload(sender, 257, 0)
        for start in range(0, len(blob), 256):
            clock.command(sender, "SEND " + blob[start:start + 256].hex(), clock.now)
        assert wait(lambda: bytes(endpoints[receiver].got) == blob, 60), {
            side: len(e.got) for side, e in endpoints.items()}
    # Continue through the final ACK and possible retries, so a briefly correct
    # prefix cannot hide a later duplicate or a response emitted after delivery.
    end = clock.now + 10 * 48000
    while clock.now < end:
        clock.step(end)
    for side, peer in [("A", "B"), ("B", "A")]:
        assert bytes(endpoints[side].got) == payload(peer, 257, 0)
    overlaps = [(a, b) for a in air for b in air
                if a[0] == "A" and b[0] == "B"
                and max(a[1], b[1]) < min(a[2], b[2])]
    assert not overlaps, overlaps
