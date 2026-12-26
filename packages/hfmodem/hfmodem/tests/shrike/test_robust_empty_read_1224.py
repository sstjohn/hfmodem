# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Receive windows that come back empty, and robust answers decoded too late."""
from contextlib import ExitStack

import numpy as np
import pytest

from hfmodem.shrike import onair
from hfmodem.tests.shrike import test_p4_robust_callee_1222 as robust
from hfmodem.tests.shrike.test_p4_first_answer_lost_1224 import CYCLE, FS, no_capture  # noqa: F401

STEP = round(.6 * FS)


@pytest.mark.parametrize('size', [0, 1, 100, 4000])
def test_short_receive_windows(size):
    from hfmodem.shrike import p1rx, p2rx, p3rx, p4receiver, robust as bridge, rxfront

    audio = np.zeros(size, np.float32)
    assert not p1rx.search_calls(audio, 'NC3Z')
    assert p1rx.acquire_control_signal(audio, 0, .1) is None
    assert p1rx.sweep_robust_answer(audio, 0, .1) is None
    assert not list(rxfront.decode_events(audio))
    assert rxfront.decode_expected_p1_packet(audio) is None
    assert rxfront.decode_expected_packet(audio) is None
    assert not p3rx.decode_p3_packets(audio).packets
    assert not p3rx.decode_body(audio, 0).packets
    assert not p3rx.decode_headed(audio, 0, size)[0].packets
    assert not p3rx.decode_changeover_details(audio, 0)[0]
    receiver = p4receiver.P4Receiver(admitted=True, breakin=True)
    assert receiver.read_opening(audio, 0, 0) is None
    assert not receiver.read_partial(audio, 0, deadline=6000)
    assert not receiver.read_window(audio, 0, whole=True)
    receiver.expect_peer_packets(0)
    assert not receiver.read_window(audio, 0, whole=True)
    assert not receiver.read_breakin(audio, 0, carrier_end=0)
    assert bridge.read_p2(audio, 0) is None
    assert not bridge.Bridge('KJ5XF', 0, counter=2).read(audio, 0, 0, 0)[0]
    assert bridge.hear_caller(audio, 0, 6000, reach=1200) is None
    assert bridge.acquire(audio, 0, radius=1200) is None
    assert not p2rx.find_markers(audio)
    assert not p2rx.decode_bursts(audio)
    assert p2rx.decode_expected_burst(audio) is None
    assert p2rx.control_signal_at(audio, 0) is None
    assert p2rx.changeover_body(audio, 0, bin_pair=p2rx.CENTRE_BIN_PAIR, swapped=False) is None
    if size <= 1:
        assert p2rx.bin_phasors(audio, 44100).shape == (0, 32)


@pytest.mark.parametrize('misses,empty,step', [
    (0, True, 0), (1, True, STEP), (2, True, STEP), (1, False, STEP),
    (1, True, round(.074 * FS)),
])
def test_robust_opening_retry(tmp_path, monkeypatch, misses, empty, step):
    repeats = max(1, misses)
    delay = repeats * CYCLE
    reads = []

    class Opening(robust.Duplex):
        LAT = round(.012 * FS)

        def read_ready(self):
            if not reads:
                # Repeat the opening before the recorded callsign and move
                # the live caller's first P4 slot by the same whole cycles.
                at, end = 3 * FS, round(4.2 * FS)
                self.audio[at + delay:end + delay] = self.audio[at:end].copy()
                self.audio[at:at + delay] = np.tile(self.audio[at - CYCLE:at], repeats)
            audio = super().read_ready()
            if len(reads) < repeats:
                reads.append(self.now)
                if misses:
                    self.spend(step)
                if empty:
                    return audio[:0]
            return audio

    probe = onair._run_p4_probe

    def delayed(tx, live, raster, **kwargs):
        live._advance(live.now + delay)
        live.flush()
        tx.aim(raster, tx.slot + repeats)
        return probe(tx, live, raster, **kwargs)

    monkeypatch.setattr(robust, 'Duplex', Opening)
    monkeypatch.setattr(onair, '_run_p4_probe', delayed)
    with ExitStack() as stack:
        ended, ours, theirs, _, tx, (near, _) = robust.paired(tmp_path, stack)
    for reason in ended.values():
        if isinstance(reason, BaseException):
            raise reason
    assert len(reads) == repeats
    # A few ms late is still inside the slot; a whole step is not.
    late = 0 < step < STEP
    assert sum(refused for _, refused, _ in tx.labels) == (0 if late else misses)
    fsk = [69312] if misses and not late else [69312, 69312 + CYCLE + (160 if late else 0)]
    assert near[:len(fsk) + 2] == fsk + [127820 + delay, 187878 + delay]
    assert ended == {'callee': 0, 'caller': 'peer closed'}
    assert ours == b'kj5xf\r' + robust.REPLY
    assert theirs == robust.GREETING
