# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Sideband sense and cycle carrier exchange are independent involutions."""
import numpy as np
import pytest
from scipy.signal import hilbert

from hfmodem.shrike import onair, p2rx, pactor2, placement, robust, spec
from hfmodem.shrike.spec import Protocol

FS = 48000
CENTRE = 1500.0


def _invert(samples):
    return np.real(np.conj(hilbert(samples)) * np.exp(
        4j * np.pi * CENTRE * np.arange(samples.size) / FS))


def _field(path):
    return pactor2.build_field(bytes(i % 256 for i in range(path.crc_bytes - 2)), path)


@pytest.mark.parametrize("level", range(4), ids=lambda n: f"sl{n + 1}")
@pytest.mark.parametrize("long_frame", [False, True], ids=["short", "long"])
@pytest.mark.parametrize("swapped", [False, True], ids=["home", "swapped"])
@pytest.mark.parametrize("inverted", [False, True], ids=["upright", "inverted"])
def test_single_cycle(level, long_frame, swapped, inverted):
    path = (pactor2.PATHS_LONG if long_frame else pactor2.PATHS)[level]
    field = _field(path)
    samples = np.pad(pactor2.data_burst(field, path, swapped=swapped, fs=FS),
                     (FS // 4, FS // 2))
    if inverted:
        samples = _invert(samples)
    marker = max(p2rx.find_markers(samples, FS), key=lambda m: m[4])
    assert marker[2] == pactor2.marker_index(level, long_frame, field[-3] & 1)
    assert marker[3] == (-1 if inverted else 1)
    assert marker[5] == (swapped ^ inverted)
    got = p2rx.decode_expected_burst(samples, FS)
    assert got is not None
    assert got[1] == path
    assert got[2] == field
    assert got[3] == p2rx.CENTRE_BIN_PAIR


@pytest.mark.parametrize("level", range(4), ids=lambda n: f"sl{n + 1}")
@pytest.mark.parametrize("long_frame", [False, True], ids=["short", "long"])
@pytest.mark.parametrize("inverted", [False, True], ids=["upright", "inverted"])
def test_recording_grid(level, long_frame, inverted):
    path = (pactor2.PATHS_LONG if long_frame else pactor2.PATHS)[level]
    cycle = p2rx.CYCLE_LONG_S if long_frame else p2rx.CYCLE_S
    field = _field(path)
    samples = np.zeros(round((.5 + 2 * cycle) * FS))
    for index in range(2):
        burst = pactor2.data_burst(field, path, swapped=bool(index), fs=FS)
        at = round((.25 + index * cycle) * FS) - pactor2.pulse_lead(FS)
        samples[at:at + burst.size] = burst
    if inverted:
        samples = _invert(samples)
    got = p2rx.decode_bursts(samples, FS, level, long_frame)
    assert [f for _, f in got] == [field, field]


def _sense(inverted):
    """Upright reads use the default sense, so they read the same on a receiver
    that predates the argument."""
    return {"sense": -1} if inverted else {}


@pytest.mark.parametrize("entry", range(7))
@pytest.mark.parametrize("swapped", [False, True], ids=["home", "swapped"])
@pytest.mark.parametrize("inverted", [False, True], ids=["upright", "inverted"])
def test_control_signal(entry, swapped, inverted):
    samples = np.pad(pactor2.control_signal(entry, swapped=swapped, fs=FS),
                     (FS // 4, FS // 4))
    at = FS // 4 + pactor2.pulse_lead(FS)
    if inverted:
        samples = _invert(samples)
    got = p2rx.control_signal_at(samples, at, FS, swapped=swapped,
                                entries=tuple(range(7)),
                                **_sense(inverted))
    assert got is not None and got[:2] == (entry, 0)
    assert abs(got[2] - at) <= FS * p2rx.CS_SLACK_FRAMES / p2rx.ACQ_RATE


@pytest.mark.parametrize("entry", robust.P2_ENTRIES)
@pytest.mark.parametrize("swapped", [False, True], ids=["home", "swapped"])
@pytest.mark.parametrize("inverted", [False, True], ids=["upright", "inverted"])
def test_robust_control(entry, swapped, inverted):
    samples = np.pad(pactor2.control_signal(entry, swapped=swapped, fs=FS),
                     (FS // 4, FS // 4))
    at = FS // 4 + pactor2.pulse_lead(FS)
    if inverted:
        samples = _invert(samples)
    got = robust.acquire(samples, at, fs=FS, radius=FS // 400,
                         preferred_swap=swapped, **_sense(inverted))
    assert got is not None and got.entry == entry and got.errors == 0
    assert got.swapped == (swapped ^ inverted)
    words = robust.read_p2(samples, at + round(.020 * FS), fs=FS,
                           **_sense(inverted))
    assert words and all(word.entry == entry for word in words)
    assert all(word.swapped == (swapped ^ inverted) for word in words)


@pytest.mark.parametrize("swapped", [False, True], ids=["home", "swapped"])
def test_inverted_control_without_sense_is_refused(swapped):
    samples = np.pad(pactor2.control_signal(0, swapped=swapped, fs=FS),
                     (FS // 4, FS // 4))
    at = FS // 4 + pactor2.pulse_lead(FS)
    assert p2rx.control_signal_at(_invert(samples), at, FS, swapped=swapped) is None


def test_session_uses_decoded_inverted_marker_for_next_control():
    from hfmodem.tests.shrike.test_p2session import _linked

    host, _ = _linked()
    host.protocol = Protocol.PACTOR2
    rx = onair._SessionRx(host, tag="TEST")
    assert rx.p2_sense == 1
    path = pactor2.PATHS[1]
    field = pactor2.build_field(
        placement.field_info(b"TEST", path.crc_bytes - 3, spec.status_byte(1)), path)
    burst = np.pad(pactor2.data_burst(field, path, fs=FS),
                   (FS // 4, FS // 2))
    assert rx._p2_packet(_invert(burst)) is not None
    assert rx.p2_sense == -1
    samples = np.pad(pactor2.control_signal(0, fs=FS),
                     (FS // 4, FS // 4))
    at = FS // 4 + pactor2.pulse_lead(FS)
    ev = rx._p2_cs(_invert(samples), at)
    assert ev is not None and ev.cs == 0


@pytest.mark.parametrize("inverted", [False, True], ids=["upright", "inverted"])
def test_faded_repeats_combine(inverted):
    from hfmodem.tests.shrike.test_p2_memory_live import _faded

    memory = p2rx.BurstMemory()
    results = []
    # Both markers must arm, or this would test acquisition instead of combining.
    for seed in ((3, 4) if inverted else (1, 3)):
        samples, field = _faded(seed)
        if inverted:
            samples = _invert(samples)
        assert p2rx.find_markers(samples, FS, p2rx.MARKER_ARM)
        assert p2rx.decode_expected_burst(samples, FS) is None
        results.append(p2rx.decode_expected_burst(samples, FS, memory=memory))
    assert results[0] is None
    assert results[1] is not None and results[1][2] == field


@pytest.mark.parametrize("inverted", [False, True], ids=["upright", "inverted"])
def test_packet_line_names_an_inverted_sense(inverted):
    from hfmodem.tests.shrike.test_p2session import _linked

    host, _ = _linked()
    host.protocol = Protocol.PACTOR2
    rx = onair._SessionRx(host, tag="TEST")
    path = pactor2.PATHS[1]
    field = pactor2.build_field(
        placement.field_info(b"TEST", path.crc_bytes - 3, spec.status_byte(1)), path)
    burst = np.pad(pactor2.data_burst(field, path, fs=FS), (FS // 4, FS // 2))
    ev, _ = rx._p2_packet(_invert(burst) if inverted else burst)
    assert ev.text.endswith(" sense=-1  [CRC-VALID]" if inverted else "'  [CRC-VALID]")
