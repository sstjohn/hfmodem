# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""P2 prefix detection, replay admission and historical waveform references.

The former direct-entry gap replays were replaced by bridge admission tests:
FSK robust answers and P2 CS1 alone must never key a P3 entry.
"""
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import poisson

from hfmodem.shrike import onair, p2rx, p3acquire, robust, session
from hfmodem.tests.float_reference import fingerprint, assert_fingerprint
from hfmodem.tests.shrike import test_robust_first_answer_1117 as first
from hfmodem.tests.shrike.test_robust_p3_after_answer_1122 import _tape

FS, SLOT = first.FS, first.SLOT
PHASE = round(.9853125 * FS)
BRIDGE_CUT, SHORT_CUT = 1176.0, 1173.3
"""The bridge loop's deadline, and one callback in front of it."""
TAKE_MS = onair.TX_ADMIT_RESERVE_S / 2 * 1e3
"""What `robust.p2_take` may spend: half the admission reserve."""


def _run(tmp_path, monkeypatch, peer, *, tape=None, flags=()):
    """Drive the admitted bridge and record its device-free TX seam."""
    _tape(peer)
    if tape is not None:
        monkeypatch.setattr(first, '_tape', lambda _: tape)
    sent = []
    key = onair.RadioTx._tx

    def tx(self, audio, what, *a, **kw):
        assert not self.transmit and self.rig is None
        record = (self.slot, self.boundary, what, fingerprint(audio))
        result = key(self, audio, what, *a, **kw)
        if not self.refused:
            sent.append(record)
        return result

    monkeypatch.setattr(onair.RadioTx, '_tx', tx)
    log = first._replay(tmp_path, monkeypatch, peer, 'p3', hold=12, flags=flags)[2]
    return SimpleNamespace(sent=sent, keyed=sent, log=log)


BASE_PATH = Path(__file__).parent / 'fixtures/robust-p2-invite-base-4f11d4b3c.json'
BASE = json.loads(BASE_PATH.read_text())
"""Historical waveform recipes; direct robust-to-P3 admission was retired 12-03."""


@pytest.mark.parametrize('peer', ['F', 'E', 'D'])
def test_no_grant_never_keys_p3(tmp_path, monkeypatch, peer):
    run = _run(tmp_path, monkeypatch, peer)
    ours = [k for k in run.sent if not k[2].startswith('connect')]
    assert ours and ours[0][2].startswith('P2 ROBUST OPENING')
    assert not any('SL1 ENTRY' in k[2] for k in ours)
    assert 'P2 bridge exhausted; receive-only observe window complete' in run.log
    result = json.loads((tmp_path / 'out/robust-bridge.json').read_text())
    assert not result['granted'] and not result['forced']


def test_stock_p3_controls_never_read_as_cs1_or_cs2():
    """K4MCK and AI4Y's P3 CS1, CS2 and CS4 in the 09-25 traffic, read every
    10 ms so each frame is read at 17 to 20 bits in both arrangements."""
    path = Path(__file__).parent / 'fixtures/k4mck-0925-kiwi-robust-p3-traffic.wav'
    audio = p3acquire.compensate(session.load_wav(str(path), FS), 82)
    lead = round(robust.P2_BEFORE_S * FS)
    reads = [robust.read_p2(audio, at, bits=robust.P2_PREFIX_BITS)
             for at in range(lead, len(audio), round(.010 * FS))]
    assert sum(got is not None for got in reads) > 2000
    assert not [c for got in reads if got for c in got if c.entry in (0, 1)]


@pytest.mark.parametrize("counter, words", [(1, (0, 6, 7, 1, 4)), (2, (0, 6, 7, 4))])
def test_noise_accepts_within_the_stated_rate(counter, words):
    """24,000 noise acquisitions through Bridge.read's exact-word reader.

    At 17 bits, 20 alignments x 2 arrangements give a union bound of
    200 / 2**17 for counter 1 and 160 / 2**17 for counter 2, which omits CS2.
    Check the 99.9th percentile for each word set at 17 and 20 bits.
    """
    rng = np.random.default_rng(1123)
    n, at = 24000, round(robust.P2_BEFORE_S * FS)
    size = at + round((robust.P2_AFTER_S - .019) * FS)
    reference = at - round(.020 * FS)
    radius, lower = robust._bracket(FS)
    upper = round(radius / FS * p2rx.ACQ_RATE)
    alignments = upper - lower + 1
    entries = robust.BRIDGE_ENTRIES[counter]
    assert alignments == 20 and entries == words
    hypotheses = alignments * 2 * len(entries)
    assert hypotheses == (200 if counter == 1 else 160)
    # The latest alignment holds exactly 17 bits, as at a delivered cut.
    frames = len(p2rx.bin_phasors(np.zeros(size, np.float32), FS))
    last = round(reference / FS * p2rx.ACQ_RATE) + p2rx.CS_FRAME_LAG + upper
    assert (frames - 1 - last) // p2rx.FRAMES_PER_SYMBOL == 17
    accepted = {17: 0, 20: 0}
    for _ in range(n):
        audio = rng.standard_normal(size).astype(np.float32)
        for bits in accepted:
            got = robust.acquire(audio, reference, radius=radius, fs=FS,
                                 lower=lower, bits=bits, entries=entries)
            accepted[bits] += got is not None
    for bits, count in accepted.items():
        assert count <= poisson.ppf(.999, hypotheses * 2 ** -bits * n), (bits, accepted)


def _queued_live(blocks, floor=0):
    """A capture stream with `blocks` delivered and queued, nothing read."""
    import queue
    live = onair._LiveInput.__new__(onair._LiveInput)
    live.fs, live.pos, live._floor = FS, floor, floor
    live._rest, live._q = np.zeros(0, np.float32), queue.SimpleQueue()
    at = 0
    for blk in blocks:
        live._q.put((0.0, at, blk))
        at += blk.size
    live.samples, live._last = at, (time.monotonic(), at)
    return live


def test_live_peek_leaves_every_sample_for_the_next_read():
    rng = np.random.default_rng(1123)
    blocks = [rng.standard_normal(128).astype(np.float32) for _ in range(40)]
    whole = np.concatenate(blocks)
    for floor, before in ((0, 0), (300, 0), (0, 1000), (300, 1000)):
        live, plain = _queued_live(blocks, floor), _queued_live(blocks, floor)
        live.take_until(floor + before)
        plain.take_until(floor + before)
        start = live.pos
        peeked = live.peek_until(start + 2000)
        assert live.pos == start and np.array_equal(peeked, whole[start:])
        assert np.array_equal(live.peek_until(start + 2000), peeked)
        for until in (start + 77, start + 2000, len(whole)):
            assert np.array_equal(live.take_until(until), plain.take_until(until))
            assert live.pos == plain.pos


def test_replay_peek_leaves_the_read_position():
    live = onair._ReplayInput.__new__(onair._ReplayInput)
    live.audio, live.pos, live.realtime = np.arange(1000, dtype=np.float32), 100, False
    assert np.array_equal(live.peek_until(300), np.arange(100, 300))
    assert live.pos == 100 and live.peek_until(50).size == 0
    assert np.array_equal(live.take_until(300), np.arange(100, 300))


def test_a_gap_point_late_or_unpeekable_is_declined_unread(monkeypatch):
    """The entry is taken on time whatever the read: a pre-key point the loop
    is already past, an input that cannot leave audio in place, or a link with
    no observer, one already invited or not on the p3 path, is not read."""
    offered, peeked = [], []
    monkeypatch.setattr(onair, '_prekey_lead', lambda live, settle_n: 100)
    monkeypatch.setattr(onair, '_offer_p2', lambda *a: offered.append(a[-1]))
    raster = SimpleNamespace(boundary=lambda slot: slot * SLOT)
    args = SimpleNamespace(after_robust='p3')
    tx = SimpleNamespace(robust_observer=SimpleNamespace(invited=None))
    live = SimpleNamespace(pos=0, sample_now=lambda: 7 * SLOT - 99,
                           peek_until=lambda until: peeked.append(until) or np.zeros(0))
    assert not onair._offer_p2_gap(args, live, raster, tx, 0, 7)
    assert peeked == [] and offered == []
    assert not onair._offer_p2_gap(args, SimpleNamespace(pos=0, sample_now=lambda: 0),
                                   raster, tx, 0, 7)
    assert offered == []
    live.sample_now = lambda: 7 * SLOT - 101
    for unread in (SimpleNamespace(robust_observer=None),
                   SimpleNamespace(robust_observer=SimpleNamespace(invited=object()))):
        assert not onair._offer_p2_gap(args, live, raster, unread, 0, 7)
    assert not onair._offer_p2_gap(SimpleNamespace(after_robust='p2'), live, raster, tx, 0, 7)
    assert peeked == [] and offered == []
    assert not onair._offer_p2_gap(args, live, raster, tx, 0, 7)
    assert peeked == [7 * SLOT - 100] and offered == [7]


def render_reference(recipe):
    from hfmodem.shrike import pactor1, placement
    options = dict(recipe)
    kind = options.pop('kind')
    if kind == 'connect':
        return pactor1.connect_signal(options.pop('call'), variant='robust', **options)
    if kind == 'entry':
        return placement.link_packet(1, b'', 0x1a, swapped=False,
                                     flush=placement.ENTRY_FLUSH, **options)
    assert kind == 'p1'
    payload = bytes.fromhex(options.pop('payload'))
    return pactor1.packet_signal(payload, 100, packet_count=2, **options)


def test_invite_reference_rejects_changed_block():
    # WHY: shared 1e-9 policy clears libm/SIMD last bits and detects signal changes.
    wave = render_reference(BASE['keyed']['F'][0][5]).astype(np.float64)
    reference = fingerprint(wave)
    at = int(np.argmax(np.abs(wave)))
    wave[max(0, at-24):at+24] *= 1.001
    with pytest.raises(AssertionError):
        assert_fingerprint(wave, reference)


def regenerate(*, overwrite=False):
    """Render historical key recipes with current code, without replaying tapes."""
    import sys
    if sys.platform != 'darwin':
        raise SystemExit('record references on macOS')
    if BASE_PATH.exists() and not overwrite:
        raise SystemExit(f'{BASE_PATH} exists; pass --overwrite explicitly')
    data = json.loads(BASE_PATH.read_text())
    cache = {}
    for rows in data['keyed'].values():
        for row in rows:
            key = json.dumps(row[5], sort_keys=True)
            if key not in cache:
                cache[key] = fingerprint(render_reference(row[5]))
            row[3] = cache[key]
    BASE_PATH.write_text(json.dumps(data, indent=1, allow_nan=False) + '\n')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Regenerate P2 invitation audio references')
    parser.add_argument('--overwrite', action='store_true')
    regenerate(overwrite=parser.parse_args().overwrite)
