# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A gateway's P2 CS1 after its robust answer is offered to the P2 lane.

WS8EOC answered robust entry 3 in slot 5 of tape F (11-21 15:39Z) and sent P2
CS1 from slot 6 to 17. Under `--after-robust p3` slot 6 is read at slot 7's
pre-key point, which nothing of ours keys in, and offers slot 7; inside the
ARQ a slot is read behind the key that followed it and offers the slot after
the next. Delivery is cut where flight's pre-key reads end, 1192.8-1195.4 ms
past the boundary of the slot read: a replay reads later than that, and would
always have the whole word.
"""
import json
from pathlib import Path
import re
import time
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import poisson

from hfmodem.shrike import onair, p2rx, p3acquire, robust, session
from hfmodem.tests.float_reference import fingerprint, assert_fingerprint
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.shrike import test_robust_first_answer_1117 as first
from hfmodem.tests.shrike.test_robust_p3_after_answer_1122 import _tape

FS, SLOT = first.FS, first.SLOT
PHASE = round(.9853125 * FS)
BRIDGE_CUT, SHORT_CUT = 1176.0, 1173.3
"""The bridge loop's deadline, and one callback in front of it."""
TAKE_MS = onair.TX_ADMIT_RESERVE_S / 2 * 1e3
"""What `robust.p2_take` may spend: half the admission reserve."""


class Claim:
    """The P2 lane's double: records each invitation and claims or declines."""

    def __init__(self, claims):
        self.claims, self.invites, self.ms = claims, [], []

    def __call__(self, invite, *ready):
        started = time.perf_counter()
        self.invites.append(invite)
        claim = self if self.claims else None
        self.ms.append((time.perf_counter() - started) * 1e3)
        return claim


def _spliced(slot7=False):
    """Tape F with slot 18's audio over slot 6's crop: the first CS1 after
    the answer is slot 9's, read inside the PACTOR-3 entries. With `slot7`,
    slot 10's CS1 is also put over slot 7's, which F never held exact."""
    tape = _tape('F').copy()
    lo, hi = PHASE - round(robust.P2_BEFORE_S * FS), PHASE + round(robust.P2_AFTER_S * FS)
    tape[6 * SLOT + lo:6 * SLOT + hi] = tape[18 * SLOT + lo:18 * SLOT + hi]
    if slot7:
        tape[7 * SLOT + lo:7 * SLOT + hi] = tape[10 * SLOT + lo:10 * SLOT + hi]
    return tape


def _run(tmp_path, monkeypatch, peer, *, cut=1194.0, claims=False, tape=None, take=None,
         flags=()):
    """Replay `peer` on `--after-robust p3`.

    `keyed` is every burst as (slot, boundary sample, label, audio digest),
    `late` each burst's read position past its boundary when it reached the
    transmitter, `events` the order of collects, peeks, P2 reads, the robust
    answer's upgrade, power writes and keys, and `reads` each offer's cost."""
    _tape(peer)
    if tape is not None:
        monkeypatch.setattr(first, '_tape', lambda _: tape)
    take = Claim(claims) if take is None else take
    keyed, sent, late, events, reads = [], [], [], [], []
    monkeypatch.setattr(robust, 'p2_take', take)

    def mark(owner, name, what):
        real = getattr(owner, name)

        def marked(*a, **kw):
            events.append(what(*a))
            return real(*a, **kw)
        monkeypatch.setattr(owner, name, marked)

    mark(onair, '_collect', lambda *a: ('collect',))
    mark(onair, '_take', lambda *a: ('collect',))
    mark(onair._ReplayInput, 'peek_until', lambda self, until: ('peek', until))
    mark(PtcHost, 'take_robust_answer', lambda self: ('take',))
    mark(PtcHost, '_phase_power', lambda self, *a: ('power',))
    read = onair._RobustHeldObserver.invite

    def delivered(self, audio, origin, offered, *rest):
        events.append(('read', offered))
        newest = (origin + len(audio) + SLOT // 2) // SLOT - 1
        end = newest * SLOT + round(cut * FS / 1000)
        return read(self, audio[:max(0, end - origin)], origin, offered, *rest)

    monkeypatch.setattr(onair._RobustHeldObserver, 'invite', delivered)
    offer = onair._offer_p2

    def timed(*args, **kw):
        started = time.perf_counter()
        try:
            return offer(*args, **kw)
        finally:
            reads.append((time.perf_counter() - started) * 1e3)

    monkeypatch.setattr(onair, '_offer_p2', timed)
    key = onair.RadioTx._tx

    def tx(self, audio, what, *a, **kw):
        events.append(('key', self.slot))
        record = (self.slot, self.boundary, what,
                  fingerprint(audio))
        keyed.append(record)
        late.append((self.slot, None if self.boundary is None else self.live.pos - self.boundary))
        result = key(self, audio, what, *a, **kw)
        if not self.refused:
            sent.append(record)
        return result

    monkeypatch.setattr(onair.RadioTx, '_tx', tx)
    log = first._replay(tmp_path, monkeypatch, peer, 'p3', hold=12, flags=flags)[2]
    return SimpleNamespace(keyed=keyed, sent=sent, late=late, events=events, reads=reads,
                           invites=take.invites, take_ms=take.ms, log=log)


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    cache = {}

    def run(peer, **kw):
        key = (peer, *sorted((k, v if k != 'tape' else id(v)) for k, v in kw.items()))
        if key not in cache:
            with pytest.MonkeyPatch.context() as patch:
                cache[key] = _run(tmp_path_factory.mktemp(peer), patch, peer, **kw)
        return cache[key]
    return run


@pytest.fixture(scope='module')
def spliced():
    _tape('F')
    return _spliced()


@pytest.fixture(scope='module')
def spliced_slot7():
    _tape('F')
    return _spliced(slot7=True)


BASE_PATH = Path(__file__).parent / 'fixtures/robust-p2-invite-base-4f11d4b3c.json'
BASE = json.loads(BASE_PATH.read_text())
"""What 4f11d4b3c, before detection, keyed on these tapes: (slot, boundary,
label, audio fingerprint, read position past the boundary, render recipe)."""


def _keyed_as_base(run, tape):
    base = BASE['keyed'][tape]
    assert [list(k) for k in run.keyed] == [k[:4] for k in base]
    for (slot, at), then in zip(run.late, (k[4] for k in base)):
        assert at == then if then is None else at <= then, (slot, at, then)


def _ours(run, since):
    """What we keyed from slot `since` on, the closing identification aside."""
    return [k for k in run.keyed if k[0] >= since and 'CW' not in k[2]]


@pytest.mark.parametrize('cut,bits', [(1192.8, 19), (1194.0, 20), (1195.4, 20), (BRIDGE_CUT, 18)])
def test_cs1_in_the_first_gap_slot_is_offered_the_next(runs, cut, bits):
    """Tape F: the CS1 in slot 6 is read at slot 7's pre-key point and the
    lane is offered slot 7, before our PACTOR-3 entry is taken."""
    run = runs('F', cut=cut, claims=True)
    invite, = run.invites
    at, swapped, s = invite.aliases[0]
    assert (invite.slot, invite.offered, invite.bits, invite.entry) == (6, 7, bits, 3)
    assert abs(invite.phase - .9691) <= .0025 and not swapped and s == 0, invite
    assert _ours(run, 6) == [] and 'link upgraded' not in run.log
    assert ('take',) not in run.events
    assert "the P2 lane claimed slot 7 on the gateway's P2 CS1 in slot 6" in run.log
    said, = re.findall(r'\[robust p2\] slot=6 [^\n]*', run.log)
    assert said.endswith('slot 7 claimed by the P2 lane'), said


@pytest.mark.parametrize('tape_f,slot,offered', [(False, 10, 12), (True, 10, 12)])
def test_a_cs1_short_of_18_bits_at_its_read_is_lost(runs, spliced, tape_f, slot, offered):
    """One callback in front of the bridge deadline, slot 6 (on F) and slot 9
    hold 17 bits where they are read, and the rest of each is gone under our
    keys. Slot 10, read at 18 bits behind our key in slot 11, offers slot 12."""
    run = runs('F', cut=SHORT_CUT, claims=True, **(dict(tape=spliced) if tape_f else {}))
    invite, = run.invites
    assert (invite.slot, invite.offered, invite.bits) == (slot, offered, 18)
    assert [k[0] for k in _ours(run, 6)] == [8, 9, 10, 11]


@pytest.mark.parametrize('claims', [True, False])
def test_a_cs1_first_in_the_second_gap_slot_is_offered_behind_the_entry(runs, spliced_slot7,
                                                                        claims):
    """Slot 7 is drained by our entry's own wait for slot 8, not read in front
    of a key: it is read behind that key and offers slot 9, the next we key."""
    run = runs('F', claims=claims, tape=spliced_slot7)
    invite, = run.invites
    at, swapped, s = invite.aliases[0]
    assert (invite.slot, invite.offered, invite.bits) == (7, 9, 20)
    assert abs(invite.phase - .9653) <= .0025 and s == 0, invite
    ours = [(k[0], k[2][:9]) for k in _ours(run, 6)]
    if claims:
        assert ours == [(8, 'SL1 ENTRY')]
        assert "the P2 lane claimed slot 9 on the gateway's P2 CS1 in slot 7" in run.log
    else:
        assert ours[:2] == [(8, 'SL1 ENTRY'), (9, 'SL1 ENTRY')]


@pytest.mark.parametrize('cut,bits', [(1192.8, 19), (1194.0, 19), (1195.4, 20), (BRIDGE_CUT, 18)])
def test_first_cs1_inside_the_entries_is_offered_the_slot_after_next(runs, spliced, cut, bits):
    """Slot 18's audio over slot 6's: the first CS1 is slot 9's, read behind
    our entry in slot 10, so the lane is offered slot 11."""
    run = runs('F', cut=cut, claims=True, tape=spliced)
    invite, = run.invites
    at, swapped, s = invite.aliases[0]
    assert (invite.slot, invite.offered, invite.bits) == (9, 11, bits)
    assert abs(invite.phase - .9703) <= .0025 and swapped and s == 0, invite
    assert 'link upgraded to PACTOR-3 at SL1 after the robust answer' in run.log
    assert [(k[0], k[2][:9]) for k in _ours(run, 6)] == [
        (8, 'SL1 ENTRY'), (9, 'SL1 ENTRY'), (10, 'SL1 ENTRY')]
    assert "the P2 lane claimed slot 11 on the gateway's P2 CS1 in slot 9" in run.log


@pytest.mark.parametrize('spliced_f', [False, True])
def test_declining_lane_keys_exactly_what_base_keys(runs, spliced, spliced_f):
    """Every burst -- calls, the entry after the gap, the PACTOR-1 slots after
    the silence rule, the goodbye -- at the same slot, boundary sample, label
    and audio as the code before detection, and reaching the transmitter no
    later."""
    tape = dict(tape=spliced) if spliced_f else {}
    run = runs('F', claims=False, **tape)
    _keyed_as_base(run, 'F spliced' if spliced_f else 'F')
    assert [k[0] for k in run.keyed if k[2].startswith('P1 pkt')][:1] == [12]
    assert [(i.slot, i.offered) for i in run.invites] == [(9, 11) if spliced_f else (6, 7)]
    assert 'declined, keyed as scheduled' in run.log and 'P2 lane claimed' not in run.log
    if not spliced_f:
        # The connecting loop's pre-key read says where it ended, as the hold's does.
        end, = re.findall(r'\[grid\] slot 6 boundary @ sample 360000, [^\n]*RX end (\d+),',
                          run.log)
        assert 6 * SLOT - round(.1 * FS) < int(end) < 6 * SLOT


@pytest.mark.parametrize('spliced_f', [False, True])
def test_nothing_new_runs_between_a_collect_and_its_key(runs, spliced, spliced_f):
    """On the declining path a P2 read follows a key or the gap's peek, never
    a window's last collect; and the gap takes the robust answer, with its
    power write, at slot 7's pre-key point, a slot ahead of the entry's key."""
    run = runs('F', claims=False, **(dict(tape=spliced) if spliced_f else {}))
    steps = [e for e in run.events if e[0] in ('collect', 'key', 'peek', 'read', 'take', 'power')]
    last = None
    for step in steps:
        if step[0] == 'read':
            assert last in ('key', 'peek'), steps
        if step[0] in ('collect', 'key', 'peek'):
            last = step[0]
    peeks = [e for e in steps if e[0] == 'peek']
    assert len(peeks) == 1 and peeks[0][1] < 7 * SLOT, peeks
    gap = steps.index(peeks[0])
    assert steps[gap + 1:gap + 5] == [('read', 7), ('take',), ('power',), ('key', 8)], steps


@pytest.mark.parametrize('peer', ['E', 'D'])
@pytest.mark.parametrize('cut', [BRIDGE_CUT, 1194.0])
def test_gateways_that_hold_fsk_are_never_invited(runs, peer, cut):
    """WS8EOC arm E (11-21 15:38Z) and W6IDS tape D held the FSK word."""
    run = runs(peer, cut=cut, claims=True)
    assert run.invites == [] and '[robust p2]' not in run.log
    _keyed_as_base(run, peer)


@pytest.mark.realtime
def test_the_lane_answers_inside_its_share_of_the_admission_reserve(runs, spliced):
    """`p2_take` within half of `TX_ADMIT_RESERVE_S`, and each read, which
    runs behind a key or in a gap slot we do not key, inside the pre-key
    reserve."""
    for kw in (dict(claims=True), dict(claims=True, tape=spliced),
               dict(claims=False), dict(claims=False, tape=spliced)):
        run = runs('F', **kw)
        assert run.take_ms and max(run.take_ms) < TAKE_MS, run.take_ms
        assert max(run.reads) < onair.PREKEY_RESERVE_S * 1e3, run.reads
        print(f"{'claim' if kw['claims'] else 'decline'}{' spliced' if 'tape' in kw else ''}: "
              f"{len(run.reads)} reads, max {max(run.reads):.2f} ms, "
              f"median {np.median(run.reads):.2f} ms; p2_take max {max(run.take_ms):.4f} ms")


def test_stock_p3_controls_never_read_as_cs1_or_cs2():
    """K4MCK and AI4Y's P3 CS1, CS2 and CS4 in the 09-25 traffic, read every
    10 ms so each frame is read at 18, 19 and 20 bits in both arrangements."""
    path = Path(__file__).parent / 'fixtures/k4mck-0925-kiwi-robust-p3-traffic.wav'
    audio = p3acquire.compensate(session.load_wav(str(path), FS), 82)
    lead = round(robust.P2_BEFORE_S * FS)
    reads = [robust.read_p2(audio, at, bits=robust.P2_PREFIX_BITS)
             for at in range(lead, len(audio), round(.010 * FS))]
    assert sum(got is not None for got in reads) > 2000
    assert not [c for got in reads if got for c in got if c.entry in (0, 1)]


def test_noise_accepts_within_the_stated_rate():
    """24,000 noise acquisitions through Bridge.read's exact-word reader.

    Count CS1, CS2, entry 6 and CS5 together, at a minimum of 18 bits. The union
    bound is 41 alignments x 2 arrangements x 4 words x 2^-bits; accepts
    stay under its count's 99.9th percentile at 18 bits and at 20.
    """
    rng = np.random.default_rng(1123)
    n, at = 24000, round(robust.P2_BEFORE_S * FS)
    size = at + round(robust.P2_AFTER_S * FS)
    reference = at - round(.020 * FS)
    radius, lower = round(.030 * FS), -16
    alignments = round(radius / FS * p2rx.ACQ_RATE) - lower + 1
    assert alignments == 41 and set(robust.P2_ENTRIES) == {0, 1, 6, 4}
    hypotheses = alignments * 2 * len(robust.P2_ENTRIES)
    assert hypotheses == 328
    # The latest alignment holds exactly 18 bits, as at a delivered cut.
    frames = len(p2rx.bin_phasors(np.zeros(size, np.float32), FS))
    last = round(reference / FS * p2rx.ACQ_RATE) + p2rx.CS_FRAME_LAG + 24
    assert (frames - 1 - last) // p2rx.FRAMES_PER_SYMBOL == 18
    accepted = {18: 0, 20: 0}
    for _ in range(n):
        audio = rng.standard_normal(size).astype(np.float32)
        for bits in accepted:
            got = robust.acquire(audio, reference, radius=radius, fs=FS,
                                 lower=lower, bits=bits)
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
