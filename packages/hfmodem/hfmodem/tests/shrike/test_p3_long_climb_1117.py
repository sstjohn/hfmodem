# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A long packet above SL2 is read in front of its own answer, so the IRS may
ask for it.

Each recording is one long cycle of KB5LZK 80 m, 11-17 04:41Z, cut where the
pre-key read closes on the SL2 span. The peer stepped its idle changeover
fields from SL2 to SL3 and SL4 on its own: SL3 at 4852674 (log line 780) and
SL4 at 8632574 (1147) are CRC-valid at the retained clock; SL3 at 5932794
(895) and SL4 at 7372574 (1034) are not, and were read only behind the key.
SL2 at 4672654 (748) is the level a peer declining our CS4 stays at.

Sample numbers are the live stream's. The lane steps 176 samples at 8658560,
inside the 8632574 packet, where the converter clock stepped and no audio was
lost; read across that step the packet fails its CRC.
"""
import hashlib
import json
import time
from pathlib import Path

import pytest
from scipy.io import wavfile

from hfmodem.shrike import arq, onair, placement, rxfront, spec
from hfmodem.tests.shrike.onair_support import _Session

FIXTURE = Path(__file__).with_name('fixtures') / 'p3-long-climb-1117'
if not (FIXTURE / 'metadata.json').is_file():
    pytest.skip('11-17 KB5LZK PACTOR-3 recordings are not included in this distribution',
                allow_module_level=True)
ROWS = {row['row0']: row for row in json.loads((FIXTURE / 'metadata.json').read_text())}


def recorded(row):
    path = FIXTURE / row['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
    fs, raw = wavfile.read(path)
    assert fs == onair.FS and raw.ndim == 1
    return raw.astype(float) / 32768


def receiver(row, held, asked=None):
    """An IRS on the long cycle holding `held`, with our CS4 for `asked` out."""
    s = _Session(role=arq.IRS)
    a = s.host.arq
    a.cycle_long = True
    a._rx_seen = True
    a._expected_seq = row['status'] & spec.STATUS_SEQ
    a._p3_rx_sl = held
    s.rx._p3_row0 = s.rx._p3_delivered_at = row['previous_row0']
    s.rx._p3_clock_role = arq.IRS
    s.rx._p3_cycle_n = round(spec.CYCLE_LONG_S * onair.FS)
    s.rx._p3_span = rxfront._frame_span(placement.LONG_PATHS[held])
    s.rx.sync.packet_level = held
    s.rx.p3_receive_offset_hz = row['offset_hz']
    if asked is not None:
        s.rx.note_p3_speedup_emitted(held, asked)
    return s


def answer(s):
    """The long cycle's three grid ticks, the last of which keys the answer."""
    for _ in range(3):
        s.host.arq.on_cycle()


def unbounded(*a, **k):
    pytest.fail('the alignment walk opened in front of the answer')


@pytest.mark.parametrize('row0, held, asked', [
    (4852674, 2, 3), (4852674, 3, None),
    (8632574, 3, 4), (8632574, 4, None),
    (4672654, 2, 3)],
    ids=['sl3-asked', 'sl3-held', 'sl4-asked', 'sl4-held', 'sl2-declined'])
def test_long_packet_above_sl2_is_answered_from_its_own_cycle(row0, held, asked, monkeypatch):
    row = ROWS[row0]
    s = receiver(row, held, asked)
    monkeypatch.setattr(s.rx, '_read_p3_packet',
                        lambda *a, **k: pytest.fail('the general reader opened'))
    onair._scan_frame(s.rx, recorded(row), row['start'], tracked_only=True)
    assert [ev.packet[:2] for ev in s.packets] == [(row['sl'], row['status'])]
    (ev,) = s.packets
    assert ev.cycle_long
    assert s.rx._p3_delivered_at == row0
    assert s.rx.sync.packet_level == row['sl']
    assert s.host.arq._expected_seq == (row['status'] + 1) & spec.STATUS_SEQ
    # Each is an idle field inviting the changeover, and this cycle's answer
    # takes it, as the air did behind 4852674 (TX[45]) and 8812574 (TX[66]).
    answer(s)
    assert s.host.peer.sent == [('pkt', 1, b'')]


@pytest.mark.parametrize('row0', [5932794, 7372574], ids=['header-owned', 'header-faded'])
@pytest.mark.parametrize('room', [True, False], ids=['admitted', 'declined'])
def test_long_miss_stays_inside_its_reserve(row0, room, monkeypatch):
    """The unbounded walk this replaces cost 59.5 and 82.3 ms on these two
    windows (`_read_p3_packet` behind the SL2 and SL1 reads), past the 58.4 ms
    a first long packet after our CS4 has before its key. Every read in front
    of the answer is now admitted on a reserve, the long one on two trials; a
    cycle with room for no more than that spends no more."""
    row = ROWS[row0]
    s = receiver(row, row['sl'] - 1, row['sl'])
    reserve = onair._SessionRx.P3_LONG_RESERVE_S[row['sl']]
    asked = []

    def fits(reserve_s):
        asked.append(reserve_s)
        return room and reserve_s <= reserve
    monkeypatch.setattr(s.rx, '_p3_acquisition_fits', fits)
    monkeypatch.setattr(s.rx.sync, 'packet', unbounded)
    if row0 == 5932794:
        # A credible SL3 header owns the trial: the narrow readers cannot hold it.
        for name in ('sl2_packet_at', 'sl1_packet_at'):
            monkeypatch.setattr(s.rx.sync, name, lambda *a, _n=name, **k: pytest.fail(
                f'{_n} read behind an owned header'))
    shifts = []
    compensate = onair.p3acquire.compensate
    monkeypatch.setattr(onair.p3acquire, 'compensate',
                        lambda audio, hz: shifts.append(audio.size) or compensate(audio, hz))
    trials = []
    decode = onair._p3_decode_header_level

    def counted(window, header, sl):
        trials.append(sl)
        return decode(window, header, sl)
    monkeypatch.setattr(onair, '_p3_decode_header_level', counted)
    onair._scan_frame(s.rx, recorded(row), row['start'], tracked_only=True)
    assert s.packets == []
    assert s.rx._p3_delivered_at == row['previous_row0']
    assert trials == ([row['sl']] * len(trials) if room else [])
    assert 1 <= len(trials) <= 2 if room else not trials
    # A credible header buys exactly the level's first-body budget; a faded
    # header leaves a speculative read inside the level's reserve, with the
    # head credited separately.
    share = onair._SessionRx.P3_LONG_HEAD_S
    if room and row0 == 5932794:
        assert onair._SessionRx.P3_LONG_FIRST_BODY_S[row['sl']] in asked
    elif room:
        assert any(reserve - share <= r < reserve for r in asked)
    # The cycle's readers share one transform of the window.
    assert len(shifts) == 1
    # The cycle is still answered, with the word that does not acknowledge it.
    answer(s)
    word = arq.CS_ACK if row['status'] & 1 else arq.CS_REQUEST
    assert s.host.peer.sent == [('cs', word)]


def test_the_long_reserves_cover_the_reads_they_guard():
    """The worst whole reads of these rows after the warm-up, at nice 0, with
    the 15% the long reserves keep over their worst: 18.6 ms for SL3
    (4672654 read for the SL3 our CS4 asked), 35.0 for the SL4 miss at
    7372574."""
    reserves = onair._SessionRx.P3_LONG_RESERVE_S
    assert reserves[3] * 1e3 >= 18.6 * 1.15
    assert reserves[4] * 1e3 >= 35.0 * 1.15
    assert max(reserves) == 4


class SteppedClock:
    """`time` for onair whose perf_counter moves only when told to."""
    def __init__(self):
        self.now = 1000.

    def __getattr__(self, name):
        return getattr(time, name)

    def perf_counter(self):
        return self.now


@pytest.mark.parametrize('spent', [.003, .050], ids=['inside-its-share', 'past-the-reserve'])
def test_the_level_is_admitted_on_what_its_reserve_has_left(monkeypatch, spent):
    """The long reserve covers the whole read, so once the window's transform
    has run (here a clock stepped by `spent` inside it), SL4 is asked only for
    the rest, and not again for the transform. A transform slowed past its own
    share, here past the whole reserve, is credited with that share and no
    more: a slow machine is no reason to ask less of the decode."""
    row = ROWS[7372574]
    s = receiver(row, 3, 4)
    clock = SteppedClock()
    monkeypatch.setattr(onair, 'time', clock)
    corrected = s.rx._corrected

    def transform(audio):
        clock.now += spent
        return corrected(audio)
    monkeypatch.setattr(s.rx, '_corrected', transform)
    asked = []
    monkeypatch.setattr(s.rx, '_p3_acquisition_fits',
                        lambda reserve_s: asked.append(reserve_s) or True)
    monkeypatch.setattr(s.rx, '_read_p3_packet', lambda *a, **k: None)
    onair._scan_frame(s.rx, recorded(row), row['start'], tracked_only=True)
    reserves = onair._SessionRx.P3_LONG_RESERVE_S
    entry = asked.index(min(onair._SessionRx.P3_LONG_FIRST_BODY_S.values()))
    share = onair._SessionRx.P3_LONG_HEAD_S
    assert asked[entry + 1] == pytest.approx(reserves[4] - min(spent, share))
    assert asked[entry + 1] >= reserves[4] - share


def admissions(s, monkeypatch):
    """The reserve each narrow read was admitted on, read by read."""
    asked, admitted = [], {'sl2_packet_at': [], 'sl1_packet_at': []}
    monkeypatch.setattr(s.rx, '_p3_acquisition_fits',
                        lambda reserve_s: asked.append(reserve_s) or True)
    for name, seen in admitted.items():
        read = getattr(s.rx.sync, name)
        monkeypatch.setattr(s.rx.sync, name, lambda *a, _read=read, _seen=seen, **k:
                            _seen.append(asked[-1]) or _read(*a, **k))
    return admitted


def test_long_narrow_reads_are_admitted_on_their_warm_cost(monkeypatch):
    """7372574 from SL2 with our CS4 for SL4 out: the faded long read misses,
    and SL2, its 0 Hz retry and SL1 follow it on the long field. After the
    warm-up the worst long SL2 attempt is 13.2 ms (4672654 with noise, the
    window's transform inside it) and the worst long SL1 18.2 (K4MSU 11-07
    15:31 hold 11 with noise), kept 15% and 7% over: SL1's figure is bounded
    by the long-ACK tape (`test_p3_long_ack_0926`). Neither fitted the short
    reserves it was admitted on."""
    row = ROWS[7372574]
    s = receiver(row, 2, 4)
    admitted = admissions(s, monkeypatch)
    # The general reader behind them is admitted on reserves of its own.
    monkeypatch.setattr(s.rx, '_read_p3_packet', lambda *a, **k: None)
    onair._scan_frame(s.rx, recorded(row), row['start'], tracked_only=True)
    assert len(admitted['sl2_packet_at']) == 2 and len(admitted['sl1_packet_at']) == 1
    assert min(admitted['sl2_packet_at']) * 1e3 >= 13.2 * 1.15
    assert min(admitted['sl1_packet_at']) * 1e3 >= 18.2 * 1.07


def test_tracked_retry_at_nominal_is_admitted_on_its_own_long_figure(monkeypatch):
    """Behind the bounded misses on 7372574 the tracked reader reads SL2 once
    more at 0 Hz (`level_at`), walking its alignment over the whole window:
    19.9 ms after the warm-up, kept 15% over. It was admitted on the short SL2
    figure."""
    row = ROWS[7372574]
    s = receiver(row, 2, 4)
    asked, admitted = [], []
    monkeypatch.setattr(s.rx, '_p3_acquisition_fits',
                        lambda reserve_s: asked.append(reserve_s) or True)
    level_at = s.rx.sync.level_at
    monkeypatch.setattr(s.rx.sync, 'level_at', lambda *a, **k:
                        admitted.append(asked[-1]) or level_at(*a, **k))
    onair._scan_frame(s.rx, recorded(row), row['start'], tracked_only=True)
    assert s.packets == []
    assert admitted == [onair._SessionRx.P3_SL2_TRACKED_RETRY_RESERVE_S[True]]
    assert admitted[0] * 1e3 >= 19.9 * 1.15
