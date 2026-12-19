# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The IRS answers a P3 changeover burst by how cleanly it came through.

Stock IRS: T (SL5) when clean, S (SL3) when moderate, else
the alternation word (SL1). Before this the IRS answered S or P by its earlier
DATA and never T, so a peer that had broken in to us resumed at SL1 or SL3.

`PIII_Complete_1.wav` is stock to stock, and its IRS answered these three
changeovers T, S and T (`test_p3_changeover_answer_level_1212`). The 12-18
16:17Z monitor heard station A break in nine times, and its peer opened it at
SL5 behind eight of them; six of those read clean on our path too.
"""
from pathlib import Path
import subprocess

import numpy as np
import pytest

from hfmodem.tests.evidence import require_input
from hfmodem.shrike import arq, onair, p3rx, placement, rx, rxfront, session, spec
from hfmodem.tests.shrike.test_entry_answer import RECORDING, _head_at

FS, SPS = rxfront.FS, rxfront.SPS
MONITOR = Path('data/evidence/c2682b6aa3b259a74cc59b1fb029dcde5ffefbb85841a60fbdbcef7b56a19c3a/'
               'receive-l7278-20261218T1617Z-s00000000000000000000.flac')

# (changeover time in the recording, the stock IRS's answer level, our grade)
STOCK_TO_STOCK = ((5.5637, 5, 1.43), (7.7681, 3, 4.01), (64.9160, 5, 1.23))
# Station A's head samples (events.jsonl) that read clean here, and their grades.
MONITOR_CLEAN = ((5116848, 1.08), (5685648, 0.71), (6314448, 1.32),
                 (6883200, 1.59), (10509792, 0.95), (12938640, 1.13))


def _monitor(at, before=0.2, after=1.2):
    monitor = require_input(MONITOR)
    start = at - round(before * FS)
    n = round((before + after) * FS)
    raw = subprocess.run(
        ['ffmpeg', '-v', 'error', '-threads', '1', '-ss', str(start / FS), '-i', str(monitor),
         '-t', str(n / FS), '-f', 'f32le', '-acodec', 'pcm_f32le', '-'],
        capture_output=True, check=True).stdout
    audio = np.frombuffer(raw, dtype='<f4')
    assert audio.size == n
    return audio, at - start


def _graded(audio, head):
    ev = rxfront._cs_event(audio, placement.BREAKIN_CS, 0, head, 0.0, '')
    assert ev.kind == 'packet' and ev.breakin, ev.text
    return ev.changeover_grade


@pytest.mark.parametrize('at,level,grade', STOCK_TO_STOCK)
def test_stock_changeovers_draw_the_stock_answer(at, level, grade):
    if not RECORDING.exists():
        pytest.skip(f'recording absent: {RECORDING}')
    audio = session.load_wav(str(RECORDING), FS)
    seg = audio[int((at - 0.2) * FS):int((at + 1.2) * FS)].astype(np.float32)
    ci, be, head = _head_at(seg, int(0.25 * FS))
    assert (ci, be) == (arq.CS_BREAKIN, 0)
    measured = _graded(seg, head)
    assert measured == pytest.approx(grade, abs=0.25)
    assert spec.changeover_answer_level(measured) == level


@pytest.mark.parametrize('at,grade', MONITOR_CLEAN)
def test_clean_monitor_breakins_draw_t(at, grade):
    audio, head = _monitor(at)
    measured = _graded(audio, head)
    assert measured == pytest.approx(grade, abs=0.25)
    assert spec.changeover_answer_level(measured) == 5


@pytest.mark.parametrize('snr_db,seeds,low,high,level', [
    (10., (1, 2, 3, 4), 3.5, 5.5, 3),
    # P sits at the decoder's cliff, as stock's 23-degree P does: at -6.5 dB
    # seed 1 no longer decodes and seeds 0, 2 and 4 grade 18.9-20.0.
    (-6.5, (3, 5, 6, 7), 20.2, 23., 1),
])
def test_noisier_copies_of_a_clean_breakin_draw_s_then_p(snr_db, seeds, low, high, level):
    clean, head = _monitor(5685648)
    rms = np.sqrt(np.mean(clean[head:head + round(.8 * FS)].astype(float) ** 2))
    # White noise at `snr_db` in 3 kHz.
    sigma = rms * 10 ** (-snr_db / 20) * np.sqrt(FS / 2 / 3000)
    for seed in seeds:
        noisy = clean + np.random.default_rng(seed).normal(0, sigma, clean.size)
        measured = _graded(noisy.astype(np.float32), head)
        assert low < measured < high
        assert spec.changeover_answer_level(measured) == level


def test_a_weaker_carrier_costs_its_imbalance():
    audio, head = _monitor(5685648)
    pulse = rx._pulse(SPS)
    delay = (pulse.size - 1) // 2
    Z = {cn: rx._baseband(audio.astype(float), cn, FS, pulse) for cn in spec.VH_CHANNELS}
    read = p3rx.decode_changeover_details(audio, head, Z=Z)
    assert read[1]
    even = p3rx.changeover_grade(Z, read.frame_at, read[2], delay=delay)
    instants = p3rx.changeover_instants(read.frame_at, read[2], delay=delay)
    weaker = min(instants, key=lambda cn: np.median(np.abs(Z[cn][instants[cn]])))
    Z[weaker] = Z[weaker] * 10 ** (-10 / 20)
    # The burst's own carriers sit within half a dB, so 10 dB adds 9.5-10.
    assert p3rx.changeover_grade(Z, read.frame_at, read[2], delay=delay) == \
        pytest.approx(even + 1.85, abs=0.2)


@pytest.mark.parametrize('thresholds', [(1.93, 5), (1.95, 3), (19.29, 3), (19.31, 1)])
def test_answer_levels_switch_at_the_stock_thresholds(thresholds):
    grade, level = thresholds
    assert spec.changeover_answer_level(grade) == level


def _opening(tmp_path, grade, *, max_sl=6, speed_up='auto'):
    from hfmodem.tests.shrike.p3_reply_support import receiving, arm_reply, emit_reply
    tmp_path.mkdir(exist_ok=True)
    s, tx, live, g = receiving(tmp_path)
    a = s.host.arq
    a.cfg.speed_up, a.cfg.max_sl, a.cfg.repeat_gear = speed_up, max_sl, 0
    a._take_link()
    tx.aim(g, 4)
    phase = (g.anchor + 4 * g.slot_n - tx.p3_answer_n + tx._p3_control_lead(arq.CS_ACK)) / onair.FS
    s.host.p3_changeover_grade = grade
    a.on_rx_packet(1, b'RMS', 0, True, breakin=True, protocol=spec.Protocol.PACTOR3,
                   packet_phase=phase)
    s.host.p3_changeover_grade = None
    arm_reply(tx, live, g, 4)
    return s, tx, live, g, emit_reply(tx, live)


@pytest.mark.parametrize('grade,max_sl,speed_up,word', [
    (0.7, 6, 'auto', arq.CS_NAK),
    (0.7, 4, 'auto', arq.CS_SPEED_UP),
    (4.0, 6, 'auto', arq.CS_SPEED_UP),
    (0.7, 6, 'hold', None),
    (25., 6, 'auto', None),
])
def test_the_grade_picks_the_answer(tmp_path, grade, max_sl, speed_up, word):
    answer = _opening(tmp_path / 'graded', grade, max_sl=max_sl, speed_up=speed_up)[-1]
    if word is None:
        # The ordinary acknowledgement: what an ungraded burst draws with no
        # DATA behind it.
        word = _opening(tmp_path / 'ungraded', None)[-1]
        assert word in (arq.CS_ACK, arq.CS_REQUEST)
    assert answer == word


def test_t_opens_at_sl5_repeats_t_then_drops_to_sl4(tmp_path):
    from hfmodem.tests.shrike.p3_reply_support import arm_reply, emit_reply
    s, tx, live, g, answer = _opening(tmp_path, 0.7)
    a = s.host.arq
    assert answer == arq.CS_NAK
    assert a._p3_irs.opening_level == 5 and a._p3_irs.expected_level == 5
    a.cfg.p3_max_down = 5
    words = []
    for slot in range(5, 12):
        arm_reply(tx, live, g, slot)
        token = a.begin_receive_opportunity()
        a.qualify_peer(token, a._link_generation, None)
        a.settle_peer_presence(elapsed_ticks=1)
        words.append(emit_reply(tx, live))
        a.finish_receive_opportunity(token)
    assert words == [arq.CS_NAK, arq.CS_ACK] + [arq.CS_ACK] * 4 + [arq.CS_NAK]
    assert (a._p3_irs.down.origin, a._p3_irs.down.target) == (4, 3)


def test_the_sl5_opening_packet_ends_the_episode(tmp_path):
    s, tx, live, g, answer = _opening(tmp_path, 0.7)
    a = s.host.arq
    a.on_rx_packet(5, b'opening', 1, True, protocol=spec.Protocol.PACTOR3)
    assert a._p3_irs.opening_level is None and a._p3_irs.expected_level == 5
