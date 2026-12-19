# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC 40 m 12-18 15:53Z: a long-cycle changeover answered two short cycles on.

The gateway handed us the link with an empty SL2 long packet, status 0x41.
TX[22] and TX[23] went unread: its long packets go on under and behind them.
It took TX[24] and answered CS1 966 ms past the key, then every 1.25 s, as a
peer that has just given up the link and waits for the new sender's first
short packet. The first copy is under QRM on the 1080 Hz carrier; the second,
at 49.13 s, reads clean. We listened for a long-cycle answer, read nothing,
handed the turn back and acknowledged on the long cycle while the gateway
waited for our first short packet, until both ends gave up.
"""
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.tests.evidence import require_input
from hfmodem.shrike import onair
from hfmodem.tests.shrike import test_p3_long_changeover_short_answer_1121 as tape

FS, CYCLE = onair.FS, tape.CYCLE
CAPTURES = Path('data/evidence/2d9457560f1192de6a8da998971a4cfc3c773887307d984c32cb5701ca397688')
CAPTURE = 'onair-20261218T155307984579Z-a3fec473-4ade-4659-be42-249c65e336df'

# arm: (capture, keyed slot, logged audio start, peer offset, long)
ARMS = {
    'tx22': (CAPTURE, 31, 1891814, -12.8, True),
    'tx23': (CAPTURE, 34, 2071816, -12.8, True),
    'tx24': (CAPTURE, 37, 2251814, -12.8, True),
}


def _read(path, start, stop):
    flac = next((require_input(CAPTURES) / CAPTURE).glob('stream*.flac'), None)
    if flac is None:
        pytest.skip('needs the 12-18 local RX capture')
    raw = subprocess.run(
        ['ffmpeg', '-v', 'error', '-threads', '1', '-ss', str(start / FS), '-i', str(flac),
         '-t', str((stop - start) / FS), '-f', 'f32le', '-acodec', 'pcm_f32le', '-'],
        capture_output=True, check=True).stdout
    audio = np.frombuffer(raw, dtype='<f4')
    assert audio.size == stop - start
    return audio


@pytest.fixture
def scene(tmp_path, monkeypatch):
    monkeypatch.setattr(tape, 'wav', SimpleNamespace(read=_read))
    monkeypatch.setattr(tape, 'evidence', SimpleNamespace(
        OPERATOR_DATA=CAPTURES.parent, require_input=lambda path: None))
    for arm, row in ARMS.items():
        monkeypatch.setitem(tape.ARMS, arm, row)
    return lambda arm: tape.scene(tmp_path, arm)


def test_tx24_answer_two_short_cycles_on_takes_the_turn(scene, capsys):
    s, tx, live, g, slot, pulse = scene('tx24')
    first = tx.tx_audio_start
    capsys.readouterr()
    probe, keyed = tape.answer_window(s, tx, live, g, slot)
    said = capsys.readouterr().out
    assert 'cs       ACK' in said
    assert abs(s.rx.cs_log[-1].t - 49.13) < .01
    assert 'answers our changeover two short cycles on' in said
    assert probe == slot + 1 and keyed == slot + 2 == 39
    assert tx.slots_used == [37, 39]
    assert not g.cycle_long and not s.host.arq.cycle_long
    assert not s.host.arq.unconfirmed_breakin
    assert abs(tx.tx_audio_start - first - 2 * CYCLE) <= 720


@pytest.mark.parametrize('arm', ['tx22', 'tx23'])
def test_unread_changeovers_keep_the_long_spacing(scene, capsys, arm):
    s, tx, live, g, slot, pulse = scene(arm)
    capsys.readouterr()
    probe, keyed = tape.answer_window(s, tx, live, g, slot)
    said = capsys.readouterr().out
    assert probe == slot + 1 and keyed == slot + 3 == tx.slot
    assert tx.slots_used == [slot]
    assert g.cycle_long and s.host.arq.cycle_long and s.host.arq.unconfirmed_breakin
    assert 'answers our changeover' not in said


@pytest.mark.parametrize('periods', [0, 1, 2])
def test_long_changeover_answer_is_read_on_the_short_period(scene, periods):
    s, tx, live, g, slot, pulse = scene('tx24')
    _, started, emitted_end, cycle_n = g._p3_keyed_reply
    assert cycle_n == 3 * CYCLE
    end = emitted_end + round(.23 * FS) + periods * CYCLE + CYCLE // 2
    lo, hi, at = s.rx._p3_reply_bracket(g, emitted_end, end)
    assert emitted_end + periods * CYCLE <= lo < hi == started + (periods + 1) * CYCLE
    assert at == emitted_end + periods * CYCLE + round(.128 * FS)
