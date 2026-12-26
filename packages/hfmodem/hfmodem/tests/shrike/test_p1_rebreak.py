# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A second P1 turn while the first changeover still awaits its answer."""
import pytest

from hfmodem.shrike.arq import State
from hfmodem.shrike.staged_runtime import CONTROL, CYCLE, PACKET
from hfmodem.tests.shrike.test_staged_runtime import Pair


@pytest.mark.parametrize('turn, losses', [(1, 1), (2, 1), (1, 5)])
def test_repeated_changeover_can_be_answered_by_the_next_turn(turn, losses):
    pair = Pair()
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    texts = (b'caller speaks first ', b'called answers now ',
             b'caller again here ', b'called once more ')
    for k, text in enumerate(texts):
        sender, listener = k % 2, 1 - k % 2
        pair.command(sender, 'data', text)
        if k:
            pair.command(sender, 'breakin')
        if k == turn + 1:
            # The previous text arrived. Lose its CS1 and optionally the
            # following CS3s, without telling either transmitter.
            ack = pair.transmissions[sender][-1]
            assert ack.start_sample >= pair.sample and len(ack.pcm) == CONTROL
            anchor = pair.stations[listener].tx.raster.anchor
            pair.muted.add(sender)
            pair.until(lambda: pair.sample >= ack.key_sample + losses * CYCLE)
            pair.muted.remove(sender)
        pair.until(lambda: text.strip() in pair.received[listener], seconds=16)
        if k == turn + 1:
            assert pair.stations[listener].tx.raster.anchor == anchor + PACKET - CONTROL
    assert pair.received == [texts[1] + texts[3], texts[0] + texts[2]]
