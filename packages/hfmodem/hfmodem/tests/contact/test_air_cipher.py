# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The burst lines of PACTOR links that have a payload cipher: each station's
operator reads the text on both, and sees which of it was encrypted on the air."""
import pytest

from hfmodem.contact.pchat import Transmissions
from hfmodem.tests.contact.test_air import Desk
from hfmodem.tests.shrike.test_encrypted_link_id import FS, TEXT, contact
from hfmodem.tests.shrike.test_pactor_cipher import Provider


def bursts(side):
    desk = Desk(protocol='pactor', framed=True)
    explain = Transmissions(side.records).explain
    for sample, record in side.records:
        desk.tick(sample / FS)
        desk.air.pactor(record, explain)
        desk.tick()
    for _ in range(3):
        desk.settle()
    return [fields for kind, fields in desk.events if kind == 'burst'], desk.said


@pytest.mark.parametrize('level', [1, 3, 4])
@pytest.mark.parametrize('clear', [True, False])
def test_both_operators_read_the_text(tmp_path, monkeypatch, level, clear):
    caller, answerer = contact(tmp_path, monkeypatch, level=level, sender=0, seconds=25,
                               provider=Provider(clear=clear))
    received = b''.join(answerer.heard).split(b'\r')[-1].decode()
    assert len(received) > 90
    (sent, lines), (read, _) = bursts(caller), bursts(answerer)
    assert any('station call' in line and line.endswith(': W9SSJ') for line in lines), lines
    shown = [[(b['text'], b['encrypted']) for b in side if b['direction'] == way and b['text']]
             for side, way in ((sent, 'tx'), (read, 'rx'))]
    assert {mark for side in shown for _, mark in side} == {None if clear else True}
    ours, theirs = ([text.removeprefix('1w9ssj\r') for text, _ in side] for side in shown)
    assert ''.join(theirs) == received
    # A packet cut again for another speed can show its text again.
    whole = TEXT.decode() * 40
    assert all(text in whole for text in ours) and set(''.join(ours)) >= set(received)
