# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Every reason a P4 link goes down ends in the closing CW ID. The ID is the
session's ordinary completion, whatever the link's reason; only an exception,
an interrupt or a keying failure skips it, and those say so (pinned in
test_p4_link_id_clock).

Each reason is put down through the same exit, a link_down from decide; the
paths that reach each one are pinned where they are tested. This pins that no
reason string, the held-entry reason's formatted text included, changes how
the session ends."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from hfmodem.shrike import onair, p4breakintx, p4probe, p4turn
from hfmodem.shrike.p4receiver import NO_DECODE_REASON
from hfmodem.tests.shrike.test_identify import _flown
from hfmodem.tests.shrike.test_p4_link_0927 import FS, Stream, Tx

SHRIKE = Path(onair.__file__).parent
CALL = re.compile(r"""link_down\(\s*(['"])([^'"]+)\1""")
REASONS = sorted({m[1] for path in ('p4turn.py', 'onair.py')
                  for m in CALL.findall((SHRIKE / path).read_text())}
                 | {'capture ended', 'session ceiling', NO_DECODE_REASON,
                    'gateway still repeating robust entry 1 (X27); held 4 cycles'})


def test_reasons_are_found():
    assert {'close deadline', 'close silence', NO_DECODE_REASON,
            'session ceiling', 'identification close timeout'} <= set(REASONS)


@pytest.mark.parametrize('reason', REASONS)
def test_every_link_down_reason_sends_the_closing_id(tmp_path, monkeypatch, capsys, reason):
    monkeypatch.setattr(p4probe, 'code_revision', lambda *a: None)
    decide = p4turn.P4Turn.decide

    def down(machine, now):
        if machine.state != p4turn.State.DOWN:
            machine.link_down(reason)
        return decide(machine, now)

    def replay(host):
        stream = Stream(np.zeros(5*FS, np.float32))
        packet = p4breakintx.changeover_packet(b'peer greeting', 0)
        at = round(.923*FS)
        stream.audio[at:at+len(packet)] = packet
        tx = Tx(stream)
        probe = host.peer.p4_probe
        probe.emissions = tx.p4_probe.emissions
        probe.request(0, b'', 0)
        tx.p4_probe = probe
        monkeypatch.setattr(p4turn.P4Turn, 'decide', down)
        onair._run_p4_link(tx, stream, onair._MasterGrid(
            0, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
        assert probe.reason == reason

    monkeypatch.setattr(onair.PtcHost, 'tick', replay)
    _flown(tmp_path, monkeypatch, '--after-connect', 'p1-robust', '--p4-link',
           '--max-cycles', '1', max_key=40)
    result = json.loads((tmp_path/'capture/p4-probe.json').read_text())
    assert not result['missing_closing_id']
    assert 'P4 identification: closing CW ID present' in capsys.readouterr().out
