# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A robust PACTOR-3 call ends on a confirmed PACTOR-4 grant."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from hfmodem.shrike import onair, session
from hfmodem.tests.shrike.test_robust_answer_0923 import _air, _keyed
from hfmodem.tests.shrike.test_robust_bridge_0927 import FS, SLOT, _bridge_peer
from hfmodem.tests.shrike.test_robust_p2_take_1125 import _offline_closing_id

TAPE = Path(__file__).parent / 'fixtures' / 've3kpg-1224-robust-entry7.wav'


def test_ve3kpg_entry_7_ends_the_pactor_3_call_and_identifies(tmp_path, monkeypatch):
    meta = json.loads(TAPE.with_suffix('.json').read_text())
    assert hashlib.sha256(TAPE.read_bytes()).hexdigest() == meta['sha256']
    x = session.load_wav(str(TAPE), FS)
    session.write_wav(str(tmp_path / 'peer.wav'), np.r_[x, np.zeros(20 * SLOT)])
    monkeypatch.setattr(onair.RadioTx, 'identify', _offline_closing_id)
    keyed = _keyed(monkeypatch)
    log = _air(tmp_path, '--dxcall', 'VE3KPG', '--after-robust', 'p2')
    calls = [(slot, what) for slot, what, _ in keyed if 'ROBUST BRIDGE' in what]
    assert len(calls) == 1 and calls[0][0] == 3, keyed
    assert 'counter=1 (inverted) field=1e7739737301bab8' in calls[0][1]
    assert not any('P4' in what or 'ENTRY' in what for _, what, _ in keyed), keyed
    assert [what for slot, what, _ in keyed if slot > 3] == ['ID W9SSJ'], keyed
    reason = ('VE3KPG answered with a move to PACTOR-4; '
              'this call asked for PACTOR-3 and ends here')
    assert log.count(reason) == 1 and f"{reason}; words seen [('P2', 0), ('P2', 7)]" in log, log
    result = json.loads((tmp_path / 'out/robust-bridge.json').read_text())
    assert result['reads'][-1]['confirmed'] and not result['granted'] and not result['forced']


def test_an_unconfirmed_entry_7_leaves_the_next_callsign_due(tmp_path, monkeypatch):
    _bridge_peer(tmp_path, [7, 6])
    keyed = _keyed(monkeypatch)
    log = _air(tmp_path, '--after-robust', 'p2', '--robust-p2-opening', 'none')
    assert [s for s, w, _ in keyed if 'ROBUST BRIDGE' in w] == [1, 2]
    assert any(s == 3 and 'SL1 ENTRY' in w for s, w, _ in keyed), log
    assert 'robust setup ended' not in log


@pytest.mark.parametrize('heard,said', [
    ([('P2', 0)] * 4, 'K7ABC answered 4 of 4 callsign packets with P2 CS1 (entry 0), asking for it again'),
    ([('P2', 0)] + [('P2', 4)] * 3, 'K7ABC answered 3 of 4 callsign packets with P2 CS5 (entry 4), asking for it slower'),
    ([('FSK', 3)] * 2, 'K7ABC answered 2 of 2 callsign packets with FSK entry 3, still answering the call itself'),
    ([(None, None)] * 3, 'nothing was read from K7ABC after 3 of 3 callsign packets'),
    ([], 'no callsign packet of ours was answered by K7ABC before the call stopped'),
])
def test_giving_up_names_what_the_peer_kept_sending(heard, said):
    names = {0: 'CS1', 4: 'CS5'}
    rows = [dict(form=form, entry=entry, name=names.get(entry)) for form, entry in heard]
    assert onair._bridge_end(rows, 'K7ABC') == said
