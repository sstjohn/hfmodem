# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""December 3 flights: FSK answers admit P2 setup, never unsolicited P3/P4."""
import json
from pathlib import Path
import sys

import pytest

from hfmodem.core import wav
from hfmodem.shrike import onair, spec
from hfmodem.tests.evidence import OPERATOR_DATA
from hfmodem.tests.shrike import test_robust_first_answer_1117 as first
from hfmodem.tests.shrike.test_robust_p3_after_answer_1122 import _robust_host


FLIGHTS = [('051736', False), ('051846', False), ('051106', True), ('051957', True)]


def _flight(stamp):
    if not OPERATOR_DATA.is_dir():
        pytest.skip('operator-data recordings unavailable')
    arms = OPERATOR_DATA / 'working/pactor/arms'
    arm, = arms.glob(f'*20261203T{stamp}Z*--*')
    identity = json.loads((arm / 'capture-identity.json').read_text())
    capture = OPERATOR_DATA / 'captures' / Path(identity['roots']['capture']['path']).name
    events = [json.loads(line.removeprefix('tx_event '))
              for line in (arm / 'arm.log').read_text().splitlines()
              if line.startswith('tx_event ') and '"event":"completed"' in line]
    anchor = events[0]['audio_start_sample']
    # Only setup is needed; never copy a full mail flight into scratch space.
    stream, = capture.glob('stream*.flac')
    audio = wav.read(stream, first.FS, start=0, stop=anchor + 14 * first.SLOT)
    assert audio.ndim == 1
    for event in events:
        lo = max(0, event['audio_start_sample'] - 1000)
        hi = event['audio_end_sample'] + 1000
        audio[lo:hi] = 0
    return audio[anchor:]


@pytest.mark.parametrize('stamp,granted', FLIGHTS)
def test_recorded_p3_admission(tmp_path, monkeypatch, stamp, granted):
    tape = _flight(stamp)
    monkeypatch.setattr(first, '_tape', lambda _: tape)
    calls, keyed, log, _ = first._replay(tmp_path, monkeypatch, 'flight', 'p3', hold=1,
                                       flags=('--robust-p2-max', '2'))
    assert calls and 'robust answer entry 0 -> link setup' in log
    assert keyed[0][1].startswith('P2 ROBUST OPENING k9'), keyed
    p3 = [(slot, label) for slot, label in keyed if 'SL1 ENTRY' in label]
    assert bool(p3) == granted, log
    assert ('state CONNECTING -> CONNECTED' in log) == granted, log
    result = json.loads((tmp_path / 'out/robust-bridge.json').read_text())
    assert result['granted'] == granted and not result['forced']
    if granted:
        assert [row['entry'] for row in result['reads']] == [0, 6]
        assert result['reads'][-1]['confirmed']
        assert p3[0][0] == result['reads'][-1]['slot'] + 1
        assert keyed[1][1].startswith('P2 ROBUST BRIDGE counter=1')
    else:
        assert not any(row['form'] == 'P2' and row['entry'] == 6
                       for row in result['reads'])


def test_host_robust_answer_cannot_key_p3():
    host = _robust_host()
    host.take_robust_answer()
    assert host.protocol is spec.Protocol.PACTOR2
    assert host.robust_bridge_active and not host.arq.entry_pending
    assert not host.peer.p3


@pytest.mark.parametrize('conflict', [('--p4-link',), ('--after-connect', 'p1-robust'),
                                     ('--p3-entry', 'p4chirp'),
                                     ('--robust-p3-without-grant', '1')])
def test_p3_conflicts_refused_before_run(monkeypatch, conflict):
    monkeypatch.setattr(sys, 'argv', ['onair', '--connect', 'robust',
                                     '--after-robust', 'p3', *conflict])
    monkeypatch.setattr(onair, 'run', lambda _: pytest.fail('conflict reached run/devices'))
    with pytest.raises(SystemExit, match='--after-robust p3 conflicts with'):
        onair.main()


def test_host_p1_ceiling_still_refuses_robust_setup():
    host = _robust_host(stay_in_pactor1=True)
    host.take_robust_answer()
    assert host.protocol is spec.Protocol.PACTOR1
    assert not host.robust_bridge_active and not host.peer.p3
