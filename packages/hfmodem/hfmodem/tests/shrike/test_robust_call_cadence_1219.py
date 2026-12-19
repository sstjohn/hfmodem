# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A robust call keys every slot while its answer search costs 20 ms.

The 12-19 robust calls from 15:42Z on keyed slots 0, 2, 4, 6...: each cycle
that followed a keyed call overran its key instant by +7 to +14 ms (`SLOT n IS
GONE`), the slot handed back gave the next cycle a whole slot of reading, and
that one keyed on time. VE3KPG 15:42Z, K4SHP, VE1YZ, N5TRS, N5TW and N4SER all
alternate; the morning's calls kept every slot at +0.4 to +3.5 ms.

The answer search (`_robust_answer`) ran after the last bridge, inside the
18 ms between that read and the admission check. On this bench 15 ms of it is
kept at +2.7 to +4.7 ms and 20 ms gives exactly the flown pattern, +8.7 and
+10.0 ms on alternate slots. It now runs in front of the last bridge, where
the wait for the tail absorbs it.
"""
from hfmodem.shrike import onair
from hfmodem.tests.shrike import test_grid as tg

SEARCH_N = 960   # 20 ms, the flown overrun's size


def _call(monkeypatch, *, after_tail: bool):
    benches = []

    class Bench(tg._Bench):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            benches.append(self)

    monkeypatch.setattr(tg, "_Bench", Bench)
    if after_tail:
        # The search's cost where it used to be paid: between the last bridge
        # and the grid's admission check.
        regrid = onair._regrid

        def charged(live, *a, **k):
            live.spend(SEARCH_N)
            return regrid(live, *a, **k)
        monkeypatch.setattr(onair, "_regrid", charged)
    else:
        search = onair._robust_answer

        def charged(*a, **k):
            benches[-1].spend(SEARCH_N)
            return search(*a, **k)
        monkeypatch.setattr(onair, "_robust_answer", charged)
    got = tg._session(cycles=12, hold=0, charge=0, peer=False, decode=True,
                      extra_argv=("--connect", "robust"))
    calls = [b["slot"] for b in got["bursts"]
             if b["what"].startswith("connect") and not b["refused"]]
    return calls, got["log"]


def test_robust_call_keys_every_slot(monkeypatch):
    calls, log = _call(monkeypatch, after_tail=False)
    assert calls == list(range(len(calls))) and len(calls) >= 6, calls
    assert onair.SLOT_GONE not in log


def test_search_after_the_last_bridge_keys_every_other_slot(monkeypatch):
    calls, log = _call(monkeypatch, after_tail=True)
    assert calls[:5] == [0, 2, 4, 6, 8], calls
    assert log.count(onair.SLOT_GONE) >= 4
