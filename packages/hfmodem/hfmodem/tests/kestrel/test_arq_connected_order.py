# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Both ends report CONNECTED caller-first, as LinBPQ reads it."""
from __future__ import annotations

from hfmodem.kestrel.arq.fsm import ArqConfig, ArqFsm
from hfmodem.tests.kestrel.test_arq_teardown import _IO, _Clock


class _Reports(_IO):
    def on_connected(self, src, dst, bw) -> None:
        self.events.append(("CONNECTED", src, dst, bw))


def test_both_ends_name_the_caller_first():
    clock = _Clock()
    ioa, iob = _Reports("A"), _Reports("B")
    a, b = ArqFsm(ioa, ArqConfig(), clock=clock), ArqFsm(iob, ArqConfig(), clock=clock)
    ioa.peer, iob.peer = b, a
    b.on_host_listen(True)
    a.on_host_connect("W9SSJ", "K7ABC", "500")
    assert ioa.events == [("CONNECTED", "W9SSJ", "K7ABC", "500")]
    assert iob.events == [("CONNECTED", "W9SSJ", "K7ABC", "500")]
