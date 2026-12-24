# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""`/monitor` switches the decoders of the calling-dial monitor beside a PACTOR chat."""
from types import SimpleNamespace

from hfmodem.tests.contact.test_vchat import Desk


def test_monitor_hands_the_line_to_the_calling_monitors_switches():
    desk, typed = Desk(), []
    desk.session.calling_monitor = SimpleNamespace(switches=SimpleNamespace(
        command=lambda line: typed.append(line) or 'decoding P4; off P1 P2 P3 ROBUST'))
    desk.session.command('/monitor p4 only')
    assert typed == ['/monitor p4 only']
    assert desk.said[-1] == 'calling-dial monitor: decoding P4; off P1 P2 P3 ROBUST'


def test_monitor_without_a_calling_monitor_says_so():
    desk = Desk()
    desk.session.command('/monitor p4 off')
    assert desk.said[-1] == 'error: no calling-dial monitor runs beside this session'
