# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import struct

import pytest

from hfmodem.core import timecheck


class Server:
    """Answers with a clock `ahead` of ours after a journey of `there` and `back`."""

    def __init__(self, ahead, journeys, first=0x24, stratum=2):
        self.now, self.ahead, self.journeys = 1.8e9, ahead, list(journeys)
        self.first, self.stratum, self.asked = first, stratum, []

    def __call__(self, server, request, timeout):
        self.asked.append(request)
        journey = self.journeys.pop(0)
        if journey is None:
            raise TimeoutError
        there, back = journey
        self.now += there
        stamp = struct.pack("!Q", round((self.now + self.ahead + 2208988800) * 2 ** 32))
        self.now += back
        return bytes([self.first, self.stratum]) + bytes(22) + request[40:] + stamp + stamp


def test_the_quickest_answer_is_the_one_believed():
    server = Server(1.8, [(0.3, 0.1), None, (0.02, 0.01)])
    off, doubt = timecheck.offset("x", ask=server, wall=lambda: server.now)
    assert off == pytest.approx(1.805, abs=1e-3) and doubt == pytest.approx(0.015, abs=1e-3)


def test_the_request_says_nothing_of_this_computer():
    server = Server(0, [(0, 0)] * 3)
    timecheck.offset("x", ask=server, wall=lambda: server.now)
    assert all(r[0] == 0x23 and not any(r[1:40]) for r in server.asked)
    assert len({r[40:] for r in server.asked}) == 3


@pytest.mark.parametrize("bad", [dict(first=0xE4), dict(first=0x23), dict(stratum=0)])
def test_a_server_that_does_not_know_the_time_is_not_believed(bad):
    server = Server(1.8, [(0, 0)] * 3, **bad)
    assert timecheck.offset("x", ask=server, wall=lambda: server.now) is None
