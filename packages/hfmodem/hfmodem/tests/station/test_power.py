# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest

from hfmodem.core.rig import RigError
from hfmodem.station import power


class Rig:
    def __init__(self, watts, *, takes=True):
        self.watts, self.takes = watts, takes
        self.operations = NS(lease=nullcontext)
        self.cat = NS(clock=lambda: 0, read=lambda *a: f"{self.watts:g}", set_power=self.set)

    def hold(self, deadline):
        return nullcontext(True)

    def set(self, watts):
        if not self.takes:
            raise RigError("no such command")
        self.watts = watts


def station(clamp=None):
    return NS(rig=NS(cat="yaesu", power_clamp_w=clamp), full_scale_w=100.0)


@pytest.mark.parametrize("found,asked,clamp,left,said", [
    (25, 25, None, 25, ""), (100, None, None, 100, ""), (100, 5, None, 5, ""), (100, None, 40, 40, "above the 40 W station clamp"),
    (20, None, 40, 20, ""), (20, 80, 40, 40, "--power asks 80 W")])
def test_the_rig_is_set_to_what_was_asked_within_the_clamp(found, asked, clamp, left, said):
    rig, lines = Rig(found), []
    if found == asked:
        rig.cat.set_power = lambda w: pytest.fail('rewrote matching power')
    assert power.hold(rig, station(clamp), asked, say=lines.append) == left == rig.watts
    assert said in "".join(lines) and bool(said) == bool(lines)


def test_a_rig_that_will_not_set_is_said_and_read_as_it_is():
    lines = []
    assert power.hold(Rig(100, takes=False), station(), 5, say=lines.append) == 100
    assert "did not take 5 W" in lines[0] and "reads 100 W" in lines[1]


def test_a_rig_with_no_cat_has_no_reading():
    lines = []
    assert power.hold(NS(cat=None), station(), say=lines.append) is None and not lines
    assert power.hold(NS(cat=None), station(), 5, say=lines.append) is None
    assert "set the radio to 5 W yourself" in lines[0]
