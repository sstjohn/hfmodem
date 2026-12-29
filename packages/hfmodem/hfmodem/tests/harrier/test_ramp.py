# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Power ramps: their steps, their messages, and the radio through one."""
from dataclasses import replace
import math
import time

import numpy as np
import pytest

from hfhost.waits import sleep_until
from hfmodem.core.rig import RigError
from hfmodem.harrier import hopping, ohfd_message
from hfmodem.harrier import station_runtime as W
from hfmodem.harrier.ohfd_message import POWERS_DBM
from hfmodem.harrier.ramp import nearest_dbm, stated_w, steps
from hfmodem.harrier.slot import OHFD, WSPR, pack
from hfmodem.harrier.wspr_message import POWERS
from hfmodem.tests.harrier.test_hopping import ALL, DIALS, Air, Plan
from hfmodem.tests.harrier.test_low_power import ROW, flown, low  # noqa: F401

UP = (.1, .2, .5, 1, 2, 5, 10)
OHFD30 = OHFD[0]


@pytest.mark.parametrize("points, way", [
    ((.1, 10), UP), ((10, .1), UP[::-1]), ((.1, 10, .1), UP + UP[-2:0:-1]), ((10, .1, 10), UP[::-1] + UP[1:-1]),
    ((.1, 1, .5), (.1, .2, .5, 1, .5)), ((.0005, .002), (.0005, .001, .002))])
def test_a_ramp_goes_through_the_powers_a_message_can_state(points, way):
    assert steps(points, POWERS_DBM) == way
    assert all(way[n] != way[n - 1] for n in range(1, len(way)))


def test_every_power_of_both_modes_is_stated_as_itself():
    assert [nearest_dbm(stated_w(dbm), POWERS_DBM) for dbm in POWERS_DBM] == list(POWERS_DBM)
    assert [nearest_dbm(stated_w(dbm), POWERS) for dbm in POWERS] == list(POWERS)


@pytest.mark.parametrize("points, why", [((.15, 10), "100 mW or 200 mW"), ((.1, 4), "2 W or 5 W"), ((5, 5), "another")])
def test_a_ramp_that_cannot_be_stated_is_refused(points, why):
    with pytest.raises(ValueError, match=why):
        steps(points, POWERS_DBM)


def test_the_users_own_words_are_given_the_power_and_may_not_state_one():
    assert W.stating(OHFD30, "K1ABC FN42AB TAG=5 W", .5)[:2] == ["K1ABC FN42AB 27dBm tag=5 W", "K1ABC FN42AB 27dBm #1 tag=5 W"]
    assert W.stating(WSPR, "K1ABC FN42", .1) == ["K1ABC FN42 20"]
    for mode, text in (OHFD30, "K1ABC FN42AB 23DBM"), (WSPR, "K1ABC FN42 37"):
        with pytest.raises(ValueError, match="leave it out"):
            W.stating(mode, text, .5)


def test_a_text_goes_out_in_pieces_and_counted():
    parts = ohfd_message.pieces(["hello world", "73"])
    assert parts == ["HELLO", "WORLD", "73"]
    texts = W.introductions(OHFD30, "K1ABC", "FN42AB", 5, [f"text={part}" for part in parts])
    assert len(texts) == 24 and texts[:4] == ["K1ABC FN42AB 37dBm text=HELLO", "K1ABC FN42AB 37dBm #1 text=WORLD",
                                              "K1ABC FN42AB 37dBm #2 text=73", "K1ABC FN42AB 37dBm #3 text=HELLO"]
    with pytest.raises(ValueError, match="tag is up to 5"):
        W.introductions(OHFD30, "K1ABC", "FN42AB", 5, ["tag=TOOLONG"])


def ohfd_texts(watts):
    return W.introductions(OHFD30, "K1ABC", "FN42AB", watts)


def noted(air, sent):
    """Sends as `air` does, with the message cut to a moment, and notes what the radio was on."""
    def send(text, slot, hz):
        if air.low:
            air._lowered(np.zeros(10, np.float32))
        sent.append((text.split()[2], air.station.rig.cat.watts, air.station.arbiter.drive, air.station.level_held))
        return True
    air.send, air.until = send, lambda *a, **kw: None


@pytest.mark.parametrize("points", [(.1, 10), (10, .1), (.1, 10, .1)])
def test_each_transmission_goes_out_at_the_power_it_states(flown, points):  # noqa: F811
    way, sent = steps(points, POWERS_DBM), []

    def session(air):
        noted(air, sent)
        W.series(air, ohfd_texts, 2600, times=len(way) + 2, every=1, heard=None)
    code, said, radio = flown(low(beacon_clamp_w=10), session, OHFD30, ramp=way)
    assert code == 0 and radio.watts == 40 and not radio.while_keyed
    own = next(drive for _, watts, drive, held in sent if not held)
    for (dbm, watts, drive, held), step in zip(sent, way + way[:2], strict=True):
        assert dbm == f"{nearest_dbm(step, POWERS_DBM)}dBm" and watts == max(step, 5) and held == (step < 5)
        if step < 5:
            assert 20 * math.log10(drive) - 37 == pytest.approx(-65 + 10 * math.log10(step), abs=.1)
        else:
            assert drive == own
    assert any(line.startswith(f"sending 2 of {len(way) + 2} at ") for line in said)


def test_the_radio_goes_back_after_an_error_on_a_ramp(flown):  # noqa: F811
    def session(air):
        air.set_power(2)
        raise RigError("the tuner did not verify")
    with pytest.raises(RigError, match="tuner"):
        flown(low(), session, OHFD30, ramp=(.1, .2))
    assert flown.radios[0].watts == 40


def test_ctrl_c_ends_an_endless_ramp_and_puts_the_radio_back(flown, capsys):  # noqa: F811
    sent = []

    def session(air):
        noted(air, sent)
        send, station = air.send, air.station

        def stopping(*args):
            send(*args)
            if len(sent) == 9:
                station._signal(2, None)
                assert sleep_until(lambda: station._stop.is_set(), time.monotonic() + 10)
        air.send = stopping
        W.series(air, ohfd_texts, 2600, times=None, every=1, heard=None)
    code, said, radio = flown(low(beacon_clamp_w=10), session, OHFD30, ramp=UP)
    assert code == 130 and len(sent) == 9 and radio.watts == 40 and "back on 40 W" in capsys.readouterr().out
    assert said[-1].startswith("sending 9 at 200 mW: ")


@pytest.mark.parametrize("changes, why", [
    (dict(), r"above the limit of 5 W. To allow it, set \[rig\] beacon_clamp_w to 10"),
    (dict(beacon_clamp_w=20, clamp=8), r"limit of 8 W. To allow it, set \[rig\] power_clamp_w to 10")])
def test_a_ramp_over_the_limit_opens_nothing(flown, changes, why):  # noqa: F811
    with pytest.raises(RigError, match=why):
        flown(low(**changes), lambda air: pytest.fail("sent"), OHFD30, ramp=UP)
    assert not flown.radios


@pytest.mark.parametrize("rows, ramp, why", [
    ((), UP[:6], "100 mW, 200 mW, 500 mW, 1 W, 2 W. .*rig drive --low-power"),
    ([replace(ROW, least_w=.3)], UP[:6], "ramp: 100 mW, 200 mW. .*good down to 300 mW")])
def test_the_steps_that_cannot_be_reached_are_named_before_the_radio_is_set(flown, rows, ramp, why):  # noqa: F811
    with pytest.raises(RigError, match=why):
        flown(low(rows=rows), lambda air: pytest.fail("sent"), OHFD30, ramp=ramp)
    assert not flown.radios[0].set


def test_a_ramp_needs_a_radio_that_can_be_set_and_goes_as_high():
    assert "needs CAT" in W.unreachable(replace(low(), rig=replace(low().rig, cat="none")), UP, 14095600)
    assert "this radio to 10 W" in W.unreachable(low(max_watts=10), (10, 20), 14095600)


def test_generic_ramp_waits_for_the_band_scale():
    from contextlib import nullcontext
    from types import SimpleNamespace
    from hfmodem.core.rigs import RIGS
    cfg = replace(low(max_watts=10), selected_rig="generic", resolved_profile=dict(RIGS["generic"], model=2029))
    answers = {"f": "14095600", "m": "USB", "\\power2mW 1.0 14095600 USB": "110000"}
    rig = SimpleNamespace(cat=SimpleNamespace(clock=lambda: 0, command=answers.get),
                          operations=SimpleNamespace(lease=nullcontext), hold=lambda deadline: nullcontext(True))
    assert W.unreachable(cfg, (10, 20), 14095600) is None
    assert W.unreachable(cfg, (10, 20), 14095600, rig=rig) is None
    assert "this radio to 110 W" in W.unreachable(cfg, (10, 120), 14095600, rig=rig)


def test_a_radio_that_does_not_say_its_power_sends_no_ramp(flown, monkeypatch):  # noqa: F811
    monkeypatch.setattr(W.power, "hold", lambda *a, **kw: None)
    with pytest.raises(RigError, match="did not say that it is on 5 W"):
        flown(low(), lambda air: pytest.fail("sent"), OHFD30, ramp=(5, 2))


def test_the_cat_is_waited_for_while_something_else_has_it(flown, monkeypatch):  # noqa: F811
    from contextlib import nullcontext
    busy = [False, False, True]

    def session(air):
        hold = air.station.rig.hold
        monkeypatch.setattr(air.station.rig, "hold", lambda *a: hold(*a) if busy.pop(0) else nullcontext(False))
        air.set_power(5)
        monkeypatch.undo()
        assert not busy and air.watts == 5
    assert flown(low(), session, OHFD30, ramp=(5, 2))[0] == 0


def test_hopping_goes_one_step_on_with_each_transmission():
    on = Air()
    on.ramp, on.set_power = UP[:5], lambda step: setattr(on, "watts", step)
    hopping.run(on, Plan(ALL, (40, 20)), DIALS, lambda watts: W.beacons("K1ABC", "FN42", watts), 1500, times=8, heard=None)
    assert len(on.keyed) == 8 and len({band for _, band, _ in on.keyed}) == 2
    assert [text for *_, text in on.keyed] == [W.beacons("K1ABC", "FN42", UP[n % 5])[0] for n in range(len(on.keyed))]


@pytest.mark.parametrize("ramp", [UP[:4], UP[:5]])
def test_a_long_callsign_gives_its_locator_at_each_power(ramp):
    on = Air()
    on.ramp, on.set_power = ramp, lambda step: setattr(on, "watts", step)
    texts = [on.next_text(lambda watts: W.beacons("PJ4/K1ABC", "FK52UD", watts), n) for n in range(2 * len(ramp))]
    assert len(set(texts)) == 2 * len(ramp) and all(pack(WSPR, text) for text in texts)
