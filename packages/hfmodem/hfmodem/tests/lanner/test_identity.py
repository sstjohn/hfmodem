# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""SITOR station numbers and the call signals they become."""
import pytest

from hfmodem.lanner.identity import Identity


@pytest.mark.parametrize("number, signals", [
    ("32610", "QCXT"), ("364775427", "PEARDBY"), ("3000", "KVVV"), ("000000000", "VVVVVVV")])
def test_a_number_and_its_signals(number, signals):
    assert Identity.parse(number).signals == signals
    assert Identity.parse(signals.lower()).number == number
    assert str(Identity.parse(number)) == f"{number} ({signals})"


def test_every_ship_number_has_its_own_signals():
    seen = {Identity.parse(f"{n:05d}").signals for n in range(100000)}
    assert len(seen) == 100000
    assert not seen & {Identity.parse(f"{n:04d}").signals for n in range(10000)}


def test_check_sums():
    assert Identity.parse("364775427").checks == "ZER"


def test_an_amateur_chooses_letters():
    assert str(Identity.parse("wssj")) == "WSSJ"
    assert Identity.parse("WSSJ").number == ""


@pytest.mark.parametrize("bad", ["", "123", "123456", "12A4", "ABC", "ABCDEFG", "1234567890", "３０００"])
def test_what_is_not_a_station(bad):
    with pytest.raises(ValueError):
        Identity.parse(bad)
