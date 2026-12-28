# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import pytest

from hfmodem.ax25 import aprs, aprs_send
from hfmodem.core.locator import grid_to_latlon


def read(info):
    return aprs.read('N0CALL', aprs_send.SOFTWARE, info)


@pytest.mark.parametrize('exact, sent', [
    ((49.05833, -72.02917), b'!4903.50N/07201.75W-Test'),     # APRS 1.0.1, chapter 8
    ((-33.99999, 151.0), b'!3400.00S/15100.00E-Test'), ((0, 0), b'!0000.00N/00000.00E-Test')])
def test_an_exact_position_goes_out_whole(exact, sent):
    info = aprs_send.position('Test', exact=exact, grid='FN20')
    assert info == sent
    report = read(info)
    assert (report.place.lat, report.place.lon) == pytest.approx(exact, abs=1e-4) and not any(report.place.box)


@pytest.mark.parametrize('grid', ['EN53ab', 'FN31pr', 'QF56od', 'GG87jc', 'IO91wm', 'RR99xx', 'AA00aa'])
def test_a_grid_square_lies_inside_what_its_position_leaves_open(grid):
    info = aprs_send.position('', grid=grid, messaging=True)
    place, middle = read(info).place, grid_to_latlon(grid)
    assert info[:1] == b'='
    assert place.box == pytest.approx((1 / 6, 1 / 6))
    for at, to, open_, half in zip((place.lat, place.lon), middle, place.box, (1.25 / 60, 2.5 / 60)):
        assert at - open_ / 2 <= to - half + 1e-9 and to + half <= at + open_ / 2 + 1e-9


def test_a_wide_square_goes_out_as_itself():
    info = aprs_send.position('hfmodem', grid='EN53')
    assert info == b'>EN53/- hfmodem'
    report = read(info)
    assert report.place == aprs.grid_place('EN53') and report.symbol == '/-' and report.text.strip() == 'hfmodem'


def test_messages_and_acknowledgements_read_back():
    said = read(aprs_send.message('n1abc-7', 'Hello there', '4471'))
    assert (said.kind, said.to, said.text, said.number) == ('message', 'N1ABC-7', 'Hello there', '4471')
    got = read(aprs_send.acknowledge('N1ABC-7', '4471'))
    assert (got.kind, got.to, got.number) == ('ack', 'N1ABC-7', '4471')
    assert read(aprs_send.status('On the air')).text == 'On the air'


@pytest.mark.parametrize('make, why', [
    (lambda: aprs_send.position(grid=''), 'no position'), (lambda: aprs_send.position('x' * 44, grid='EN53ab'), 'room for 43'),
    (lambda: aprs_send.position(grid='EN53ab', symbol='-'), 'symbol'), (lambda: aprs_send.status('caf\u00e9'), 'plain ASCII'),
    (lambda: aprs_send.status(' '), 'some text'), (lambda: aprs_send.message('N1ABC', 'a{b'), 'without'),
    (lambda: aprs_send.message('TOOLONGCALL', 'hi'), '')])
def test_what_aprs_cannot_carry_is_refused(make, why):
    with pytest.raises(ValueError, match=why):
        make()
