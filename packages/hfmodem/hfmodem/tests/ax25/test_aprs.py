# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""APRS against the examples printed in the protocol reference, version 1.0.1."""
import random

import pytest

from hfmodem.ax25 import aprs, heard
from hfmodem.ax25.frame import ui_frame

HOME = (43.0729, -89.4)


def read(info, to='APRS'):
    return aprs.read('W1AW', to, info.encode('latin-1'))


def at(report, lat, lon):
    assert (report.place.lat, report.place.lon) == pytest.approx((lat, lon), abs=1e-4)


@pytest.mark.parametrize('info,text,when', (
    ('!4903.50N/07201.75W-Test 001234', 'Test 001234', ''),
    ('/092345z4903.50N/07201.75W>Test1234', 'Test1234', '23:45 UTC on day 9'),
    ('@092345/4903.50N/07201.75W>Test1234', 'Test1234', '23:45 their time on day 9'),
    ('@234517h4903.50N/07201.75W>PHG5132', '', '23:45:17 UTC')))
def test_positions_with_and_without_a_time(info, text, when):
    r = read(info)
    at(r, 49 + 3.5 / 60, -(72 + 1.75 / 60))
    assert (r.kind, r.text, r.when, r.place.box) == ('position', text, when, (0, 0))


def test_what_may_follow_a_position():
    r = read('@092345/4903.50N/07201.75W>088/036')
    assert r.course == 88 and r.mph == pytest.approx(41.4, abs=0.1)
    assert read('=4903.50N/07201.75W#PHG5132').station == '25 W, antenna 20 ft up, 3 dB to the E'
    assert read('@092345z4903.50N/07201.75W>RNG0050').station == 'range 50 miles'
    r = read('=4903.50N/07201.75W\\088/036/270/729')
    assert r.station == 'hears a signal at 270°' and r.text == ''
    assert read('!4903.50N/07201.75W>000/000x').course is None
    assert read('!4903.50N/07201.75W-up here/A=001234 ok').feet == 1234


@pytest.mark.parametrize('lat,box,middle', (
    ('4903.5 N', 0.1, 3.55), ('4903.  N', 1, 3.5), ('490 .  N', 10, 5), ('49  .  N', 60, 30)))
def test_a_withheld_digit_widens_the_place(lat, box, middle):
    r = read(f'!{lat}/07201.75W-')
    assert r.place.lat == pytest.approx(49 + middle / 60)
    assert r.place.box == pytest.approx((box / 60, box / 60))


def test_compressed_positions():
    for info in ('=/5L!!<*e7> sTComment', '=/5L!!<*e7>7P[', '=/5L!!<*e7>{?!', '=/5L!!<*e7OS]S',
                 '@092345z/5L!!<*e7>{?!'):
        at(read(info), 49.5, -72.75)
    r = read('=/5L!!<*e7> sTComment')
    assert r.text == 'Comment' and r.mph is None
    r = read('=/5L!!<*e7>7P[')
    assert r.course == 88 and r.mph == pytest.approx(36.2 * aprs.MPH, abs=0.1)
    assert read('=/5L!!<*e7>{?!').station == 'range 20 miles'
    assert read('=/5L!!<*e7OS]S').feet == pytest.approx(10004, abs=2)


def test_mic_e():
    r = read('`(_fn"Oj/', 'S32U6T')
    at(r, 33 + 25.64 / 60, -(12 + 7.74 / 60))
    assert r.symbol == '/j' and r.text == 'returning'
    assert r.course == 251 and r.mph == pytest.approx(20 * aprs.MPH)
    # With the longitude offset, as the specification's decoding example has it.
    at(read('`(_fn"Oj/', 'S32UVT'), 33 + 25.64 / 60, -(112 + 7.74 / 60))
    assert read('`(_fn"Oj/]"4T}Hello', 'S32U6T').feet == pytest.approx(200, abs=2)
    assert read('`(_fn"Oj/', '234U6T').text == 'EMERGENCY'
    assert read('`(_fn"Oj/', 'F2D056').text == 'custom 2'
    r = read('`(_fn"Oj/', 'T4SQZZ')
    assert r.place.box == pytest.approx((1 / 60, 1 / 60))
    assert read('`(_fn"O', 'S32U6T') is None and read('`(_fn"Oj/', 'APRS') is None
    assert read("'(_fn\"Oj/'7200007100", 'S32U6T').text == 'returning: telemetry 114, 0, 0, 113, 0'


def test_objects_and_items():
    r = read(';LEADER   *092345z4903.50N/07201.75W>088/036')
    assert (r.kind, r.name, r.live, r.course) == ('object', 'LEADER', True, 88)
    assert not read(';LEADER   _092345z4903.50N/07201.75W>088/036').live
    assert read(';LEADER   *092345z/5L!!<*e7>7P[').course == 88
    r = read(')AID #2!4903.50N/07201.75WA')
    assert (r.kind, r.name, aprs.symbol_words(r.symbol)) == ('item', 'AID #2', 'aid station')
    r = read(')G/WB4APR!53  .  N\\002  .  Wd')
    assert r.place == aprs.Place(53.5, -2.5, (1, 1))
    assert not read(')AID #2_4903.50N/07201.75WA').live
    at(read(')MOBIL!\\5L!!<*e79 sT'), 49.5, -72.75)


@pytest.mark.parametrize('info', (
    '!4903.50N/07201.75W_220/004g005t077r000p000P000h50b09900wRSW',
    '@092345z4903.50N/07201.75W_220/004g005t077r000p000P000h50b09900wRSW',
    ';BRENDA   *4903.50N/07201.75W_220/004g005t077r000p000P000h50b09900wRSW',
    '_10090556c220s004g005t077r000p000P000h50b09900wRSW'))
def test_weather(info):
    w = read(info).weather
    assert (w['wind_from'], w['gust_mph'], w['temp_f'], w['humidity'], w['hpa']) == (220, 5, 77, 50, 990.0)
    assert w['wind_mph'] == pytest.approx(4 if info[0] == '_' else 4.6, abs=0.01)


def test_weather_with_gaps_and_below_zero():
    assert read('@092345z4903.50N/07201.75W_220/004g005t-07r000p000P000h00b09900wRSW').weather['temp_f'] == -7
    assert read('!4903.50N/07201.75W_220/004g005t077h00').weather['humidity'] == 100
    assert 'hpa' not in read('!4903.50N/07201.75W_220/004g005t077r000p000P000h50b.....wRSW').weather
    r = read('_10090556c...s...g...t...P012Jim')
    assert r.weather == {'rain_today_in': 0.12} and r.text == 'Jim'
    assert read('=/5L!!<*e7_7P[g005t077r000p000P000h50b09900wRSW').weather['temp_f'] == 77
    r = read(';BRENDA   *092345z4903.50N\\07202.75W@088/036/HC/150^200/0980>090&030%040')
    assert r.text == 'hurricane, winds 173 mph gusting 230, 980 hPa'


def test_messages_and_bulletins():
    r = read(':WU2Z     :Testing')
    assert (r.kind, r.to, r.text, r.number) == ('message', 'WU2Z', 'Testing', '')
    assert read(':WU2Z     :Testing{003').number == '003'
    assert (read(':KB2ICI-14:ack003').kind, read(':KB2ICI-14:rej003').kind) == ('ack', 'reject')
    assert aprs.words(read(':BLN3     :Snow expected in Tampa RSN')) == 'bulletin 3: Snow expected in Tampa RSN'
    assert aprs.words(read(':BLNQ     :Mt St Helen digi will be QRT this weekend')).startswith('bulletin Q: Mt')
    assert aprs.words(read(':BLN4WX   :Stand by your snowplows')) == 'bulletin 4 to WX: Stand by your snowplows'
    assert read(':N0QBF-11 :EQNS.0,5.2,0,0,.53,-32').kind == 'telemetry'


def test_status_telemetry_grids_and_relayed_reports():
    r = read('>092345zNet Control Center')
    assert (r.kind, r.when, r.text) == ('status', '23:45 UTC on day 9', 'Net Control Center')
    r = read('>IO91SX/- ^B7')
    assert aprs.symbol_words(r.symbol) == 'house' and r.station == 'beam at 110°, 490 W radiated'
    assert r.place.box == pytest.approx((2.5 / 60, 5 / 60))
    assert read('>IO91/G').place == aprs.Place(51.5, -1.0, (1, 2))
    assert read('[IO91SX] 35 miles NNW of London').text == '35 miles NNW of London'
    assert read('T#005,199,000,255,073,123,01101001').text == '199, 000, 255, 073, 123; switches 01101001'
    at(read('$GPRMC,063909,A,3349.4302,N,11700.3721,W,43.022,89.3,291099,13.6,E*52'), 33.82384, -117.0062)
    assert read('$GPRMC,063909,A,3349.4302,N,11700.3721,W,43.022,89.3,291099,13.6,E*53') is None
    r = read('}WB4APR-14>APRS,RELAY*,WIDE:!4903.50N/07201.75W-Test')
    assert (r.sender, r.through) == ('WB4APR-14', 'W1AW')


@pytest.mark.parametrize('info', ('', 'hello', '!garbage', '!9903.50N/07201.75W-', '/092345z', ';SHORT*', ')no',
                                  ':WU2Z:short', '_1009', 'T#', '}W1AW>:!', '{Q1user', '!4903.5 5N/07201.75W-'))
def test_what_cannot_be_read_is_left_alone(info):
    assert read(info) is None


def test_no_body_can_raise_or_reach_the_screen_raw():
    rng = random.Random(4)
    seeds = ('!4903.50N/07201.75W_220/004g005t077', '`(_fn"Oj/]"4T}Hello', ';LEADER   *092345z4903.50N/07201.75W>',
             ':WU2Z     :Testing{003', '=/5L!!<*e7>7P[', 'T#005,199,000,255', '>IO91SX/- ^B7', '$GPGLL,2554.459,N,08020.187,W')
    for _ in range(4000):
        body = bytearray(rng.choice(seeds).encode())
        for _ in range(rng.randrange(1, 5)):
            body[rng.randrange(len(body))] = rng.randrange(256)
        r = aprs.read('W1AW', 'S32U6T', bytes(body))
        if r:
            assert aprs.words(r, HOME).isprintable()


def test_words_say_who_what_where_and_how_far():
    r = read('!4300.00N/08900.00W>090/020on the way')
    assert aprs.words(r, HOME) == 'car, 43.0000 N 89.0000 W, 21 miles E (104°), moving 23 mph E: on the way'
    assert aprs.words(read('!4300.  N/08900.00W-')) == 'house, 43.01 N 89.01 W to within 1 mile'


def test_a_frame_in_words_with_its_path():
    raw = bytearray(ui_frame('W9SSJ-9', 'APRS', b'!4300.00N/08900.00W-', ('N9ABC', 'WIDE1-1')))
    raw[20] |= 0x80
    one = heard.read(bytes(raw))
    assert one.sender == 'W9SSJ-9' and one.words().endswith('  via N9ABC*, WIDE1-1')
    assert one.facts()['aprs']['kind'] == 'position'
    plain = heard.read(ui_frame('W9SSJ', 'CQ', b'!not a report\x1b[2J'))
    assert plain.words() == 'to CQ: !not a report\\x1b[2J'


def test_a_digipeated_copy_is_known_for_one():
    repeats = heard.Repeats()
    first, copy = (ui_frame('W9SSJ', 'APRS', b'>hi', via) for via in ((), ('N9ABC',)))
    assert not repeats(first, 10) and repeats(copy, 14)
    assert not repeats(copy, 60)
    assert not repeats(first, 61)
