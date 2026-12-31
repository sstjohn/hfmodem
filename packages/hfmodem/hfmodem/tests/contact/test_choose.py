# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import pytest

from hfmodem.contact import choose as choosing
from hfmodem.contact.choose import FAST, SLOW, STEADY, bits, choose
from hfmodem.tests.kahu.conftest import pexit_compiler as pexit_compiler

ALL = ('vara', 'pactor', 'ardop')


@pytest.mark.parametrize('snr_db, fading, mode', [
    (15, STEADY, 'pactor'), (15, SLOW, 'pactor'), (15, FAST, 'pactor'),
    (0, STEADY, 'vara'), (5, SLOW, 'vara'), (6, FAST, 'vara'),
    (0, SLOW, 'vara'), (-10, SLOW, 'vara'), (-4, FAST, 'vara')])
def test_the_shortest_turn_with_signal_to_spare(snr_db, fading, mode):
    assert choose(ALL, bits(ALL), snr_db, fading)[0] == mode


def test_only_a_modem_both_ends_have_is_chosen():
    assert choose(ALL, bits(['ardop']), 20, STEADY)[0] == 'ardop'
    assert choose(['vara'], bits(ALL), 20, STEADY)[0] == 'vara'
    assert choose(['vara'], bits(['ardop']), 20, STEADY) is None


def test_ardop_does_not_outrank_vara_in_conversation():
    for fading in (STEADY, SLOW, FAST):
        assert choose(['vara', 'ardop'], bits(ALL), 20, fading)[0] == 'vara'


def test_the_reason_is_given_in_one_line():
    assert choose(ALL, bits(ALL), 15, STEADY)[1] == '15 dB, steady: shortest turns'


def test_a_modem_wider_than_the_room_is_left_out(monkeypatch):
    broad = choosing.Modem(1 << 10, .5, dict.fromkeys(choosing.FADING, -20), width_hz=2300)
    monkeypatch.setitem(choosing.MODEMS, 'broad', broad)
    ours = [*choosing.MODEMS]
    assert [choosing.choose(ours, 0xFFFF, 10, 1, width)[0] for width in (0, 2300, 500)] == ['broad', 'broad', 'pactor']


def test_message_time_interpolates_within_one_fading_class():
    modem = choosing.Modem(1, 2, text_rate={
        STEADY: ((20, 40, 60, 80, 100), (40, 60, 80, 100, 120)),
        SLOW: ((10, 20, 30, 40, 50), (20, 30, 40, 50, 60)),
    })
    assert modem.seconds(9, 600, STEADY) == pytest.approx(600 / 70)
    assert modem.seconds(9, 1800, STEADY) == pytest.approx((600 / 70 + 3000 / 90) / 2)
    assert modem.seconds(-3, 100, STEADY) == pytest.approx(2 + (30 - 2) / 6)
    assert modem.seconds(25, 4000, 0) == pytest.approx(4000 / 60)
    assert modem.seconds(9, 0, FAST) == modem.turn_s


def test_incomplete_and_late_messages_count_at_the_time_limit(tools, monkeypatch, capsys):
    mark_campaign = pytest.importorskip('mark_campaign')

    def send(paths, data, patch, seed):
        assert len(data) == 600
        assert paths[0].rng.random() != paths[1].rng.random()
        return (20, 20, None, 300)[seed]

    monkeypatch.setattr(choosing, 'LENGTHS', (600,))
    monkeypatch.setattr(choosing, 'MARGINS', (0,))
    monkeypatch.setattr(mark_campaign, '_vara_text', send)
    mark_campaign.rates(4, 'vara')
    rows = capsys.readouterr().out.splitlines()[1:]
    assert len(rows) == 3
    for line in rows:
        mean_rate, median, slow, at_limit = line.split()[-4:]
        assert float(mean_rate) == pytest.approx(600 / 130, abs=.005)
        assert float(median) == pytest.approx(16.25)
        assert float(slow) == pytest.approx(2.5)
        assert int(at_limit) == 2


def test_fading_changes_the_choice_for_the_same_message():
    assert choose(ALL, bits(ALL), 12, STEADY, text=150)[0] == 'ardop'
    assert choose(ALL, bits(ALL), 12, FAST, text=150)[0] == 'pactor'
    assert choose(ALL, bits(ALL), 12, FAST, text=3000)[0] == 'ardop'


def test_unknown_fading_uses_the_slow_need_and_rate():
    both = bits(['vara', 'pactor'])
    assert choose(ALL, both, 9, STEADY, text=600)[0] == 'vara'
    assert choose(ALL, both, 9, SLOW, text=600)[0] == 'pactor'
    assert choose(ALL, both, 9, 0, text=600) == ('pactor', '9 dB, fading unknown: soonest done with the message')


def test_the_3000_byte_time_includes_the_whole_wait():
    vara = choosing.MODEMS['vara']
    assert vara.seconds(0, 3000, FAST) == pytest.approx(240)
    assert vara.seconds(12, 3000, STEADY) == pytest.approx(3000 / 52.23)


def test_sabir_is_advertised_in_the_probe_bitmap():
    assert bits(['sabir']) == 0x800
    assert choosing.names(0x801) == ['vara', 'sabir']
    assert choose(['vara', 'sabir'], 0x800, 10, SLOW, 500)[0] == 'sabir'
    assert choose(['sabir'], 0x800, 10, SLOW, 499) is None
    assert choose(['vara', 'sabir'], 0x801, 10, SLOW)[0] == 'vara'


def test_an_older_station_reads_the_modems_it_knows(monkeypatch):
    from hfmodem.sabir.arq import wire

    advertised = bits(['ardop', 'ion', 'ion'])
    assert advertised == 0x0204
    packed = wire.Probe(wire.ANSWER, 'W1AW', 'K6XYZ', advertised).pack()
    assert packed[14:16] == b'\x02\x04'
    monkeypatch.delitem(choosing.MODEMS, 'ion')
    heard = wire.Probe.unpack(packed)
    assert choosing.names(heard.modems) == ['ardop']
    assert choose(ALL, heard.modems, 10, STEADY)[0] == 'ardop'
    assert choose(ALL, 0x200, 10, STEADY) is None


@pytest.mark.parametrize('mode, bit, minimum', [
    ('mercury', 3, 500), ('data2g', 4, 500), ('aether', 5, 500), ('ion', 9, 2450)])
def test_shared_modes_have_turns_and_message_rates(mode, bit, minimum):
    modem = choosing.MODEMS[mode]
    assert bits([mode]) == 1 << bit
    assert choose([mode], bits(ALL), 20, SLOW) is None
    assert choose(ALL, modem.bit, 20, SLOW) is None
    assert choose([mode], modem.bit, 20, SLOW, minimum - 1) is None
    for fading in choosing.FADING:
        need = modem.need_db[fading]
        for size in (0, *choosing.LENGTHS):
            assert choose([*ALL, mode], modem.bit, need + 3, fading, minimum, size)[0] == mode
            assert all(modem.seconds(db, size, fading) > 0 for db in choosing.MARGINS)


def test_three_db_to_spare_before_turn_length_decides():
    pair = ('pactor', 'aether')
    both = bits(pair)
    assert choose(pair, both, 3, STEADY)[0] == 'pactor'
    assert choose(pair, both, 2, STEADY)[0] == 'aether'
    assert choose(pair, both, -30, STEADY)[0] == 'aether'


@pytest.mark.parametrize('mode', ['mercury', 'data2g', 'aether', 'ion', 'ohf2800', 'modem73'])
def test_probe_measurement_reads_a_clear_frame_and_delivers_a_line(mode, tools, tmp_path, monkeypatch, request):
    if mode == 'ion':
        request.getfixturevalue('pexit_compiler')
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    campaign = pytest.importorskip('probe_modes')
    from mark_campaign import _Path, through

    rate = 48000 if mode in ('ion', 'ohf2800', 'modem73') else 8000
    samples, read = campaign.robust(mode)
    assert read(through(samples, rate, 24, 'awgn', 0))
    paths = [_Path('awgn', 24, rate, seed) for seed in (1, 2)]
    elapsed = getattr(campaign, mode)(paths, b'How is the signal at your end?', monkeypatch, 1)
    assert 0 < elapsed < 240
