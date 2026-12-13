# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import random
from types import SimpleNamespace

import pytest

from hfmodem.contact.hop_score import NO_RECEIVERS_SCALE, Evidence, choose, spotted, weight
from hfmodem.station.pskreporter import Sighting

NOW = 1_800_000_000.0
HOUR, DAY = 3600, 86400
CHANNELS = tuple(SimpleNamespace(id=i, band=b) for i, b in
                 (('vchat80', 80), ('pchat80', 80), ('vchat40', 40), ('pchat40', 40)))


def listened(channel, minutes=30, ago=0, receivers=True):
    start = NOW - ago - minutes * 60
    return [Evidence(start, channel, 'listen', seconds=minutes * 60),
            *([Evidence(NOW, channel, 'receivers')] if receivers else [])]


def everywhere(**kw):
    return [e for c in CHANNELS for e in listened(c.id, **kw)]


RECENT = {c.id: NOW - 600 for c in CHANNELS}


def rate(choice, channel):
    return next(r for r in choice.ratings if r.channel == channel)


def test_weights_rank_answer_inquiry_spot_heard():
    log = everywhere()
    log += [Evidence(NOW - 60, 'vchat80', 'answer'),
            Evidence(NOW - 60, 'pchat80', 'inquiry'),
            Evidence(NOW - 300, 'vchat40', 'beacon'), Evidence(NOW - 60, 'vchat40', 'spot', 'K1ABC'),
            Evidence(NOW - 60, 'pchat40', 'heard', 'W1AW')]
    choice = choose(CHANNELS, log, NOW, RECENT)
    scores = [rate(choice, c.id).score for c in CHANNELS]
    assert scores[0] / scores[3] == pytest.approx(8, rel=1e-9)
    assert scores[1] / scores[3] == pytest.approx(4, rel=1e-9)
    assert scores[2] == pytest.approx(2 * weight(60), rel=1e-9)
    assert scores[3] == pytest.approx(weight(60) / (6 * weight(900)), rel=1e-9)
    assert choice.channel == 'vchat40' and choice.reason == 'highest score'


def test_listening_events_are_per_five_minutes_listened():
    log = listened('vchat80', 10) + listened('pchat80', 60)
    log += [Evidence(NOW - 1, c, 'heard', 'W1AW') for c in ('vchat80', 'pchat80')]
    log += [Evidence(NOW - 1, 'pchat80', 'heard', p) for p in ('K1A', 'K1B', 'K1C', 'K1D', 'K1E')]
    choice = choose(CHANNELS[:2], log, NOW, RECENT)
    assert rate(choice, 'vchat80').score == pytest.approx(weight(1) / (2 * weight(300)), rel=1e-9)
    assert rate(choice, 'pchat80').score == pytest.approx(6 * weight(1) / (12 * weight(1800)), rel=1e-9)


def test_short_listening_never_inflates_past_one_unit():
    log = listened('vchat80', 1) + [Evidence(NOW - 1, 'vchat80', 'heard', 'W1AW')]
    assert rate(choose(CHANNELS[:1], log, NOW, RECENT), 'vchat80').score == pytest.approx(1, rel=1e-3)


def test_spots_are_per_beacon_sent_and_distinct_per_beacon():
    log = listened('vchat80')
    log += [Evidence(NOW - 1500 + 300 * n, 'vchat80', 'beacon') for n in range(4)]
    log += [Evidence(NOW - 1400, 'vchat80', 'spot', 'K1ABC'), Evidence(NOW - 1390, 'vchat80', 'spot', 'K1ABC'),
            Evidence(NOW - 1100, 'vchat80', 'spot', 'K1ABC'), Evidence(NOW - 1100, 'vchat80', 'spot', 'N0CALL')]
    score = rate(choose(CHANNELS[:1], log, NOW, RECENT), 'vchat80').score
    assert score == pytest.approx(2 * 3 / 4, rel=0.05)


def test_heard_counts_each_station_once_per_listening_span():
    log = listened('vchat80', 30, ago=0) + listened('vchat80', 30, ago=1800)
    log += [Evidence(NOW - 3000, 'vchat80', 'heard', 'W1AW'), Evidence(NOW - 2900, 'vchat80', 'heard', 'W1AW'),
            Evidence(NOW - 600, 'vchat80', 'heard', 'W1AW')]
    score = rate(choose(CHANNELS[:1], log, NOW, RECENT), 'vchat80').score
    assert score == pytest.approx(2 / 12, rel=0.25)
    log.append(Evidence(NOW - 500, 'vchat80', 'heard', 'W1AW'))
    assert rate(choose(CHANNELS[:1], log, NOW, RECENT), 'vchat80').score == pytest.approx(score, rel=0.01)


def test_recency_halves_every_two_hours():
    assert weight(0) == 1
    assert weight(2 * HOUR) == pytest.approx(0.5)
    assert weight(4 * HOUR) == pytest.approx(0.25)
    assert weight(-1) == 0


def test_same_utc_hour_on_previous_seven_days_adds_a_quarter():
    for days in range(1, 8):
        assert weight(days * DAY) == pytest.approx(0.25, abs=1e-3)
        assert weight(days * DAY + HOUR) == pytest.approx(0.25, abs=1e-3)
        assert weight(days * DAY - HOUR - 1) == pytest.approx(0, abs=1e-3)
    assert weight(8 * DAY) == pytest.approx(0, abs=1e-9)
    assert weight(12 * HOUR) == pytest.approx(2 ** -6)


def test_cold_start_knows_the_time_of_day():
    log = everywhere(ago=2 * DAY) + everywhere(ago=2 * DAY + 12 * HOUR)
    log += [Evidence(NOW - 2 * DAY - 600, 'pchat40', 'answer'),
            Evidence(NOW - 2 * DAY - 12 * HOUR - 600, 'vchat80', 'answer')]
    choice = choose(CHANNELS, log, NOW, RECENT)
    assert choice.channel == 'pchat40'
    assert rate(choice, 'pchat40').score == pytest.approx(8 / 6, rel=0.02)
    assert rate(choice, 'vchat80').score == pytest.approx(0, abs=1e-3)


def test_no_spot_receivers_means_no_spot_term_and_no_penalty():
    log = listened('vchat80') + listened('pchat80', receivers=False)
    log += [Evidence(NOW - 1, c, 'heard', 'W1AW') for c in ('vchat80', 'pchat80')]
    choice = choose(CHANNELS[:2], log, NOW, RECENT)
    assert rate(choice, 'pchat80').score == pytest.approx(rate(choice, 'vchat80').score * 15 / 13, rel=1e-9)
    assert 'no spot receivers' in rate(choice, 'pchat80').reason
    assert 'no spot receivers' not in rate(choice, 'vchat80').reason


def test_receivers_older_than_a_day_do_not_count():
    log = listened('vchat80', receivers=False) + [Evidence(NOW - DAY - 1, 'vchat80', 'receivers')]
    assert 'no spot receivers' in rate(choose(CHANNELS[:1], log, NOW, RECENT), 'vchat80').reason


def test_unscored_channel_is_explored_first():
    log = [e for e in everywhere() if e.channel != 'pchat40']
    log.append(Evidence(NOW - 1, 'vchat80', 'answer'))
    choice = choose(CHANNELS, log, NOW, RECENT)
    assert choice.channel == 'pchat40' and choice.reason == 'explore: unscored'
    assert rate(choice, 'pchat40').score is None and rate(choice, 'pchat40').reason.startswith('unscored')


def test_unvisited_in_the_last_hour_is_explored_oldest_first():
    log = everywhere() + [Evidence(NOW - 1, 'vchat80', 'answer')]
    visits = {**RECENT, 'pchat80': NOW - 2 * HOUR, 'vchat40': NOW - 3 * HOUR}
    assert choose(CHANNELS, log, NOW, visits).channel == 'vchat40'
    assert choose(CHANNELS, log, NOW, visits).reason == 'explore: here 180 min ago'
    visits = {**RECENT, 'pchat80': NOW - HOUR + 1}
    assert choose(CHANNELS, log, NOW, visits).channel == 'vchat80'
    del visits['pchat40']
    assert choose(CHANNELS, log, NOW, visits).reason == 'explore: never here'


def test_ties_go_least_recently_listened_then_current_band_then_command_order():
    log = everywhere()
    visits = {**RECENT, 'vchat40': NOW - 1200}
    choice = choose(CHANNELS, log, NOW, visits, current='pchat80')
    assert choice.channel == 'vchat40' and choice.reason == 'highest score; tie, least recently here'
    visits = {c.id: NOW - 600 for c in CHANNELS}
    choice = choose(CHANNELS[::-1], log, NOW, visits, current='vchat80')
    assert choice.channel == 'pchat80' and choice.reason == 'highest score; tie, current band'
    choice = choose(CHANNELS[::-1], log, NOW, visits, current='pchat40')
    assert choice.channel == 'pchat40' and choice.reason == 'highest score; tie, current band'
    choice = choose(CHANNELS, log, NOW, visits)
    assert choice.channel == 'vchat80' and choice.reason == 'highest score; tie, first named'


def test_exploration_ties_use_the_same_order():
    choice = choose(CHANNELS, [], NOW, {}, current='vchat40')
    assert choice.channel == 'vchat40' and choice.reason == 'explore: never here; tie, current band'
    choice = choose(CHANNELS, [], NOW, {})
    assert choice.channel == 'vchat80' and choice.reason == 'explore: never here; tie, first named'


def test_future_and_foreign_evidence_is_ignored():
    log = everywhere()
    base = choose(CHANNELS, log, NOW, RECENT)
    noisy = log + [Evidence(NOW + 60, 'pchat40', 'answer'), Evidence(NOW - 1, 'pchat20', 'answer')]
    assert choose(CHANNELS, noisy, NOW, RECENT) == base


def test_same_input_same_output_in_any_order():
    rng = random.Random(1211)
    kinds = ('answer', 'inquiry', 'spot', 'heard', 'beacon')
    log = everywhere(minutes=45) + everywhere(ago=DAY, minutes=60)
    log += [Evidence(NOW - rng.uniform(0, 2 * DAY), rng.choice(CHANNELS).id, rng.choice(kinds),
                     rng.choice(('W1AW', 'K1ABC', 'N0CALL'))) for _ in range(300)]
    first = choose(CHANNELS, log, NOW, RECENT, current='pchat80')
    for _ in range(5):
        rng.shuffle(log)
        assert choose(CHANNELS, log, NOW, RECENT, current='pchat80') == first


def test_status_reasons_name_each_term_and_the_last_visit():
    log = listened('vchat80') + [Evidence(NOW - 1, 'vchat80', 'answer'),
                                 Evidence(NOW - 1, 'vchat80', 'heard', 'W1AW'),
                                 Evidence(NOW - 900, 'vchat80', 'beacon'),
                                 Evidence(NOW - 800, 'vchat80', 'spot', 'K1ABC')]
    log += listened('pchat80')
    choice = choose(CHANNELS, log, NOW, {**RECENT, 'vchat40': NOW - 3720})
    reasons = {r.channel: r.reason for r in choice.ratings}
    assert [r.channel for r in choice.ratings] == [c.id for c in CHANNELS]
    assert reasons['vchat80'] == '3.49: answer 0.18/5 min, heard 0.18/5 min, spot 0.93/beacon; here 10 min ago'
    assert reasons['pchat80'] == '0.00: nothing heard; here 10 min ago'
    assert reasons['vchat40'] == 'unscored; here 62 min ago'
    assert choice.channel == 'vchat40' and choice.reason == 'explore: here 62 min ago'


def test_unknown_evidence_and_empty_hops_are_refused():
    with pytest.raises(ValueError):
        Evidence(NOW, 'vchat80', 'qso')
    with pytest.raises(ValueError):
        choose((), [], NOW, {})


def by_mode(mode, band):
    return {'VARAC': 'vchat', 'SAFECOM': 'pchat'}[mode] + str(band) if band in (80, 40) else None


def test_spotwatch_sightings_are_spot_and_receivers_evidence_on_their_channel():
    sightings = [Sighting(int(NOW) - 60, 'VARAC', 40, 'spot', 'K1ABC'),
                 Sighting(int(NOW), 'VARAC', 40, 'receivers'),
                 Sighting(int(NOW), 'SAFECOM', 20, 'receivers')]
    assert spotted(sightings, by_mode) == [Evidence(NOW - 60, 'vchat40', 'spot', 'K1ABC'),
                                           Evidence(NOW, 'vchat40', 'receivers')]


def test_a_mode_nobody_receives_on_a_band_scores_without_a_spot_term():
    log = [e for c in ('vchat40', 'pchat40') for e in listened(c, receivers=False)]
    log += [Evidence(NOW - 300, c, 'beacon') for c in ('vchat40', 'pchat40')]
    log += [Evidence(NOW - 60, c, 'heard', 'W1AW') for c in ('vchat40', 'pchat40')]
    log += spotted([Sighting(int(NOW) - 60, 'VARAC', 40, 'spot', 'K1ABC'),
                    Sighting(int(NOW), 'VARAC', 40, 'receivers')], by_mode)
    choice = choose(CHANNELS[2:], log, NOW, RECENT)
    heard = weight(60) / (6 * weight(900))
    assert rate(choice, 'vchat40').score == pytest.approx(2 * weight(60) + heard, rel=1e-9)
    assert rate(choice, 'pchat40').score == pytest.approx(NO_RECEIVERS_SCALE * heard, rel=1e-9)
    assert 'no spot receivers' in rate(choice, 'pchat40').reason
