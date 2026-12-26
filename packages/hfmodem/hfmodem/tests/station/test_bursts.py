# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Bursts are bracketed by their energy, on the card's own clock."""
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import pytest

from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.wav import read_pcm
from hfmodem.station.bursts import BurstMeter, Bursts, Tap
from hfmodem.tests.evidence import require_input

CHUNK = 4800


def audio(seconds, *bursts, hz=1500):
    """Noise with a tone of amplitude `level` from `start` for `length` seconds."""
    rng = np.random.default_rng(7)
    samples = rng.normal(0, .01, round(seconds * CARD_RATE_HZ)).astype(np.float32)
    for start, length, level in bursts:
        at = np.arange(round(start * CARD_RATE_HZ), round((start + length) * CARD_RATE_HZ))
        samples[at] += (level * np.sin(2 * np.pi * hz * at / CARD_RATE_HZ)).astype(np.float32)
    return samples


def metered(samples, keyed=lambda at: False):
    bursts = Bursts(SimpleNamespace(sample_now=lambda: 0))
    meter = BurstMeter(bursts)
    for at in range(0, len(samples), CHUNK):
        meter.push(at, samples[at:at + CHUNK], keyed(at))
    zero = time.time()
    return [(kind, at - zero, fields) for kind, at, fields in bursts.take()]


def test_a_burst_is_timed_where_it_was_on_the_air():
    rise, heard = metered(audio(8, (3, 1.3, .1)))
    assert (rise[0], heard[0]) == ('rise', 'heard')
    assert rise[1] == pytest.approx(3, abs=.15) and heard[1] == pytest.approx(3, abs=.15)
    assert heard[2]['seconds'] == pytest.approx(1.3, abs=.2)
    assert heard[2]['db'] > 15


def test_two_bursts_with_a_turnaround_between_them_are_two():
    heard = [report for report in metered(audio(10, (3, 1, .1), (4.6, 1, .1))) if report[0] == 'heard']
    assert [round(at, 1) for _, at, _ in heard] == [pytest.approx(3, abs=.15), pytest.approx(4.6, abs=.15)]


def test_noise_and_a_tone_outside_the_passband_are_no_burst():
    assert metered(audio(20)) == []
    assert metered(audio(8, (3, 1, .1), hz=2500)) == []


def test_our_own_transmission_is_not_heard():
    keyed = lambda at: 3 * CARD_RATE_HZ <= at < 4.5 * CARD_RATE_HZ
    assert metered(audio(8, (3, 1.5, .5)), keyed) == []


def test_a_station_that_fills_the_channel_does_not_become_the_noise():
    # PACTOR's cycle as the answering end hears it: 1 s of packet, then our own answer.
    cycles = [4 + 1.25 * n for n in range(60)]
    keyed = lambda at: at >= 4 * CARD_RATE_HZ and (at / CARD_RATE_HZ - 4) % 1.25 >= 1.04
    heard = [at for at, _ in spans(metered(audio(80, *((start, 1, .1) for start in cycles)), keyed))]
    # A packet begins under the last of our own echo.
    assert heard == [pytest.approx(start, abs=.2) for start in cycles]


def test_noise_that_rises_is_the_noise_after_half_a_minute():
    samples = audio(60)
    samples[10 * CARD_RATE_HZ:] *= 4
    (at, end), = spans(metered(samples))
    assert at == pytest.approx(10, abs=.15) and end == pytest.approx(at + 30, abs=.5)


TESTS = Path(__file__).parents[1]


def recorded(name):
    params, pcm = read_pcm(require_input(TESTS / name))
    assert (params.framerate, params.nchannels) == (CARD_RATE_HZ, 1)
    return np.frombuffer(pcm, '<i2').astype(np.float32) / 32768


def spans(reports):
    return [(at, at + fields['seconds']) for kind, at, fields in reports if kind == 'heard']


def test_the_two_polls_of_a_vara_station_are_two_bursts():
    ends = [end for _, end in spans(metered(recorded('kestrel/fixtures/w0trm-setup-poll-1108/polls.wav')))]
    for poll in (3.4, 6.4):
        assert [end for end in ends if end == pytest.approx(poll, abs=.35)], ends
    assert len(ends) <= 4


def test_the_acknowledgements_between_our_keyings_are_each_one_burst():
    """KE8LVA's DATAACK followed our second to fifth ConAck, too weak in part to be read."""
    facts = json.loads((TESTS / 'besra/fixtures/offair_ke8lva_unread_acks.json').read_text())
    stored = recorded('besra/fixtures/offair_ke8lva_unread_acks.flac').reshape(-1, facts['block'])
    ours = [(a, b) for a, b in facts['keyed_blocks']]
    keyed = {block for a, b in ours for block in range(a, b)}
    whole = np.zeros((facts['blocks'], facts['block']), np.float32)
    whole[[n for n in range(facts['blocks']) if n not in keyed]] = stored
    heard = spans(metered(whole.ravel(), lambda at: at // facts['block'] in keyed))
    block_s = facts['block'] / CARD_RATE_HZ
    for (_, ended), (begins, _) in zip(ours[1:], [*ours[2:], (facts['blocks'], None)]):
        between = [(a, b) for a, b in heard if ended * block_s <= a and b <= begins * block_s + .1]
        assert len(between) == 1, (ended * block_s, heard)


def test_a_gateways_break_between_our_idles_is_heard():
    facts = json.loads((TESTS / 'besra/fixtures/offair_w6ids_1216.json').read_text())
    zero, _ = facts['break_clip']
    ours = [(a - zero, b - zero) for a, b in facts['muted_intervals']]
    keyed = lambda at: any(a <= at / CARD_RATE_HZ < b for a, b in ours)
    heard = spans(metered(recorded('besra/fixtures/offair_w6ids_1216_break.flac'), keyed))
    begins, ends = facts['break_header_s'] - zero, facts['break_end_s'] - zero
    assert [1 for a, b in heard if a <= ends and b >= begins], heard
    assert not [1 for a, b in heard for on, off in ours if a > on and b < off]


def test_a_report_carries_the_time_of_its_sample_and_the_queue_is_bounded():
    now = SimpleNamespace(sample_now=lambda: 10 * CARD_RATE_HZ)
    bursts = Bursts(now)
    bursts.put('read', sample=4 * CARD_RATE_HZ, said='idle')
    (kind, at, fields), = bursts.take()
    assert (kind, fields) == ('read', {'said': 'idle'}) and at == pytest.approx(time.time() - 6, abs=1)
    for _ in range(5000):
        bursts.put('rise')
    assert len(list(bursts.take())) == 1024


def test_a_tap_leaves_the_measuring_to_the_reader():
    tap = Tap(lambda: False)
    bursts = Bursts(tap=tap)
    samples = audio(8, (3, 1.3, .1))
    for at in range(0, len(samples), CHUNK):
        tap(samples[at:at + CHUNK])
    assert not bursts._reports
    reports = list(bursts.take())
    assert [kind for kind, *_ in reports] == ['rise', 'heard']
    assert reports[1][1] == pytest.approx(time.time() - 5, abs=1)


def test_a_modem_that_keys_for_itself_reports_the_same_bursts():
    bursts = Bursts()
    about = dict(packet_kind='data', over_id=2, identification=False)
    bursts.diagnostic('tx_end', dict(about, outcome='refused'))
    bursts.diagnostic('tx_start', about)
    bursts.diagnostic('tx_end', dict(about, outcome='unconfirmed'))
    bursts.diagnostic('rx_protocol', dict(text='over-continue from N1TEST'))
    key, unkey, read = bursts.take()
    assert (key[0], unkey[0], read[0]) == ('key', 'unkey', 'read')
    assert unkey[2]['note'] == 'key not confirmed' and unkey[2]['protocol'] == 'vara'
    assert read[2]['said'] == 'rx over-continue from N1TEST'
