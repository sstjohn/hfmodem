# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The PACTOR chat message lead: our own construction, and NC3Z's <SMP> lead off the air."""
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile
from scipy.signal import resample_poly

from hfmodem.shrike import pchat_lead, rup
from hfmodem.shrike.pchat_unproto import check_char, parse
from hfmodem.tests.evidence import require_input

FIXTURES = Path(__file__).parent / 'fixtures'
SMP = b'<4|NC3Z|W9SSJ|<SMP>|S>'
LONG = '<4|NC3Z|KM6CQ|Try 1 more thing. Send this:    «CB» Test«SR»|Q>'.encode()


def audio(raw, *, offset=0., timing=5000, noise=0., seed=3):
    z = pchat_lead.baseband(raw, 12000)
    t = np.arange(len(z)) / 12000
    x = np.pad(np.real(z * np.exp(2j * np.pi * (1500 + offset) * t)), (timing, 6000))
    return x + np.random.default_rng(seed).normal(0, noise, len(x))


def test_the_check_covers_the_raw_body():
    assert check_char(b'4|NC3Z|W9SSJ|<SMP>') == b'S'
    envelope = parse(SMP, 0, 0)
    assert (envelope.check_status, envelope.body, envelope.sender) == ('valid', b'<SMP>', b'NC3Z')


def test_the_envelope_picks_the_smallest_form_that_holds_it():
    assert [len(pchat_lead.frame(e)) for e in (SMP, LONG)] == [44, 86]
    assert [round(f.seconds, 2) for f in pchat_lead.FORMS] == [10.25, 10.04]
    with pytest.raises(ValueError):
        pchat_lead.frame(LONG + bytes(17))


@pytest.mark.parametrize('envelope', [SMP, LONG])
@pytest.mark.parametrize('offset, noise', [(0., 0.), (37., .5), (-61., 1.)])
def test_a_lead_reads_back_through_carrier_offset_and_noise(envelope, offset, noise):
    raw = pchat_lead.frame(envelope, b'leftover buffer')
    obs, = pchat_lead.observe(audio(raw, offset=offset, noise=noise), first_sample=7)
    assert (obs.raw, obs.envelope) == (raw, envelope)
    # A chirp's matched peak moves a chip per 75 Hz of carrier offset.
    assert abs(obs.first_sample - 7 - 5000) <= 12000 / 1800
    form, = (f for f in pchat_lead.FORMS if f.rows == len(raw))
    assert obs.end_sample - obs.first_sample == round(form.seconds * 12000)


def test_a_lead_rides_a_step_in_time_from_air_the_card_lost():
    x = audio(pchat_lead.frame(LONG), noise=.3)
    x = np.r_[x[:5000 + 3 * 12000], x[5000 + 3 * 12000 + 32:]]
    obs, = pchat_lead.observe(x)
    assert obs.envelope == LONG


def test_a_corrupt_frame_or_noise_reads_nothing():
    raw = bytearray(pchat_lead.frame(SMP))
    raw[-1] ^= 1
    assert pchat_lead.observe(audio(bytes(raw))) == []
    assert pchat_lead.observe(np.random.default_rng(5).normal(size=16 * 12000)) == []


def test_a_length_past_the_envelope_field_names_no_envelope():
    raw = bytearray(pchat_lead.frame(SMP))
    raw[-4] = 41
    obs = pchat_lead.Observation(bytes(raw), 0, 1, 0.)
    assert obs.envelope is None


def test_the_rup_collector_reads_leads_across_its_windows_once():
    x = np.r_[np.zeros(5 * 12000), audio(pchat_lead.frame(SMP)), np.zeros(5 * 12000)]
    collector, out = rup.Collector(observe=pchat_lead.observe), []
    for i in range(0, len(x), 4096):
        out += collector.push(x[i:i + 4096], 100 + i)
    out += collector.flush()
    assert [o.envelope for o in out] == [SMP]


def test_nc3z_smp_lead_after_our_beacon_1219():
    """14120 kHz, 16:34:49Z: NC3Z's VMail notice to us, the lead of its faded P1 type 3."""
    rate, pcm = wavfile.read(require_input(FIXTURES / 'nc3z-1219-smp-lead.wav'))
    obs, = pchat_lead.observe(pcm / 32768., rate)
    assert obs.envelope == SMP
    assert abs(obs.first_sample - .25 * rate) < .01 * rate
    # The padding is the sender's buffer; re-encoded with it, the frame is the one heard.
    assert pchat_lead.frame(SMP, obs.raw[len(SMP):40]) == obs.raw


@pytest.mark.parametrize('name, envelope, at', [
    # 17:42:54Z, DBPSK: an overflow 5 s in moved the rest of it 2.7 ms earlier.
    ('nc3z-1219-lead-dbpsk-overflow', '<4|NC3Z|KM6CQ|«R-01»|p>'.encode(), .25),
    # 17:43:59Z, DQPSK, and an overflow 2.7 s in.
    ('nc3z-1219-lead-dqpsk', LONG, .25),
])
def test_nc3z_leads_to_km6cq_1219(name, envelope, at):
    """14120 kHz, the leads the station console missed; 6 kHz crops, read at 12 kHz."""
    rate, pcm = wavfile.read(require_input(FIXTURES / f'{name}.wav'))
    obs, = pchat_lead.observe(resample_poly(pcm / 32768., 2, 1), 2 * rate)
    assert obs.envelope == envelope
    assert abs(obs.first_sample - at * 2 * rate) < .01 * 2 * rate
    assert pchat_lead.frame(envelope, obs.raw[len(envelope):-4]) == obs.raw
