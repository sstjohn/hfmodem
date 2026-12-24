# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The PACTOR chat message lead: our own construction, and NC3Z's leads off the air."""
import base64
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile
from scipy.signal import resample_poly

from hfmodem.shrike import pchat_lead, rup, unproto
from hfmodem.shrike.pchat_unproto import check_char, envelope, parse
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


def p1_copy(type4):
    """The P1 type-3 envelope a type-4 one is the lead of: the same fields, the body in Base64."""
    _, sender, aux, body = parse(type4, 0, 0).fields[:4]
    inner = b'3|' + sender + b'|' + aux + b'|' + base64.b64encode(body)
    return b'<' + inner + b'|' + check_char(inner) + b'>'


@pytest.mark.parametrize('copy, lead', [
    # Each P1 copy as heard after its lead: 12-12 16:51Z and 12-19 17:42:54Z and 17:43:59Z.
    (b'<3|NC3Z|W9SSJ|PFNNUD4=|#>', SMP),
    (b'<3|NC3Z|KM6CQ|wqtSLTAxwrs=|0>', '<4|NC3Z|KM6CQ|«R-01»|p>'.encode()),
    (b'<3|NC3Z|KM6CQ|wqtSKzA5wrs=|p>', '<4|NC3Z|KM6CQ|«R+09»|z>'.encode()),
    (p1_copy(LONG), LONG),
    # The 12-12 broadcast lead, read from its last 139 symbols.
    (p1_copy('<4|NC3Z|ALL|KM6CQ»text|n>'.encode()), '<4|NC3Z|ALL|KM6CQ»text|n>'.encode()),
])
def test_a_message_or_broadcast_leads_with_its_own_fields_as_type_4(copy, lead):
    assert parse(copy, 0, 0).check_status == 'valid'
    assert pchat_lead.message_frame(copy) == pchat_lead.frame(lead)


@pytest.mark.parametrize('data', [
    envelope(1, 'N0CALL', '0A', 'EN52WX'), envelope(2, 'N0CALL'), SMP,
    b'<3|NC3Z|W9SSJ|PFNNUD4=|$>', envelope(3, 'NC3Z', 'W9SSJ', 'not base64'), b'<3|NC3Z|W9SSJ|PFNNUD4=|#>\r',
    envelope(3, 'N0CALL', 'ALL', base64.b64encode(bytes(67)).decode()),
])
def test_only_a_checked_type_3_that_fits_a_lead_has_one(data):
    assert pchat_lead.message_frame(data) is None


def test_a_lead_takes_the_smallest_form_that_holds_it():
    # `<4|N0CALL|ALL||c>` is 17 bytes around the body.
    sizes = [pchat_lead.message_frame(envelope(3, 'N0CALL', 'ALL', base64.b64encode(b'x' * n).decode()))
             for n in (23, 24, 65, 66)]
    assert [s and len(s) for s in sizes] == [44, 86, 86, None]


def heard(x, fs):
    """A message lead and each P1 field a receiver reads in `x`, both in seconds from its start."""
    obs, = pchat_lead.observe(x[:16 * fs], fs)
    collector = unproto.Collector()
    events = collector.push(np.r_[resample_poly(x, 48000 // fs, 1), np.zeros(4 * 48000)], 0) + collector.flush()
    fields = [e.observation for e in events if e.kind == 'observation']
    return obs, obs.end_sample / fs, [(f.first_sample / 48000, f.wire) for f in fields]


def test_nc3z_keys_the_lead_the_gap_then_each_field_of_the_copy_once_1212():
    """14120 kHz, 17:51:06Z: NC3Z's <SMP> to us, lead and P1 copy whole."""
    rate, pcm = wavfile.read(require_input(FIXTURES / 'nc3z-1212-smp-lead-and-copy.wav'))
    obs, end, fields = heard(resample_poly(pcm / 32768., 2, 1), 2 * rate)
    copy = b'<3|NC3Z|W9SSJ|PFNNUD4=|#>'
    assert obs.envelope == SMP and pchat_lead.frame(SMP, obs.raw[len(SMP):40]) == obs.raw
    assert [wire for _, wire in fields] == unproto.packets(copy)
    starts = np.array([at for at, _ in fields])
    assert starts[0] - end == pytest.approx(rup.GAP_S, abs=.06)
    assert np.diff(starts) == pytest.approx(unproto.PERIOD_S, abs=3e-3)
