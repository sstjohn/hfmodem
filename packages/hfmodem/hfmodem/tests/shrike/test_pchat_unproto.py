# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import base64
import json
from pathlib import Path

import pytest
from scipy.io import wavfile

from hfmodem.core.beacon_services import status_letter
from hfmodem.shrike import p1rx, pchat_unproto as sc, unproto
from hfmodem.tests import evidence
from hfmodem.tests.shrike.test_unproto_stream import observation

N1ZZZ = b'<1|N1ZZZ|0I|FN21BG|l>'
CQ = b'<2|KJ5XF-12|||k>'
BODY = b'Not many folks on 20 mtr right now. Back ltr. KJ5XF'
BROADCAST = b'<3|KJ5XF|ALL|' + base64.b64encode(BODY) + b'|#>'
FIXTURES = Path(__file__).parent / 'fixtures' / 'unproto-1203'


#: Every distinct envelope body heard so far.
HEARD = [
    "<1|DB0BES|0C|JO62TF|L>", "<1|KJ5XF|0A|EM00WA|O>", "<1|KM6CQ|1O|DM09CH|S>",
    "<1|N1ZZZ|0I|FN21BG|l>", "<1|NC3Z|1K|FM15QD|'>", "<1|OE1EKG|0E|JN88DE|T>", "<1|OE3FQU|0O|JN78LD|->",
    "<1|OE8RGL|0A|JN66XN|'>", "<1|OK2ZAW|0K|JO80CF|V>", "<1|VY2XU|||)>", "<1|WB2YZX|0A|FN20VN|V>",
    "<2|KJ5XF-12|||k>", "<2|N7FUL-2|||n>", "<2|WB2YZX-1|||=>",
    "<3|KJ5XF|ALL|Tm90IG1hbnkgZm9sa3Mgb24gMjAgbXRyIHJpZ2h0IG5vdy4gQmFjayBsdHIuIEtKNVhG|#>",
    "<3|WB2YZX|ALL|dGhhbmtzIGZvciB0cnlpbmcgQWxhbi4=|Q>",
]


def test_crc8_is_smbus():
    assert sc.crc8(b'123456789') == 0xF4
    assert len(sc.CHECK_ALPHABET) == 91 and not set(b'<>|') & set(sc.CHECK_ALPHABET)


@pytest.mark.parametrize('body', HEARD)
def test_every_heard_body_checks_valid_and_rebuilds(body):
    message, = parse(body.encode())
    assert message.check_status == 'valid' and 'check ✓' in message.render()
    assert sc.envelope(*body[1:-1].split('|')[:4]) == body.encode()


def test_a_wrong_check_character_is_invalid():
    message, = parse(b'<1|NC3Z|1K|FM15QD|(>')
    assert message.check_status == 'invalid' and 'check ✗' in message.render()


def test_the_builder_makes_beacons_cqs_and_broadcasts():
    assert sc.envelope(1, 'OE8RGL', '0A', 'JN66XN') == b"<1|OE8RGL|0A|JN66XN|'>"
    assert sc.envelope(2, 'WB2YZX-1') == b'<2|WB2YZX-1|||=>'
    data = base64.b64encode(b'thanks for trying Alan.').decode()
    assert sc.envelope(3, 'WB2YZX', 'ALL', data) == b'<3|WB2YZX|ALL|dGhhbmtzIGZvciB0cnlpbmcgQWxhbi4=|Q>'


@pytest.mark.parametrize('fields', [(1, 'N0CALL|X'), (1, 'N0CALL', '<'), (1, 'N0CALL', '', 'JN66XN\r'), (1, 'N0CALLé')])
def test_the_builder_refuses_fields_it_cannot_frame(fields):
    with pytest.raises(ValueError, match='printable ASCII'):
        sc.envelope(*fields)


@pytest.mark.parametrize('raw,rank,services', [('0I', 0, 'VMail BBS'), ('1K', 1, 'VMail email BBS'), ('0A', 0, 'VMail')])
def test_beacon_services_keep_raw(raw, rank, services):
    tag = sc.beacon_tag(raw)
    assert (tag.raw, tag.rank, tag.status_letter, tag.services) == (raw, rank, raw[1], services)
    message, = parse(f'<1|N1ZZZ|{raw}|FN21BG|l>'.encode())
    assert f'services {services}' in message.render()
    assert raw in message.render()


@pytest.mark.parametrize('heard,announced', [(b"<1|NC3Z|1K|FM15QD|'>", 'VEBC'), (N1ZZZ, 'VB')])
def test_a_stock_beacon_letter_is_the_stations_own_services(heard, announced):
    message, = parse(heard)
    assert message.tag.status_letter == status_letter(announced)


@pytest.mark.parametrize('offered,aux,services', [('V', '0A', 'VMail'), ('VEB', '0K', 'VMail email BBS'),
                                                  ('B', '0H', 'BBS')])
def test_our_pchat_beacon_letter_reads_back_as_the_services_offered(offered, aux, services):
    assert '0' + status_letter(offered) == aux
    assert sc.beacon_tag(aux).services == services


@pytest.mark.parametrize('raw', ['', 'ALL', '1Q', '10I', '0@'])
def test_unknown_beacon_metadata_stays_opaque(raw):
    assert sc.beacon_tag(raw) is None


def parse(data, **kw):
    return sc.Parser().feed(data, 1, **kw)


@pytest.mark.parametrize('raw', [N1ZZZ, CQ, BROADCAST, b'<1|VY2XU|||)>', b'<99||opaque||?>'])
def test_exact_envelope_at_every_seam(raw):
    for split in range(len(raw)+1):
        parser = sc.Parser()
        result = parser.feed(raw[:split], 1) + parser.feed(raw[split:], 2)
        assert len(result) == 1
        envelope = result[0]
        assert isinstance(envelope, sc.Envelope)
        assert envelope.raw == raw
        assert envelope.fields == tuple(raw[1:-1].split(b'|'))
        assert envelope.check_status == ('invalid' if raw.startswith(b'<99') else 'valid')


def test_observed_types_keep_raw_and_tentative_interpretation():
    beacon, cq, broadcast = parse(N1ZZZ+CQ+BROADCAST)
    assert beacon.locator == 'FN21BG'
    assert beacon.fields[2] == b'0I'
    assert cq.sender == b'KJ5XF-12' and cq.cq_slot == (b'KJ5XF', 12)
    assert cq.fields[2:4] == (b'', b'')
    assert broadcast.body == BODY
    assert b'ALL' == broadcast.fields[2]
    assert 'check ✓' in broadcast.render()
    assert 'possible slot 12' in cq.render()
    wb, = parse(b'<2|WB2YZX-1|||=>')
    assert wb.cq_slot == (b'WB2YZX', 1)


@pytest.mark.parametrize('raw', [b'<1|x|a|ZZ00ZZ|!>', b'<1|x|a||!>', b'<1|x|a|FN21B|!>'])
def test_invalid_or_empty_locators_are_not_invented(raw):
    assert parse(raw)[0].locator is None


@pytest.mark.parametrize('body', [b'!', b'YWJ', b'YW Jj', b'YWJj\n', b'YW=J'])
def test_invalid_base64_stays_raw_without_padding_repair(body):
    message, = parse(b'<3|X|ALL|'+body+b'|?>')
    assert message.body is None
    assert message.fields[3] == body
    assert 'invalid Base64' in message.render()


@pytest.mark.parametrize('raw, data, check', [
    (b'<1|X|||>', b'', 'missing'), (b'<1|X||GRID>', b'GRID', 'missing'), (b'<1|X|||xx>', b'', 'invalid'),
    (b'<1|X|||\x01>', b'', 'invalid'), (b'<1|X||||?>', b'|', 'invalid')])
def test_unchecked_and_odd_envelopes_are_kept_and_marked(raw, data, check):
    envelope, = parse(raw)
    assert isinstance(envelope, sc.Envelope) and envelope.raw == raw
    assert envelope.fields[3] == data and envelope.check_status == check
    assert envelope.render().endswith({'missing': 'check missing', 'invalid': 'check ✗'}[check])


def test_too_few_fields_remain_a_fragment():
    fragment, = parse(b'<1|X|>')
    assert isinstance(fragment, sc.Fragment) and fragment.raw == b'<1|X|>'


def test_fresh_opener_gap_overflow_and_deadline_preserve_completed_messages():
    p = sc.Parser(max_bytes=25)
    events = p.feed(N1ZZZ+b'<1|oops<2|X|||?>', 1)
    assert [type(e) for e in events] == [sc.Envelope, sc.Fragment, sc.Envelope]
    assert events[1].reason == 'fresh opener'
    assert p.feed(b'<1|X', 2) == []
    fragment, = p.gap('source loss', 3)
    assert fragment.raw == b'<1|X'
    fragment, = p.feed(b'<'+b'a'*25, 4)
    assert len(fragment.raw) == 25 and fragment.reason == 'overflow'
    p.gap('discard orphan')
    assert p.feed(b'<1|', 10) == []
    assert p.advance(39.99) == []
    assert p.advance(40)[0].reason == 'expiry'
    assert parse(N1ZZZ)[0].raw == N1ZZZ


def test_source_change_and_orphan_suffix_are_inspectable():
    p = sc.Parser()
    assert p.feed(b'<1|X', 1, source='one') == []
    events = p.feed(b'|||)>', 2, source='two')
    assert [(e.raw, e.reason) for e in events] == [(b'<1|X', 'source/epoch'), (b'|||)>', 'orphan')]


def test_controls_are_safe_and_body_utf8_is_conditional():
    assert sc.safe_text(b'A\x1b\r\n\x81') == 'A\\x1b\\x0d\\x0aü'
    assert sc.safe_text('héllo'.encode(), broadcast=True) == 'héllo'
    assert sc.safe_text(b'\x81\x00', broadcast=True) == 'ü\\x00'
    message, = parse(b'<3|X|ALL|'+base64.b64encode(b'<AWQ>\x1b')+b'|!>')
    assert '<AWQ>\\x1b' in message.render()


def test_station_updates_empty_fields_occurrences_boundedness_and_age():
    stations = sc.StationList(2)
    p = sc.Parser()
    m, = p.feed(N1ZZZ, 1, source='one', frequency_hz=14120000)
    first = stations.heard(m)
    assert first.first_heard == first.last_heard == 1
    assert first.locator == 'FN21BG'
    m, = p.feed(N1ZZZ, 301, source='two', frequency_hz=14121000)
    second = stations.heard(m)
    assert (second.first_heard, second.last_heard, second.occurrences) == (1, 301, 2)
    assert (second.source, second.frequency_hz, second.age(311)) == ('two', 14121000, 10)
    m, = p.feed(b'<1|N1ZZZ|||?>', 302)
    last = stations.heard(m)
    assert last.locator is None and last.raw_metadata == (b'', b'')
    assert last.check_status == 'invalid'
    stations.heard(parse(CQ)[0])
    assert stations.entries[b'KJ5XF-12'].tentative_slot == 12
    stations.heard(parse(b'<9|OTHER|||!>')[0])
    assert list(stations.entries) == [b'KJ5XF-12', b'OTHER']


def test_blank_rup_locator_clears_previous_station_locator():
    from hfmodem.shrike import rup
    stations = sc.StationList()
    p1, = parse(b'<1|0Z0ZZ|0I|KM72JA|?>')
    stations.heard(p1)
    raw = bytes.fromhex('0b6399d18c786d1c8209d502')
    obs = rup.Observation(raw, rup.decode_fields(raw), 24000, 188480,
                          0., -3., 'recording')
    station = stations.heard_rup(obs, 12000)
    assert station.advertised_call == b'0Z0ZZ'
    assert station.locator is None
    assert station.raw_metadata == (b'0A', b'')
    assert station.check_status == 'CRC valid' and station.occurrences == 2
    assert station.p1_beacon == p1 and station.rup_beacon == obs


def deliver(events):
    p = sc.Parser()
    out = []
    for e in events:
        if e.kind == 'gap':
            out.extend(p.gap(e.reason, e.sample/p1rx.FS))
        elif e.kind == 'text':
            out.extend(p.feed(e.data, e.sample/p1rx.FS, source=e.source))
    out.extend(p.gap('eof'))
    return out


@pytest.mark.parametrize('skip', [dict(mode=3), dict(qrt=True)])
def test_skipped_wire_cannot_join_an_envelope(skip):
    c = unproto.Collector(source='test')
    events = c.accept_observation(observation(b'<1|X'))
    events += c.accept_observation(observation(b'ignored', 1, 1, **skip))
    events += c.accept_observation(observation(b'|||?>', 2, 2))
    assert not any(isinstance(e, sc.Envelope) for e in deliver(events))


def test_fixture_messages_losses_and_explicit_offline_union():
    if not evidence.private_source_tree(evidence.TREE, evidence.RECORD):
        evidence.require_input(FIXTURES / 'manifest.json')
    rows = json.loads((FIXTURES/'manifest.json').read_text())['fixtures']
    all_observations = []
    decoded = {}
    for row in rows:
        fs, pcm = wavfile.read(FIXTURES/row['file'])
        c = unproto.Collector(source=row['file'], fs=fs)
        events = c.push(pcm.astype(float)/32768, 0) + c.flush()
        # Event sample clocks are converted only for this shared parser helper.
        from dataclasses import replace
        result = deliver([replace(e, sample=round(e.sample*p1rx.FS/fs)) for e in events])
        decoded[row['file']] = result
        if row['file'].startswith('broadcast'):
            assert not any(isinstance(e, sc.Envelope) for e in result)
            all_observations.extend(e.observation for e in events if e.kind == 'observation')
    assert [e.raw for e in decoded['n1zzz-k9dxi.wav'] if isinstance(e, sc.Envelope)] == [N1ZZZ]
    for receiver in ['k9dxi', 'lodi']:
        assert [e.raw for e in decoded[f'vy2xu-{receiver}.wav'] if isinstance(e, sc.Envelope)] == [b'<1|VY2XU|||)>']
        assert [e.raw for e in decoded[f'kj5xf-cq-{receiver}.wav'] if isinstance(e, sc.Envelope)] == [CQ]
    assert [e.raw for e in decoded['wb2yzx-cq-k9dxi.wav'] if isinstance(e, sc.Envelope)] == [b'<2|WB2YZX-1|||=>']
    nc = decoded['nc3z-suffix-k9dxi.wav']
    assert [(type(e), e.raw) for e in nc] == [(sc.Envelope, b"<1|NC3Z|1K|FM15QD|'>"), (sc.Fragment, b'|||)>')]
    assert not any(isinstance(e, sc.Envelope) for e in decoded['announcement-k9dxi.wav'])
    assert decoded['precursor-k9dxi.wav'] == decoded['quiet-k9dxi.wav'] == []
    # Explicit offline union: align these simultaneous cuts, collapse RF copies
    # from either receiver, then feed ONE collector. Never a live source policy.
    c = unproto.Collector(source='offline-union', fs=12000)
    events = []
    unique = []
    for o in sorted(all_observations, key=lambda o: o.first_sample):
        if any(abs(o.first_sample-old.first_sample) < 12000
               and (o.status, o.field) == (old.status, old.field) for old in unique[-8:]):
            continue
        unique.append(o)
        events += c.accept_observation(replace(o, source='offline-union'))
    messages = deliver([replace(e, sample=round(e.sample*p1rx.FS/12000)) for e in events])
    envelope, = [e for e in messages if isinstance(e, sc.Envelope)]
    assert envelope.raw == BROADCAST and envelope.body == BODY


def test_epoch_boundaries_and_station_ages_use_the_right_sample_clock():
    p = sc.Parser()
    p.feed(b'<1|N1', 100, source='one', epoch=1)
    fragment, message = p.feed(N1ZZZ, 1, source='one', epoch=2)
    assert fragment.reason == 'source/epoch' and fragment.epoch == 1
    assert message.epoch == 2
    station = sc.StationList().heard(message)
    assert station.age(10, 2) == 9
    assert station.age(10, 3) is None


def test_default_four_kibibyte_envelope_bound_is_enforced():
    parser = sc.Parser()
    fragments = parser.feed(b'<' + b'x'*4096, 1)
    assert len(fragments) == 1
    assert fragments[0].reason == 'overflow' and len(fragments[0].raw) == 4096
    assert len(parser._buf) == 0
    assert parser.feed(N1ZZZ, 2)[0].raw == N1ZZZ
