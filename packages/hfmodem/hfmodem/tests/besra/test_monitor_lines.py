# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A contact as a third station hears it, both sides in one recording, against what was sent."""
import numpy as np
import pytest

from hfmodem.besra import crc
from hfmodem.besra.phy import modulator as M
from hfmodem.core.resample import to_card
from hfmodem.monitor.ardop import read

from .burst_link import PAIR, TEXT, burst_link

CALLER, TARGET = PAIR
SESSION = crc.session_id(*PAIR)
CONREQ, CONACK, ACK, DATA_E, DATA_O, BREAK, DISC, END = 0x31, 0x3A, 0xF0, 0x4A, 0x4B, 0x23, 0x29, 0x2C
LEADER = 2880
CONTACT = [
    (CALLER, CONREQ, {}), (TARGET, CONACK, dict(payload=bytes([24] * 3))),
    (CALLER, CONACK, dict(payload=bytes([24] * 3))), (TARGET, ACK, {}),
    (CALLER, DATA_E, dict(payload=b'good evening')), (TARGET, ACK, {}),
    (CALLER, DATA_O, dict(payload=b'and more')), (TARGET, BREAK, {}), (CALLER, ACK, {}),
    (TARGET, DATA_E, dict(payload=b'hello')), (CALLER, ACK, {}),
    (TARGET, DISC, {}), (CALLER, END, {}),
]


def frame(kind, **what):
    if kind == CONREQ:
        return M.render_frame(kind, caller=CALLER, target=TARGET, session_id=0xFF)
    return M.render_frame(kind, session_id=SESSION, **what)


def contact(steps=CONTACT, gap=.4, tuned=(0., 0.), noise=0.):
    """48 kHz s16, and (start of the leader, sender, type, payload) of each transmission."""
    parts, sent = [np.zeros(12000)], []
    for sender, kind, what in steps:
        audio = np.asarray(frame(kind, **what), dtype=float)
        if hz := tuned[sender == TARGET]:
            audio = shifted(audio, hz)
        sent.append((sum(map(len, parts)), sender, kind, what.get('payload', b'')))
        parts += [audio, np.zeros(int(gap * 12000))]
    return card(np.concatenate([*parts, np.zeros(12000)]), noise), sent


def shifted(audio, hz):
    from hfmodem.besra.burst.demod import analytic
    return (analytic(audio) * np.exp(2j * np.pi * hz * np.arange(len(audio)) / 12000)).real


def card(audio, noise=0.):
    x = np.concatenate([to_card(np.clip(audio * .5, -32768, 32767).astype('<i2'), 12000)])
    if noise:
        x = x + np.random.default_rng(3).normal(0, noise, len(x))
    return np.clip(np.round(x * 32768), -32768, 32767).astype('<i2')


def payload(line):
    return bytes.fromhex(line['payload_hex'] or '')


@pytest.mark.parametrize('noise', [0., .02])
def test_a_whole_contact(noise):
    pcm, sent = contact(noise=noise)
    heard = read(pcm)
    assert [h['frame_type'] for h in heard] == [kind for _, _, kind, _ in sent]
    assert [h['sender'] for h in heard] == [sender for _, sender, _, _ in sent]
    assert {(h['caller'], h['target']) for h in heard} == {PAIR}
    assert {h['sender_from'] for h in heard} == {'callsign', 'turn'}
    for h, (start, _, kind, data) in zip(heard, sent):
        assert abs(h['start_sample'] / 4 - start - LEADER) < 40
        assert h['start_sample'] < h['end_sample'] and h['start_is'] == 'first_symbol'
        assert h['session'] == (0xFF if kind == CONREQ else SESSION)
        if data and kind != CONACK:
            assert h['check'] is True and payload(h) == data
        if kind in (ACK, BREAK, DISC, END):
            assert h['check'] is None and h['payload_hex'] is None
    assert read(pcm) == heard


def test_joining_late_names_nobody():
    pcm, sent = contact(CONTACT[4:])
    heard = read(pcm)
    assert [h['frame_type'] for h in heard] == [kind for _, _, kind, _ in sent]
    assert payload(heard[0]) == b'good evening'
    assert {h['session'] for h in heard} == {SESSION}
    assert {h[name] for h in heard for name in ('caller', 'target', 'sender', 'sender_from')} == {None}


def test_a_repeat_has_its_own_line():
    data = CONTACT[4]
    pcm, sent = contact([*CONTACT[:4], data, data, data], gap=.05)
    heard = read(pcm)
    assert [payload(h) for h in heard[4:]] == [b'good evening'] * 3
    pcm, _ = contact([*CONTACT[:4], (TARGET, ACK, {}), (TARGET, ACK, {})], gap=.03)
    assert [h['frame_type'] for h in read(pcm)][3:] == [ACK] * 3


def test_a_gap_that_may_hide_an_answer_leaves_the_sender_open():
    pcm, _ = contact(CONTACT[:4])
    later, _ = contact([CONTACT[6], CONTACT[5]])
    assert [h['sender'] for h in read(np.concatenate((pcm, later)))][4:] == [None, None]


def test_tuning_tells_the_stations_apart_after_a_gap():
    tuned = (-15., 15.)
    pcm, _ = contact(CONTACT[:6], tuned=tuned)
    later, _ = contact([CONTACT[9], CONTACT[10]], tuned=tuned)
    heard = read(np.concatenate((pcm, later)))[6:]
    assert [(h['sender'], h['sender_from']) for h in heard] == [(TARGET, 'frequency'), (CALLER, 'frequency')]


def test_a_damaged_frame_is_reported_without_its_bytes():
    pcm, sent = contact([*CONTACT[:5], CONTACT[5]])
    start = 4 * (sent[4][0] + LEADER + 2400)
    pcm = pcm.copy()
    pcm[start + 8000:start + 120000] = np.random.default_rng(1).normal(0, 6000, 112000)
    heard = read(pcm)
    damaged = heard[4]
    assert damaged['frame_type'] == DATA_E and damaged['check'] is False
    assert damaged['payload_hex'] is damaged['sender'] is None
    assert heard[-1]['frame_type'] == ACK and heard[-1]['sender'] is None


def test_overlapping_transmissions_say_nothing_that_was_not_sent():
    one, sent = contact()
    other, more = contact([(CALLER, DATA_O, dict(payload=b'from another link'))])
    mixed = one.astype(int)
    at = 4 * sent[6][0] - 4 * more[0][0] + 24000
    mixed[at:at + len(other)] += other
    heard = read(np.clip(mixed, -32768, 32767).astype('<i2'))
    data = {data for _, _, _, data in sent + more}
    checked = [h for h in heard if h['check']]
    assert len(checked) >= 5 and all(payload(h) in data for h in checked)


def test_noise_holds_no_checked_transmission():
    noise = np.random.default_rng(8).normal(0, 3000, 60 * 48000).astype('<i2')
    assert not [h for h in read(noise) if h['check']]


def test_a_transmission_cut_by_the_end_of_the_file():
    pcm, sent = contact(CONTACT[:5])
    heard = read(pcm[:4 * (sent[4][0] + LEADER + 6000)])
    assert [h['frame_type'] for h in heard[:4]] == [CONREQ, CONACK, CONACK, ACK]
    assert all(h['check'] is False and h['end_sample'] is None for h in heard[4:])


@pytest.mark.parametrize('noise', [.02, .3])
def test_a_burst_link(noise):
    audio, marks = burst_link(noise=noise)
    pcm = card(audio)
    heard = read(pcm)
    assert [h['kind'] for h in heard] == ['burst-offer', 'burst-accept', *['burst-data'] * 4,
                                          'burst-closing', 'burst-closed']
    assert [h['sender'] for h in heard] == [PAIR[n] for n in (0, 1, 0, 1, 0, 1, 0, 1)]
    assert [payload(h) for h in heard[2:6]] == [data for _, data in TEXT]
    assert all(h['check'] and (h['caller'], h['target']) == PAIR for h in heard)
    assert len({h['session'] for h in heard[2:]}) == 1
    for h, at in zip(heard, marks.values()):
        assert abs(h['start_sample'] / 4 - at) < 40 and h['start_is'] == 'leader'
    assert read(pcm) == heard


def test_a_burst_transmission_sent_twice():
    audio, marks = burst_link()
    again = np.concatenate((audio[:marks[1]], audio[marks[0]:marks[1]], audio[marks[1]:]))
    heard = [h for h in read(card(again)) if h['kind'] == 'burst-data']
    assert [payload(h) for h in heard] == [TEXT[0][1], *(data for _, data in TEXT)]


def test_a_burst_link_joined_late():
    audio, marks = burst_link()
    heard = read(card(audio[marks[1] - 6000:]))
    assert [payload(h) for h in heard if h['kind'] == 'burst-data'] == [data for _, data in TEXT[1:]]
    assert {h[name] for h in heard for name in ('caller', 'target', 'sender')} == {None}
