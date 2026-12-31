# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The burst lines of a PACTOR link, from what two linked stations report to the chat."""
from collections import deque
from types import SimpleNamespace

import pytest

from hfmodem.contact.overs import Overs
from hfmodem.contact.pchat import Transmissions
from hfmodem.core.identification import id_label
from hfmodem.shrike import compress, pactor1, unproto
from hfmodem.shrike.arq import State
from hfmodem.tests.contact.test_air import Desk, unwrapped
from hfmodem.tests.shrike.test_p1_link_rate_0923 import _packet, irs_at_200
from hfmodem.tests.shrike.test_p4_self_pair_1215 import connected_pair
from hfmodem.tests.shrike.test_staged_runtime import Pair

FS = 48000


def listen(pair, station):
    records = []
    pair.stations[station].ptc.arq.rx_listener = lambda record: records.append((pair.sample, record))
    return records


def shown(records):
    """The burst events of a chat given `records` when they came."""
    desk = Desk(protocol='pactor')
    for sample, record in records:
        desk.tick(sample / FS)
        desk.air.pactor(record, str)
        desk.tick()
    for _ in range(3):
        desk.settle()
    return [fields for kind, fields in desk.events if kind == 'burst']


@pytest.mark.parametrize('word, level', [(pactor1.CS_59A, 3), (pactor1.CS_6A9, 2)])
def test_each_grant_names_the_level_and_counts_as_read(word, level):
    from hfmodem.tests.shrike.test_chat_6a9_p2_grant_1219 import chat_call
    from hfmodem.tests.shrike.test_p2_policy import grant

    host, _ = chat_call(0)
    desk, records = Desk(protocol='pactor'), deque()
    host.arq.rx_listener = records.append
    tx = Transmissions(records)
    tx.each = lambda record: desk.air.pactor(record, str)
    for at in (1, 2.25, 3.5):
        desk.heard(at, .2, db=25)
        desk.tick(at + .25)
        host.arq.rx_position = lambda: at + .2
        host.on_rx_event(grant(word))
        host.tick()
        assert not list(tx.lines())
    desk.settle()
    assert [line.partition(': ')[2] for line in desk.said] == [f'agrees to PACTOR-{level}, 0.2 s, +25 dB'] * 3


def test_the_arbiter_and_the_ptc_report_one_unproto_id_on_the_air():
    desk = Desk(protocol='pactor')
    desk.sent(1, 4., 'unproto', protocol='ident', call='N0CALL')
    desk.tick(5)
    record = dict(label=id_label('N0CALL', unproto_copies=unproto.COPIES), outcome='sent', ptt_s=4.)
    desk.air.pactor(record, str)
    desk.settle()
    assert desk.said == ['SENT     08:00:01 slot 1  PACTOR unproto ID N0CALL, 4.0 s']


@pytest.mark.parametrize('copies, text', [(unproto.COPIES, 'PACTOR unproto ID N0CALL'), (None, 'station ID N0CALL')])
@pytest.mark.parametrize('tuned', ['', '  TX +2.5 Hz'])
def test_the_mail_over_names_the_closing_id(copies, text, tuned):
    overs = Overs()
    label = id_label('N0CALL', unproto_copies=copies)
    overs.feed(f'  TX[4] {label}{tuned}  (4.0s)  -- keying')
    assert overs.flush() == [f'         → {text}\n']


def test_a_pactor_3_sender_sees_each_acknowledgement_and_the_one_request():
    pair = Pair(level=3)
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    pair.command(0, 'data', bytes(range(256)) * 16)
    pair.until(lambda: all(s.ptc.protocol.value == 'PACTOR-3' for s in pair.stations))
    records = listen(pair, 0)
    def word_count():
        return sum('word' in record for _, record in records)

    pair.until(lambda: word_count() >= 6)
    good = word_count()
    before = len(pair.transmissions[0])
    pair.muted.add(0)
    pair.until(lambda: len(pair.transmissions[0]) > before
               and pair.sample > pair.transmissions[0][-1].end_sample + pair.delay)
    pair.muted.discard(0)
    pair.until(lambda: word_count() >= good + 5)
    words = [record['word'] for _, record in records if 'word' in record]
    totals = [r['confirmed'] for _, r in records if 'confirmed' in r]
    assert totals == sorted(totals) and totals[-1] > 0
    assert 1 not in words[:good - 1] and 1 in words[good - 1:]
    said = [burst['what'] for burst in shown(records)]
    assert set(said[:good - 1]) <= {'acknowledged', 'speed change', 'cycle change'}
    assert said.count('acknowledged') == words.count(0) >= 4
    assert said.count('asks for a repeat') == words.count(1) + words.count(4)


@pytest.fixture
def p4_exchange():
    """A PACTOR-4 link that carries text both ways, and what each end reports of it."""
    pair = connected_pair(0, delay=960, settle_samples=0, ptt_tail_samples=0, receive_guard_samples=0)
    records = [listen(pair, n) for n in range(2)]
    pair.until(lambda: all(s.p4 is not None for s in pair.stations))
    for station in pair.stations:
        observe, arq = station.p4.observe, station.ptc.arq

        def observed(reg, *, now=None, observe=observe, arq=arq):
            arq.on_rx_p4(reg)       # as the live link reads each burst
            return observe(reg, now=now)
        station.p4.observe = observed
    sent = [b'good morning, how do you copy? ' * 6, b'solid copy here, nice signal. ' * 5]
    for n, text in enumerate(sent):
        pair.command(n, 'data', text)
        pair.until(lambda: bytes(pair.received[1 - n]) == text)
    pair.command(0, 'close')
    pair.until(lambda: all(s.ptc.arq.state == State.DISCONNECTED for s in pair.stations))
    return pair, records, sent


def test_a_pactor_4_contact_is_read_named_and_has_its_text(p4_exchange):
    pair, records, sent = p4_exchange
    for n in range(2):
        bursts = shown(records[n])
        assert all(burst['what'] for burst in bursts)
        text = ''.join(burst['text'] or '' for burst in bursts)
        # The caller's first packet names it.
        assert text.removeprefix('1w9ssj\r') == sent[1 - n].decode()
        assert {'data', 'acknowledged'} <= {burst['what'] for burst in bursts}
        assert all(burst['bytes'] for burst in bursts if burst['what'] == 'data')


def test_a_sent_pactor_4_burst_has_the_same_names(p4_exchange):
    pair, _, _ = p4_exchange
    for station in pair.stations:
        keyed = [(sample, dict(outcome='sent', label=f'P4 LINK {proposal.kind} ', p4=proposal, ptt_s=.8,
                               reason=None)) for sample, proposal in sorted(station.p4._emissions.items())]
        said = {burst['what'] for burst in shown(keyed)}
        assert {'data', 'acknowledged'} <= said
        assert not [what for what in said if 'P4' in what]


def test_a_word_that_was_not_keyed_does_not_make_the_next_a_request():
    word = lambda outcome: dict(outcome=outcome, label='P4 LINK word X27', ptt_s=.25, reason='late',
                                p4=SimpleNamespace(kind='word', word='X27'))
    said = [burst['what'] for burst in shown([(FS, word('refused')), (3 * FS, word('sent')), (5 * FS, word('sent'))])]
    assert said == ['acknowledged', 'acknowledged', 'asks for a repeat']


def test_pactor_4_words_mean_what_they_change():
    sent = lambda word: dict(outcome='sent', label=f'P4 LINK word {word}', ptt_s=.25, reason=None,
                             p4=SimpleNamespace(kind='word', word=word))
    words = 'X27', 'V27', 'V27', 'T27', 'X27', 'Z27', 'Y27'
    said = [burst['what'] for burst in shown([((1 + 2 * n) * FS, sent(word)) for n, word in enumerate(words)])]
    assert said == ['acknowledged', 'acknowledged', 'asks for a repeat', 'acknowledged, asks for faster', 'answer',
                    'asks for a repeat in another form', 'asks for the turn']


def test_the_turn_is_the_pactor_4_links_own():
    desk = Desk(protocol='pactor')
    machine = SimpleNamespace(state='ISS_DATA')
    host = SimpleNamespace(arq=SimpleNamespace(role='irs'), protocol='PACTOR-4')
    desk.air.ptc(SimpleNamespace(host=host, tx=SimpleNamespace(p4_machine=machine, live=None)), None)
    turn = lambda: desk.air.modem('pactor')['turn']
    assert turn() == 'our turn'
    machine.state = 'IRS_ANSWER'
    assert turn() == 'their turn'
    machine.state = 'IRS_BREAKIN'
    assert turn() == 'asking for the turn'
    host.protocol, host.arq.role = 'PACTOR-1', 'iss'
    assert turn() == 'our turn'


def test_a_packet_that_keeps_coming_is_said_to_be_sent_again():
    """A 200 Bd packet read three times over: our acknowledgements are not arriving."""
    host, _ = irs_at_200()
    desk, records = Desk(protocol='pactor', framed=True), []
    host.arq.rx_listener = records.append
    for n in range(4):
        at = 1 + 1.25 * n
        host.on_rx_event(_packet(1, 200, compress.transparent(b'10 de K1ABC~#').ljust(20, b'\x1e')))
        host.arq.on_cycle()
        desk.put('heard', at, seconds=.96, db=20)
        desk.tick(at + 1)
        desk.air.pactor(dict(records.pop(), read_to=at + 1), str)
        assert not records
        desk.air.pactor(dict(outcome='sent', label='acknowledge (P1 CS1)', ptt_s=.16), str)
    desk.settle()
    assert [unwrapped(line).partition(': ')[2] for line in desk.said if line.startswith('HEARD ')] == [
        'data 20 bytes, 1.0 s, +20 dB: de K1ABC',
        *['sent again, 1.0 s, +20 dB; our answer did not arrive'] * 3]
