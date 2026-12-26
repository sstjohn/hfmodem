# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Mail taken from one caller and collected by another, over links that break."""
from datetime import datetime, timezone
import random
import threading

import pytest

from hfmodem.core.config import ConfigError, HeldMail as Rules
from hfmodem.winlink import B2FSession, InboxStore, MailClient, compose, write_inbox
from hfmodem.winlink import held as held_module
from hfmodem.winlink.held import DAY, HeldMail, mailbox
from hfmodem.winlink.lzhuf import compress
from hfmodem.winlink.message import Attachment, MessageError

NOW = datetime(2026, 12, 22, 18, tzinfo=timezone.utc)


def letter(index=1, to='K1ABC', *, size=1500, date=NOW, **options):
    data = random.Random(index).randbytes(size)
    return compose('N0CALL', to, f'Letter {index}', 'Hello\n', mid=f'LETTER{index:06d}', date=date,
                   attachments=[Attachment('data.bin', data)], **options)


class Station:
    def __init__(self, root, rules, clock):
        self.root, self.rules, self.clock = root, rules, clock
        self.held = self.start()

    def start(self):
        self.held = HeldMail(self.root / 'held', self.rules, 'W9SSJ-10', clock=lambda: self.clock[0])
        return self.held

    def contact(self, caller, outbox=(), *, down=None, up=None, inbox=None, settle=True):
        """One call by the repo's own client. `down` and `up` cut the link after
        that many bytes from the station and from the caller."""
        visit = self.held.visit(caller, self.root / 'mail')
        ours = B2FSession('W9SSJ-10', role='answering', target=caller, outbox=visit.outbox,
                          forward=('W9SSJ', *visit.forward), greeting_sid_first=True, inbox_store=visit)
        options = {} if inbox is None else dict(inbox_store=inbox)
        theirs = B2FSession(caller, target='W9SSJ-10', outbox=list(outbox), **options)
        to_caller, to_station = bytearray(), bytearray()
        sent = dict(down=0, up=0)
        near = MailClient(ours, to_caller.extend)
        far = MailClient(theirs, to_station.extend)
        near.link_up()
        while to_caller or to_station or ours._saves:
            for name, queue, client, limit in (('down', to_caller, far, down), ('up', to_station, near, up)):
                data = bytes(queue[:200])
                if limit is not None:
                    data = data[:max(0, limit - sent[name])]
                del queue[:200]
                sent[name] += len(data)
                if data:
                    client.on_link_data(data)
            if ours._saves and ours.saves_finished:
                near.poll()
            if limit_reached(sent, down, up):
                break
        write_inbox(ours, self.root / 'mail')
        if settle:
            visit.settle(ours)
            self.held._writer.submit(lambda: None).result()
        self.sent = sent
        return ours, theirs


def limit_reached(sent, down, up):
    return down is not None and sent['down'] >= down or up is not None and sent['up'] >= up


@pytest.fixture
def clock():
    return [NOW.timestamp()]


@pytest.fixture
def station(tmp_path, clock):
    made = []

    def make(**rules):
        rules.setdefault('calls', ['K1ABC', 'N2XYZ'])
        made.append(Station(tmp_path, Rules(**rules), clock))
        return made[-1]
    yield make
    for each in made:
        each.held.close()


def states(station):
    return {(row['mid'], row['recipient']): row['state'] for row in station.held.listing(
        ('held', 'paused', 'expired', 'declined', 'delivered', 'deleted'))}


def notices(station):
    said = list(station.held.notices)
    station.held.notices.clear()
    return said


def test_one_caller_leaves_a_message_and_another_collects_it_unchanged(station):
    here, message = station(), letter()
    ours, theirs = here.contact('N0CALL', [message])
    assert not ours.failure and not theirs.failure
    assert theirs.proposals[0].confirmed
    assert ours.sent_text[1] == ';FW: W9SSJ-10 W9SSJ K1ABC N2XYZ'
    assert not list((here.root / 'mail').glob('*.b2f'))
    assert states(here) == {(message.mid, 'K1ABC'): 'held'}

    assert not here.contact('N2XYZ')[1].inbox
    _, theirs = here.contact('K1ABC')
    assert [m.render() for m in theirs.inbox] == [message.render()]
    row, = here.held.listing(('delivered',))
    assert row['collected_by'] == 'K1ABC' and row['brought_by'] == 'N0CALL'
    assert not list((here.root / 'held').glob('*.lzh'))
    assert not here.contact('K1ABC')[1].inbox
    assert [n.split(': ')[1].split()[0] for n in notices(here)] == [message.mid] * 2


def test_two_ssids_of_the_addressee_in_turn_get_it_once(station):
    here = station()
    here.contact('N0CALL', [letter()])
    assert len(here.contact('K1ABC-7')[1].inbox) == 1
    assert not here.contact('K1ABC-2')[1].inbox
    assert not here.contact('K1ABC')[1].inbox


def test_mail_for_one_ssid_waits_for_it_and_the_base_rule_can_be_turned_off(station):
    here = station()
    here.contact('N0CALL', [letter(1, 'K1ABC-7')])
    assert not here.contact('K1ABC')[1].inbox
    assert len(here.contact('K1ABC-7')[1].inbox) == 1
    here.contact('N0CALL', [letter(2)])
    here.held.close()
    strict = station(any_ssid=False)
    assert not strict.contact('K1ABC-7')[1].inbox
    assert len(strict.contact('K1ABC')[1].inbox) == 1


def test_it_is_not_offered_again_while_the_record_is_on_its_way_to_disk(station):
    here = station()
    here.contact('N0CALL', [letter()])
    gate = threading.Event()
    here.held._writer.submit(gate.wait)
    try:
        ours, theirs = here.contact('K1ABC', settle=False)
        ours.inbox_store.settle(ours)
        assert len(theirs.inbox) == 1
        assert states(here) == {('LETTER000001', 'K1ABC'): 'held'}
        assert not here.held.visit('K1ABC-7', here.root / 'mail').outbox
    finally:
        gate.set()


def test_a_hand_over_recorded_while_the_offers_are_read_is_not_offered(station, monkeypatch):
    here = station()
    here.contact('N0CALL', [letter()])
    packed, = here.held.outbox('K1ABC')
    here.held._handed.add((packed.mid, 'K1ABC'))
    read = here.held._read

    def recorded_meanwhile(*args):
        rows = read(*args)
        here.held._record(packed, 'K1ABC', 'delivered')
        return rows
    monkeypatch.setattr(here.held, '_read', recorded_meanwhile)
    assert here.held.outbox('K1ABC') == []


def test_nothing_is_acknowledged_before_it_is_on_disk(station, monkeypatch):
    here, message = station(), letter()

    def full(path, data):
        raise OSError(28, 'No space left on device')
    monkeypatch.setattr(held_module, 'write_durably', full)
    ours, theirs = here.contact('N0CALL', [message])
    assert ours.receive_failed and 'No space left' in ours.failure
    assert not theirs.proposals[0].confirmed and not theirs.done
    assert not states(here)
    monkeypatch.undo()
    _, theirs = here.contact('N0CALL', [message])
    assert theirs.proposals[0].confirmed and states(here)


def test_a_link_dropped_anywhere_while_leaving_mail_loses_nothing(station):
    here = station()
    here.contact('N0CALL', [letter(999)])
    down, up = here.sent['down'], here.sent['up']
    cuts = [dict(up=n) for n in {*range(0, up, 97), up - 1, up}] + [dict(down=n) for n in range(0, down + 1, 9)]
    for index, cut in enumerate(cuts, 1):
        message = letter(index)
        ours, theirs = here.contact('N0CALL', [message], **cut)
        if theirs.proposals and theirs.proposals[0].confirmed:
            assert states(here)[message.mid, 'K1ABC'] == 'held'
        _, theirs = here.contact('N0CALL', [message])
        assert theirs.proposals[0].confirmed or theirs.proposals[0].status == 'duplicate'
        assert states(here)[message.mid, 'K1ABC'] == 'held'
        assert here.held.message(message.mid).render() == message.render()


def test_a_link_dropped_anywhere_while_collecting_delivers_on_the_next_call(station):
    here = station()
    here.contact('N0CALL', [letter(999)])
    here.contact('K1ABC')
    down, up = here.sent['down'], here.sent['up']
    cuts = [dict(down=n) for n in {*range(0, down, 97), down - 1}] + [dict(up=n) for n in range(0, up + 1, 9)]
    for index, cut in enumerate(cuts, 1):
        message = letter(index)
        here.contact('N0CALL', [message])
        _, first = here.contact('K1ABC', **cut)
        if states(here)[message.mid, 'K1ABC'] == 'delivered':
            assert [m.render() for m in first.inbox] == [message.render()]
            assert not here.contact('K1ABC')[1].inbox
            continue
        _, second = here.contact('K1ABC-7')
        assert [m.render() for m in second.inbox] == [message.render()]
        assert states(here)[message.mid, 'K1ABC'] == 'delivered'


def test_a_collector_that_already_has_it_ends_the_offers(station):
    here, message = station(), letter()
    here.contact('N0CALL', [message])
    inbox = InboxStore()
    inbox.mids.add(message.mid)
    here.contact('K1ABC', inbox=inbox)
    assert states(here)[message.mid, 'K1ABC'] == 'delivered'


@pytest.mark.parametrize('to,options,reason', [
    ('K9ZZZ', {}, 'no mail is held here for K9ZZZ'),
    (['K1ABC', 'someone@example.net'], {}, 'someone@example.net'),
    ('K1ABC', dict(date=datetime(2026, 1, 1, tzinfo=timezone.utc)), 'dated 2026/01/01'),
])
def test_what_is_refused_stays_with_its_sender_and_is_not_transferred_twice(station, to, options, reason):
    here, good, message = station(), letter(1), letter(2, to, **options)
    ours, theirs = here.contact('N0CALL', [good, message])
    assert reason in ours.failure and not ours.receive_failed
    assert reason in theirs.remote_refusal
    assert not any(offer.confirmed for offer in theirs.proposals)
    assert states(here) == {(good.mid, 'K1ABC'): 'held'}
    assert not list((here.root / 'mail').glob('*'))
    assert [row['mid'] for row in here.held.refusals()] == [message.mid]

    ours, theirs = here.contact('N0CALL', [good, message])
    assert not ours.failure and not theirs.failure
    assert [offer.status for offer in theirs.proposals] == ['duplicate', 'deferred']


def test_a_refusal_ends_when_the_operator_adds_the_call(station):
    here, message = station(), letter(1, 'K9ZZZ')
    here.contact('N0CALL', [message])
    here.held.close()
    here = station(calls='anyone')
    ours, theirs = here.contact('N0CALL', [message])
    assert theirs.proposals[0].confirmed and not here.held.refusals()
    assert ours.sent_text[1] == ';FW: W9SSJ-10 W9SSJ'
    assert len(here.contact('K9ZZZ-1')[1].inbox) == 1


def test_an_oversized_message_is_deferred_before_it_is_sent(station):
    here = station(max_message_kb=1)
    _, theirs = here.contact('N0CALL', [letter(size=9000)])
    assert theirs.proposals[0].status == 'deferred' and here.sent['up'] < 200


def test_a_full_store_takes_no_more_and_makes_room_again(station):
    here = station(max_message_kb=1024, space_mb=1)
    blob = bytes(600_000)
    here.held.take(letter(1), blob, 'N0CALL')
    assert here.held.forward() == ()
    with pytest.raises(held_module.MailRefused, match='no room'):
        here.held.take(letter(2), blob, 'N0CALL')
    assert 'no room' in here.held.defer('LETTER000002', 600_000)
    here.held.change('LETTER000001', 'deleted')
    assert here.held.forward() == ('K1ABC', 'N2XYZ')
    assert here.held.defer('LETTER000002', 600_000) == ''
    assert here.held.defer('LETTER000001', 600_000) == 'it was deleted here'


def test_mail_naming_the_station_goes_to_its_own_inbox(station):
    here, message = station(), letter(1, ['W9SSJ', 'K1ABC'])
    here.contact('N0CALL', [message])
    assert (here.root / 'mail' / f'{message.mid}.b2f').read_bytes() == message.render()
    assert not states(here)


def test_several_addressees_each_collect_a_copy(station):
    here, message = station(), letter(1, 'K1ABC', cc='N2XYZ@winlink.org')
    here.contact('N0CALL', [message])
    assert len(here.contact('K1ABC')[1].inbox) == 1
    assert states(here) == {(message.mid, 'K1ABC'): 'delivered', (message.mid, 'N2XYZ'): 'held'}
    assert [m.render() for m in here.contact('N2XYZ')[1].inbox] == [message.render()]


def test_held_mail_expires_with_a_notice_and_can_be_released(station, clock):
    here, message = station(keep_days=10), letter()
    here.contact('N0CALL', [message])
    notices(here)
    clock[0] += 11 * DAY
    assert not here.contact('K1ABC')[1].inbox
    here.held.tidy()
    said, = notices(here)
    assert message.mid in said and 'expired' in said
    here.held.tidy()
    assert not notices(here)
    assert here.held.change(message.mid, 'held') == ['K1ABC']
    assert len(here.contact('K1ABC')[1].inbox) == 1


def test_old_records_are_forgotten_and_files_go_with_them(station, clock):
    here = station()
    here.contact('N0CALL', [letter(1), letter(2, 'N2XYZ')])
    here.contact('K1ABC')
    clock[0] += 31 * DAY
    here.held.tidy()
    assert states(here) == {('LETTER000001', 'K1ABC'): 'delivered', ('LETTER000002', 'N2XYZ'): 'expired'}
    assert len(list((here.root / 'held').glob('*.lzh'))) == 1
    clock[0] += 61 * DAY
    here.held.tidy()
    assert not states(here) and not list((here.root / 'held').glob('*.lzh'))


def test_pause_release_and_delete(station):
    here = station()
    here.contact('N0CALL', [letter(1), letter(2)])
    assert here.held.change('LETTER000001', 'paused') == ['K1ABC']
    assert here.held.change('LETTER000002', 'deleted') == ['K1ABC']
    assert not here.contact('K1ABC')[1].inbox
    assert here.held.change('LETTER000001', 'held') == ['K1ABC']
    assert here.held.change('LETTER000002', 'held') == []
    assert [m.mid for m in here.contact('K1ABC')[1].inbox] == ['LETTER000001']


def test_status_counts_what_waits(station):
    here = station()
    here.contact('N0CALL', [letter(1), letter(2), letter(3, 'N2XYZ'), letter(4, 'K9ZZZ')])
    status = here.held.status()
    assert status['waiting'] == {'K1ABC': 2, 'N2XYZ': 1} and status['refused'] == 1
    assert 0 < status['used_bytes'] < status['space_bytes']
    assert here.held.status_line().startswith(
        'held mail: taking for K1ABC, N2XYZ; 3 waiting (K1ABC 2, N2XYZ 1), 1 refused; ')


def test_a_damaged_file_is_not_offered(station):
    here = station()
    here.contact('N0CALL', [letter()])
    notices(here)
    path, = (here.root / 'held').glob('*.lzh')
    path.write_bytes(path.read_bytes()[:-1] + b'!')
    ours, theirs = here.contact('K1ABC')
    assert not ours.failure and not theirs.inbox
    assert 'damaged' in notices(here)[0]


def test_an_unreadable_store_still_answers_the_caller(station):
    here = station()
    for path in (here.root / 'held').glob('held.db*'):
        path.write_bytes(b'not a database' * 100)
    ours, theirs = here.contact('N0CALL', [letter()])
    assert ours.sent_text[1] == ';FW: W9SSJ-10 W9SSJ'
    assert ours.receive_failed and not theirs.proposals[0].confirmed
    assert any('cannot read the store' in n for n in notices(here))


def test_mail_is_still_handed_over_when_no_more_is_taken(station, tmp_path):
    here = station()
    here.contact('N0CALL', [letter()])
    here.held.close()
    here = station(calls=[])
    assert HeldMail.open(tmp_path / 'held', Rules(), 'W9SSJ') is not None
    assert HeldMail.open(tmp_path / 'elsewhere', Rules(), 'W9SSJ') is None
    assert len(here.contact('K1ABC')[1].inbox) == 1
    here.contact('N0CALL', [letter(2, 'K9ZZZ')])
    assert (here.root / 'mail' / 'LETTER000002.b2f').exists()


def test_addresses_and_rules():
    assert [mailbox(a) for a in ('k1abc', 'K1ABC-0', 'SMTP:K1ABC-7@Winlink.org', 'SMTP:a@b.net', 'a b')] == [
        'K1ABC', 'K1ABC', 'K1ABC-7', '', '']
    assert Rules(calls=['K1ABC-07', 'K1ABC-0', 'K1ABC-10']).calls == ('K1ABC-7', 'K1ABC', 'K1ABC-10')
    assert Rules(calls='anyone').anyone and Rules(calls=['k1abc', 'Anyone']).named == ('K1ABC',)
    for bad in (dict(calls=['K1\rFQ']), dict(calls=5), dict(space_mb=0), dict(keep_days=True), dict(any_ssid=1)):
        with pytest.raises(ConfigError, match='held_mail'):
            Rules(**bad)


def test_a_notice_carries_no_terminal_controls(station):
    here = station()
    message = letter()
    message.headers = [(k, '\x9b2Jboo' if k == 'Subject' else v) for k, v in message.headers]
    here.contact('N0CALL', [message])
    assert '\x9b' not in ''.join(notices(here))
    assert here.held.message(message.mid).subject == '\x9b2Jboo'


def test_an_id_that_cannot_be_proposed_is_never_taken_or_offered(station):
    here, bad = station(), letter(1)
    bad.headers = [(k, 'B\xc9D000000001' if k == 'Mid' else v) for k, v in bad.headers]
    assert here.held.defer(bad.mid, 100) == 'its ID is not letters and digits'
    here.held.take(bad, compress(bad.render()), 'N0CALL')     # as an earlier store may have
    here.contact('N0CALL', [letter(2)])
    ours, theirs = here.contact('K1ABC')
    assert not ours.failure and [m.mid for m in theirs.inbox] == ['LETTER000002']


def test_control_characters_in_a_header_are_refused_once_and_a_title_never_carries_them(station):
    here, bad = station(), letter(1)
    bad.headers = [(k, 'hi\0there' if k == 'Subject' else v) for k, v in bad.headers]
    assert 'control characters' in here.contact('N0CALL', [bad])[0].failure
    assert here.contact('N0CALL', [bad])[1].proposals[0].status == 'deferred'
    assert not states(here)
    sender = B2FSession('N0CALL', outbox=[bad])
    sender._proposed = sender._out
    framed = bytearray()
    sender._send_body(sender._out[0], 0, framed)
    assert framed.startswith(b'\x01\x0bhi?there\x000\x00')


def test_a_message_that_breaks_every_call_lets_the_others_through(station, tmp_path, monkeypatch):
    here = station()
    for i in (1, 2, 3):
        here.contact('N0CALL', [letter(i)])
    parse, got = held_module.Message.parse, set()

    def refuse(data):
        message = parse(data)
        if message.mid == 'LETTER000001':
            raise MessageError('unreadable here')
        return message
    monkeypatch.setattr('hfmodem.winlink.session.Message.parse', refuse)
    for _ in range(3):
        inbox = InboxStore([tmp_path / 'theirs'], save_to=tmp_path / 'theirs')
        theirs = here.contact('K1ABC', inbox=inbox)[1]
        write_inbox(theirs, tmp_path / 'theirs')
        got |= {m.mid for m in theirs.inbox}
    assert got == {'LETTER000002', 'LETTER000003'}


def test_the_number_of_waiting_messages_is_limited(station):
    here = station(max_messages=1)
    here.contact('N0CALL', [letter(1)])
    assert here.held.forward() == ()
    ours, theirs = here.contact('N0CALL', [letter(2)])
    assert 'no room' in ours.failure
    here.contact('K1ABC')
    assert here.held.forward() == ('K1ABC', 'N2XYZ')
