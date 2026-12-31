# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from collections import deque
from types import SimpleNamespace

import pytest

from hfmodem.contact.pchat import OPENING_HOLD_S, PtcLink, PtcCarrier, Transmissions
from hfmodem.contact.vchat import Client, call_options, profile_text
from hfmodem.contact.wire_profile import PchatWireProfile, VaraWireProfile
from hfmodem.core.identification import id_label, parse_id_label
from hfmodem.shrike import unproto
from hfmodem.shrike.pchat_unproto import envelope

PROFILE = PchatWireProfile()


@pytest.mark.parametrize('record, count', [
    ('<QSYD>', 8), ('<TL>', 6), ('<LHR>', 7), ('<Q>', 5), ('de NC3Z <R+00>', 16),
    ('de N1ZZZ <S:VB>\r\n<AWQ>', 24),
    ('Heard your RING! but was easting lunch.', 41)])
def test_heard_counts_include_the_tilde_hash_terminator(record, count):
    assert PROFILE.frame(record) == f'{count} {record}~#'.encode()


def test_counts_are_utf8_bytes():
    assert PROFILE.frame('<GPS:52°33.8045 N>') == '21 <GPS:52°33.8045 N>~#'.encode()


def test_the_profile_keeps_automatic_services_gated_but_can_frame_explicit_mail():
    channel = SimpleNamespace(protocol='pactor', profile='pchat')
    assert not any(PROFILE.permits(channel, s) for s in ('mail', 'bbs', 'files', 'email'))
    from hfmodem.contact.vchat import VMail
    mail = VMail('subject', 'body')
    assert PROFILE.vmail(mail) == b'29 <SM><SBJ:subject><MSG:body>~#'


class LevelLink:
    """A PTC that links in P1 and upgrades when told."""
    placed_level, takes_no_p3, station = PtcLink.placed_level, PtcLink.takes_no_p3, None
    mycall, mylevel, connected, idle, answering, robust_calls = 'N0CALL', 3, False, True, False, True
    unproto_mode = '1'

    def __init__(self):
        self.level, self.now, self.peer, self.events = 1, 0.0, None, []

    def clock(self):
        return self.now

    def call(self, peer, *, variant='normal', level=None, type4=False):
        self.peer, self.variant, self.cap, self.type4 = peer, variant, level, type4
        self.events.append(('connected', peer))

    def poll(self):
        events, self.events = self.events, []
        return events


@pytest.mark.parametrize('sending', [False, True])
def test_ptc_cancellation_checks_the_job(sending):
    link = LevelLink()
    link.sending = sending
    host = PtcCarrier(link, sleep=lambda seconds: None)
    client = Client(None, None, clock=link.clock, direct=host)
    client.initialize(link.mycall)
    assert client.direct is host and client.supports_frame_cancel
    assert client.cancel_frame() is not sending
    assert client.pending is sending


@pytest.mark.parametrize('upgrade', [True, False])
def test_an_outgoing_link_is_reported_at_p3_or_once_the_hold_runs_out(upgrade):
    link = LevelLink()
    host = PtcCarrier(link, sleep=lambda seconds: None)
    host.call('OE8RGL')
    host.pump()
    link.now = OPENING_HOLD_S - 1
    host.pump()
    assert host.events == [] and host._outgoing
    if upgrade:
        link.level = 3
    else:
        link.now = OPENING_HOLD_S
    host.pump()
    assert host.events == [('peer', ('N0CALL', 'OE8RGL'))]


def _placed(level=None, variant=None, known=False):
    link = LevelLink()
    host = PtcCarrier(link, sleep=lambda seconds: None)
    said = []
    host.distance_known = lambda: known
    host.notice, host.call_options = said.append, lambda: (level, variant, False)
    host.call('OE8RGL')
    return link, host, said


def test_a_pactor_4_call_granted_pactor_3_is_up_at_once_and_says_so():
    link, host, said = _placed(4)
    link.level = 3
    host.pump()
    assert host.events == [('peer', ('N0CALL', 'OE8RGL'))]
    assert said == ['OE8RGL answered without PACTOR-4; the link is PACTOR-3']


def test_a_pactor_4_call_left_in_pactor_1_says_to_call_at_p3():
    link, host, said = _placed(4)
    host.pump()
    link.events = [('down', 'link disconnected')]
    host.pump()
    assert said == ['the station never took up PACTOR-4; some answer only a call at p3']


def test_a_pactor_4_call_that_goes_up_late_is_not_called_a_refusal():
    link, host, said = _placed(4)
    host.pump()
    link.now = OPENING_HOLD_S
    host.pump()
    assert host.events[-1] == ('peer', ('N0CALL', 'OE8RGL'))
    link.level = 4
    host.pump()
    link.level, link.events = 0, [('down', 'link disconnected')]
    host.pump()
    assert not said


@pytest.mark.parametrize('variant, stopped, advised', [(None, None, True), ('longpath', None, False),
                                                       (None, b'DISCONNECT', False), (None, b'ABORT', False)])
def test_a_call_nobody_answers_names_the_longpath_call(variant, stopped, advised):
    link, host, said = _placed(3, variant)
    link.events, link.disconnect = [('down', 'link disconnected')], lambda **kw: None
    link.abort = lambda: None
    if stopped:
        host.close(abort=stopped == b'ABORT')
    host.pump()
    assert [('longpath' in line) for line in said] == [True] * advised


def test_an_unanswered_call_at_a_known_distance_needs_no_longpath_advice():
    link, host, said = _placed(3, known=True)
    link.events = [('down', 'link disconnected')]
    host.pump()
    assert not said


def test_a_connect_with_no_options_is_normal():
    link = LevelLink()
    host = PtcCarrier(link, sleep=lambda seconds: None)
    host.call('NC3Z')
    assert link.variant == 'normal'


def test_the_operators_options_decide_the_call():
    link = LevelLink()
    host = PtcCarrier(link, sleep=lambda seconds: None)
    host.call_options = lambda: (1, 'longpath', False)
    host.call('OE8RGL')
    assert (link.variant, link.cap) == ('longpath', 1)


@pytest.mark.parametrize('variant, placed', [(None, 'normal'), ('robust', 'robust')], ids=['p1', 'p1-robust'])
def test_a_call_on_the_calling_dial_is_normal_unless_robust_is_named(variant, placed):
    link = LevelLink()
    host = PtcCarrier(link, sleep=lambda seconds: None)
    host.call_options = lambda: (1, variant, False)
    host.call('NC3Z')
    assert (link.variant, link.cap) == (placed, 1)


def test_a_link_capped_at_p1_is_reported_at_once_without_waiting_for_p3():
    link = LevelLink()
    host = PtcCarrier(link, sleep=lambda seconds: None)
    host.call_options = lambda: (1, None, False)
    host.call('OE8RGL')
    host.pump()
    assert host.events == [('peer', ('N0CALL', 'OE8RGL'))]


def test_a_robust_call_is_the_percent_operator_a_longpath_one_the_bang_and_an_ordinary_one_is_bare():
    asked = []
    link = PtcLink(None, 'N0CALL')
    link._ask = asked.append
    for variant in ('robust', 'longpath', 'normal'):
        link.call('OE8RGL', variant=variant)
        link.peer = None
    assert asked == ['C %OE8RGL', 'C !OE8RGL', 'C OE8RGL']


def test_a_capped_call_sets_mylevel_first_and_restores_it_once_the_link_ends():
    asked = []
    link = PtcLink(None, 'N0CALL')
    link._ask = asked.append
    link.call('OE8RGL', level=3)
    link._ended()
    assert asked == ['C OE8RGL']
    link.call('OE8RGL', level=1)
    assert asked[1:] == ['#MYL 1', 'C OE8RGL']
    link._ended()
    link._ended()
    assert asked[3:] == ['#MYL 3']


def test_p4_opts_one_call_into_pactor_4_and_the_default_stays_p3():
    assert call_options(['NC3Z', 'p4', 'robust']) == (['NC3Z'], 4, 'robust', False)
    asked = []
    link = PtcLink(None, 'N0CALL')
    link._ask = asked.append
    link.call('NC3Z', level=4)
    assert asked == ['#MYL 4', 'C NC3Z']
    link._ended()
    assert asked[2:] == ['#MYL 3'] and link.mylevel == 3


def test_a_station_that_answers_pactor_4_still_places_its_calls_at_p3():
    asked = []
    link = PtcLink(None, 'N0CALL')
    link.mylevel, link._ask = 4, asked.append
    link.call('NC3Z')
    link._ended()
    assert asked == ['#MYL 3', 'C NC3Z', '#MYL 4']


def test_a_station_that_took_none_of_our_pactor3_is_called_in_pactor2():
    asked, said = [], []
    link = PtcLink(None, 'N0CALL')
    link._ask = asked.append
    link.station = SimpleNamespace(untaken_p3=SimpleNamespace(holds=lambda call: call == 'NC3Z'))
    host = PtcCarrier(link, sleep=lambda seconds: None)
    host.notice = said.append
    host.call('NC3Z')
    assert asked == ['#MYL 2', 'C NC3Z'] and len(said) == 1
    link._ended()
    del asked[:]
    host.call('KJ5XF')
    assert asked == ['C KJ5XF'] and len(said) == 1
    link._ended()
    assert link.placed_level(3, 'NC3Z') == 3


def test_a_type4_call_sets_the_entry_type_first_and_restores_it_with_mylevel_once_the_link_ends():
    asked = []
    link = PtcLink(None, 'N0CALL')
    link._ask = asked.append
    link.call('NC3Z', level=2, type4=True)
    assert asked == ['#MYL 2', '#ENTRYT 4', 'C NC3Z']
    link._ended()
    link._ended()
    assert asked[3:] == ['#ENTRYT 6', '#MYL 3']


def test_the_operators_type4_option_goes_with_the_connect():
    link = LevelLink()
    host = PtcCarrier(link, sleep=lambda seconds: None)
    host.call_options = lambda: (None, None, True)
    host.call('NC3Z')
    assert link.type4


@pytest.mark.parametrize('profile, record', [
    ({'NAME': 'Jan', 'QTH': r'Kampen\nAGE: 65'}, '<NAME:Jan>\r\n<QTH:Kampen>\r\nAGE: 65'),
    ({'QTH': r'\nPWR: 50W°'}, 'PWR: 50W°'),
    ({'NAME': 'Jan', 'LOC': 'JO22XN'}, '<NAME:Jan>\r\n<LOC:JO22XN>'),
    ({'NAME': r'Jan\n', 'QTH': r'Kampen\n\n \nAGE: 65\n'}, '<NAME:Jan>\r\n<QTH:Kampen>\r\nAGE: 65'),
])
def test_profile_line_breaks_and_counts(profile, record):
    assert profile_text(profile) == record
    framed = PROFILE.frame(record)
    assert framed == f'{len(record.encode()) + 2} {record}~#'.encode()


def test_profile_counts_are_exact():
    assert PROFILE.frame(profile_text({'QTH': r'Kampen\nPWR: 50W°'})) == b'26 <QTH:Kampen>\r\nPWR: 50W\xc2\xb0~#'
    # Class B, f774ddd2d (K9AJC 12-16 host.jsonl:359): VARA chat counts
    # UTF-16 units, like the peer.
    assert VaraWireProfile().frame(profile_text({'QTH': r'Kampen\nPWR: 50W°'})) == b'23 <QTH:Kampen>\r\nPWR: 50W\xc2\xb0'


def test_an_incoming_link_is_reported_at_once_caller_first():
    link = LevelLink()
    host = PtcCarrier(link, sleep=lambda seconds: None)
    link.peer, link.events = 'OE8RGL', [('connected', 'OE8RGL')]
    host.pump()
    assert host.events == [('peer', ('OE8RGL', 'N0CALL'))]


def test_a_call_being_answered_shows_before_the_caller_names_itself():
    link, said = LevelLink(), []
    host = PtcCarrier(link, sleep=lambda seconds: None)
    host.notice = said.append
    link.answering = True
    host.pump()
    host.pump()
    assert host.events == [('busy', True)]
    assert said == ['answering a call to N0CALL; the link shows once the caller names itself']


def test_an_answered_call_that_never_completes_says_so():
    link, said = LevelLink(), []
    host = PtcCarrier(link, sleep=lambda seconds: None)
    host.notice = said.append
    link.answering = True
    host.pump()
    link.answering = False
    host.pump()
    assert host.events == [('busy', True), ('busy', False)]
    assert said[-1] == 'the call to N0CALL was not completed'


def test_an_answered_call_that_links_is_not_called_incomplete():
    link, said = LevelLink(), []
    host = PtcCarrier(link, sleep=lambda seconds: None)
    host.notice = said.append
    link.answering = True
    host.pump()
    link.answering, link.peer, link.events = False, 'NC3Z', [('connected', 'NC3Z')]
    host.pump()
    assert not [line for line in said if 'not completed' in line]


def sent(label, **fields):
    return dict(label=label, outcome='sent', **fields)


def missed(label, late_ms, backlog_n=None):
    return dict(label=label, outcome='refused', reason='late', late_ms=late_ms, backlog_n=backlog_n)


def narrated(*records, peer='NC3Z', now=0.0):
    clock = SimpleNamespace(now=now)
    transmissions = Transmissions(deque(records), peer=lambda: peer, clock=lambda: clock.now)
    return transmissions, clock


def test_a_connect_upgrade_and_close_explain_every_transmission():
    transmissions, _ = narrated(
        sent('connect->NC3Z'), sent('P1 pkt#1 100Bd 12B'), sent('0x59A LSB'),
        sent('SL1 ENTRY 12B +burst P3 status=0x10 field=00'), sent('CS1 ACK seq=3 [lead-5, tail]'),
        sent('SL2 pkt 24B status=0x21'), sent('CS3 BREAK-IN'), sent('SL1 pkt 0B status=0x80'),
        sent('P1 pkt#2 100Bd 0B QRT'), sent('ID W9SSJ'))
    assert transmissions.lines() == [
        'TX call to NC3Z (P1 100 Bd): sent',
        'TX data pkt 1, 12 B (P1 100 Bd): sent',
        'TX P3 upgrade grant (P1 0x59A): sent',
        'TX P3 entry SL1 (upgrade): sent',
        'TX ACK of pkt 3 (P3 CS1): sent',
        'TX data 24 B (P3 SL2): sent',
        'TX changeover request (P3 CS3): sent',
        'TX QRT to NC3Z (disconnect, P3 SL1): sent',
        'TX QRT to NC3Z (disconnect, P1 100 Bd): sent',
        'TX ID W9SSJ (CW): sent']


def test_a_run_of_identical_misses_is_one_line_once_it_ends():
    entry = 'SL1 ENTRY 12B P3 status=0x10 field=00'
    transmissions, clock = narrated(*[missed(entry, late) for late in (2.1, 37, 9, 4, 12)])
    assert transmissions.lines() == []
    clock.now = Transmissions.QUIET_S
    assert transmissions.lines() == ['TX P3 entry SL1 (upgrade): not keyed ×5 (late 2.1–37 ms)']
    transmissions.records.extend([missed(entry, 3, backlog_n=4800), sent(entry + ' +4.0ms')])
    assert transmissions.lines() == [
        'TX P3 entry SL1 (upgrade): not keyed: late by 3 ms (receive backlog 100 ms)',
        'TX P3 entry SL1 (upgrade): sent']


def test_a_burst_moved_to_a_later_slot_and_a_failed_id_say_so():
    transmissions, _ = narrated(sent('CS2 REPEAT/await seq=1', slot=43, moved_from=(41, 12.5)),
                                dict(label='ID W9SSJ', outcome='error', reason='slot missed'))
    assert transmissions.lines() == [
        'TX repeat request, awaiting pkt 1 (P3 CS2): late to slot 41 by 12.5 ms, keyed on slot 43',
        'TX ID W9SSJ (CW): failed: slot missed']


def test_only_a_cw_id_read_back_low_identifies_the_station():
    calls = []
    transmissions, _ = narrated(dict(label='ID W9SSJ', outcome='unconfirmed'),
                                dict(label='ID W9SSJ', outcome='error', reason='slot missed'),
                                sent('P1 CS2 LSB'), dict(label='ID W9SSJ', outcome='sent'))
    transmissions.identified = calls.append
    assert transmissions.lines() == ['TX ID W9SSJ (CW): sent, key not confirmed',
                                     'TX ID W9SSJ (CW): failed: slot missed',
                                     'TX acknowledge (P1 CS2): sent', 'TX ID W9SSJ (CW): sent']
    assert calls == ['W9SSJ']


def test_only_a_station_id_names_a_call_among_unproto_jobs():
    label = id_label('N0CALL/P', unproto_copies=unproto.COPIES)
    assert label == 'ID N0CALL/P P1 unproto 100Bd x2'
    assert parse_id_label(label) == ('N0CALL/P', True)
    assert parse_id_label(id_label('N0CALL/P')) == ('N0CALL/P', False)
    calls = []
    transmissions, _ = narrated(sent('P1 unproto 100Bd x2 18B'),
                                sent('robust lead 0123abcd + P1 unproto 100Bd x1 32B'), sent(label))
    transmissions.identified = calls.append
    assert transmissions.lines()[-1] == 'TX ID N0CALL/P (P1 unproto): sent'
    assert calls == ['N0CALL/P']


@pytest.mark.parametrize('label', ['ID ', 'ID N0CALL extra', 'ID N0CALL P1 unproto',
                                   'ID N0CALL P1 unproto 100Bd x0', 'ID N0CALL P1 unproto 100Bd x6',
                                   'ID N0CALL P1 unproto 100Bd x2 18B', 'P1 unproto 100Bd x2 18B'])
def test_only_a_whole_id_label_identifies(label):
    assert parse_id_label(label) is None


def test_the_report_keeps_the_station_id_only_with_a_public_callsign():
    from hfmodem.operator.report import forms
    label = id_label('N0CALL', unproto_copies=unproto.COPIES)
    assert forms.label(label) and forms.label(id_label('N0CALL'))
    assert not forms.label(id_label('private', unproto_copies=unproto.COPIES))
    assert not forms.label(label + ' extra')


def received(text, *, seq=1, size=8, speed='P1 100 Bd', breakin=False, recut=False, qrt=False, held=0, repeat=False):
    return dict(direction='rx', repeat=repeat, breakin=breakin, recut=recut, qrt=qrt, seq=seq, size=size, speed=speed, text=text,
                held=held)


def test_each_packet_received_shows_its_text_and_a_run_of_idle_ones_collapses():
    """NC3Z, 2026-12-12: its away tag in two packets, then minutes of Huffman idle fill."""
    idle = [received(b'', seq=n % 4, size=20, speed='P1 200 Bd') for n in range(5)]
    transmissions, _ = narrated(received(b'7 <AWQ>', seq=0, size=7, breakin=True), received(b'~#'),
                                sent('P1 CS2 LSB'), *idle, received(b'hi\r\n"x"', seq=1, size=20, speed='P1 200 Bd'))
    seen = []
    transmissions.peer_idle = lambda: seen.append('idle')
    assert transmissions.lines() == [
        'RX break-in pkt 0, 7 B (P1 100 Bd): "7 <AWQ>"',
        'RX data pkt 1, 8 B (P1 100 Bd): "~#"',
        'TX acknowledge (P1 CS2): sent',
        'RX idle (P1 200 Bd): the peer has nothing to send',
        'RX idle ×5 (P1 200 Bd)',
        'RX data pkt 1, 20 B (P1 200 Bd): "hi\\r\\n\\"x\\""']
    assert seen == ['idle'] * 5


def test_an_idle_run_is_counted_once_it_goes_quiet_and_a_recut_and_qrt_say_so():
    transmissions, clock = narrated(received(b'', size=20, speed='P1 200 Bd'),
                                    received(b'', size=20, speed='P1 200 Bd'))
    assert transmissions.lines() == ['RX idle (P1 200 Bd): the peer has nothing to send']
    clock.now = Transmissions.IDLE_QUIET_S - .1
    assert transmissions.lines() == []
    clock.now = Transmissions.IDLE_QUIET_S
    assert transmissions.lines() == ['RX idle ×2 (P1 200 Bd)']
    transmissions.records.extend([received(b'lo', seq=2, size=20, speed='P1 200 Bd', recut=True),
                                  received(b'', seq=3, held=8), received(b'', seq=3, qrt=True)])
    assert transmissions.lines() == ['RX re-cut pkt 2, 20 B (P1 200 Bd): "lo"',
                                     'RX data pkt 3, 8 B (P1 100 Bd): 8 characters already delivered',
                                     'RX QRT from NC3Z (disconnect, P1 100 Bd)']


def test_an_idle_run_open_when_the_link_ends_is_counted_then():
    link = LevelLink()
    host = PtcCarrier(link, sleep=lambda seconds: None)
    host.transmissions, said = narrated(*[received(b'') for _ in range(3)])[0], []
    host.narrate = said.append
    host.pump()
    assert said == ['RX idle (P1 100 Bd): the peer has nothing to send']
    link.events = [('down', 'link disconnected')]
    host.pump()
    assert said[1:] == ['RX idle ×3 (P1 100 Bd)']


def test_verbose_narrates_through_the_host_and_names_the_beacon():
    link = LevelLink()
    link.unproto = lambda payload, copies, robust=True: None
    host = PtcCarrier(link, sleep=lambda seconds: None)
    host.transmissions, said = narrated()[0], []
    host.narrate = said.append
    host.beacon('20AEN52WXN0CALL')
    host.transmissions.records.append(sent('RUP 0123abcd + P1 unproto 100Bd x2 18B'))
    host.pump()
    assert said == ['TX beacon, 18 B x2 (RUP + P1 unproto 100 Bd): sent']


def test_verbose_names_a_broadcast_keyed_behind_its_robust_lead():
    link = LevelLink()
    link.unproto = lambda payload, copies, robust=True: None
    host = PtcCarrier(link, sleep=lambda seconds: None)
    host.transmissions, said = narrated()[0], []
    host.narrate = said.append
    host._unproto(envelope(3, 'N0CALL', 'ALL', 'UVJWIDQwIG0='))
    host.transmissions.records.append(sent('robust lead 0123abcd + P1 unproto 100Bd x1 32B'))
    host.pump()
    assert said == ['TX broadcast, 32 B x1 (robust lead + P1 unproto 100 Bd): sent']


def test_a_lowercase_subsquare_still_beacons_with_its_rup_frame():
    from hfmodem.shrike import rup
    host = PtcCarrier(LevelLink(), sleep=lambda seconds: None)
    payload = host.beacon('20AEN63bcN0CALL', submit=False)
    assert payload.startswith(b'<1|N0CALL|0A|EN63BC|') and rup.beacon_frame(payload) is not None


def test_locator_free_beacon_carries_the_configured_service_letter():
    host = PtcCarrier(LevelLink(), sleep=lambda seconds: None)
    host.beacon_aux = lambda: '0H'
    payloads = []
    host._unproto = lambda payload: payloads.append(payload)
    host.cq('N0CALL-9')
    assert payloads[0].startswith(b'<1|N0CALL|0H|')


def test_text_queued_when_a_link_drops_never_reaches_the_next_caller():
    from hfmodem.contact import pchat

    def reply(code, data=b'', text=''):
        return SimpleNamespace(channel=pchat.CHANNEL, code=code, data=data, text=text)

    class Ptc:
        stream, state, lines, sent = SimpleNamespace(deadline=0), 4, [], []

        def ask(self, text, channel=None):
            if text != 'G':
                answer = reply(pchat.OK)
            elif channel == 255:
                answer = reply(pchat.MSG, bytes([pchat.CHANNEL + 1]) if self.lines else b'')
            else:
                answer = reply(pchat.LINK, text=self.lines.pop(0)) if self.lines else reply(pchat.OK)
            answer.channel = channel
            return answer

        def status(self):
            return SimpleNamespace(state=self.state, unsent=0, unacked=0, link_events=0)

        def exchange(self, packet):
            self.sent.append(packet)
            return reply(pchat.OK)

    ptc = Ptc()
    link = PtcLink(ptc, 'N0CALL')
    ptc.lines = [f'({pchat.CHANNEL}) CONNECTED to N1AAA via N0CALL']
    link.poll()
    link.write(b'for N1AAA ' * 200)
    link.poll()
    assert ptc.sent and link.outbox
    ptc.state = 0
    link.poll()
    ptc.sent.clear()
    ptc.state, ptc.lines = 4, [f'({pchat.CHANNEL}) CONNECTED to N1BBB via N0CALL']
    link.poll()
    assert link.connected and not ptc.sent


def test_a_packet_sent_again_is_neither_idle_nor_text():
    transmissions, _ = narrated(received(b'', seq=2, size=20, speed='P1 200 Bd', repeat=True))
    seen = []
    transmissions.peer_idle = lambda: seen.append('idle')
    assert transmissions.lines() == ['RX pkt 2 again, 20 B (P1 200 Bd)'] and not seen
