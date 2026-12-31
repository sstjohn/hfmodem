# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""BBS directory and file exchange; fake host only, no transmissions."""
import pytest

from hfmodem.contact import vchat as v
from hfmodem.tests.contact.test_vchat import Desk

# First two rows from the p65 screenshot, with its trailing line before >.
LIST = '<BL:current_wx_oh8xat.txt|2026-02-11|8758\nhf_r1_bandplan.pdf|2026-02-05|63366\n>'


def linked():
    desk = Desk()
    desk.flow.dial = 14_106_500
    desk.hear('CONNECTED W9SSJ OH8XAT 500')
    return desk


def test_list_round_trip_fragmented_reply_keeps_lossless_evidence():
    desk = linked()
    desk.session.command('/bbs list')
    assert desk.texts == ['5 <BLR>']
    wire = v.frame_message(LIST)
    for byte in wire[:-1]:
        desk.host.data.incoming.append(bytes([byte]))
    desk.tick()
    assert desk.session.steps is not None
    desk.host.data.incoming.append(wire[-1:])
    desk.tick()
    assert desk.session.steps is None
    assert any('current_wx_oh8xat.txt  2026-02-11  8758 bytes' in line for line in desk.said)
    assert desk.kinds('bbs_directory')[-1]['text'] == LIST
    assert desk.host.client.connected
    assert desk.texts == ['5 <BLR>']


def test_single_row_public_example_and_crlf_screenshot_shape():
    assert v.bbs_files('<BL:hello.txt|2025-01-01|5>') == [v.BBSFile('hello.txt', '2025-01-01', 5)]
    assert len(v.bbs_files(LIST.replace('\n', '\r\n'))) == 2


@pytest.mark.parametrize('text, refusal', [
    ('<BL:>', 'empty or too long'), *((text, 'not understood') for text in (
        '<BL:bad>', '<BL:x|2026-01-01|-1>', '<BL:x|today|1>', '<BL:x|2026-01-01|1|extra>', '<BL:x\x1b|2026-01-01|1>')),
    ('<BL:' + 'a' * 65536 + '>', 'over 64 KiB')],
                         ids=['empty', 'short-row', 'negative-size', 'date', 'extra-field', 'control', 'oversize'])
def test_unknown_or_excessive_directory_preserves_raw_but_does_not_fabricate_entries(text, refusal):
    desk = linked()
    desk.session.command('/bbs list')
    desk.receive(text)
    assert desk.session.steps is None
    assert desk.kinds('bbs_directory')[-1]['text'] == text
    assert f'BBS directory {"" if refusal == "not understood" else "is "}{refusal}; the session log has it' in ' '.join(desk.said)
    assert desk.texts == ['5 <BLR>']


def test_a_board_without_files_says_so():
    desk = linked()
    desk.session.command('/bbs list')
    desk.receive('<BL:No file>')
    assert desk.session.steps is None and desk.host.client.connected
    assert any('OH8XAT has no files to download' in line for line in desk.said)
    assert not any('not understood' in line for line in desk.said)


def test_rejection_and_no_implicit_retry():
    desk = linked()
    desk.session.command('/bbs list')
    desk.receive('<BLJ>')
    assert 'OH8XAT rejected the BBS directory request' in desk.said
    assert desk.texts == ['5 <BLR>']


@pytest.mark.parametrize('state', ['unlinked', 'cf', 'exchange'])
def test_list_warns_on_policy_and_refuses_without_link(state):
    desk = Desk() if state == 'unlinked' else linked()
    if state == 'cf':
        desk.flow.dial = desk.session.calling_hz
    elif state == 'exchange':
        desk.session.steps = iter([.1])
    before = desk.texts[:]
    desk.session.command('/bbs list')
    if state == 'unlinked':
        assert desk.texts == before and desk.kinds('error')
    else:
        assert desk.texts[-1] == '5 <BLR>'
        assert any(line.startswith('Warning:') for line in desk.said)


def test_stop_cancels_wait_but_does_not_claim_request_unsent():
    desk = linked()
    desk.session.command('/bbs list')
    desk.session.command('/stop')
    assert desk.session.steps is None and not desk.session._bbs_waiting
    assert 'the request may still go out' in desk.said[-1]
    desk.receive(LIST)
    assert not desk.kinds('bbs_directory')
    assert desk.host.client.connected


def test_timeout_and_old_reply_cannot_satisfy_a_new_request():
    desk = linked()
    desk.receive(LIST)
    desk.session.command('/bbs list')
    desk.drive()
    assert desk.session.steps is None and not desk.session._bbs_waiting
    assert any('timed out' in line for line in desk.said)
    assert desk.host.client.connected
    assert not desk.kinds('bbs_directory')


def test_bye_and_quit_remain_available_during_bbs_wait():
    for close in ('/bye', '/quit'):
        desk = linked()
        desk.session.command('/bbs list')
        if close == '/quit':
            assert desk.session.command(close) is False
            desk.session.quit()
        else:
            desk.do(close)
        assert not desk.session._bbs_waiting
        assert not desk.host.client.connected
        assert sum('<BLR>' in text for text in desk.texts) == 1


def test_number_without_directory_requires_a_filename():
    desk = linked()
    desk.session.command('/bbs get 1')
    assert desk.texts == []
    assert 'no directory on this link; name the file' in desk.said[-1]
    with pytest.raises(ValueError):
        v.emit_tag('BG', 'hello.txt')


def test_explicit_tag_warns_and_lists_on_calling_frequency():
    desk = linked()
    desk.session.intent = 'call'
    desk.flow.dial = desk.session.calling_hz
    desk.session.command('/tag BLR')
    assert desk.texts == ['5 <BLR>']
    assert 'Warning: still on the calling frequency' in desk.said


def test_directory_row_limit_and_tag_argument_validation():
    with pytest.raises(ValueError, match='too long'):
        v.bbs_files('<BL:' + '\n'.join(['x.txt|2026-01-01|1'] * 501) + '>')
    desk = linked()
    desk.session.command('/tag BLR unexpected')
    assert desk.texts == []
    assert 'takes no value' in desk.said[-1]


@pytest.mark.parametrize('intent', ['call', None])
@pytest.mark.parametrize('frequency', v.CALLING_HZ.values())
def test_list_warns_on_every_configured_calling_frequency(frequency, intent):
    desk = linked()
    desk.session.intent = intent
    desk.flow.dial = frequency
    desk.session.command('/bbs list')
    assert desk.texts == ['5 <BLR>']
    assert any('Warning:' in line and 'calling frequency' in line for line in desk.said)


@pytest.mark.parametrize('ending', ['disconnect', 'eof'])
def test_incomplete_list_is_retained_but_never_rendered(ending):
    desk = linked()
    desk.session.command('/bbs list')
    partial = v.frame_message(LIST)[:-5]
    desk.host.data.incoming.append(partial)
    desk.tick()
    if ending == 'disconnect':
        desk.hear('DISCONNECTED')
    else:
        desk.host.data.incoming.append(b'')
        with pytest.raises(v.HostError, match='closed'):
            desk.tick()
        # The terminal's finally owns quit on socket failure.
        try:
            desk.session.quit()
        except v.HostError:
            pass
    assert not desk.session._bbs_waiting
    assert not desk.kinds('bbs_directory')
    assert desk.kinds('bbs_incomplete')[-1]['text'] == partial.decode()
    assert not any('files (sizes in bytes)' in line for line in desk.said)


def test_mail_transaction_warns_and_allows_bbs_directory_and_named_offer():
    from hfmodem.tests.contact.test_vchat_cf_qsy import advance_mail, parked
    desk = linked()
    parked(desk, 'OH8XAT')
    advance_mail(desk)
    assert desk.session.mail_ack.busy
    before = list(desk.texts)
    desk.session.command('/bbs list')
    desk.session.command('/bbs get weather.txt')
    assert desk.texts[len(before):] == ['5 <BLR>', '16 <BG:weather.txt>']
    assert desk.session.files.active
    assert any(line.startswith('Warning:') for line in desk.said)


@pytest.mark.parametrize('parking', [False, True])
def test_native_file_owner_refuses_deposit_then_resumes_local_mail(parking):
    from hfmodem.tests.contact.test_vchat_cf_qsy import advance_mail, mail_wires, parked
    desk = linked()
    desk.session.files.waiting = True
    desk.session.files.generation = desk.host.client.link_generation
    desk.session.parking.store.configure(parking=parking)
    row = parked(desk, 'OH8XAT')
    advance_mail(desk)
    assert not mail_wires(desk)
    desk.receive('<SM><TO:K1ABC><SBJ:deposit><MSG:must be refused explicitly>')
    assert ('5 <SMF>' if parking else '6 <SMFP>') in desk.texts
    assert len(desk.session.parking.store.records) == 1 and not desk.mailbox.entries()
    desk.session.files.waiting = False
    advance_mail(desk)
    assert len(mail_wires(desk)) == 1
    assert desk.session.parking.store.get(row['id'])['state'] == 'in_flight'


def test_binary_transfer_owns_peek_shaped_bytes_until_application_framing_resumes():
    from types import SimpleNamespace
    desk = linked()
    received = []
    desk.host.client.raw_transfer = SimpleNamespace(raw=lambda direction, data: received.append(data) or True)
    frame = v.frame_message('<VRP>')
    for byte in frame:
        desk.host.data.incoming.append(bytes([byte]))
        desk.tick()
    assert b''.join(received) == frame and '6 <VRPJ>' not in desk.texts
    desk.host.client.raw_transfer = None
    desk.receive('<VRP>')
    assert desk.texts.count('6 <VRPJ>') == 1


def test_remote_bbs_view_pauses_forwarding_refuses_deposits_and_resumes_on_exit():
    from hfmodem.tests.contact.test_vchat_cf_qsy import advance_mail, mail_wires, parked
    desk = linked()
    desk.session.bbs.remote_view = True
    row = parked(desk, 'OH8XAT')
    advance_mail(desk)
    assert not mail_wires(desk)
    desk.receive('<SM><TO:K1ABC><SBJ:deposit><MSG:remote BBS owns this link>')
    assert '5 <SMF>' in desk.texts and len(desk.session.parking.store.records) == 1
    desk.receive('BBS EXIT OK')
    advance_mail(desk)
    assert not desk.session.bbs.owned and len(mail_wires(desk)) == 1
    assert desk.session.parking.store.get(row['id'])['state'] == 'in_flight'


def test_vara_bbs_on_calling_frequency_warns_and_requests_directory():
    desk = linked()
    desk.session.intent = 'call'
    desk.flow.dial = desk.session.calling_hz
    desk.session.command('/bbs list')
    assert desk.texts == ['5 <BLR>']
    assert any('Warning:' in line and 'calling frequency' in line for line in desk.said)
    assert not any('unverified over PACTOR' in line for line in desk.said)


@pytest.mark.parametrize('mode', ['get', 'request'])
@pytest.mark.parametrize('directory', ['missing', 'rejected', 'stale', 'different-name'])
def test_named_file_warns_and_queues_without_a_matching_listing(mode, directory):
    desk = linked()
    if directory == 'rejected':
        desk.session.command('/bbs list')
        desk.receive('<BLJ>')
    elif directory in ('stale', 'different-name'):
        desk.session.files.listed([v.BBSFile('other.txt', '2026-01-01', 1)])
        if directory == 'stale':
            desk.session.files.list_generation -= 1
    before = len(desk.texts)
    desk.session.command(f'/bbs {mode} weather.txt')
    assert desk.texts[before:] == ['16 <BG:weather.txt>']
    assert desk.session.files.waiting
    assert any('Warning:' in line and 'not from a listing' in line for line in desk.said)



def test_named_offer_on_calling_frequency_during_opening_warns_and_queues():
    desk = linked()
    desk.flow.dial = desk.session.calling_hz
    desk.session._opening = True
    desk.session.command('/bbs offer weather.txt')
    assert desk.texts == ['16 <BG:weather.txt>']
    assert desk.session.files.waiting
    assert 'Warning: still on the calling frequency; another exchange is under way' in desk.said



@pytest.mark.parametrize('command', ['/bbs request second.txt', 'operator text'])
def test_pending_offer_warns_and_allows_the_next_operator_command(command):
    desk = linked()
    desk.session.command('/bbs request first.txt')
    desk.session.command(command)
    assert len(desk.texts) == 2
    expected = 'second.txt' if command.startswith('/bbs') else 'operator text'
    assert expected in desk.texts[-1]
    assert any('Warning:' in line and 'offer request is pending' in line for line in desk.said)


@pytest.mark.parametrize('phase', ['opaque', 'receiving'])
def test_active_binary_stream_keeps_its_owner_when_another_file_is_requested(phase):
    from hfmodem.contact import chat_state as state
    from hfmodem.tests.contact.test_chat_controller import adapter, execute
    desk, port, _ = adapter(connected=True)
    setattr(desk.session.files, phase, True)
    before = list(desk.texts)
    _, result = execute(port, state.BBSRequest('other.txt'))
    assert result.state == 'refused'
    assert desk.texts == before and getattr(desk.session.files, phase)



@pytest.mark.parametrize('typed', [False, True])
def test_unresolvable_number_keeps_the_pending_offer_request(typed):
    from hfmodem.contact import chat_state as state
    from hfmodem.tests.contact.test_chat_controller import adapter, execute
    desk, port, _ = adapter(connected=True)
    first, _ = execute(port, state.BBSRequest('first.txt'))
    recorder = desk.session.files.recorder
    if typed:
        _, result = execute(port, state.BBSRequest('1'))
        assert result.state == 'refused'
    else:
        desk.session.command('/bbs request 1')
    assert first.id not in port._results
    assert desk.session.files.recorder is recorder and desk.session.files.waiting
    assert desk.texts == ['14 <BG:first.txt>']
