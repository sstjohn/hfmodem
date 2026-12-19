# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG 04:50Z: standing IRS words through an unfinished greeting draw the
empty request; we waited for the mail client and closed after 24 copies.

The PCM ends before the greeting resumes. It cannot prove delivery of a mail
message.
"""
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import arq, onair, p4oracle
from hfmodem.shrike.p4observation import Kind, Observation, Registered
from hfmodem.shrike.p4receiver import Emission, Role
from hfmodem.shrike.p4turn import State
from hfmodem.shrike.ptc import PtcHost, SimPeer
from hfmodem.tests import evidence
from hfmodem.tests.shrike.p4_declared_clock_1111 import declared_time
from hfmodem.tests.shrike.test_p4_client_turn_1125 import STOCK, STOCK_LINK, SID, at, hear, hear_body
from hfmodem.tests.shrike.test_p4_link_0927 import FS, Stream, Tx
from hfmodem.tests.shrike.test_p4_offered_turn_1128 import step
from hfmodem.tests.shrike.test_p4turn import machine, word
from hfmodem.winlink import B2FSession, MailClient, compose
from hfmodem.tests.shrike.test_p4_greeting_resegment_1010 import GOOD, packet

FX = Path(__file__).with_name('fixtures') / 'p4-v27-turn-1204'
META = evidence.source_fixture_manifest(FX / 'provenance.json')
GREETING = b'RMS Trimode 1.4.4.2\r\nW9SSJ has '
# Confirmed/new V27 onsets from this capture's p4-probe.json, through the
# original 24-copy close trigger (57.863 s). Same 48 kHz clock as provenance.
STANDING_V27 = (1397443, 1457435, 1517452, 1577487, 1637505, 1697503,
                1757447, 1817483, 1877448, 1937440, 1997447, 2057440,
                2117438, 2177427, 2237432, 2297427, 2357472, 2417418,
                2477423, 2537420, 2597427, 2657428, 2717425, 2777425)


def key(m, rx, due):
    p = m.decide(due - m.lead)
    assert p is not None and m.can_key(p)
    m.keyed(p.stream_sample)
    rx.note_emission(Emission(p.kind, Role.IRS if p.kind == Kind.WORD else Role.ISS,
                             p.stream_sample, .244 if p.kind == Kind.WORD else .798,
                             packet_reply=p.kind == Kind.BODY))
    rx.sync_peer_watch(m.peer_watch)
    return p


def after_control(*, ready=False):
    if META is None:
        evidence.require_input(FX / 'provenance.json')
    from hfmodem.shrike.p4receiver import P4Receiver
    m, a = machine(role='irs', data='long', managed_application=True, prekey_lead=.025, **STOCK)
    rx = P4Receiver(FS, admitted=True, breakin=True)
    hear_body(m, rx, META['greeting_onset'], GREETING, 0)
    key(m, rx, META['greeting_onset'] + at(.926))
    for row in META['controls']:
        obs = Observation(Kind.SHORT, FS, 0, row['onset'], row['onset'], .758,
                          0., .57, value=row['value'], header='A', placed=True, walsh_peak=64)
        hear(m, rx, obs)
        key(m, rx, row['onset'] + at(.926))
    m.allow_breakin = ready
    if ready:
        a.on_host_data(SID)
    # Class B, rows 35b/36: VE3KPG-40 12-12 19:39Z, K4MSU-80
    # 12:52Z and WS8EOC-40 14:23Z retain U27 across announcements.
    assert m.last.word == 'U27' and m.last.peer_control == 60
    return m, a, rx


def idle_turn(p):
    # Row 46 / W05 05:24Z (2d6917fd8): a standing V27 run hands us the
    # turn; with nothing to send we start idle v13, not an empty request.
    return (p.kind, p.value, p.payload, p.state) == (Kind.SHORT, 13, b'', State.ISS_LADDER)


def hear_v27(m, rx, onset, **changes):
    obs = word('V27', onset, extent=.243, responds_to=None).observation
    hear(m, rx, replace(obs, **changes))


def first_word(m, rx):
    hear_v27(m, rx, META['local_words'][0])
    due = m.last.stream_sample + at(1.25)
    m.silence(due - m.lead)
    repeat = key(m, rx, due)
    assert (repeat.kind, repeat.word) == (Kind.WORD, 'U27')
    return repeat


def test_a_standing_v27_run_with_bytes_queued_hands_us_the_turn():
    # A gateway standing on V27 has yielded and waits for a packet: WS8EOC-80
    # 12-12 04:48Z stood V27 35 times behind our words and K4MSU-80 12-11
    # 23:26Z 34 s, both unanswered. No tape shows a request keyed there; the
    # granted side keys v13 0.325 s after the V27 and runs its ladder.
    m, a, rx = after_control(ready=True)
    first_word(m, rx)
    onset = META['local_words'][1]
    hear_v27(m, rx, onset)
    due = m.last.stream_sample + at(1.25)
    short = key(m, rx, due)
    assert (short.kind, short.value, short.header) == (Kind.SHORT, 13, 'A')
    assert short.stream_sample == due
    short = step(m, rx, 'X27', short)
    assert (short.kind, short.value) == (Kind.SHORT, 60)
    data = step(m, rx, 'U27', short)
    assert data.kind == Kind.LONG and data.payload == SID
    assert a.tx_acked_bytes == 0  # ladder words never acknowledge bytes
    assert a._buffer_raw == len(SID)


@pytest.mark.parametrize('queue', ['empty', 'gated', 'drained'])
def test_standing_v27_hands_us_an_idle_turn_before_mail_is_ready(queue):
    m, a, rx = after_control()
    if queue == 'gated':
        a.on_host_data(b'link setup, not a mail reply')
    m.allow_breakin = queue == 'drained'  # Historical sent_text is not queued data.
    for copies, onset in enumerate(STANDING_V27, 1):
        hear_v27(m, rx, onset)
        due = m.last.stream_sample + at(1.25)
        m.silence(due - m.lead)
        answer = key(m, rx, due)
        if answer.kind != Kind.WORD:
            break
        assert (answer.word, answer.state) == ('U27', State.IRS_ANSWER)
    assert copies == 2
    assert idle_turn(answer)
    assert not m.app_done and m.close_context is None
    assert a.tx_acked_bytes == 0


@pytest.mark.parametrize('kind', [Kind.NORMAL, Kind.LONG])
def test_queued_mail_waits_for_peer_data_to_finish_even_after_scheduling_deadline(kind):
    m, a = machine(role='irs', data='long', managed_application=True, **STOCK)
    a.on_host_data(SID)
    # A full field: a padded one would draw the request while bytes wait.
    width = 40 if kind == Kind.NORMAL else 69
    incoming = packet(kind, 10., 0, (b'peer header still incomplete ' * 3)[:width], width=width)
    m.observe(incoming, now=at(10.))
    due = at(10.) + round(m.t[kind] * FS)
    ack = m.decide(due - m.lead)
    assert ack.kind == Kind.WORD
    m.keyed()
    for i in range(1, 5):
        due += at(3.75 if kind == Kind.LONG else 1.25)
        m.reschedule_breakin(due - m.lead)
        m.silence(due - m.lead, answer_due=due)
        reply = m.decide(due - m.lead)
        assert reply.kind == Kind.WORD and reply.state == State.IRS_ANSWER
        assert m.can_key(reply)
        m.keyed()
    assert a._buffer_raw == len(SID) and a.tx_acked_bytes == 0


@pytest.mark.parametrize('ready', [False, True])
def test_control_copy_limit_is_not_mail_turn_completion(ready):
    m, a, rx = after_control(ready=ready)
    m.v53_hold = 3
    for i in range(1, 7):
        onset = META['controls'][-1]['onset'] + at(1.25) * i
        obs = Observation(Kind.SHORT, FS, 0, onset, onset, .758, 0., .57,
                          value=53, header='A', placed=True, walsh_peak=64)
        m.observe(rx.register(obs), now=onset+at(.81))
        due = onset+round(m.t[Kind.SHORT]*FS)
        phase = m._announced_phase
        if phase is not None:
            first = phase.onset+round(m.t[phase.kind]*FS)
            owned = first+round((due-first)/phase.cycle)*phase.cycle
            if abs(due-owned) > at(.035):
                assert m.decide(due-m.lead) is None
                assert not m.app_done and m.close_context is None
                continue
            due = owned
        reply = key(m, rx, due)
        assert (reply.kind, reply.word, reply.state) == (Kind.WORD, 'U27', State.IRS_ANSWER)
        assert not m.app_done and m.close_context is None
    assert a.tx_acked_bytes == 0


def test_new_body_source_supersedes_an_older_offer_before_mail_is_queued():
    m, a = machine(role='irs', data='long', managed_application=True, **STOCK)
    for kind, seconds, status, data, width in [
        (Kind.LONG, 10., 0x40, b'', 69),
        (Kind.BODY, 13.75, 0, b'new peer header fragment', 31),
    ]:
        m.observe(packet(kind, seconds, status, data, width=width), now=at(seconds))
        due = at(seconds) + round(m.t[kind] * FS)
        reply = m.decide(due - m.lead)
        # k0003 1480.887: a long's offer draws the 0x40 body, bytes or none.
        assert (reply.kind, reply.status) == ((Kind.BODY, 0x40) if kind == Kind.LONG
                                              else (Kind.WORD, 0))
        m.keyed()
    a.on_host_data(SID)
    m.reschedule_breakin(due + at(3.75) - m.lead)
    assert m._next is None or m._next.kind == Kind.WORD
    assert not m._peer_data_complete()


def test_recorded_k4msu_greeting_acks_every_packet_and_its_idle_fill():
    m, a = machine(role='irs', data='long', managed_application=True, **STOCK)
    message = compose('W9SSJ', 'SMTP:offline@example.net', 'Turn regression', b'hello\r\n',
                      mid='P4TURN1204', date=datetime(2026, 12, 4, tzinfo=timezone.utc))
    mail = MailClient(B2FSession('W9SSJ', target='K4MSU', outbox=[message]), a.on_host_data)
    m.adapter.host = SimpleNamespace(deliver=mail.on_link_data, supervisor=lambda *args: None)
    mail.link_up()
    answers = []
    for kind, seconds, status, data in GOOD:
        reg = packet(kind, seconds, status, data, width=len(data))
        m.observe(reg, now=at(seconds))
        m.allow_breakin = bool(mail.session.sent_text)
        due = at(seconds) + round(m.t[kind] * FS)
        reply = m.decide(due - m.lead)
        assert reply is not None and m.can_key(reply)
        assert reply.stream_sample == due
        answers.append((reply.kind, reply.word, reply.state))
        m.keyed()
        if seconds < 38.493:
            assert not mail.session.sent_text and not mail.session.proposals and a._buffer_raw == 0
    # Class B / rule 3, KB5LZK 05:33Z and WS8EOC-80 12-17
    # 14:14:47Z: c2/c0 copies retain their taking X27. The padded
    # c1 at 38.493 draws the request and the fill behind it asks again under
    # the watch with Y27: gateways granted requests keyed to fill or
    # part-filled packets without the offer bit (WS8EOC 09-29 23:27Z, 11-28;
    # K4MSU 12-12 02:35Z; WS8EOC 12-12 04:48Z).
    assert answers[:7] == [(Kind.WORD, word, State.IRS_ANSWER) for word in
                           ['X27', 'V27', 'X27', 'X27', 'V27', 'X27', 'X27']]
    assert answers[7:] == [(Kind.BODY, None, State.IRS_BREAKIN),
                           (Kind.WORD, 'Y27', State.IRS_BREAKIN)]
    assert mail.session.remote_sid == '[WL2K-5.0-B2FWIHJM$]'
    assert b'FC EM P4TURN1204 ' in bytes(a._outbuf) and a.tx_acked_bytes == 0
    assert len(mail.session.proposals) == 1


@pytest.mark.parametrize('revoked', ['drained', 'gated'])
def test_prepared_turn_request_keys_without_mail(revoked):
    m, a, rx = after_control()
    first_word(m, rx)
    hear_v27(m, rx, META['local_words'][1])
    request = m.decide(m._next.stream_sample - m.lead)
    assert idle_turn(request) and m.can_key(request)
    if revoked == 'drained':
        a._outbuf.clear()
    else:
        m.allow_breakin = False
    assert m.can_key(request) and request.payload == b''
    assert a.tx_acked_bytes == 0


@pytest.mark.parametrize('changes', [dict(provisional=True), dict(weak=True), dict(unexpected=True),
                                     dict(cfo_hz=113.), dict(extent_s=.798), dict(word='X27')])
def test_nonqualifying_second_word_keeps_the_packet_turn(changes):
    m, _, rx = after_control()
    first_word(m, rx)
    hear_v27(m, rx, META['local_words'][1], **changes)
    assert m.peer_phase is not None
    assert m._next is None or m._next.kind == Kind.WORD


def test_peer_control_between_words_breaks_the_run():
    m, _, rx = after_control(ready=True)
    first_word(m, rx)
    onset = META['controls'][-1]['onset'] + at(2.5)
    obs = Observation(Kind.SHORT, FS, 0, onset, onset, .758, 0., .57,
                      value=60, header='B', placed=True, walsh_peak=64)
    hear(m, rx, obs)
    key(m, rx, onset + at(.926))
    hear_v27(m, rx, META['local_words'][2])
    assert m.peer_phase is not None
    assert m._next is None or m._next.kind == Kind.WORD


@pytest.mark.parametrize('case', ['duplicate', 'expired', 'stale-response', 'off-grid', 'late', 'gap'])
def test_invalid_or_late_word_cannot_open_the_turn(case):
    m, _, rx = after_control()
    first_word(m, rx)
    onset = META['local_words'][1]
    if case == 'duplicate':
        onset = META['local_words'][0]
    elif case == 'off-grid':
        onset += at(.25)
    elif case == 'gap':
        onset += at(1.25)
    reg = word('V27', onset, extent=.243, responds_to=None)
    if case == 'expired':
        reg = replace(reg, outcome=Registered.EXPIRED)
    elif case == 'stale-response':
        reg = replace(reg, response_generation=123, response_owner=rx)
    m.observe(reg, now=onset + at(.34 if case == 'late' else .27))
    assert m.peer_phase is not None
    assert m._next is None or m._next.kind == Kind.WORD


def test_off_carrier_first_word_cannot_seed_a_run():
    m, _, rx = after_control()
    hear_v27(m, rx, META['local_words'][0], cfo_hz=113.)
    due = m.last.stream_sample + at(1.25)
    m.silence(due-m.lead)
    key(m, rx, due)
    hear_v27(m, rx, META['local_words'][1])
    assert m.peer_phase is not None
    assert m._next is None or m._next.kind == Kind.WORD


@pytest.mark.parametrize('extent', [.230, .239])
@pytest.mark.parametrize('evidence', [dict(symbols_read=27), dict(word_span_supported=True),
                                      dict(symbols_read=27, word_span_supported=True)])
def test_measured_short_words_keep_peer_protection_despite_full_word_evidence(extent, evidence):
    m, _, rx = after_control()
    phase, watch = m.peer_phase, m.peer_watch
    for onset in META['local_words'][:2]:
        hear_v27(m, rx, onset, extent_s=extent, **evidence)
        assert m.peer_phase is phase and m.peer_watch is watch
        assert m._next is None or m._next.kind == Kind.WORD
        due = m.last.stream_sample + at(1.25)
        m.silence(due - m.lead)
        reply = key(m, rx, due)
        assert (reply.kind, reply.word) == (Kind.WORD, 'U27')
    assert not m._held_v27_run


@pytest.mark.parametrize('extent,evidence', [(.240, {}), (.243, {}),
    (None, dict(symbols_read=27)), (None, dict(word_span_supported=True))])
def test_complete_word_evidence_still_admits_the_control_handshake(extent, evidence):
    m, _, rx = after_control()
    hear_v27(m, rx, META['local_words'][0], extent_s=extent, **evidence)
    due = m.last.stream_sample + at(1.25)
    m.silence(due - m.lead)
    key(m, rx, due)
    onset = META['local_words'][1]
    hear_v27(m, rx, onset, extent_s=extent, **evidence)
    due = m.last.stream_sample + at(1.25)
    reply = key(m, rx, due)
    assert idle_turn(reply)


def test_valid_refinement_after_our_repeat_preserves_control_run_credit():
    m, _, rx = after_control()
    first_word(m, rx)
    obs = replace(rx.observations[-1], word_span_supported=True)
    refinement = rx.register(obs)
    assert refinement.outcome == Registered.ENRICHED
    m.observe(refinement, now=m.last.stream_sample + at(.244))
    hear_v27(m, rx, META['local_words'][1])
    assert idle_turn(m._next)


@pytest.mark.parametrize('changes,outcome', [
    (dict(extent_s=.230), Registered.EXTENDED),
    (dict(cfo_hz=113.), Registered.ENRICHED),
])
def test_disqualifying_word_refinement_resets_control_run(changes, outcome):
    m, _, rx = after_control()
    onset = META['local_words'][0]
    hear_v27(m, rx, onset, symbols_read=27)
    assert m._held_v27_run == [onset]
    obs = replace(rx.observations[-1], **changes)
    refinement = hear(m, rx, obs)
    assert refinement.outcome == outcome and refinement.replaced is not None
    assert not m._held_v27_run
    due = m.last.stream_sample + at(1.25)
    m.silence(due - m.lead)
    key(m, rx, due)
    hear_v27(m, rx, META['local_words'][1])
    assert m.peer_phase is not None
    assert m._next is None or m._next.kind == Kind.WORD
    due = m.last.stream_sample + at(1.25)
    m.silence(due - m.lead)
    key(m, rx, due)
    hear_v27(m, rx, META['local_words'][2])
    assert idle_turn(m._next)


@pytest.mark.parametrize('supporting_word', [0, 1])
@pytest.mark.parametrize('changes,outcome', [
    (dict(extent_s=.230), Registered.EXTENDED),
    (dict(cfo_hz=113.), Registered.ENRICHED),
])
def test_disqualifying_support_withdraws_prepared_control_request(supporting_word, changes, outcome):
    m, a, rx = after_control()
    first_word(m, rx)
    phase, watch, consumed = m.peer_phase, m.peer_watch, m._peer_consumed
    hear_v27(m, rx, META['local_words'][1])
    request = m.decide(m._next.stream_sample - m.lead)
    assert idle_turn(request) and m.can_key(request)
    assert m.peer_phase is None
    obs = next(o for o in rx.observations
               if o.stream_sample == META['local_words'][supporting_word])
    refinement = rx.register(replace(obs, **changes))
    assert refinement.outcome == outcome and refinement.replaced is not None
    # Preparation can precede a final decode refinement at the physical key.
    m.observe(refinement, now=request.stream_sample)
    assert not m.can_key(request)
    assert m._next is None or m._next.kind == Kind.WORD
    assert m.peer_phase is phase and m.peer_watch is watch
    assert m._peer_consumed == consumed and m.state == State.IRS_ANSWER
    assert not m._held_v27_run
    assert a._buffer_raw == 0 and a.tx_acked_bytes == 0
    m.silence(request.stream_sample - m.lead)
    reply = key(m, rx, request.stream_sample)
    assert (reply.kind, reply.word, reply.state) == (Kind.WORD, 'U27', State.IRS_ANSWER)


@pytest.mark.parametrize('supporting_word', [0, 1])
def test_valid_refinement_keeps_prepared_control_request_keyable(supporting_word):
    m, _, rx = after_control()
    first_word(m, rx)
    # Re-reading a credited word adds no credit and does not invalidate it.
    hear_v27(m, rx, META['local_words'][0])
    hear_v27(m, rx, META['local_words'][1])
    request = m.decide(m._next.stream_sample - m.lead)
    assert m.can_key(request)
    obs = next(o for o in rx.observations
               if o.stream_sample == META['local_words'][supporting_word])
    refinement = rx.register(replace(obs, word_span_supported=True))
    assert refinement.outcome == Registered.ENRICHED
    m.observe(refinement, now=request.stream_sample)
    assert m.can_key(request) and m._next is request
    assert m.peer_phase is None
    m.keyed(request.stream_sample)
    assert idle_turn(m.last) and m.last.control_run is None
    # Once keyed, later evidence cannot roll the actual emission back.
    m.observe(rx.register(replace(refinement.observation, extent_s=.230)),
              now=request.stream_sample + at(.798))
    assert m.state == State.ISS_LADDER and m.peer_phase is None


def test_prepared_control_request_rechecks_response_lease_at_key():
    m, _, rx = after_control()
    first_word(m, rx)
    phase = m.peer_phase
    onset = META['local_words'][1]
    reg = rx.register(word('V27', onset, extent=.243, responds_to=None).observation)
    rx.train_lease = SimpleNamespace(generation=123, active=m.last.stream_sample)
    m.observe(replace(reg, responds_to=m.last.stream_sample,
                      response_generation=123, response_owner=rx), now=onset + at(.275))
    request = m.decide(m._next.stream_sample - m.lead)
    assert m.can_key(request) and m.peer_phase is None
    # No new word observation is needed for its response authority to expire.
    rx.revoke_train()
    assert not m.can_key(request)
    assert m.peer_phase is phase and m._next is None


def test_pending_peer_burst_prevents_turn_entry():
    m, _, rx = after_control()
    first_word(m, rx)
    onset = META['controls'][-1]['onset'] + at(2.5)
    # An acquired but unread long owns its physical span before CRC.
    obs = Observation(Kind.LONG, FS, 0, onset, onset, 3.3, 0., .57,
                      provisional=True, placed=True)
    m.observe(rx.register(obs), now=onset + at(.7))
    hear_v27(m, rx, META['local_words'][1])
    assert m.peer_phase is not None
    assert m._next is None or m._next.kind == Kind.WORD


def test_two_independent_recordings_resolve_the_same_bare_v27_run():
    if META is None:
        evidence.require_input(FX / 'provenance.json')
    for row, onsets, cfo in [(META['files'][0], [n/FS for n in META['local_words']], .49),
                             (META['files'][1], META['witness_words_s'], -.2)]:
        pcm = onair.session.load_wav(str(FX/row['file']), FS)
        origin = round(row['start_sample'] * FS / row['sample_rate'])
        assert len(pcm) == (row['samples'] * FS + row['sample_rate'] - 1) // row['sample_rate']
        for onset in onsets[:3]:
            obs = p4oracle.word_at(pcm, FS, origin, onset-origin/FS, cfo_hz=cfo,
                                   carrier_offsets={}, whole=True)
            assert obs is not None and obs.word == 'V27' and not obs.provisional
            assert obs.score > .95
            assert obs.stream_sample == pytest.approx(onset*FS, abs=at(.002))
            if row['file'] == 'witness.flac':
                assert obs.extent_s == pytest.approx(.243, abs=.015)


@pytest.mark.parametrize('setup', [b'', b'queued link setup'])
@pytest.mark.parametrize('wait_greeting', [False, True])
def test_arm_pcm_with_real_mail_client_waits_for_complete_greeting(wait_greeting, setup):
    if META is None:
        evidence.require_input(FX / 'provenance.json')
    row = META['files'][0]
    audio = np.r_[np.zeros(row['start_sample']), onair.session.load_wav(str(FX/'stream.flac'), FS)]
    for e in META['emissions']:
        audio[e['audio_start']:e['audio_end']] = 0
    live = Stream(audio)
    live.pos = row['start_sample']
    tx = Tx(live)
    tx.settle = .037
    tx.p4_probe.emissions = [META['opening'].copy()]
    tx.p4_probe.values = (7, 38)
    vars(tx.p4_link_options).update(STOCK_LINK, p4_data='long',
                                  p4_link_timeout=(len(audio)-live.pos)/FS,
                                  mail_wait_greeting=wait_greeting)
    host = PtcHost(SimPeer(), mycall='W9SSJ')
    host.arq.state, host.arq.role = arq.State.CONNECTED, arq.IRS
    if setup:
        host.arq.on_host_data(setup)
    mail = MailClient(B2FSession('W9SSJ', target='VE3KPG'), host.arq.on_host_data)
    host.app = mail
    mail.link_up()
    tx.p4_link_host, tx.p4_link_mail = host, mail
    transmit = tx._tx

    def emit(wave, label):
        transmit(wave, label)
        live.pos = max(live.pos, tx.tx_end)

    tx._tx = emit
    with declared_time(live.sample_now, fs=FS):
        onair._run_p4_link(tx, live, onair._MasterGrid(META['opening']['audio_start'] % 60000,
            60000, 0, packet_n=36000, cs_n=12000, d_max_n=at(.04)))
    keys = [e for e in tx.p4_probe.link_events if e['event'] == 'Keyed']
    controls = [h['value'] for h in tx.p4_probe.heard
                if h['kind'] == Kind.SHORT and not h['provisional']]
    assert controls == [61, 60]
    assert not mail.session.sent_text and host.arq._buffer_raw == len(setup)
    assert not [e for e in keys if e.get('payload')]
    assert mail.session.stage == 'awaiting greeting' and not mail.session.proposals
    # Past our request the tape's words answered U27s on air.
    after = [e for e in keys if e['at'] > META['greeting_onset']]
    request = next(i for i, e in enumerate(after) if e['kind'] != Kind.WORD)
    assert all(e['kind'] == Kind.WORD and e['state'] == State.IRS_ANSWER for e in after[:request])
    assert (after[request]['kind'], after[request]['value'], after[request]['state']) == (
        Kind.SHORT, 13, State.ISS_LADDER)
    assert not [e for e in tx.p4_probe.link_events if e['event'] == 'Refused']
    for e in tx.p4_probe.emissions:
        if e['audio_start'] >= META['local_words'][0]:
            for onset in META['local_words']:
                assert e['audio_end'] + at(.04) <= onset or e['audio_start'] - at(.04) >= onset + at(.244)
