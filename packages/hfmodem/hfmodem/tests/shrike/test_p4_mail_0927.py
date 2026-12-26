# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Scripted gateway audio through the link driver and a real B2F client."""
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.io import wavfile
from scipy.signal import resample_poly

from hfmodem.shrike import arq, compress, onair, p4breakintx, p4robusttx, p4shorttx
from hfmodem.shrike.p4turn import P4Turn
from hfmodem.shrike.ptc import PtcHost, SimPeer
from hfmodem.tests.shrike.test_p4_link_0927 import FS, Stream, Tx
from hfmodem.winlink import B2FSession, MailClient, compose
from hfmodem.tests.shrike import p4_stock_peer as stock

# Continue at the recorded greeting's body carrier.
peer_body = partial(stock.body, cfo=-2.75)
peer_word = partial(stock.word, cfo=-2.75)


def options(monkeypatch, *extra):
    got = []
    monkeypatch.setattr(sys, 'argv', ['onair', '--after-connect', 'p1-robust',
                                     '--p4-link', '--p4-data', 'body', *extra])
    monkeypatch.setattr(onair, 'run', lambda args: got.append(args) or 0)
    assert onair.main() == 0
    return got[0]


@pytest.mark.parametrize('lead', [0, .074])
@pytest.mark.parametrize('ending', ['sent', 'empty', 'unsupported'])
def test_mail_exchange(monkeypatch, capsys, ending, lead):
    monkeypatch.setattr(onair, '_prekey_lead', lambda *a: round(lead * FS))
    args = options(monkeypatch, '--mail-fetch', '--mail-wait-greeting',
                   '--p4-link-timeout', '120', '--p4-entry-timeout', '120')
    stream = Stream(np.zeros(120 * FS))
    tx = Tx(stream)
    receiver = tx.sessrx.p4
    tx.p4_probe.timeout = 120
    tx.p4_link_options = args
    host = PtcHost(SimPeer(), mycall='W9SSJ')
    host.arq.state = arq.State.CONNECTED
    host.arq.role = arq.IRS
    message = compose('W9SSJ', 'SMTP:offline@example.net', 'P4 test', b'hello\r\n',
                      mid='P4TEST0927', date=datetime(2026, 9, 27, tzinfo=timezone.utc))
    session = B2FSession('W9SSJ', target='VE3KPG', comment=False,
                         outbox=[message] if ending != 'empty' else [])
    mail = MailClient(session, host.arq.on_host_data)
    host.app = mail
    mail.link_up()
    tx.p4_link_host, tx.p4_link_mail = host, mail
    closed = []

    class Budget(onair._HoldBudget):
        def close(self, n):
            closed.append(n)
            super().close(n)

    # No --hold is typed, so stock loss bounds the link, not the hold.
    tx.p4_link_budget = Budget(16, p4_limit=False)
    emitted, counts, waves = [], [], []
    transmit = tx._tx

    def transmit_audio(audio, label):
        waves.append(audio.copy())
        transmit(audio, label)

    tx._tx = transmit_audio
    settled = []
    settle = host.arq.settle_bytes

    def check():
        assert host._txbuf == host.arq._buffer_raw
        assert host._txbuf == len(host.arq._outbuf) + len(host.arq._p4_lent)
        counts.append(host._txbuf)

    def ack(wire):
        nonlocal phase, reply
        settled.append(wire)
        settle(wire)
        check()
        if host._txbuf == 0 and not session.done:
            reply = b'FS Y\r' if phase == 'sending' and ending == 'sent' else b'FF\r'
            phase = 'message' if reply.startswith(b'FS') else 'closing'
            place(receiver.clock.next_due + round(1.25 * FS),
                  peer_body(reply, 0))

    monkeypatch.setattr(host.arq, 'settle_bytes', ack)
    fixture = Path(__file__).parent / 'fixtures/p4-breakin/ve3kpg-audio.wav'
    rate, pcm = wavfile.read(fixture)
    first = json.loads(fixture.with_suffix('.json').read_text())['first_chip']
    greeting = resample_poly(pcm[first:].astype(float) / 32768, FS // rate, 1)
    incoming = [
        peer_body(b'no messages\r', 0),
        peer_body(b'[RMS-1.0-B2FHM$]\r', 0),
        peer_body(b'VE3KPG>\r', 0),
    ]
    phase = 'greeting'
    reply = b''

    def place(at, wave):
        # The capture ends with the typed link timeout; so does the peer.
        stream.audio[at:at + len(wave)] = wave[:max(0, len(stream.audio) - at)]

    place(round(.923 * FS), greeting)
    keyed = P4Turn.keyed

    def peer(machine, at=None):
        nonlocal phase, reply
        proposal = keyed(machine, at)
        emitted.append(proposal)
        check()
        at = proposal.stream_sample
        if proposal.kind == 'word':
            if phase == 'greeting' and incoming:
                assert not session.sent_text or not incoming
                wave = incoming.pop(0)
            elif session.sent_text:
                # The gateway's turn ends with the offer bit (k0003 1468.437).
                wave = peer_body(b'', 0x40)
            else:
                wave = p4robusttx.robust_short(13)
            place(at + round(.330 * FS), wave)
        elif proposal.kind == 'normal' and not proposal.payload and not session.done:
            place(at + round(.920 * FS), peer_body(b'', 0x40))
        elif proposal.kind in ('body', 'normal'):
            if proposal.kind == 'body' and proposal.status == 0x40:
                assert session.sent_text
                place(at + round(.920 * FS), peer_body(
                    reply if proposal.state == 'ISS_GRANT' else b'',
                    0 if proposal.state == 'ISS_GRANT' else 0x40))
                phase = 'sending' if phase == 'greeting' else phase
            elif proposal.status == 0x20:
                pass
            else:
                np.testing.assert_array_equal(waves[-1], (
                    p4breakintx.changeover_packet(proposal.payload, proposal.status, word_render='stock')
                    if proposal.kind == 'body' else
                    p4shorttx.short_packet(proposal.payload, proposal.status)))
                if ending == 'unsupported':
                    wave = peer_body(b'cannot decode source', 12)
                elif proposal.status & 0x40:
                    # Row 43: the last normal's offer draws a request, not
                    # a plain ACK (k0003 1488.061 -> 1488.986).
                    wave = peer_body(b'', 0x40)
                else:
                    wave = peer_word('V27' if proposal.status & 1 else 'X27')
                place(at + round(.920 * FS), wave)
        elif proposal.kind == 'short':
            if proposal.value == 37:
                wave = peer_word('V27')
            elif host._txbuf == 0 and not session.done:
                if phase == 'sending' and ending == 'sent':
                    reply = b'FS Y\r'
                    wave = peer_body(reply, 0)
                    phase = 'message'
                else:
                    reply = b'FF\r'
                    wave = peer_body(reply, 0)
                    phase = 'closing'
            else:
                wave = peer_word('X27' if proposal.value == 13 else 'U27')
            place(at + round(.920 * FS), wave)
        return proposal

    monkeypatch.setattr(P4Turn, 'keyed', peer)
    onair._run_p4_link(tx, stream, onair._MasterGrid(
        0, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    check()
    log = capsys.readouterr().out
    assert len(closed) == (0 if ending == 'unsupported' else 1), (log, emitted, session.exchange)
    assert not any(e['event'] == 'Refused' for e in tx.p4_probe.link_events)
    assert len(emitted) >= 4 and all(p.kind == 'word' for p in emitted[:3])
    assert session.remote_sid == '[RMS-1.0-B2FHM$]'
    assert session.remote_text.count('RMS Trimode 1.4.4.0') == 1
    assert not host.arq._p4_lent
    if ending == 'unsupported':
        assert not session.failure and not session.done
        assert tx.p4_probe.stopped is None
        assert 'source-unread' in log
        assert host._txbuf > 0 and not settled
        # Row 28 / rule 1: the Y27 + 0x0c answering our counter body (placed
        # at +0.920) is answered at +0.925, clear of its body. Standing rule
        # (27e2193dd) and row 34: the failed source closes nothing. Row 28:
        # each Y27 counter draws our data body again, however its body
        # matches the one answered (974e5073c), until the typed link timeout.
        first = next(i for i, p in enumerate(emitted) if p.purpose == 'counter-body')
        counter, after = emitted[first], emitted[first + 1:]
        assert after[0].stream_sample - counter.stream_sample == round(.920 * FS) + round(.925 * FS)
        assert all((p.kind, p.purpose, p.status, p.payload) == (
            'body', 'counter-body', counter.status, counter.payload) for p in after)
        assert tx.p4_probe.reason == 'session ceiling'
    else:
        assert '[mail]' in log
        wire = b''.join(settled)
        plain = compress.Supervisor().feed(wire)
        assert session.done and not session.failure
        assert host._txbuf == 0 and host.sent_total == len(plain)
        assert plain.count(session.sid.encode()) == 1
        assert all(field in [p.payload for p in emitted if p.kind in ('body', 'normal')]
                   for field in settled)
        assert b'FC EM ' in plain if ending == 'sent' else b'FF\r' in plain
        assert b'FQ\r' in plain
        assert 'exchange complete' in log
        if ending == 'sent':
            assert session.sent_mids == [message.mid]
        # Rule 8 / row 47: the close answers the request our last offer drew
        # (placed at +0.920) at +0.925, clear of its body.
        first = next(i for i, p in enumerate(emitted) if p.kind == 'body' and p.status == 0x20)
        offer, close = emitted[first - 1], emitted[first]
        assert offer.kind == 'normal' and offer.status & 0x40
        assert close.stream_sample - offer.stream_sample == round(.920 * FS) + round(.925 * FS)


@pytest.mark.parametrize('resolution', ['confirmed', 'contradicted', 'expired'])
@pytest.mark.parametrize('step', ['ladder', 'data'])
def test_partial_ack_waits_for_confirmation_then_uses_the_deferred_slot(step, resolution):
    from hfmodem.tests.shrike.test_p4turn import machine, word
    from hfmodem.shrike.p4observation import Registered
    from hfmodem.shrike.p4turn import State

    turn, queue = machine(data='long' if step == 'ladder' else 'body')
    queue.on_host_data(b'A' * 31 + b'B' * 31)
    if step == 'ladder':
        turn._short(0, 1)
        name = 'U27'
    else:
        turn._data(0)
        name = 'X27'
    turn.keyed()
    early = word(name, round(.920 * FS), partial=True)
    turn.observe(early, now=round(1.13 * FS))
    turn.silence(round(1.176 * FS))
    # Row 13: X27 to the first body keys the next bytes in a c1 normal
    # at body +1.250 (k0003 1456.911 -> 1458.161); d07755b85 proposes it
    # provisionally. Here the whole read misses its notice, so an unkeyed
    # normal still waits for the deferred slot.
    slot = round((1.25 if step == 'ladder' else 2.5) * FS)
    proposal = turn.decide(round(1.176 * FS))
    if step == 'ladder':
        assert turn.keyed().stream_sample == proposal.stream_sample == slot
    else:
        assert (proposal.kind, proposal.stream_sample, proposal.status,
                proposal.payload) == ('normal', round(1.25 * FS), 1, b'B' * 31)
        assert queue._buffer_raw == 62
    turn.observe(word(name if resolution == 'confirmed' else 'Z27',
                      early.observation.stream_sample,
                      outcome=Registered(resolution), replaced=early.observation,
                      answered=None), now=round(1.20 * FS))
    if resolution != 'confirmed':
        assert queue._buffer_raw == 62
        assert bytes(queue._outbuf) + turn.outbox.inflight in (b'A' * 31 + b'B' * 31,
                                                              b'B' * 31 + b'A' * 31)
        assert turn._waiting_ack is None
        return
    if step == 'data':
        proposal = turn.decide(round(2.426 * FS))
    assert proposal.kind == ('long' if step == 'ladder' else 'normal') and proposal.stream_sample == slot
    assert proposal.payload == (b'A'*31+b'B'*31 if step == 'ladder' else b'B'*31)
    assert queue._buffer_raw == (62 if step == 'ladder' else 31)
    if step == 'data':
        stale = word('V27', round(2.170 * FS), partial=True)
        turn.observe(stale, now=round(2.385 * FS))
        turn.keyed()
        turn.observe(word('V27', stale.observation.stream_sample,
                          outcome=Registered.CONFIRMED, replaced=stale.observation,
                          answered=proposal.stream_sample), now=round(2.51 * FS))
        assert turn.state == State.ISS_DATA
        assert queue._buffer_raw == 31 and turn.outbox.inflight == b'B' * 31




@pytest.mark.parametrize('step', ['data', 'peer-close', 'close-silence'])
def test_unresolved_ack_cannot_suspend_retry_or_close_forever(step):
    from dataclasses import replace
    from hfmodem.tests.shrike.test_p4_ack_expiry_0927 import assert_peer_close
    from hfmodem.tests.shrike.test_p4turn import machine, word
    from hfmodem.shrike.p4turn import CYCLE, State

    turn, queue = machine(data='body')
    queue.on_host_data(b'A' * 31)
    turn._data(0)
    turn.keyed()
    onset = round(.920 * FS)
    turn.observe(word('X27', onset, partial=True), now=onset + round(.210 * FS))
    limit = onset + round((.275 + 1.25) * FS)
    # Class B / 925bf5aee, VE3KPG-40 12-17 14:46:09Z: the provisional X27
    # keys the empty successor ahead. Row 7 / rule 3: that credits no body,
    # and the body's read still waits to expire.
    slot = round(1.25 * FS)
    ahead = turn.decide(slot - turn.lead)
    assert (ahead.kind, ahead.stream_sample, ahead.payload, ahead.state) == (
        'normal', slot, b'', State.ISS_HOLD)
    turn.keyed()
    assert turn._waiting_ack == onset and queue.tx_acked_bytes == 0
    if step == 'peer-close':
        turn.state = State.IRS_CLOSE
    elif step == 'close-silence':
        turn.state = State.ISS_CLOSE
        turn.last = replace(turn.last, kind='short', value=37)
        turn.repeats = 2
    if step == 'peer-close':
        turn.last = replace(turn.last, kind='word', word='X27')
        assert_peer_close(turn, limit)
    else:
        turn.silence(limit)
    assert turn._waiting_ack is None
    if step in ('peer-close', 'close-silence'):
        assert turn.state == State.DOWN
        assert turn.reason == ('peer closed' if step == 'peer-close' else 'close silence')
    else:
        keys = []
        for _ in range(40):
            proposal = turn.decide(limit if not keys else
                                   keys[-1].stream_sample + round(CYCLE[keys[-1].kind] * FS) - turn.lead)
            assert proposal is not None
            keys.append(turn.keyed())
            turn.silence(keys[-1].stream_sample + round(CYCLE[keys[-1].kind] * FS) - turn.lead)
        # Rows 2/7, rule 3: the expired read repeats the keyed successor,
        # then the unconfirmed body goes again and fails down after three
        # copies (FAILDOWN 41930659e). Standing rule 27e2193dd, N5TW 12-16
        # 21:17Z: silence never closes the link, and nothing is credited.
        assert [(p.kind, p.payload == b'', p.repeat) for p in keys[:5]] == [
            ('normal', True, True), ('body', False, False), ('body', False, True),
            ('short', True, False), ('short', True, True)]
        assert [p.value for p in keys[3:5]] == [53, 53]
        # Silence holds the announcing short for thirty copies (K4MSU-80
        # 12-19 22:43Z v49, 12-20 06:32Z v60), then the bytes go as a chirp.
        assert [(p.kind, p.value, p.header) for p in keys[5:33]] == [('short', 53, 'B')] * 28
        assert (keys[33].kind, keys[33].payload) == ('normal', b'')
        assert {(p.kind, p.payload) for p in keys[34:]} == {('chirp', b'A' * 22)}
        assert turn.state == State.ISS_DATA and turn.close_context is None
        assert queue.tx_acked_bytes == 0 and queue._buffer_raw == 31
        return
    assert queue._buffer_raw == len(queue._outbuf) == 31
    assert not queue._p4_lent
