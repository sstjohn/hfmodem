# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Station identification on Winlink offer turns."""
from dataclasses import replace
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest

from hfmodem.core import config, identification
from hfmodem.shrike import onair
from hfmodem.tests.station.test_listener import listener as listener
from hfmodem.tests.station.test_listener_dispatch import connect
from hfmodem.tests.station.test_listener_mail import mail as mail
from hfmodem.winlink import B2FSession, MailClient, MailScreen, compose


def test_id_in_mail_is_opt_in_and_boolean():
    station = dict(control='local', regulatory='part97', licence='general')
    raw = dict(schema=1, station=station)
    assert config.parse(raw).station.id_in_mail is False
    for value in (True, False):
        station['id_in_mail'] = value
        assert config.parse(raw).station.id_in_mail is value
    for value in (1, 'false', None):
        station['id_in_mail'] = value
        with pytest.raises(config.ConfigError, match='id_in_mail'):
            config.parse(raw)


@pytest.mark.parametrize('role', ['calling', 'answering'])
def test_interval_runs_from_link_up_and_confirmation_through_cr(role):
    now, confirmed, sent = 0, 0, []
    session = B2FSession('W9SSJ', role=role, target='K1ABC', comment=False)
    session.identify_on_turns('n0call', interval=10, clock=lambda: now, confirmed=lambda: confirmed)
    client = MailClient(session, sent.append)
    now = 100
    client.link_up()
    message = compose('K1ABC', 'W9SSJ', 'duplicate', 'already here')
    session.inbox_store.mids.add(message.mid)
    peer = B2FSession('K1ABC', target='W9SSJ', outbox=[message])
    greeting = b'[PEER-1-B2F$]\r; K1ABC DE W9SSJ>\r'
    proposals = peer.feed(greeting)
    offer = proposals[proposals.index(b'FC EM '):]
    now = 109
    client.on_link_data(greeting if role == 'calling' else proposals)
    line = b'; K1ABC DE N0CALL\r'
    assert line not in b''.join(sent)

    def turn(at, expected):
        nonlocal now
        now = at
        before = len(sent)
        client.poll()
        assert len(sent) == before
        client.on_link_data(offer)
        assert sent[before:] == [b'FS -\r' + expected + b'FF\r']

    turn(110, line)
    confirmed = b''.join(sent).index(line) + len(line) - 1
    turn(140, b'')
    now = 150
    confirmed += 1
    client.poll()
    turn(159, b'')
    turn(160, line)
    confirmed = len(b''.join(sent))
    client.poll()
    now = 200
    client.on_link_data(b'FF\r')
    assert sent[-1] == b'FQ\r' and client.done and not session.failure


def test_a_late_login_uses_the_existing_courtesy_line_once():
    session = B2FSession('W9SSJ', target='K1ABC')
    session.identify_on_turns('W9SSJ', since=0, interval=10, clock=lambda: 10, confirmed=lambda: 0)
    assert session.start() == b''
    assert session.feed(b'[PEER-1-B2F$]\rReady>\r') == (
        f';FW: W9SSJ\r{session.sid}\r; K1ABC DE W9SSJ\rFF\r'.encode())


@pytest.mark.parametrize('age', [269, 539])
def test_a_large_offer_waits_for_the_whole_interval(age):
    message = compose('W9SSJ', 'K1ABC', 'message', Random(3).randbytes(3000))
    session = B2FSession('W9SSJ', target='K1ABC', outbox=[message], comment=False)
    session.identify_on_turns('W9SSJ', since=0, interval=540, clock=lambda: age, confirmed=lambda: 0)
    assert session.start() == b''
    proposal = session.feed(b'[PEER-1-B2F$]\rReady>\r')
    assert proposal.startswith(f';FW: W9SSJ\r{session.sid}\rFC EM '.encode())


def caller(mode, messages, sent, ledger, clock, tmp_path, monkeypatch):
    identity = identification.resolve('K1ABC', 'K2ABC')
    if mode == 'pactor':
        session = B2FSession('K1ABC', target='W9SSJ-10', outbox=messages, grid='EN63')
        arq = SimpleNamespace(payload_ledger=ledger, on_host_data=sent.append, clear_unconfirmed=sent.clear)
        return onair._pactor_mail(session, SimpleNamespace(arq=arq), identity, clock=clock)

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[5] / 'tools'))
    import kestrel_connect as kc
    monkeypatch.setattr(kc, 'time', SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(MailScreen, 'start', lambda self: self)
    paths = []
    for message in messages:
        path = tmp_path / message.mid
        path.write_bytes(message.render())
        paths.append(path)
    args = SimpleNamespace(mycall='K1ABC', gateway='W9SSJ-10', mail_send=paths, mail_fetch=False,
                           mail_to='', mail_subject='', mail_password='', mail_sid='')
    hs = SimpleNamespace(payload_ledger=ledger, send=sent.append, clean_tx_buffer=sent.clear,
                         withdraw_tx_buffer=sent.clear)
    client, _ = kc.attach_mail(args, hs, SimpleNamespace(), identity=identity)
    return client


@pytest.mark.parametrize('mode', ['pactor', 'vara'])
@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('replies', [6, 11])
def test_both_ends_send_the_plain_exchange_except_for_due_offers(
        listener, mail, mode, enabled, replies, tmp_path, monkeypatch):
    now = 100
    listener.clock = lambda: now
    path = tmp_path / 'station.toml'
    path.write_text('schema = 1\n[station]\nmycall = "K1ABC"\ngrid = "EN63"\n'
                    'control = "local"\nregulatory = "part97"\nlicence = "general"\n'
                    f'id_interval_s = 10\nid_in_mail = {str(enabled).lower()}\n')
    monkeypatch.setenv(config.STATION_ENV, str(path))
    listener.station.cfg.station = replace(config.load(path).station, mycall='W9SSJ')
    outgoing = [compose('K1ABC', 'W9SSJ', f'out {i}', bytes(range(256))) for i in range(11)]
    back = [compose('W9SSJ', 'K1ABC', f'back {i}', 'reply') for i in range(replies)]
    mail.prepare = lambda peer: (back, mail.received.append)
    sent = ([], [])
    prefix = 17 if mode == 'pactor' else 0
    ledger = SimpleNamespace(accepted=prefix, discarded=0, confirmed=prefix)
    calling = caller(mode, outgoing, sent[0], ledger, listener.clock, tmp_path, monkeypatch)
    confirmed = 23
    listener.hosts[mode] = replace(listener.hosts[mode], write=sent[1].append,
                                   payload_counts=lambda: (23, confirmed))
    calling.link_up()
    connect(listener, mode, 'W9SSJ-10')
    answering = mail.exchanges[mode][1]
    clients = calling, answering
    plain = (B2FSession('K1ABC', target='W9SSJ-10', outbox=outgoing, grid='EN63', comment=mode == 'pactor'),
             B2FSession('W9SSJ-10', role='answering', target='K1ABC', outbox=back, client_sid='LOCAL-7.3',
                        greeting_sid_first=True, forward=['W9SSJ']))
    lines = b'; W9SSJ-10 DE K2ABC\r', b'; K1ABC DE W9SSJ\r'
    assert not sent[0] and sent[1] == [plain[1].start()]
    for step in range(40):
        now += 100
        receiver = step % 2
        sender = 1 - receiver
        packet, = sent[sender]
        sent[sender].clear()
        if sender:
            confirmed += len(packet)
        else:
            ledger.confirmed += len(packet)
        clients[sender].poll()
        assert not sent[sender]
        client = clients[receiver]
        client.on_link_data(packet)
        client.session.wait_saved()
        client.poll()
        expected = plain[receiver].feed(packet)
        if enabled and not expected.startswith(b'\x01'):
            for command in (b'FC EM ', b'FF\r'):
                if command in expected:
                    expected = expected.replace(command, lines[receiver] + command, 1)
                    break
        assert sent[receiver] == ([expected] if expected else [])
        if not expected:
            break
    for client, messages in ((calling, back), (answering, outgoing)):
        assert client.done and not client.session.failure
        assert [m.render() for m in client.session.inbox] == [m.render() for m in messages]
