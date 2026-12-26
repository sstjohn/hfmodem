# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A mail call over two half-duplex modems, including their last turns."""
from contextlib import ExitStack
import random
from types import SimpleNamespace

import pytest

from hfmodem import winlink
from hfmodem.besra.arq.modem import BesraModem
from hfmodem.besra.host import run_server
from hfmodem.core import goodbye
from hfmodem.station.mail import ArdopMail
from hfmodem.winlink import B2FSession, MailClient, compose, limit

from hfmodem.tests.besra.test_burst import TimedAir, exchange, labels, on_burst, pair, run_until
from hfmodem.tests.besra.test_mail import _mail_args


@pytest.mark.parametrize('burst', [False, True], ids=['plain', 'burst'])
@pytest.mark.parametrize('end', [
    'sending', 'receiving', 'silent', 'stall', 'ctrl-g', 'failed', 'done', 'fetch',
])
def test_mail_close(monkeypatch, tmp_path, capsys, burst, end):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path / 'data'))
    air = TimedAir()
    us, peer = (BesraModem(bandwidth=500, burst=burst) for _ in range(2))
    complete = end in ('done', 'fetch')
    body = b'hello\r\n' if complete else random.Random(14).randbytes(12000)
    receiving = end in ('receiving', 'fetch')
    sender, target = ('K7ABC', 'W9SSJ') if receiving else ('W9SSJ', 'K7ABC')
    message = compose(sender, target, 'mail', body, mid='OWN000000001')
    path = tmp_path / 'ours.b2f'
    path.write_bytes(message.render())
    args = _mail_args(tmp_path, mail_send=[] if receiving else [str(path)], mail_timeout=600)
    rms = B2FSession('K7ABC', role='answering', target='W9SSJ',
                     outbox=[message] if receiving else [])
    peer.set_mycall('K7ABC')
    peer.set_listen(True)
    keyed = {us: [], peer: []}
    for modem in keyed:
        def emit(samples, *, label, m=modem, send=modem._emit_samples, **kw):
            keyed[m].append(label)
            return send(samples, label=label, **kw)
        monkeypatch.setattr(modem, '_emit_samples', emit)
        air.join(modem)
    if not burst:
        # The live receive pump holds timers while a frame is on the air.
        us.receive_poll = lambda **kw: air._busy(peer, air.at, air.at + 1)

    def clock():
        return air.clock

    cut = None
    disconnect = us.disconnect

    def closing(**kw):
        nonlocal cut
        if end == 'stall':
            cut = len(keyed[us])
        disconnect(**kw)

    monkeypatch.setattr(us, 'disconnect', closing)

    def advance(seconds):
        nonlocal cut
        air.run(air.clock + seconds)
        assert air.clock < 240, keyed
        if cut is not None or complete or end == 'stall':
            return
        source = peer if receiving else us
        if (source.queued < 3000 or not air._busy(source, air.at, air.at + 1)
                or not source.emitting['payload_bytes']):
            return
        cut = len(keyed[us])
        if end == 'ctrl-g':
            args.leaving.request()
        elif end == 'failed':
            us._observer.client.session._fail('exchange interrupted')
        else:
            monkeypatch.setattr(limit, 'MAIL_CAP_S', int(air.clock))
            if end == 'silent':
                air.modems.remove(peer)

    if end == 'ctrl-g':
        args.leaving = goodbye.Goodbye(goodbye.LONGEST_S, clock=clock)
    monkeypatch.setattr(run_server, 'time', SimpleNamespace(monotonic=clock, sleep=advance))
    monkeypatch.setattr(winlink, 'MailLimit', lambda *a, **kw: limit.MailLimit(*a, clock=clock, **kw))
    client = MailClient(rms, peer.transmit)
    if end == 'stall':
        monkeypatch.setattr(limit, 'MAIL_STALL_S', 8)
        monkeypatch.setattr(client, 'link_up', lambda: None)
    with ExitStack() as stack:
        peer.start(ArdopMail(client))
        stack.callback(peer.stop)
        result = run_server._run_mail(args, us)
        out = capsys.readouterr().out
        if end == 'ctrl-g':
            assert args.leaving.outcome == goodbye.CLOSED
        if burst:
            assert 'BURST-STREAM CONNECTED' in out
        assert result == (0 if complete else 1), out
        sent = keyed[us][cut:]
        assert sent and sent[-1] == 'IDFrame', (keyed, out)
        assert sent.count('IDFrame') == 1
        disc = ' closing' if burst else 'DISC'
        if complete:
            if receiving:
                if burst:
                    assert sent[-2].endswith(' closed')
                assert [p.read_bytes() for p in (tmp_path / 'in').glob('*.b2f')] == [message.render()]
            else:
                assert [m.render() for m in rms.inbox] == [message.render()]
            assert rms.done and 'the exchange finished and the link was closed' in out
        else:
            assert cut is not None
            if burst and end == 'silent':
                assert all(label.endswith(' poll') for label in sent[:-2]), sent
                assert sent[-2].endswith(' abort')
            else:
                assert sent[0].endswith(disc), sent
                assert all(label.endswith(disc) for label in sent[:-1]), sent
            assert not rms.inbox and not list((tmp_path / 'in').glob('*.b2f'))
            if end == 'stall':
                assert 'answers, but no mail has moved' in out
            elif receiving:
                assert 'receiving OWN000000001' in out
            else:
                assert path.read_bytes() == message.render()
                assert us.last_payload_status['discarded'] > 0
                assert 'stays in the outbox' in out
                assert end == 'ctrl-g' or 'OWN000000001 stays in the outbox' in out
        if end == 'silent':
            assert len(sent) == (6 if burst else 5) + 1
            assert 'did not answer' in out and 'the link was closed' not in out
        else:
            closed = 'the operator closed the link' if end == 'ctrl-g' else 'the link was closed'
            assert not peer.connected and closed in out, (keyed, out)
            if not complete:
                assert any(label.endswith(' closed' if burst else 'END') for label in keyed[peer])


@pytest.mark.parametrize('reply', ['data', 'closed', 'silent'])
def test_burst_final_close(monkeypatch, reply):
    air, us, peer, ours, theirs = pair(2000, air=TimedAir(noise=0.))
    try:
        us.burst_connect('K7ABC', 5)
        assert run_until(air, lambda: on_burst(ours) and on_burst(theirs), 40)
        exchange(air, us, peer, ours, theirs, b'hello', b'')
        local, remote = us._burst.stream, peer._burst.stream
        if reply == 'data':
            # A 0.9.2 peer keeps sending data when CLOSING omits FINISHED.
            monkeypatch.setattr(remote, 'cancel', lambda: peer.transmit(b'more' * 100))
        keyed = labels(us, peer)
        if reply == 'silent':
            us.disconnect()
            while not keyed[us]:
                air.step()
                assert air.clock < 40
            assert keyed[us][0].endswith(' closing')
            air.modems.remove(peer)
            assert run_until(air, lambda: len(keyed[us]) == 6, 60)
            us.id_interval_s = 1
        else:
            us.transmit(b'unconfirmed')
            us.disconnect(discard=True)
        assert run_until(air, lambda: not us.connected, 60)
        sent = [label.split()[-1] for label in keyed[us]]
        if reply != 'closed':
            assert sent == ['closing'] * 6 + ['abort', 'IDFrame']
            assert local.outcome == 'lost' and not us.close_acknowledged
            if reply == 'data':
                assert sum(' answer+' in label for label in keyed[peer]) == 6
                assert run_until(air, lambda: not peer.connected, 5)
                assert remote.outcome == 'aborted' and peer.ended == 'peer_abort'
        else:
            assert sent == ['closing', 'IDFrame']
            assert local.outcome == remote.outcome == 'closed' and us.close_acknowledged
            assert not peer.connected
        assert us.confirmed == len(b'hello')
    finally:
        us.stop()
        peer.stop()


@pytest.mark.parametrize('width', [500, 1000, 2000])
def test_discard_during_offer_waits_for_burst_ack(width):
    air, us, peer, _, _ = pair(width, air=TimedAir())
    try:
        us.connect('K7ABC')
        while us.emitting.get('packet_kind') != 'BurstProbe':
            air.step()
            assert air.clock < 15
        probe = air.at
        us.disconnect(discard=True)
        assert run_until(air, lambda: not us.connected and not peer.connected, 18)
        assert us.close_acknowledged
        ack = next(end for m, start, end, _ in air.keyed if m is peer and start > probe)
        assert all(start >= ack for m, start, _, _ in air.keyed
                   if m is us and start > probe)
    finally:
        us.stop()
        peer.stop()
