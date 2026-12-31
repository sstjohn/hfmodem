# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import ExitStack
from types import SimpleNamespace as NS
import time

import pytest

from hfmodem.bbs.config import BBSConfig
from hfmodem.bbs.core import BBSCore
from hfmodem.bbs.store import Store
from hfmodem.contact.chat_channels import MODES, mode_list, vara_channel
from hfmodem.contact.chat_link import CallingRecord
from hfmodem.contact.vchat import Flow, Session, VMail
from hfmodem.core.config import Listener as Config
from hfmodem.sabir.arq import wire
from hfmodem.sabir.offair import to_analytic
from hfmodem.station.arbiter import Identity, TxArbiter
from hfmodem.station.link import SabirLink
from hfmodem.station.listener import Listener, Service
from hfmodem.station.listener_chat import Bridge, linked_retune_adapter, plan, retire_client
from hfmodem.mailroom.chat import ChatRows
from hfmodem.tests.bbs.test_core import Game, settle
from hfmodem.tests.core.test_arbiter import Card, LineRig


def station(own, root, call, core=None):
    card = Card()
    card.subscribe = lambda lane, **kw: lane
    card.unsubscribe = lambda lane: None
    rig = LineRig(card)
    rig.hz = 14105000
    rig.dial = lambda: rig.hz
    arb = TxArbiter(card, rig, identity=Identity(call))
    own.callback(arb.close)
    cfg = NS(declared_power_w=1, listener=Config(), rig=NS(max_key_s=30., ptt=NS(settle_s=0)))
    owner = NS(arbiter=arb, rig=rig, audio=card, cfg=cfg)
    lane = SabirLink(owner)
    owner.lanes = {'sabir': lane}
    arb.active_protocols = lambda: ('sabir',) if lane.active else ()
    air = lane.air
    frames, completed = [], []
    def finish():
        completed.append((air.kind, air.identifying, air.contact.token))
        frames.append(card.pending[0])
        return Card.finish_burst(card)
    card.finish_burst = finish
    bridge = Bridge('sabir', call)
    bridge.native = bridge.carrier.mount(bridge, lane, arb.authority('chat'), lambda: True, own)
    listener = bridge.listener = Listener(owner, {'sabir': bridge.host}, mycall=call)
    own.callback(listener.close)
    channel = vara_channel()
    listener._busy = lambda form: (None, None, None)
    listener.channel, listener.dial_hz = channel, rig.hz
    assert not listener._ceilings(channel, ('sabir',))
    client = bridge.factory(direct=bridge.native)
    client.initialize(call)
    flow = Flow(client, lambda hz: None, channel=plan(channel, 'sabir'), wire_profile=MODES['sabir'].records())
    flow.dial = rig.hz
    received, said, broadcasts = [], [], []
    mail = NS(waiting=lambda peer: [], arrived=lambda peer, item: received.append((peer, item)) is None)
    session = bridge.session = Session(client, flow, say=said.append, mailbox=ChatRows(root / call), mail=mail,
                                      bbs_core=core, line_state=lambda: rig.keyed, id_interval_s=0, closing_cwid=False)
    def move(dial, generation):
        assert generation == client.link_generation
        with arb.try_contact_hold('sabir', air.contact.token, authority=air.authority,
                                  fence=air.fence, paused=lambda: not rig.keyed) as held:
            assert held
            listener.dial_hz = rig.hz = dial
            bridge.retuned()
    flow.received_retune_steps = linked_retune_adapter(session, move)
    session.link.confirmed = bridge.host.confirmed
    own.callback(session.parking.store.close)
    own.callback(lambda: retire_client(client, deadline=time.monotonic() + 2))
    listener.broadcast = lambda via, message: broadcasts.append((via, message))
    client.event = session.handle
    listener.register(Service('chat', bridge.connected))
    session.monitor()
    return NS(**locals())


def drive(a, b, done):
    missed = set()
    for _ in range(1000):
        for end, peer in ((a, b), (b, a)):
            end.session.tick(0)
            while not end.air._cmds.empty():
                end.air._cmds.get_nowait()()
            modem = end.bridge.native.modem
            modem.after_step()
            if end.call in missed and end.rig.hz == peer.rig.hz:
                missed.remove(end.call)
                if modem.fsm._deadline:
                    modem.fsm.on_timer(modem.fsm._deadline)
            if not modem.link.outbox and modem.fsm._kind == 'turnreq' and modem.fsm._deadline:
                modem.fsm.on_timer(modem.fsm._deadline)
            end.air._transmit()
            while end.frames:
                wave = end.frames.pop(0)
                if end.rig.hz != peer.rig.hz:
                    missed.add(end.call)
                    continue
                peer.air._end.link.on_air(to_analytic(wave))
        if done():
            return
        time.sleep(.002)
    pytest.fail(str([(s.said[-5:], s.air._end.link.events[-6:], s.client.buffer) for s in (a, b)]))


def test_sabir_answers_only_armed_addresses(tmp_path):
    with ExitStack() as own:
        a, b = station(own, tmp_path, 'W9SSJ'), station(own, tmp_path, 'K1ABC')
        taken = []
        b.listener.register(Service('mail', taken.append))
        drive(a, b, lambda: b.air._end.calls == ('K1ABC', 'K1ABC-10'))
        modem = b.air._end
        for target in ('K1ABC-9', 'K1ABC-10'):
            a.bridge.native.call(target)
            drive(a, b, lambda: bool(a.completed))
            if target == 'K1ABC-9':
                assert not modem.connected and not modem.link.outbox
                a.bridge.native.close(abort=True)
                drive(a, b, lambda: not a.lane.active)
                a.completed.clear()
        drive(a, b, lambda: bool(taken))
        link, = taken
        assert (link.called, link.caller, link.service) == ('K1ABC-10', 'W9SSJ', 'mail')
        assert modem.fsm.cfg.callsign == link.called


def test_two_station_chat(tmp_path, monkeypatch):
    monkeypatch.setattr("hfmodem.contact.vchat.QSY_COUNTDOWN_S", .5)
    assert mode_list('all') == tuple(MODES)
    assert mode_list('vara,sabir') == ('vara', 'sabir')
    game = Game()
    with ExitStack() as own:
        store = Store(tmp_path / 'state')
        own.callback(store.close)
        core = BBSCore(BBSConfig(state_root=tmp_path / 'state', title='Radio Board'), store,
                       games={'zork': lambda: game})
        own.callback(core.shutdown)
        own.callback(settle, core)
        own.callback(core.shutdown)
        a, b = station(own, tmp_path, 'W9SSJ'), station(own, tmp_path, 'K1ABC', core)
        link = a.session.link
        def wait(done):
            drive(a, b, done)
        def complete(op):
            wait(lambda: link.operation(op))
            assert link.operation(op).outcome == 'complete', link.operation(op)
        wait(lambda: b.air._end.fsm.state == 'LISTENING')
        for kind, text in [('beacon', '20AEN51AAW9SSJ'), ('cq', 'W9SSJ-1')]:
            complete(link.send_unconnected(link.scope, CallingRecord(kind, text)))
        wait(lambda: len(b.listener.heard) == 2)
        beacon, cq = b.listener.heard
        assert beacon.grid == 'EN51AA' and beacon.beacon
        assert cq.slot == 1 and cq.observation.actionable and cq.observation.protocol == 'sabir'
        a.session.broadcast.selected = a.flow.dial
        complete(link.send_unconnected(link.scope, CallingRecord('broadcast', 'Hello all')))
        wait(lambda: b.broadcasts)
        assert b.broadcasts[0][0] == 'sabir' and b.broadcasts[0][1].info == b'Hello all'
        complete(link.connect(link.scope, 'K1ABC'))
        wait(lambda: b.client.connected and a.bridge.native.confirmed > 0 and b.bridge.native.confirmed > 0
             and all(not end.air._end.link.outbox and not end.bridge.native.queued for end in (a, b)))
        tokens = [end.air.contact.token for end in (a, b)]
        assert all(tokens)
        invitation = a.flow.request_qsy_steps(1, ready=True)
        wait(lambda: next(invitation, 'done') == 'done')
        for end, token in zip((a, b), tokens):
            assert end.rig.hz == end.flow.dial == 14104250
            assert end.air.contact.token is token
        for end, peer, name, text in ((a, b, 'Sam', 'Hello there'), (b, a, 'Lee', 'Good morning')):
            end.client.send_text(f'<NAME:{name}>')
            end.client.send_text(text)
            wait(lambda: any(text in line for line in peer.said))
            assert any(name in line for line in peer.said)
        item = VMail('Report', 'Five nine')
        a.client.send_vmail(item)
        wait(lambda: b.received)
        assert b.received == [('W9SSJ', item)]
        for command, reply in [('BBS', 'Radio Board'), ('PLAY zork', 'A room.'), ('look', 'You moved.')]:
            a.client.send_text(command)
            wait(lambda: any(reply in line for line in a.said))
        assert game.submissions == [('look', 'default')]
        assert link.capabilities.confirmed_bytes > 0
        a.client.send_text('73')
        wait(lambda: not a.bridge.native.queued and not a.client.buffer)
        a.client.end_link()
        wait(lambda: not a.client.connected and not b.client.connected)
        assert a.completed[-1] == (wire.DISC, True, tokens[0])
        assert b.completed[-1] == (wire.DISC_ACK, True, tokens[1])
        for end in (a, b):
            assert end.arb.contact is None and not end.arb.identity.owed and not end.air.refused
