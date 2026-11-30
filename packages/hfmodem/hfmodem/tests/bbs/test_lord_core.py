# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.bbs.config import BBSConfig, Limits
from hfmodem.bbs.core import BBSCore
from hfmodem.bbs.frontends.stream import StreamPump
from hfmodem.bbs.games.base import GameEvent
from hfmodem.bbs.store import Store
from .test_core import Clock, settle
from .test_stream import Writer, settled


class PausingDoor:
    capabilities = frozenset({'structured_prompts','door_pauses','continuous_save'})

    def __init__(self):
        self.events, self.submissions = [], []

    def start(self,player,directory):
        self.events = [GameEvent('text',''.join(f'row {i:03d} ABCDEFGHIJKLMNOPQRSTUVWXYZ\n' for i in range(40))),GameEvent('prompt',mode='pause')]

    def poll(self):
        result,self.events = self.events,[]
        return result

    def submit(self,text,mode='default'):
        self.submissions.append((text,mode))
        return True

    def close(self,reason):
        self.events.append(GameEvent('exited'))


@pytest.fixture
def door_stream(tmp_path):
    clock = Clock()
    config = BBSConfig(state_root=tmp_path,limits=Limits(idle_seconds=60,connection_seconds=900,door_seconds_per_day=900))
    with Store(tmp_path) as store:
        core = BBSCore(config,store,games={'lord':PausingDoor},clock=clock,utcnow=clock.utc)
        writer = Writer()
        writer.limit = 4096
        pump = StreamPump(core,writer)
        pump.up('ptc',1,'K1ABC',{'page_bytes':256,'width':20,'height':8})
        settled(pump)
        assert core.input(core.session.id,'launch','PLAY lord')
        settle(core)
        door = core.session.adapter
        core.tick()
        yield pump,writer,clock,door
        core.shutdown()
        settle(core)


def page_wait(pump):
    for _ in range(1000):
        pump.tick()
        s = pump.core.session
        if not pump.event and not s.outstanding and (s.paused or not s.pending): return
    pytest.fail('page did not drain')


def command(pump,line):
    pump.receive(pump.token,(line+'\r').encode())
    for _ in range(1000):
        pump.tick()
        if not pump.lines: return
    pytest.fail('held pause blocked input dequeue')


def test_overflow_preserved_and_exactly_one_continue_through_stream(door_stream):
    pump,writer,clock,door = door_stream
    s = pump.core.session
    assert s.door_pause and not s.ready
    page_wait(pump)
    command(pump,'REPEAT')
    page_wait(pump)
    for forbidden in ('A','BBS KEY A','BBS LINE Hello','BBS SEND Hello','BBS ENTER'):
        command(pump,forbidden)
        page_wait(pump)
        assert not door.submissions
    for _ in range(100):
        page_wait(pump)
        if not s.pending: break
        command(pump,'MORE')
    else: pytest.fail('retained output did not drain')
    assert not door.submissions and s.door_pause and not s.ready
    for n in range(40): assert f'row {n:03d}'.encode() in writer.sent
    command(pump,'MORE')
    assert door.submissions == [('', 'pause')]
    assert not s.door_pause and not s.ready
    assert not pump.lines


@pytest.mark.parametrize('escape',['BBS MENU','BBS EXIT'])
def test_held_pause_escape_controls_through_stream(door_stream,escape):
    pump,writer,clock,door = door_stream
    page_wait(pump)
    command(pump,escape)
    assert not door.submissions
    assert pump.core.session.state in ('stopping','lobby','closed')


def test_bbs_idle_authority_counts_paging_but_excludes_delivery(door_stream):
    pump,writer,clock,door = door_stream
    s = pump.core.session
    page_wait(pump)
    s.usage = None
    writer.limit = 0
    command(pump,'REPEAT')
    pump.tick()
    clock.now += 61
    pump.tick()
    assert s.state == 'playing'
    writer.limit = 4096
    page_wait(pump)
    for _ in range(3):
        clock.now += 30
        command(pump,'REPEAT')
        page_wait(pump)
        assert s.state == 'playing' and not s.connection.busy
    clock.now += 59
    pump.tick()
    assert s.state == 'playing'
    clock.now += 1
    pump.tick()
    assert s.state == 'closed'


def test_hard_deadline_wins_during_stalled_delivery(door_stream):
    pump,writer,clock,door = door_stream
    writer.limit = 0
    clock.now = pump.core.session.connection.deadline
    pump.tick()
    assert pump.core.session.state == 'closed'


def test_utf8_ingress_with_ascii_egress(door_stream,monkeypatch):
    pump,writer,clock,door = door_stream
    page_wait(pump)
    s = pump.core.session
    s.ready, s.door_pause, s.input_mode, s.paused = True, False, 'line', False
    s.pending.clear()
    received=[]
    monkeypatch.setattr(pump,'submit',lambda token,iid,line: received.append(line))
    command(pump,'café 😀')
    assert received == ['café 😀']


def test_session_context_samples_total_allowance_after_admission(tmp_path):
    clock=Clock()
    captured=[]
    class Factory:
        def for_session(self,context):
            captured.append(context)
            return PausingDoor()
    config=BBSConfig(state_root=tmp_path,limits=Limits(idle_seconds=60,connection_seconds=500,door_seconds_per_day=300))
    with Store(tmp_path) as store:
        core=BBSCore(config,store,games={'lord':Factory()},clock=clock,utcnow=clock.utc)
        try:
            sid=core.open('K1ABC',mode='varac')
            from .test_core import drain
            drain(core,sid)
            core.input(sid,'play','PLAY lord')
            settle(core)
            assert captured[0].deadline == 300
            assert captured[0].entrance == 'varac'
            assert captured[0].player_id == core.session.player.id
            assert core.session.usage.deadline == 10
        finally:
            core.shutdown(); settle(core)


def test_mail_hello_then_blank_through_stream_leaves_no_suffix(tmp_path):
    class MailDoor(PausingDoor):
        def start(self,player,directory):
            self.events=[GameEvent('text','Message: '),GameEvent('prompt',mode='line')]
        def submit(self,text,mode='default'):
            self.submissions.append((text,mode))
            self.events=[GameEvent('prompt',mode='line' if text else 'key')]
            return True
    with Store(tmp_path) as store:
        core=BBSCore(BBSConfig(state_root=tmp_path),store,games={'lord':MailDoor})
        writer=Writer();writer.limit=4096
        pump=StreamPump(core,writer)
        pump.up('ptc',1,'K1ABC')
        try:
            settled(pump)
            core.input(core.session.id,'play','PLAY lord')
            settled(pump)
            door=core.session.adapter
            assert core.session.input_mode=='line'
            command(pump,'Hello')
            settled(pump)
            assert core.session.input_mode=='line'
            command(pump,'')
            settled(pump)
            assert core.session.input_mode=='key'
            assert door.submissions==[('Hello','default'),('','default')]
            assert not pump.lines and not pump.partial
        finally:
            core.shutdown();settle(core)


def test_context_cutoff_uses_status_sample_not_worker_return_time():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from hfmodem.bbs.policy import QuotaStatus
    status=QuotaStatus(0,300,datetime.now(timezone.utc),'UTC',sampled_at=10)
    core=BBSCore.__new__(BBSCore)
    core.clock=lambda:50
    core.quota=SimpleNamespace(status=lambda player,callsign:status)
    result,sampled=core._door_status('player','K1ABC')
    assert sampled+result.remaining_seconds==310
