# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Station-owned observation routing never consumes another session's credit."""
import queue
from types import SimpleNamespace

from hfmodem.contact import chat_state as s
from hfmodem.contact.chat_session import SessionAdapter
from hfmodem.kestrel.host.audio_runtime import AudioHostRuntime
from hfmodem.kestrel.host.station_runtime import StationTransport
from hfmodem.station.diagnostics import Diagnostics, LostAudio
from hfmodem.station.process import Station
from hfmodem.tests.contact.test_vchat import Desk


def test_single_station_tick_drains_and_copies_only_matching_authority():
    router = Diagnostics()
    first, second, public = [], [], []
    router.subscribe(('chat-a', 3), lambda kind, **fields: first.append((kind, fields)))
    router.subscribe(('chat-b', 4), lambda kind, **fields: second.append((kind, fields)))
    arbiter = SimpleNamespace(records=queue.SimpleQueue())
    rig = SimpleNamespace(meter_reports=queue.SimpleQueue())
    arbiter.records.put(dict(authority=('chat-a', 3), protocol='vara', outcome='released'))
    arbiter.records.put(dict(authority=('chat-b', 4), protocol='ident', outcome='released'))
    rig.meter_reports.put(dict(authority=('chat-a', 3), peak_watts=12., peak_alc=.2))
    rig.meter_reports.put(dict(peak_watts=99.))  # Never infer its owner from the current chat.
    router.put('acknowledged', authority=('chat-a', 3), bytes=5)
    item = Station.__new__(Station)
    item.diagnostics, item.arbiter, item.rig, item.audio = router, arbiter, rig, None
    item.service = SimpleNamespace(events=SimpleNamespace(publish=lambda *args: public.append(args)))
    import threading
    item._stop, item._polling = threading.Event(), threading.Lock()
    item._identify_if_due = lambda: None
    item.capture = None
    item.replay = None
    item._poll_stop = SimpleNamespace(wait=lambda delay: None)
    item.lanes = {}
    item._tick()
    assert [kind for kind, _ in first] == ['arbiter', 'tx_meters', 'acknowledged']
    assert [kind for kind, _ in second] == ['arbiter']
    assert first[1][1]['peak_watts'] == 12.
    assert len(public) == 4
    assert public[-1][1]['authority'] is None
    assert arbiter.records.empty() and rig.meter_reports.empty()
    item._tick()
    assert len(first) == 3 and len(second) == 1 and len(public) == 4


def test_a_lane_with_a_link_up_is_polled_ahead_of_the_listening_lanes():
    import threading
    item = Station.__new__(Station)
    item.diagnostics, item.arbiter, item.rig, item.audio = Diagnostics(), None, None, None
    item._stop, item._polling = threading.Event(), threading.Lock()
    item._identify_if_due = lambda: None
    item.capture = item.replay = None
    item._poll_stop = SimpleNamespace(wait=lambda delay: None)
    polled = []
    lane = lambda name, active: SimpleNamespace(active=active, poll=lambda: polled.append(name))
    item.lanes = {'pactor': lane('pactor', False), 'rpr': lane('rpr', False),
                  'vara': lane('vara', True), 'packet': lane('packet', False)}
    item._tick()
    assert polled == ['vara', 'pactor', 'rpr', 'packet']
    item.lanes['vara'].active = False
    polled.clear()
    item._tick()
    assert polled == ['pactor', 'rpr', 'vara', 'packet']


def test_bounded_runtime_queue_reports_loss_and_unsubscribe_stops_delivery():
    router = Diagnostics(capacity=1)
    notes = []
    leave = router.subscribe(('chat', 1), lambda kind, **fields: notes.append((kind, fields)))
    fields = dict(nested={'value': 1})
    router.put('first', authority=('chat', 1), **fields)
    fields['nested']['value'] = 99
    router.put('second', authority=('chat', 1))
    router.drain()
    assert notes == [('first', {'nested': {'value': 1}}), ('dropped', {'count': 1})]
    leave()
    router.put('late', authority=('chat', 1))
    router.drain()
    assert len(notes) == 2


def test_runtime_credit_uses_captured_modem_authority_and_station_route():
    router = Diagnostics()
    notes = []
    router.subscribe(('chat', 7), lambda kind, **fields: notes.append((kind, fields)))
    station = SimpleNamespace(arbiter=None, audio=SimpleNamespace(samples=0), diagnostics=router)
    transport = StationTransport(SimpleNamespace(station=station))
    runtime = AudioHostRuntime(transport)
    runtime.modem = SimpleNamespace(authority=('chat', 7), confirmed_total=5, discarded_total=2)
    runtime._report_payload_credit()
    assert notes == []
    router.drain()
    assert notes == [('acknowledged', {'bytes': 5}), ('discarded', {'bytes': 2})]
    runtime._report_payload_credit()
    router.drain()
    assert len(notes) == 2


def test_an_answer_withheld_for_its_age_reaches_the_session_record():
    router, desk = Diagnostics(), Desk()
    router.subscribe(('chat', 7), desk.session.diagnostic)
    station = SimpleNamespace(arbiter=None, audio=SimpleNamespace(samples=0), diagnostics=router)
    transport = StationTransport(SimpleNamespace(station=station))
    transport._claimant = SimpleNamespace(authority=('chat', 7))
    transport.answer_late('session-responder-idle', 'N1TEST', .3804, .28)
    router.drain()
    assert desk.kinds('answer_late') == [dict(kind='answer_late', frame='session-responder-idle',
                                              peer='N1TEST', late_ms=380, receive_delay_ms=280)]


def test_a_linked_readers_receive_delay_reaches_the_session_record_once_a_second(monkeypatch):
    from hfmodem.kestrel.host import station_runtime as SR
    now = [100.]
    monkeypatch.setattr(SR.time, 'monotonic', lambda: now[0])
    router, desk = Diagnostics(), Desk()
    router.subscribe(('chat', 7), desk.session.diagnostic)
    station = SimpleNamespace(arbiter=None, audio=SimpleNamespace(samples=0), diagnostics=router)
    transport = StationTransport(SimpleNamespace(station=station))
    transport._claimant = SimpleNamespace(authority=('chat', 7))
    engaged = [False]
    hs = SimpleNamespace(io=SimpleNamespace(modem=SimpleNamespace(link_engaged=lambda: engaged[0])))
    said = len(desk.said)
    transport._note_lag(int(.4 * SR.RATE), hs)      # listening: no link is late
    engaged[0] = True
    for at, lag in ((100.1, .05), (100.2, .31), (100.5, .52), (100.9, .2), (101.3, .12), (102.4, .02)):
        now[0] = at
        transport._note_lag(int(lag * SR.RATE), hs)
    router.drain()
    assert desk.kinds('receive_late') == [dict(kind='receive_late', delay_ms=310),
                                          dict(kind='receive_late', delay_ms=520)]
    assert len(desk.said) == said


def test_tagged_meter_and_arbiter_observations_reach_controller_notices():
    desk = Desk()
    port = SessionAdapter(desk.session)
    notes = []
    port.on_event = lambda payload, *rest: notes.append(payload)
    desk.session.diagnostic('tx_meters', peak_watts=12., peak_alc=.2)
    desk.session.diagnostic('arbiter', protocol='vara', outcome='released')
    port._flush()
    text = [note.text for note in notes if isinstance(note, s.Notice)]
    assert any('12 W' in line for line in text)
    assert any('vara: released' in line for line in text)


def test_attachment_drop_count_survives_producer_during_owner_reporting(monkeypatch):
    from hfmodem.station import chat
    attachment = chat.Attachment(SimpleNamespace(station=object(), fence=lambda: True))
    attachment._initializing = False
    attachment._cleaning = True
    attachment.runtime = SimpleNamespace(failure=None)
    attachment._diagnostics = queue.Queue(1)
    notes = []
    def diagnostic(kind, **fields):
        notes.append((kind, fields))
        if kind == 'dropped' and len(notes) == 2:
            import threading
            def produce():
                attachment._diagnostic('next')
                attachment._diagnostic('overflow')
            worker = threading.Thread(target=produce)
            worker.start()
            worker.join(10)
            assert not worker.is_alive()
    attachment.session = SimpleNamespace(diagnostic=diagnostic)
    monkeypatch.setattr(chat.select, 'select', lambda *args: ([], [], []))
    attachment._diagnostic('first')
    attachment._diagnostic('overflow')
    attachment._ready([], 0)
    attachment._ready([], 0)
    assert notes == [('first', {}), ('dropped', {'count': 1}),
                     ('next', {}), ('dropped', {'count': 1})]


def test_lost_audio_is_one_line_a_minute_with_what_each_mode_lost():
    now = [100.]
    lanes = {name: SimpleNamespace(lost_audio=48000) for name in ('vara', 'pactor', 'ardop')}
    lost = LostAudio(SimpleNamespace(lanes=lanes), clock=lambda: now[0])
    assert lost.notice() is None        # What was lost before the chat opened is not its news.
    lanes['vara'].lost_audio += 100800
    assert lost.notice() == 'This computer fell behind and lost received audio: VARA 2.1 s'
    lanes['vara'].lost_audio += 48000
    lanes['ardop'].lost_audio += 24000
    lanes['pactor'].lost_audio += 480
    now[0] += 59
    assert lost.notice() is None
    now[0] += 1
    assert lost.notice() == ('This computer fell behind and lost received audio: '
                             'VARA 1.0 s (3.1 s in all), ARDOP 0.5 s')
    now[0] += 60
    assert lost.notice() is None
    lanes['pactor'].lost_audio += 4800
    assert lost.notice() == 'This computer fell behind and lost received audio: PACTOR 0.1 s'


def test_lost_audio_reaches_the_console_and_the_browser_chat(monkeypatch):
    from hfmodem.station import chat
    desk = Desk()
    port = SessionAdapter(desk.session)
    notes = []
    port.on_event = lambda payload, *rest: notes.append(payload)
    lane = SimpleNamespace(lost_audio=0)
    station = SimpleNamespace(lanes={'vara': lane})
    attachment = chat.Attachment(SimpleNamespace(station=station, fence=lambda: True))
    attachment._initializing, attachment._cleaning = False, True
    attachment.runtime = SimpleNamespace(failure=None)
    attachment.session = desk.session
    attachment.lost_audio = LostAudio(station)
    monkeypatch.setattr(chat.select, 'select', lambda *args: ([], [], []))
    lane.lost_audio = 100800
    attachment._ready([], 0)
    attachment._ready([], 0)
    port._flush()
    line = 'This computer fell behind and lost received audio: VARA 2.1 s'
    assert desk.said.count(line) == 1
    assert [note.text for note in notes if isinstance(note, s.Notice)].count(line) == 1
