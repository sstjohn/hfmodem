# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.bateleur.ale.history import History, WEEK
from hfmodem.contact.chat_channels import CALLING_HZ, CARRIERS, REPORTS
from hfmodem.contact.chat_heard import envelope_heard, fec_heard
from hfmodem.contact.mailgate import Announcer, Book, Notice, parse, schedule
from hfmodem.contact.pchat import broadcast_payload
from hfmodem.core.config import Beacon
from hfmodem.core.regulatory import Control, profile
from hfmodem.kestrel.broadcast import Broadcast
from hfmodem.station.listener import Service
from hfmodem.contact import mail_carriers as carriers
from hfmodem.tests.contact.test_advertise_trips import HOME, home, run, trip as trip
from hfmodem.tests.contact.test_broadcast_client import desk, select, wait, wire
from hfmodem.tests.station.test_listener import listener as listener

TEXT = b'<GW:RP/10,WL;7101.0;A500,V2300;24>'
NAMES = b'<GWM:K1ABC,N0XYZ>'
SHORT = b'<GW:RP/10;14105.0;V500;24>'
MULTI = b'<GW:RP/10;14105.0,10147.5;B2400,P;00-20,40-60>'
ENVELOPE = b'<3|W9SSJ|ALL|PEdXOlJQLzEwLFdMOzcxMDEuMDtBNTAwLFYyMzAwOzI0Pg==|O>'


@pytest.mark.parametrize('mode', ['vara', 'pactor', 'ardop'])
def test_broadcast_round_trip(mode):
    notice = Notice('W9SSJ', ('RP/10', 'WL'), (7101000,), ('AETHER/500', 'VARA/2300'), '24')
    msg = Broadcast(1, notice.call, 'ALL', notice.text().encode())
    assert msg.info == TEXT
    assert msg.encode() == bytes.fromhex('82989840404040e0ae72a6a69440406103f0') + TEXT
    assert broadcast_payload(msg) == ENVELOPE
    if mode == 'vara':
        from hfmodem.kestrel.tx.broadcast import synth_broadcast
        from hfmodem.kestrel.rx.cq_stream import CQDetector
        from hfmodem.kestrel.tx.ui import packetize
        level, packets = packetize(msg)
        assert level == 2 and [frame.hex() for frame in packets] == [
            'd0d0a979134ca000f23d7754a82f62c165798edbb160011c10',
            '50c57307705ab060b2b3266c183b64d1f7140000000000401d']
        samples = synth_broadcast(msg)
        assert len(samples) == 543744
        got, = CQDetector().feed(np.pad(samples, (24000, 96000)))
    elif mode == 'pactor':
        from hfmodem.shrike import unproto, pactor1, pchat_unproto
        data = broadcast_payload(msg)
        lead = unproto.lead(data)
        assert lead.raw == (b'<4|W9SSJ|ALL|' + TEXT + b'|Q>').ljust(82, b'\0') + bytes.fromhex('3200a5c5')
        copies = lead.copies
        assert unproto.keyed_seconds(data, 200, copies) == pytest.approx(15.7544167, abs=.00001)
        assert unproto.keyed_seconds(data, 100, copies) == pytest.approx(20.6974375, abs=.00001)
        collector = unproto.Collector()
        audio = unproto.signal(data, 100, copies)
        events = collector.push(np.pad(audio, (3000, 4 * pactor1.FS)), 0) + collector.flush()
        raw = b''.join(e.data for e in events if e.kind == 'text')
        got = envelope_heard(pchat_unproto.parse(raw, 0, 0), 0)
    else:
        from hfmodem.besra.frame import callsign
        from hfmodem.besra.phy.modulator import render_frame
        from hfmodem.besra.phy.demodulator import decode
        samples = render_frame(0x4a, broadcast_payload(msg))
        assert len(samples) == 45420
        identity = callsign.pack_callsign(msg.source) + callsign.packed6_encode('NO-GS')
        assert len(render_frame(0x30, identity)) == 20940
        frame, = decode(np.pad(samples, (2400, 4800)))
        assert frame.ok and frame.session_id == 255
        got = fec_heard(frame.payload, 0)
    assert (got.source, got.destination, got.text) == ('W9SSJ', 'ALL', msg.text)
    assert parse(got.source, got.info) == notice


@pytest.mark.parametrize('payload', [
    b'', b'x ' + TEXT, TEXT + b'\n', TEXT + b'\xff', TEXT + b'<QSYD>', TEXT + b'<GWM:>', TEXT + b'<GWM>',
    TEXT + b'<GWM:N0CALL-1>', TEXT + b'<GWM:K1ABC,K1ABC>', TEXT + b'<GWM:--execute>',
    TEXT + NAMES * 2, NAMES, NAMES + TEXT, TEXT + TEXT, TEXT[:-1], TEXT.lower(),
    TEXT.replace(b';24', b';24;' + b'X'*56 + b'X'), SHORT.replace(b'RP/10', b'RP,RP/0'),
    SHORT.replace(b'/10', b'/16'), SHORT.replace(b'14105', b'14000000'),
    SHORT.replace(b'14105.0', b'14105.0009'), SHORT.replace(b'14105', b'15000'),
    SHORT.replace(b';24', b';40-60,20-50'), SHORT.replace(b';24', b';00-61'),
    SHORT.replace(b'500', b'510'), SHORT.replace(b'V', b'Z'), SHORT.replace(b';', b'; '),
    SHORT.replace(b';V500', b';V500,'), SHORT.replace(b'.0', b'.0,14105'), b'<GW:WL;;;24>'])
def test_invalid(payload):
    assert parse('W9SSJ', payload) is None


def test_ohf2800_widths_in_text_and_binary():
    notice = Notice('W9SSJ', ('WL',), (7101000,), ('OHF2800/500', 'OHF2800/2800'), '24')
    for body in (notice.text().encode(), notice.binary()):
        assert parse(notice.call, body).pairs == notice.pairs


def test_future_codes_exact_dial_and_limits():
    from hfmodem.contact.vchat import TextParser
    parser = TextParser()
    parts = [part for char in (TEXT + NAMES).decode() for part in parser.feed(char)]
    assert [part.tag for part in parts] == ['GW', 'GWM']
    item = parse('N1CALL', b'<GW:RP,X;14105.021;B2400,Z750,A600;00-20,40-60;NEXT><GWM:K1ABC>')
    assert item == Notice('N1CALL', ('RP',), (14105021,), ('BURST/2400',), '00-20,40-60', ('K1ABC',))
    assert not parse('BAD/1', TEXT)
    assert parse('W9SSJ', SHORT.replace(b'14105', b'50330')).dials == (50330000,)
    multi = parse('W9SSJ', MULTI)
    assert multi.dials == (14105000, 10147500) and multi.pairs == ('BURST/2400', 'PACTOR/2500')
    assert multi.text().encode() == MULTI
    assert schedule(range(20, 40)) == '00-20,40-60'
    assert schedule(range(60)) == ''
    assert schedule([]) == '24'
    item = replace(item, dials=(14105000,), hours='24', pairs=('VARA/500', 'ARDOP/500', 'BURST/2400'),
                   names=('W9SSJ', 'K1ABC'))

    limited = replace(REPORTS['ardop'], room=40)
    assert limited.prepare(item).payload == b'<5|N1CALL|ALL|RP;14105;V500,T500;24|' + check_byte(
        b'5|N1CALL|ALL|RP;14105;V500,T500;24') + b'>'
    assert item.text().endswith('B2400;24><GWM:W9SSJ,K1ABC>')
    assert limited.prepare(replace(item, hours='00-10,20-40,50-60')) is None


def check_byte(inner):
    from hfmodem.shrike.pchat_unproto import check_char
    return check_char(inner)


def test_book_is_not_an_ale_route(tmp_path):
    now, said = [1000000], []
    b = Book(tmp_path, 'W9SSJ', lambda: now[0])
    for dst, live in [('W9SSJ', True), ('ALL', False)]:
        b.receive('K1ABC', dst, TEXT, 'vara', 7105000, said.append, live=live)
    assert not b.path.exists()
    b.receive('K1ABC', 'ALL', TEXT + b'<GWM:W9SSJ>', 'vara', 7105000, said.append, sn=-7)
    assert any('40 m -7.0 dB' in s and 'mail waiting for you' in s for s in said)
    assert not History(b.path, b.clock).recent()
    b.receive('K2ABC', 'ALL', SHORT, 'ardop', 14105000, said.append)
    assert len(list(b.recent('rp'))) == 2 and len(list(b.recent('wl'))) == 1
    now[0] += WEEK + 1
    assert not list(b.recent())


def test_handwritten_and_stale_broadcasts_never_key(monkeypatch, tmp_path):
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    d = desk()
    select(d)
    d.do('/all ' + TEXT.decode())
    d.do('/all force ' + TEXT.decode())
    valid = [True]
    d.session.broadcast.send(TEXT.decode(), announcement=lambda: valid[0])
    valid[0] = False
    wait(d, 15)
    assert not wire(d) and d.session.broadcast.waiting is None
    d.session.broadcast.received(Broadcast(1, 'N0CALL', 'ALL', TEXT), dial=7105000)
    d.do('/gateways')
    assert sum('heard N0CALL (unsigned)' in line for line in d.said) >= 2


def test_announcement_listens_and_cannot_be_forced():
    from hfmodem.contact.vchat import BEACON_CLEAR_S
    d = desk()
    select(d)
    d.session.broadcast.send(TEXT.decode(), announcement=lambda: True)
    d.do('/all force')
    wait(d, BEACON_CLEAR_S - 1)
    assert not wire(d)
    d.hear('BUSY ON')
    wait(d, BEACON_CLEAR_S + 1)
    assert not wire(d)
    d.hear('BUSY OFF')
    wait(d, BEACON_CLEAR_S + 1)
    assert wire(d) == [Broadcast(1, 'W9SSJ', 'ALL', TEXT).encode()]


def serving(roam, scans=()):
    l = roam.listener
    l.station.cfg.station = replace(l.station.cfg.station, transmit=True, control='automatic')
    l.station.cfg.beacon = Beacon()
    l.station.cfg.profile = profile('unregulated', because='simulation')
    l.station.cfg.control = Control.AUTOMATIC
    l.register(Service('mail', lambda link: None))
    l.register(Service('chat', lambda link: None))
    roam.announcer = Announcer(l, winlink=True, queued=lambda: ['N1CALL'], scans=scans, declared='automatic')
    air = roam.stacks['vara'].session.air
    l.occupied = lambda form: None if air.clear() else 1.
    submit = l.send

    def send(form, channel, slot, burst, **kwargs):
        result = submit(form, channel, slot, burst, **kwargs)
        if result.end is not None:
            air.sent.append((channel.id, form.protocol, burst))
        return result
    l.send = send
    roam.command('/advertise mail on')
    assert roam.advert_mail


@pytest.mark.parametrize('names', [True, False])
def test_trip_mail_and_pending(trip, names):
    roam, air = trip
    serving(roam)
    if names:
        roam.command('/advertise names on')
    roam.listener.pending.add('vara')
    roam.command('/advertise 40 vara every 30 dwell 10')
    run(roam, air, 30)
    assert not air.sent and home(roam)
    roam.listener.pending.clear()
    run(roam, air, 600, until=lambda: air.sent and home(roam))
    assert home(roam)
    assert [(where, mode) for where, mode, _ in air.sent] == [('vchat40', 'vara'), ('pchat40', 'vara')]
    n = read_vara(air.sent[-1][-1].samples)
    assert n.services == ('WL',) and n.dials == (HOME,)
    assert ('N1CALL' in n.names) == names
    assert all(pair.partition('/')[0].lower() in roam.on for pair in n.pairs)


def test_no_mail_in_a_busy_stop_or_after_a_caller_arrives(trip):
    roam, air = trip
    serving(roam, [1])
    air.busy.add('vchat40')
    roam.command('/advertise 40 20 vara every 30 dwell 10')
    run(roam, air, 15)
    assert home(roam)
    run(roam, air, 200, until=lambda: bool(air.sent))
    assert [row[:2] for row in air.sent] == [('pchat40', 'vara')]
    s = roam.stacks['vara'].session
    s.contact, s.client.connected, s.peer = {}, True, 'N1CALL'
    run(roam, air, 60)
    assert len(air.sent) == 1 and roam.channel.id == 'pchat40'
    s.contact, s.client.connected = None, False
    run(roam, air, 10)
    assert home(roam)


def test_ale_preempts_a_dwell_and_leaves_home_armed(trip):
    roam, air = trip
    serving(roam, [2])
    roam.command('/advertise 40 vara every 30 dwell 120')
    run(roam, air, 12)
    assert roam.hop.advert.stage == 'dwell'
    assert read_vara(air.sent[-1][-1].samples).hours == '00-02,03-60'
    run(roam, air, 12)
    assert home(roam) and roam.listener._armed['vara']
    assert 'returning for ALE' in roam.hop.advert.last


def test_office_only_offers_armed_calls_and_valid_credentials(trip):
    roam, air = trip
    serving(roam)
    listener = roam.listener
    listener.table['W9SSJ-10'] = 'radiopost'
    service = listener.register(Service('radiopost', lambda link: None))
    credential = SimpleNamespace(expires=float('inf'))
    store = SimpleNamespace(credential=credential, waiting_calls=lambda: ['K1ABC'])
    office = SimpleNamespace(call='W9SSJ-10', store=store, waiting_calls=store.waiting_calls)
    a = Announcer(listener, office=office, declared='local')
    a.check()
    listener.station.cfg.station = replace(listener.station.cfg.station, transmit=False)
    with pytest.raises(ValueError, match='transmit'):
        a.check()
    listener.station.cfg.station = replace(listener.station.cfg.station, transmit=True)
    a.declared = 'automatic'
    a.check()
    listener.answer(False, 'ardop')
    assert a.prepare(roam.home, roam.on, True) is None
    assert a.notice.services == ('RP/10',) and a.notice.names == ('K1ABC',)
    assert all(pair.startswith(('VARA/', 'PACTOR/')) for pair in a.notice.pairs)
    assert a.current(roam.home, roam.on)
    listener.services['radiopost'] = replace(service, answers=lambda mode: False)
    assert not a.current(roam.home, roam.on)
    listener.services['radiopost'] = service
    credential.expires = 0
    assert not a.current(roam.home, roam.on)
    assert a.prepare(roam.home, roam.on, True)
    listener.unregister(service)


def test_drop_stale_and_handwritten_tags_on_a_busy_channel(trip):
    roam, air = trip
    serving(roam)
    roam.command('/advertise text hello ' + TEXT.decode())
    assert roam.advert_text is None
    roam.command('/advertise 40 vara')
    air.busy.add('vchat40')
    run(roam, air, 15)
    roam.listener.answer(False)
    air.busy.clear()
    run(roam, air, 150)
    assert not air.sent and home(roam)


def test_validated_pactor_hearing_and_no_automatic_actions(tmp_path):
    from hfmodem.tests.contact.test_chat_heard import envelope, ingest
    d = desk()
    d.session.gateway_root = tmp_path
    msg = Broadcast(1, 'K1ABC', 'ALL', TEXT + b'<GWM:W9SSJ>')
    raw = broadcast_payload(msg)
    before = list(d.tunes), list(d.armed)
    ingest(d.session, envelope(raw[:-2] + b'!>', 1))
    assert not d.session.gateways.path.exists()
    record = envelope(raw, 2)
    record['monitor']['snr_db'] = -8.5
    ingest(d.session, record)
    report, = d.session.gateways.recent()
    assert report.notice.names == ('W9SSJ',) and report.sn == pytest.approx(-8.5)
    assert before == (d.tunes, d.armed) and not wire(d)


def test_waiting_calls_from_personal_and_office_mail(tmp_path):
    from contextlib import closing
    from hfmodem.rpoffice.common import encode
    from hfmodem.rpoffice.spool import Spool
    from hfmodem.tests.radiopost.test_session import NOW, Pair
    from hfmodem.tests.radiopost.vectors import message

    pair = Pair(tmp_path, caller_mail=(), called_mail=())
    with closing(pair.one), closing(pair.two), closing(Spool(tmp_path / 'spool.db', clock=lambda: NOW)) as spool:
        pair.call()
        peer = pair.one.credential
        item, _ = pair.two.queue(message('ana-to-facundo'))
        assert list(pair.two.waiting_calls()) == [peer.operator]
        pair.two.withdraw(item.content_id)
        assert not list(pair.two.waiting_calls())
        spool.remember(peer)
        held = message('ana-to-facundo')
        assert not list(spool.waiting_calls())
        spool.place(dict(cursor='c_1', items=[{
            'kind': 'copy', 'address': peer.address, 'serial': 1, 'expires': NOW + 1, 'id': held.id,
            'from': held.sender, 'subject': held.subject, 'size': len(held.air()), 'priority': 0,
            'third_party': False, 'air': encode(held.air())}]))
        assert list(spool.waiting_calls()) == [peer.operator]
        spool.clock = lambda: NOW + 1
        assert not list(spool.waiting_calls())


PLAIN = Notice('W9SSJ', ('RP', 'WL'), (7101000,), ('AETHER/500', 'VARA/2300'), '24')
REPORT = b'<5|W9SSJ|ALL|RP,WL;7101;A500,V2300;24|c>'
COMPACT = bytes.fromhex('32130020006c5a4801955922')
FLOOR = bytes.fromhex('321b8e8715aa20000020006c5a48019500000000e0b8')


def read_vara(samples):
    from hfmodem.kestrel.rx.cq_stream import CQDetector
    frame, = CQDetector().feed(np.pad(samples, (24000, 96000)))
    return parse(frame.source, frame.info)


def test_fields_and_binary_checks():
    assert PLAIN.binary() == COMPACT and PLAIN.binary(size=22) == FLOOR
    assert carriers.envelope(PLAIN) == REPORT
    assert parse('W9SSJ', PLAIN.text().replace('RP,', 'RP/0,').encode()) == PLAIN
    multi = replace(PLAIN, services=('RP', 'RP/15', 'WL'), dials=(7101001, 14105999),
                    names=('K1ABC', 'N0XYZ'), hours='00-20,40-60')
    for item in (PLAIN, multi):
        for data in (item.binary(), item.text().encode()):
            assert parse(item.call, data) == item
        for n in range(len(item.binary())):
            bad = bytearray(item.binary())
            bad[n] ^= 4
            assert parse(item.call, bytes(bad)) is None
    assert not parse('K1ABC', FLOOR)
    assert parse('', FLOOR) == PLAIN
    assert not parse('', COMPACT)
    assert not parse('W9SSJ', PLAIN.plain().encode())


@pytest.mark.parametrize('mode', [*REPORTS, 'p1'])
def test_carrier_samples(mode):
    carrier = carriers.NARROW if mode == 'p1' else REPORTS[mode]
    tx = (carriers.AETHER if mode == 'aether' else carrier).prepare(PLAIN)
    if mode in ('ardop', 'pactor', 'p1'):
        assert tx.payload == REPORT
    elif mode in ('sabir', 'ion'):
        assert tx.payload == FLOOR
    elif mode in ('js8', 'ohf2800'):
        assert tx.payload == b'<GW:RP,WL;7101.0;A500,V2300;24>'
    else:
        assert tx.payload == COMPACT
    samples = np.pad(tx.frames[0], (tx.rate // 2, tx.rate))
    if mode == 'vara':
        assert len(tx.frames[0]) == 304640
        assert read_vara(tx.frames[0]) == PLAIN
    if mode == 'ardop':
        from hfmodem.besra.phy.demodulator import decode
        frames = decode(samples)
        assert frames[0].ok and frames[0].payload == REPORT
        msg = fec_heard(frames[0].payload, 0)
        assert parse(msg.source, msg.info) == PLAIN
        assert frames[-1].ok and frames[-1].type == 0x30
    if mode in ('pactor', 'p1'):
        from hfmodem.shrike import pchat_lead, pchat_unproto, unproto
        if mode == 'pactor':
            lead, = pchat_lead.observe(samples, tx.rate)
            raw = lead.envelope
        else:
            c = unproto.Collector()
            raw = b''.join(e.data for e in c.push(samples, 0) + c.flush() if e.kind == 'text')
        assert raw == REPORT
        msg = envelope_heard(pchat_unproto.parse(raw, 0, 0), 0)
        assert parse(msg.source, msg.info) == PLAIN
        assert envelope_heard(pchat_unproto.parse(raw[:-2] + b'!>', 0, 0), 0) is None
    if mode == 'sabir':
        from hfmodem.sabir import sounding
        block, _, _ = sounding.hear_block(samples)
        assert parse('', block) == PLAIN
        assert not sounding.hear(samples)
    if mode in ('packet', 'rpr'):
        from hfmodem.brubru import fsk, rx
        from hfmodem.ax25 import frame
        decoded, = (rx if mode == 'rpr' else fsk).receive(samples)
        raw, = decoded.frames
        assert raw == frame.ui_frame(PLAIN.call, 'ALL', COMPACT)
        assert raw.hex() == '829898404040e0ae72a6a694406103f032130020006c5a4801955922'
        assert carriers.ui(frame.parse(raw), PLAIN.call, 'ALL') == PLAIN
    if mode == 'aether':
        from hfmodem.kite import receiver, link
        reader = receiver.Receiver(tx.rate)
        frame, = reader.feed(samples) + reader.flush()
        assert frame.payload.hex() == 'c1000000145e44d3280000000032130020006c5a48019559220000000000000000000000'
        assert carriers.datagram(link.read(frame)) == PLAIN
    if mode == 'js8':
        from hfmodem.harrier import js8
        parts = js8.Assembler(tx.slot_s, js8.SLOW.signal.spacing_hz)
        heard = []
        for n, wave in enumerate(tx.frames):
            slot = np.pad(wave, (int(tx.rate * tx.start_s), 3 * tx.rate))
            d, = js8.decode(js8.SLOW, slot, tx.rate, low_hz=1400, high_hz=1600)
            heard += parts.hear(n * tx.slot_s, d.hz, d.snr_db, d.payload, d.flags, d.frame)
        m, = heard
        assert carriers.group(m) == PLAIN
        assert not carriers.group(replace(m, whole=False))


@pytest.mark.parametrize('listener', [500, 1500, 2750], indirect=True)
def test_sabir_mail_offer(listener):
    cfg = listener.station.cfg
    cfg.profile = profile('unregulated', because='simulation')
    cfg.station = replace(cfg.station, transmit=True, control='automatic')
    cfg.control = Control.AUTOMATIC
    listener.enter(replace(listener.channel, calling_hz=None, dial_hz=HOME, slots=(),
                           slot_width_hz=3000, spacing_hz=3000))
    listener.register(Service('mail', lambda link: None))
    report = Announcer(listener, winlink=True, declared='automatic')
    assert report.prepare(listener.channel, ['sabir'], False) is None
    item = report.notice
    assert item.pairs == (f'SABIR/{listener.config.answer_bw}',)
    assert parse(item.call, item.text().encode()) == parse('', item.binary(size=22)) == item
    routed = replace(item, services=('RP',), hours='03-33', carry=True, routes=((0x1234, 1, 0),))
    assert parse('', carriers.SABIR.prepare(routed).payload) == routed


def test_plain_office_and_optional_ssid(trip):
    roam, air = trip
    serving(roam)
    listener = roam.listener
    listener.register(Service('radiopost', lambda link: None))
    store = SimpleNamespace(credential=SimpleNamespace(expires=float('inf')), waiting_calls=lambda: [])
    office = SimpleNamespace(call=listener.mycall, store=store, waiting_calls=store.waiting_calls)
    a = Announcer(listener, office=office, declared='automatic')
    assert a.prepare(roam.home, roam.on, False) is None
    assert a.notice.services == ('RP',)
    a.direct = store
    assert a.prepare(roam.home, roam.on, True) is None
    assert a.notice.services == ('RP',)
    office.store = SimpleNamespace(credential=SimpleNamespace(expires=0))
    assert not list(a.services())
    office.store = store
    office.call += '-7'
    assert dict(a.services()) == {'RP': 'W9SSJ', 'RP/7': 'W9SSJ-7'}


def test_trip_carrier_order_and_named_channel(trip):
    roam, air = trip
    serving(roam)
    before = tuple(roam.on)
    roam.command('/advertise vchat40 sabir,vara,sabir every 30 dwell 1')
    run(roam, air, 90)
    assert home(roam) and tuple(roam.on) == before
    assert [row[:2] for row in air.sent] == [('vchat40', 'sabir'), ('vchat40', 'vara')]
    assert all(burst.what == 'mail announcement' for _, _, burst in air.sent)
    assert all(r.identifies and r.emission.power_w == roam.station.cfg.declared_power_w
               for r in roam.station.arbiter.requests)
    roam.command('/advertise mail off')
    assert not roam.hop.advert and not roam.advert_names


def test_no_key_after_admission_changes(trip):
    roam, air = trip
    serving(roam)
    arbiter = roam.station.arbiter
    submit = arbiter.submit

    def caller(request):
        roam.listener.pending.add('vara')
        return submit(request)

    arbiter.submit = caller
    roam.command('/advertise vchat40 vara')
    run(roam, air, 20)
    assert roam.listener.pending and not arbiter.requests and not air.sent


def test_announcement_spacing(trip):
    roam, air = trip
    serving(roam)
    roam.stacks['vara'].session.hopping.last_tx[40] = air.now[0] - 1
    roam.command('/advertise vchat40 vara')
    run(roam, air, 15)
    assert not air.sent and home(roam)


def test_filter_shift_neighbour_and_identification(trip):
    from hfmodem.station.arbiter import Identity
    roam, air = trip
    serving(roam)
    listener = roam.listener
    cfg = roam.station.cfg
    channel = roam.lookup('vchat40')
    form = REPORTS['vara'].form
    assert carriers.allowed(cfg, channel, form)
    close = replace(channel, slots=((1, channel.calling_hz + 450),))
    assert not carriers.allowed(cfg, close, form)
    cfg.resolved_profile = {'tx_passband_hz': (1200, 2000)}
    assert not carriers.allowed(cfg, channel, form)
    listener.passband_hz = 800
    assert carriers.in_filter(listener, form)
    cfg.resolved_profile = {'if_shift_hz': 100}
    assert not carriers.in_filter(listener, form)
    listener.passband_hz = None
    assert not carriers.in_filter(listener, form)
    carrier = REPORTS['sabir']
    original = carrier.prepare(PLAIN)
    tx = carrier.prepare(PLAIN, identity=Identity('K1ABC', tone_hz=1100))
    assert tx.seconds > original.seconds and tx.form.extent_hz[0] < -400
    assert not carrier.prepare(PLAIN, identity=Identity('K1ABC'), longest=original.seconds)
    assert not REPORTS['js8'].prepare(PLAIN, longest=20)


def test_bad_binary_with_valid_crc():
    from binascii import crc_hqx
    for body in (COMPACT[:-3], COMPACT[:-2] + b'\0', b'2\x23' + COMPACT[2:-2],
                 FLOOR[:-3] + b'\1', COMPACT[:3] + b'\x2f' + COMPACT[4:-2]):
        assert not parse(PLAIN.call, body + crc_hqx(body, 65535).to_bytes(2, 'big'))


def test_binary_broadcast_and_plain_envelope_reach_chat(tmp_path):
    from hfmodem.tests.contact.test_chat_heard import envelope, ingest
    d = desk()
    d.session.gateway_root = tmp_path
    notice = replace(PLAIN, call='K1ABC')
    d.session.broadcast.received(Broadcast(1, notice.call, 'ALL', COMPACT, sn=-7), dial=7105000)
    report, = d.session.gateways.recent()
    assert report.notice == notice and report.sn == -7
    ingest(d.session, envelope(carriers.envelope(notice), 1))
    report, = d.session.gateways.recent()
    assert report.notice == notice and report.mode == 'pactor'
    assert not wire(d)


def test_packet_bridge():
    from hfmodem.station.listener_chat import Bridge
    from hfmodem.ax25 import frame
    events = []
    bridge = SimpleNamespace(emit=lambda *event: events.append(event))
    Bridge.packet(bridge, frame.parse(frame.ui_frame(PLAIN.call, 'ALL', COMPACT)))
    assert events == [('gateway', (PLAIN, None))]


def test_connected_text_uses_peer(tmp_path):
    from hfmodem.contact.vchat import Event
    d = desk()
    d.session.gateway_root = tmp_path
    d.session.peer = 'K1ABC'
    d.session.handle(Event('message', PLAIN.text()))
    item, = d.session.gateways.recent()
    assert item.notice == replace(PLAIN, call='K1ABC')
    assert not wire(d)


@pytest.mark.parametrize('interrupt', [False, True])
def test_js8_slot_clock_and_interruption(trip, interrupt):
    roam, air = trip
    serving(roam)
    roam.station.audio.sample_now = lambda: round(air.now[0] * 48000)
    roam.command('/advertise vchat40 js8 dwell 1')
    for _ in range(3000):
        roam.tick(0)
        air.now[0] += .1
        if air.sent and home(roam):
            break
        if air.sent and interrupt:
            air.busy.add('vchat40')
    keyed = roam.station.arbiter.requests
    assert air.sent and home(roam)
    assert len(keyed) == (1 if interrupt else len(REPORTS['js8'].prepare(roam.announcer.notice).frames))
    assert all(r.at % (30 * 48000) == 24000 for r in keyed)
    assert all(b.at - a.at == 30 * 48000 for a, b in zip(keyed, keyed[1:]))
    assert keyed[-1].identifies == (not interrupt)


def test_pactor_uses_only_the_width_available(trip):
    roam, air = trip
    serving(roam)
    listener = roam.listener
    wide = roam.lookup('pchat40')
    narrow = roam.lookup('vchat40')
    assert CARRIERS['pactor'].prepare(listener, wide, PLAIN).form.nominal_hz == 2500
    assert CARRIERS['pactor'].prepare(listener, narrow, PLAIN).form.nominal_hz == 500
    listener.passband_hz = 1000
    assert CARRIERS['pactor'].prepare(listener, wide, PLAIN).form.nominal_hz == 500
    listener.passband_hz = 300
    assert CARRIERS['pactor'].prepare(listener, wide, PLAIN) is None


def test_sabir_idle_reader_without_probe_replies():
    from hfmodem.tests.station.test_prober import Station
    station = Station('K1ABC', 7101000)
    reader = station.roam.prober
    reader.recognize = False
    heard = []
    reader.gateway = lambda *values: heard.append(values)
    tx = REPORTS['sabir'].prepare(PLAIN)
    station.audio.feed(np.pad(tx.frames[0], tx.rate // 2))
    reader.poll()
    reader.poll()
    station.audio.feed(np.zeros(tx.rate))
    reader.poll()
    reader.poll()
    reader.close()
    (data, sn, dial), = heard
    assert data == FLOOR and dial == 7101000 and sn > 0
    assert not station.sent


def test_aether_datagram_does_not_open_a_session():
    from hfmodem.tests.station.test_aether import Band, attach
    band = Band()
    caller, called = attach(band)
    tx = carriers.AETHER.prepare(PLAIN)
    band.play(None, 24000, tx.frames[0])
    band.run(lambda: called.told('datagram'), limit_s=3)
    (message, sn), = called.told('datagram')
    assert carriers.datagram(message) == PLAIN and sn > 0
    assert not called.told('ptt') and not caller.told('connected')


def test_automatic_segments_and_power(trip):
    roam, air = trip
    serving(roam)
    cfg = roam.station.cfg
    cfg.profile = profile('part97', licence='general')
    cfg.declared_power_w = 20
    stop = replace(roam.lookup('vchat40'), dial_hz=7101000, calling_hz=7101000, slots=())
    assert carriers.fits(cfg, stop, 'sabir')
    outside = replace(stop, dial_hz=7104000, calling_hz=7104000)
    assert not carriers.fits(cfg, outside, 'sabir')
    cfg.declared_power_w = 1600
    assert not carriers.fits(cfg, stop, 'sabir')


@pytest.mark.parametrize('mode', ['data2g', 'mercury', 'ion'])
def test_public_frame_can_announce_without_a_connection(trip, mode):
    roam, air = trip
    serving(roam)
    roam.command('/advertise 20 ' + mode)
    assert roam.hop.advert.modes == (mode,) and not air.sent
    assert [c.id for c in roam.hop.channels] == ['vchat20', 'pchat20']
    assert not any('no mail announcement frame' in text for text in roam.listener.warnings)


def test_fixed_block_fits_schedule_before_names():
    item = replace(PLAIN, hours='00-20,40-60', names=('K1ABC',))
    tx = REPORTS['sabir'].prepare(item)
    assert parse('', tx.payload) == replace(item, names=(), pairs=item.pairs[:1])
    assert REPORTS['sabir'].prepare(replace(item, hours='00-10,20-30,40-60')) is None
    envelope = carriers.envelope(item)
    assert b';GWM:K1ABC|' in envelope
    from hfmodem.shrike import pchat_unproto
    message = envelope_heard(pchat_unproto.parse(envelope, 0, 0), 0)
    assert parse(message.source, message.info) == item


def test_carrier_services():
    from hfmodem.contact.mailgate import office_tag
    n = Notice('W9SSJ', ('RP', 'RP/10', 'WL'), (7101000,), ('AETHER/500',), '24',
               carry=True, routes=((office_tag('hill.example'), 3, 2),))
    assert n.gateway == 'W9SSJ-10' and 'WL,C,O' in n.text()
    assert parse(n.call, n.text().encode()) == parse(n.call, n.plain().encode(), plain=True) == n
    assert parse(n.call, n.binary()) == parse('', n.binary(size=24)) == n
    assert n.binary()[3] >> 4 == 7 and all(b >> 4 >= 10 for b in n.binary()[9:-2])
    assert not parse(n.call, b'<GW:WL,C;7101;A500;24>')
    assert parse(n.call, b'<GW:RP,C;7101;A500;24>').carry


def test_route_fields_and_floor_capacity():
    from hfmodem.contact.mailgate import office_tag
    import hashlib
    tag = office_tag('Hill.example')
    assert tag == int(hashlib.sha256(b'hill.example').hexdigest()[:5], 16) >> 2
    bare = Notice('W9SSJ', ('RP',), (7101000,), ('AETHER/500',), '24')
    for hours, free in [('24', 5), ('00-30', 2), ('00-10,40-60', 0)]:
        notice = replace(bare, hours=hours)
        assert len(notice.binary()) + 6 + free == carriers.SABIR.room == 22
    for hours in ['24', '15-45']:
        for carry, internet in [(False, False), (True, False), (True, True)]:
            n = replace(bare, routes=((tag, 4, 3),), carry=carry, internet=internet, hours=hours)
            assert f'O{tag:05X}/19' in n.text()
            assert parse(n.call, n.binary()) == parse(n.call, n.text().encode()) == n
            if hours != '24' or not carry:
                assert parse('', n.binary(size=22)) == n
    routes = ((tag, 0, 0), (0, 1, 0), (1, 2, 1), (2, 3, 2))
    n = replace(bare, routes=routes)
    assert parse(n.call, n.text().encode()) == n
    for code in ['OFFFFF/0', 'O10000/20', 'CI,C']:
        assert not parse(n.call, f'<GW:RP,{code};7101;A500;24>'.encode())


def test_attended_report_on_named_dial(trip):
    roam, air = trip
    serving(roam)
    cfg = roam.listener.station.cfg
    cfg.station = replace(cfg.station, control='local')
    cfg.profile = profile('part97', licence='extra')
    cfg.declared_power_w = 20
    roam.announcer.declared = 'local'
    roam.command('/advertise 7078000 sabir')
    run(roam, air, 120, until=lambda: air.sent and home(roam))
    assert [(where, mode) for where, mode, _ in air.sent] == [('mail-7078000', 'sabir')]


def test_network_counts_each_live_beacon_once(trip):
    from hfmodem.tests.contact.test_chat_heard import envelope
    roam, air = trip
    serving(roam)
    heard = []
    net = SimpleNamespace(beacon=heard.append)
    roam.announcer.office = SimpleNamespace(maintenance=SimpleNamespace(gateway=SimpleNamespace(network=net)))
    roam.move(roam.lookup('vchat40'))
    listener = roam.listener
    listener.receive('vara', 'line', 'CQFRAME K1ABC-9 500')
    listener.receive('vara', 'line', 'CQFRAME N1ABC 500')
    listener.receive('packet', 'ui', ('K1ABC', '', 'Hello'))
    listener.receive('packet', 'ui', ('K1ABC', 'N0DIG', 'Hello'))
    session = desk().session
    session.heard = roam.heard
    for at, live in enumerate((True, False)):
        session.ingest_monitor(envelope(b'<1|0Z0ZZ|||?>', at), channel='vchat40', band=40,
                               dial_hz=7105000, live=live)
    roam._observe()
    roam._observe()
    assert heard == [7105000] * 3


def carriage(roam, dials=()):
    serving(roam)
    roam.listener.table['W9SSJ-10'] = 'radiopost'
    roam.listener.register(Service('radiopost', lambda link: None))
    net = SimpleNamespace(dials=dials, interval=1800,
                          announce=lambda n: replace(n, carry=True, routes=((1, 0, 0),)), away=lambda now, scans: 200 < now < 300,
                          remaining=lambda now, scans: 300-now, gateway=SimpleNamespace(
                              settings={'call': 'W9SSJ'}, listen=[]))
    roam.announcer.office = SimpleNamespace(call='W9SSJ-10',
        store=SimpleNamespace(credential=SimpleNamespace(expires=float('inf'))),
        maintenance=SimpleNamespace(gateway=SimpleNamespace(network=net)))
    return net


@pytest.mark.parametrize('limits, control, expected', [
    ('part97', 'automatic', [3595000, 7099000, 10139300, 14105000, 18107000, 21098000, 24927000, 28130000, 50330000]),
    ('part97', 'local', [3595000, 7105000, 10133000, 14105000, 18107000, 21105000, 24927000, 28105000, 50330000]),
    ('unregulated', 'automatic', list(CALLING_HZ.values())),
])
def test_carrier_dials_by_profile(trip, limits, control, expected):
    roam, air = trip
    carriage(roam)
    cfg = roam.station.cfg
    if limits == 'part97':
        cfg.profile = profile(limits, licence='general')
    cfg.station = replace(cfg.station, control=control)
    cfg.control, cfg.declared_power_w = Control(control), 20
    roam.command('/advertise 80 40 30 17 15 12 10 6 dwell 0')
    assert [c.calling_hz for c in roam.hop.channels] == [
        3595000, 7105000, 7099000, 10133000, 10139300, 14105000, 18107000,
        21105000, 21098000, 24927000, 28105000, 28130000, 50330000]
    run(roam, air, 100, until=lambda: air.sent and home(roam))
    assert home(roam)
    assert [r.emission.dial_hz for r in roam.station.arbiter.requests] == expected


def test_carrier_uses_measured_width_on_each_dial(trip, monkeypatch):
    roam, air = trip
    carriage(roam)
    cfg = roam.station.cfg
    cfg.profile = profile('part97', licence='general')
    cfg.declared_power_w = 20
    monkeypatch.setitem(CALLING_HZ, 40, 7103100)
    roam.command('/advertise 40 vara dwell 0')
    run(roam, air, 80, until=lambda: air.sent and home(roam))
    assert [(r.emission.dial_hz, r.protocol) for r in roam.station.arbiter.requests] == [
        (7103100, 'sabir'), (7099000, 'vara'), (14105000, 'sabir'), (14105000, 'vara')]


def test_carrier_includes_morse_id_in_dial_choice(trip):
    from hfmodem.station.arbiter import Identity
    roam, air = trip
    carriage(roam)
    roam.station.arbiter.identity = Identity('K1ABC', tone_hz=700)
    roam.command('/advertise 40 dwell 0')
    assert [c.calling_hz for c in roam.hop.channels if roam._permitted_modes(c)] == [7099000]


def test_carrier_skips_a_send_that_would_overrun_the_trip(trip):
    roam, air = trip
    net = carriage(roam)
    net.interval = 8
    roam.command('/advertise 40 dwell 60')
    run(roam, air, 9)
    assert not air.sent and home(roam)
    assert any('not enough time' in line for line in roam.listener.warnings)


@pytest.mark.parametrize('control', ['local', 'automatic'])
def test_carrier_listens_on_both_dials_within_budget(trip, control):
    roam, air = trip
    carriage(roam)
    cfg = roam.station.cfg
    cfg.profile = profile('part97', licence='general')
    cfg.station = replace(cfg.station, control=control)
    cfg.control, cfg.declared_power_w = Control(control), 20
    roam.command('/advertise 40 dwell 1')
    air.now[0], roam.hop.due = 201, 261
    visits = []
    for _ in range(61):
        roam.tick(0)
        if roam.hop.advert.stage == 'dwell':
            visits.append(roam.listener.dial_hz)
        air.now[0] += 1
    assert set(visits) == {7105000, 7099000, 14105000}
    assert all(17 <= visits.count(dial) <= 20 for dial in set(visits))
    assert home(roam) and not air.sent


def test_network_trips_listen_and_order_carriers(trip):
    roam, air = trip
    carriage(roam, (7101000,))
    roam.command('/advertise 20 vara dwell 1')
    assert [c.calling_hz for c in roam.hop.channels] == [7101000]
    run(roam, air, 95, until=lambda: len(air.sent) >= 2 and home(roam))
    assert [(where, mode) for where, mode, _ in air.sent[:2]] == [
        ('mail-7101000', 'sabir'), ('mail-7101000', 'vara')]
    run(roam, air, 150, until=lambda: air.now[0] > 210 and air.here() == 'mail-7101000')
    n = len(air.sent)
    assert air.here() == 'mail-7101000'
    visits = []
    roam.scanner = SimpleNamespace(tick=lambda r: visits.append(air.here()) or True)
    roam.tick(0)
    assert visits == ['mail-7101000']
    roam.scanner = None
    run(roam, air, 120, until=lambda: home(roam))
    assert home(roam) and len(air.sent) == n


@pytest.mark.parametrize('mode', [*REPORTS, 'p1'])
def test_routes_on_every_report(mode):
    notice = Notice('W9SSJ', ('RP',), (7101000,), ('AETHER/500',), '03-33',
                    carry=True, internet=True, routes=((0x3FFFF, 4, 3),))
    carrier = carriers.NARROW if mode == 'p1' else REPORTS[mode]
    payload = carrier.prepare(notice).payload
    if mode in ('ardop', 'pactor', 'p1'):
        from hfmodem.shrike import pchat_unproto
        payload = envelope_heard(pchat_unproto.parse(payload, 0, 0), 0).info
    assert parse(notice.call, payload) == notice
    if mode == 'sabir':
        split = replace(notice, hours='03-10,15-33', span=1)
        assert parse('', carrier.prepare(split).payload) == replace(notice, hours='15-33')


def test_modem73_width_in_text_and_binary():
    notice = Notice('W9SSJ', ('WL',), (7101000,), ('MODEM73/2400',), '24')
    assert parse(notice.call, notice.text().encode()).pairs == notice.pairs
    assert parse(notice.call, notice.binary()).pairs == notice.pairs


@pytest.mark.parametrize('mode', CARRIERS)
@pytest.mark.parametrize('beacon', [True, False], ids=['beacon', 'announcement'])
def test_shared_public_audio(listener, tmp_path, mode, beacon):
    from hfmodem.contact.chat_roam import builtin
    from hfmodem.contact.pchat import beacon_payload
    from hfmodem.contact.vchat import Heard
    from hfmodem.station.listener_chat import Bridge

    channel = replace(builtin('pchat40'), slot_width_hz=2800, spacing_hz=3000, slots=())
    listener.enter(channel)
    station = listener.station
    station.cfg.profile = profile('unregulated', because='simulation')
    station.cfg.station = replace(station.cfg.station, transmit=True, control='automatic')
    station.audio.sample_now = lambda: station.audio.samples
    bridge = Bridge(mode, PLAIN.call)
    bridge.listener = listener
    client = bridge.factory()
    client.initialize(PLAIN.call, 50 if mode == 'js8' else 500)
    book = Book(tmp_path, 'N0CALL')
    bridge.session = SimpleNamespace(gateways=book, say=lambda line: None, transmit_refusal=None,
                                     flow=SimpleNamespace(cancelled=False), _band_fault=False)
    text = '20IEN50AAW9SSJ'
    if mode == 'pactor':
        bridge.native = SimpleNamespace(pump=lambda: None, read=lambda: ())
    listener.hosts[mode] = replace(listener.hosts[mode], receive=bridge.receive)
    if beacon and CARRIERS[mode].rendered_beacon:
        now = [10.]
        client.clock = lambda: now[0]
        for delay in client.send_beacon_steps(text, force=False):
            now[0] += delay
        requests = station.arbiter.requests
        assert all(r.protocol == mode and r.connectionless for r in requests)
        waves = [r.audio for r in requests]
        rate = requests[0].rate
    elif not beacon:
        tx = REPORTS[mode].prepare(PLAIN)
        waves, rate = tx.frames, tx.rate
    else:
        rate = 48000
        if mode == 'vara':
            from hfmodem.kestrel.tx.beacon import synth_beacon
            waves = [synth_beacon(text)]
        if mode == 'pactor':
            from hfmodem.shrike import unproto
            waves = [unproto.signal(beacon_payload(text))]
        if mode == 'ardop':
            from hfmodem.besra.phy.modulator import render_frame
            rate, waves = 12000, [render_frame(0x4a, beacon_payload(text)).astype(float) / 32768]
        if mode == 'sabir':
            from hfmodem.sabir import offair
            from hfmodem.sabir.arq.fsm import ArqConfig
            from hfmodem.sabir.arq.modem import LinkModem
            modem = LinkModem(ArqConfig(callsign=PLAIN.call))
            modem.send_datagram(beacon_payload(text), 'narrow')
            waves = [offair.to_real(modem.outbox[0])]
        if mode == 'aether':
            from hfmodem.kite import draft, link, transmit
            raw = link.beacon(PLAIN.call, 500, True, chat=True, grid='EN50AA')
            waves = [transmit.audio([transmit.Frame(draft.TONE_KINDS[1], raw)], rate)]
        if mode == 'ohf2800':
            from hfmodem.aplomado import wave
            waves = [wave.beacon(PLAIN.call, 1, 16, 30, 'EN50AA', narrow=True)]
    samples = np.pad(waves[0], (rate // 4, rate * 2))
    if mode == 'mercury':
        from hfmodem.osprey import link
        session = link.Session()
        name = link.NARROW
        result = link.WAVEFORMS[name].receive(samples)
        session.heard(name, result, 30)
        (kind, data, sn), = session.events
        assert kind == 'public_frame' and not session.active
        bridge.public_frame(data, sn)
    if mode == 'data2g':
        from hfmodem.goshawk import receive, session
        rx = session.Session(notify=lambda name, *args: getattr(bridge, name)(*args))
        assert rx.hear(receive.receive(samples), 4)
        assert not rx.active
    if mode == 'ion':
        from hfmodem.tests.station.test_ion import HeardBand, attach
        band = HeardBand()
        caller, called = attach(band)
        called.modem_public_frame = bridge.public_frame
        band.play(None, 24000, samples)
        assert not called.told('connected')
        band.run(lambda: not bridge.events.empty(), limit_s=3)
    if mode == 'ohf2800':
        from hfmodem.tests.station.test_ohf2800 import Lane, run
        sender, receiver = Lane(PLAIN.call, 2800), Lane('N0CALL', 2800)
        receiver.modem.chat_beacon = bridge.heard_beacon
        receiver.host.modem_group = bridge.group
        sender.air = samples
        run(sender, receiver, lambda: not bridge.events.empty())
        assert not receiver.sent
    if mode == 'modem73':
        from hfmodem.modem73 import Modem, session
        rx = session.Session(lambda: 1.)
        packet, = Modem('NOCALL').feed(samples)
        rx.heard(packet)
        (kind, *args), = rx.events
        assert kind == 'ui' and not rx.active
        bridge.group(*args)
    if mode in ('rpr', 'packet'):
        from hfmodem.ax25 import frame
        from hfmodem.brubru import fsk, rx
        decoded, = (rx if mode == 'rpr' else fsk).receive(samples)
        raw, = decoded.frames
        bridge.packet(frame.parse(raw))
    if mode == 'sitor':
        from hfmodem.station.sitor_host import Collective
        collective = Collective(lambda line: bridge.group(*carriers.telex(line)))
        listener.hosts[mode] = replace(listener.hosts[mode], collective=collective)
        samples = np.pad(samples, (0, rate * 6))
        for at in range(0, len(samples), 4800):
            station.audio.feed(samples[at:at+4800])
            listener.poll()
    if mode == 'aether':
        from hfmodem.tests.station.test_aether import Band, attach
        band = Band()
        _, called = attach(band)
        called.modem.set_bandwidth('500')
        called.modem.set_chat(True)
        called.modem_beacon = bridge.heard_beacon
        called.modem_datagram = lambda message, sn: bridge.emit('gateway', (carriers.datagram(message), sn))
        band.play(None, 24000, samples)
        band.run(lambda: not bridge.events.empty(), limit_s=3)
        assert not called.told('ptt')
    if mode == 'js8':
        from hfmodem.harrier import js8
        speed = js8.NORMAL if beacon else js8.SLOW
        parts = js8.Assembler(speed.signal.slot_s, speed.signal.spacing_hz)
        for i, wave in enumerate(waves):
            slot = np.pad(wave, (round(rate * speed.signal.start_s), 3 * rate))
            d, = js8.decode(speed, slot, rate, low_hz=1400, high_hz=1600)
            for msg in parts.hear(i * speed.signal.slot_s, d.hz, d.snr_db, d.payload, d.flags, d.frame):
                assert msg.whole and msg.to == '@ALLCALL'
                bridge.group(msg.call, msg.text.encode(), msg.snr_db)
    if mode == 'vara':
        from hfmodem.kestrel.rx.cq_stream import CQDetector
        result, = CQDetector().feed(samples)
        if beacon:
            bridge.emit('heard', Heard.advanced(0, result.text, result.sn, 0))
        else:
            bridge.group(result.source, result.info)
    if mode == 'ardop':
        from hfmodem.besra.phy.demodulator import decode
        listener.broadcast = lambda via, msg: bridge.group(msg.source, msg.info)
        bridge.emit('fec', decode(samples)[0].payload)
        listener.poll()
    if mode == 'sabir':
        if beacon:
            modem = LinkModem(ArqConfig())
            modem.on_datagram = lambda body: bridge.emit('fec', body)
            modem.on_air(offair.to_analytic(samples))
        else:
            from hfmodem.sabir.sounding import hear_block
            data, path, _ = hear_block(samples)
            bridge.group('', data, path.snr_db)
    if mode == 'pactor':
        from hfmodem.shrike import pchat_lead, pchat_unproto
        if beacon:
            collector = unproto.Collector()
            raw = b''.join(e.data for e in collector.push(samples, 0) + collector.flush() if e.kind == 'text')
            bridge.emit('heard', envelope_heard(pchat_unproto.parse(raw, 0, 0), 0))
        else:
            message, = pchat_lead.observe(samples, rate)
            report = envelope_heard(pchat_unproto.parse(message.envelope, 0, 0), 0)
            bridge.group(report.source, report.info)
    listener.poll()
    assert not listener.failed
    if beacon:
        entry, = listener.heard
        assert entry.beacon and entry.grid == 'EN50AA' and entry.call == PLAIN.call
        assert entry.observation.protocol == mode and entry.observation.channel == channel.id
        assert entry.status in ('20I', '0I', 'BBS', 'answering')
        assert not list(book.recent())
    else:
        item, = book.recent()
        assert item.notice == PLAIN and item.mode == mode and item.received == channel.dial_hz
        assert not listener.heard


@pytest.mark.parametrize('mode, narrow, wide', [
    ('mercury', carriers.MERCURY_SHORT, carriers.MERCURY_WIDE),
    ('data2g', carriers.DATA2G, carriers.DATA2G_WIDE),
    ('ion', None, carriers.ION_SLICE),
    ('js8', carriers.JS8_NORMAL, carriers.JS8_NORMAL),
    ('modem73', None, carriers.MODEM73),
    ('aether', carriers.AETHER, carriers.AETHER_WIDE),
    ('ohf2800', carriers.OHF, carriers.OHF),
    ('pactor', carriers.NARROW, carriers.PACTOR),
])
def test_channel_and_key_time_choose_the_public_frame(listener, mode, narrow, wide):
    from hfmodem.contact.chat_roam import builtin
    from hfmodem.station.arbiter import Identity
    cfg = listener.station.cfg
    cfg.profile = profile('unregulated', because='simulation')
    cfg.station = replace(cfg.station, transmit=True, control='automatic')
    cfg.control = Control('automatic')
    cfg.rig = SimpleNamespace(max_key_s=30, ptt=SimpleNamespace(settle_s=.1))
    for name, carrier in [('pchat40', wide), ('vchat40', narrow)]:
        channel = builtin(name)
        listener.enter(channel)
        tx = CARRIERS[mode].prepare(listener, channel, PLAIN)
        assert (tx.form if tx else None) == (carrier.form if carrier else None)
    listener.station.arbiter.identity = Identity('N0CALL', tone_hz=2200)
    assert CARRIERS[mode].prepare(listener, channel, PLAIN) is None


def test_mercury_short_notice_needs_both_halves_on_one_dial():
    from hfmodem.osprey import link
    from hfmodem.station.listener_chat import Bridge
    wave = link.WAVEFORMS[link.CONTROL]
    tx = carriers.MERCURY_SHORT.prepare(PLAIN)
    samples, = tx.frames
    cut = 800 + wave.mode.samples + round(wave.mode.gap * tx.rate / 2)
    first, last = (wave.receive(part).payload for part in (samples[:cut], samples[cut:]))
    bridge = Bridge('mercury', 'N0CALL')
    for part in (last, first, last[:-1] + bytes([last[-1] ^ 1]), first):
        bridge.public_frame(part, 0.)
        assert bridge.events.empty()
    bridge.retuned()
    bridge.public_frame(last, 0.)
    assert bridge.events.empty()
    for part in (first, last):
        bridge.public_frame(part, 0.)
    assert bridge.events.get_nowait() == ('gateway', (PLAIN, 0.))
    raw = carriers.mercury(carriers.MERCURY_SHORT.form, PLAIN.call, b'CHAT 20IEN50AAW9SSJ')
    body = wave.receive(raw.frames[0]).payload
    assert carriers.mercury_body(body) == (PLAIN.call, b'CHAT 20IEN50AAW9SSJ')


def test_sitor_beacon_needs_its_check_and_packet_needs_its_sender():
    from hfmodem.station.listener_chat import Bridge
    with pytest.raises(ValueError):
        carriers.telex('CHAT 20IEN50AAW9SSJ 0000')
    bridge = Bridge('packet', 'N0CALL')
    assert not bridge.group('K1ABC', b'CHAT 20IEN50AAW9SSJ')
    assert bridge.events.empty()


def test_stop_before_the_next_js8_slot_cancels_the_beacon(listener):
    from hfmodem.contact.chat_roam import builtin
    from hfmodem.contact.vchat import Unsupported
    from hfmodem.station.listener_chat import Bridge
    listener.enter(builtin('vchat40'))
    station = listener.station
    station.cfg.profile = profile('unregulated', because='simulation')
    station.cfg.station = replace(station.cfg.station, transmit=True, control='automatic')
    bridge = Bridge('js8', PLAIN.call)
    bridge.listener = listener
    bridge.session = SimpleNamespace(flow=SimpleNamespace(cancelled=False), transmit_refusal=None, _band_fault=False)
    client = bridge.factory()
    client.initialize(PLAIN.call, 50)
    client.clock = lambda: 10.
    steps = client.send_beacon_steps('20IEN50AAW9SSJ', force=True)
    next(steps)
    bridge.session.flow.cancelled = True
    with pytest.raises(Unsupported, match='cancelled'):
        next(steps)
    assert not station.arbiter.requests
