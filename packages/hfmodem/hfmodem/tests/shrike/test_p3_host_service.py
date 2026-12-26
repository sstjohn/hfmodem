# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The host and the next key after the ISS drains its long packet."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike import arq, onair, placement, spec
from hfmodem.tests.shrike.test_p3_iss_notice import sender

FS = onair.FS


def test_mail_stream_allows_a_long_host_exchange(monkeypatch):
    from hfhost import ptc
    from hfmodem.contact import pchat
    from hfmodem.shrike.ptc import PtcHost

    host = PtcHost()
    host.feed(b'JHOST4\r')
    queued = bytearray()
    now = 0.

    def sleep(seconds):
        nonlocal now
        now += seconds

    def read(size):
        assert now < stream.deadline
        if now < ready:
            return b''
        reply = host.feed(bytes(queued))
        queued.clear()
        return reply

    clock = SimpleNamespace(monotonic=lambda: now, sleep=sleep)
    monkeypatch.setattr(ptc, 'time', clock)
    monkeypatch.setattr(pchat, 'time', clock)
    stream = SimpleNamespace(write=queued.extend, read=read)
    link = pchat.PtcLink(ptc.PtcClient(stream, channel=31), 'N0CAL')
    ready = 0.
    assert not link._state().state
    ready = 3.
    assert link._ask('G', 255).code == ptc.MSG
    assert not link._state().state


def test_duplex_idle_is_ready_before_the_draining_ack(tmp_path):
    s, tx = sender(tmp_path, long=True)
    s.host.settings['PDUPLEX'] = '1'
    a = s.host.arq
    packet = a._inflight
    tx._prerender_p3('long', packet.sl, packet.payload, packet.status, False)
    level, data, status = a.next_packet()
    assert not data and not status & spec.STATUS_CHANGEOVER
    with patch.object(placement, 'link_packet', wraps=placement.link_packet) as render:
        tx._p3_link_packet(('long', level, data, status | spec.STATUS_CHANGEOVER, False))
    render.assert_not_called()
    assert a._inflight is packet and not a.tx_acked_bytes


def test_late_new_packet_takes_the_next_long_slot(tmp_path):
    s, tx = sender(tmp_path, long=True)
    a, g, live = s.host.arq, tx.raster, tx.live
    live.limit = 14 * FS
    a.confirm_p3_entry()
    tx.aim(g, g.ticks)
    a.on_rx_cs(arq.CS_ACK)
    a.on_host_over()
    live.take_until(g.boundary(g.ticks) - round(.04 * FS))
    with patch.object(tx, '_tx_admitted', side_effect=lambda *a, **kw:
                      tx._late_unkeyed('empty', round(.02 * FS), rerender=True)):
        s.host.tick(cycle_ticks=g.ticks)
    packet = a._inflight
    assert tx.refused and packet.status & spec.STATUS_CHANGEOVER
    assert not packet.sent_at_level and tx.slots_used == [0]
    s.rx.new_cycle()
    slot = 2 * g.ticks
    boundary = tx.aim(g, slot)
    settle = round(tx.settle * FS)
    empty = np.zeros(0, np.float32)
    # Four rolling decodes costing 400 ms each cannot fit the last 1.25 s.
    with patch.object(s.rx.rx, '_decode', side_effect=lambda seg: live.spend(round(.4 * FS))):
        read = onair._read_hold(live, g, tx, s.host, s.rx, slot, boundary, tx.key_instant(g, slot),
                                empty, live.pos, settle, prefix=empty, prefix_at=live.pos,
                                flowing=False, quiet=False, listen=False, args=SimpleNamespace(replay=False),
                                h=2, final_listen=False)
    assert read.whole.size > 3.5 * FS
    assert not live.clamp_late(boundary)
    s.host.tick(cycle_ticks=g.ticks)
    assert tx.slots_used == [0, slot]
    assert a._inflight is packet


@pytest.mark.parametrize('confirmed,expected,watch', [
    (True, False, False), (False, False, True), (True, True, True)])
def test_post_key_watch_does_not_hold_the_host_on_established_p3(tmp_path, confirmed, expected, watch):
    s, tx = sender(tmp_path, long=True)
    if confirmed:
        s.host.arq.confirm_p3_entry()
    s.rx.p4 = SimpleNamespace(admitted=True, expected=expected, consumed=None)
    audio = np.zeros(2 * tx.raster.cycle_n, np.float32)
    start = tx.live.now
    with patch.object(s.rx, '_p4_read', side_effect=lambda *a, **kw: tx.live.spend(round(1.3 * FS))), \
            patch.object(s.rx, 'upgrade_scan'):
        onair._scan_frame(s.rx, audio, 0, upgrade=True)
    assert tx.live.now - start == (round(1.3 * FS) if watch else 0)


def test_owner_answers_between_post_key_reads(tmp_path, monkeypatch):
    from hfhost.ptc import Deframer, MSG, Packet
    from hfmodem.tests.shrike.p3_cycle_support import scene
    from hfmodem.tests.shrike.test_station_io import port

    s, tx, grid, live = scene(tmp_path, monkeypatch)
    live.flush_to(grid.boundary(0) - 9000)
    pending, replies = [], []
    s.host.hostmode = True
    poll = Packet(255, True, b'G', ignore_counter=True).encode()

    def service():
        if pending:
            replies.extend(Deframer().feed(s.host.feed(pending.pop())))

    station, _ = port(owner_poll=service)
    live.service_host = station._check
    scan = onair._scan_frame

    class ReadComplete(BaseException):
        pass

    def read(*args, **kw):
        if kw.get('upgrade') and s.rx._p3_recovery:
            assert len(replies) == 1 and replies[0].code == MSG
            assert station.pos == 0
            raise ReadComplete
        return scan(*args, **kw)

    def flush():
        replies.clear()
        pending[:] = [poll]
        live.spend(round(.02 * FS))

    monkeypatch.setattr(onair, '_scan_frame', read)
    monkeypatch.setattr(s.rx, 'flush', flush)
    monkeypatch.setattr(s.host.arq, 'on_host_connect', lambda *args: None)
    monkeypatch.setattr(onair, '_MasterGrid', lambda *args, **kwargs: grid)
    monkeypatch.setattr(onair, '_save_capture_async', lambda *args, **kwargs: None)
    args = onair.build_parser().parse_args(['--mycall', 'W9SSJ', '--hold', '4'])
    identity = SimpleNamespace(cw_call='W9SSJ', closing_required=lambda *a, **kw: False)
    with pytest.raises(ReadComplete):
        onair._drive_session(args, tx=tx, host=s.host, sessrx=s.rx, live=live,
                             rig=None, dx='DL6MAA', reply=None, outdir=tmp_path, identity=identity)
