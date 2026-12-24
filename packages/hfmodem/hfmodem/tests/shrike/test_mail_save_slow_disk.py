# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A disk that takes its time over a received mail costs PACTOR no reply slot,
and nothing that acknowledges the mail is queued until it is saved."""
import math
from types import SimpleNamespace

import pytest

from hfmodem.shrike import onair, ptc
from hfmodem.shrike.arq import ISS
from hfmodem.shrike.p4observation import Kind
from hfmodem.tests.shrike import test_hold_stall as hold
from hfmodem.tests.shrike import test_late_entry_loop as loop
from hfmodem.tests.shrike import test_p3_current_packet_loop as p3
from hfmodem.tests.shrike.test_p1_mail_turns_1208 import _packet
from hfmodem.tests.shrike.test_p1_speed_down import irs_at_200
from hfmodem.tests.shrike.test_p3_current_packet_loop import captured_turn  # noqa: F401
from hfmodem.tests.shrike.test_p4_downfix_1218 import irs, n
from hfmodem.tests.shrike.test_p4turn import ack_frame
from hfmodem.tests.winlink.test_receive_failure import SlowDisk, last_bytes_pending

DISKS = pytest.mark.parametrize('seconds', [.5, 3])


@DISKS
def test_p1_answers_every_cycle_while_the_mail_is_saved(tmp_path, monkeypatch, seconds):
    disk = SlowDisk(monkeypatch, seconds)
    host, peer = irs_at_200()
    client, tail, path = last_bytes_pending(tmp_path, host.arq.on_host_data,
                                            host.arq.clear_unconfirmed, tail=20)
    host.arq.clear_unconfirmed()
    host.app = client
    keyed = len(peer.frames)
    saves = []
    for cycle in range(8):
        _packet(host, (cycle + 1) & 3, tail if cycle == 0 else b'more')
        saves.append(disk.tick(client, cycle * 1.25))
        assert bool(host._txbuf) == saves[-1] == path.exists()
        host.app_turns()
        host.tick()
        if host.arq.role is ISS:
            break
        assert len(peer.cs) == cycle + 1 and not peer.frames[keyed:]
    assert saves.index(True) == math.ceil(seconds / 1.25)
    assert peer.frames[keyed][2:] == ('BK', b'FF\r')


@DISKS
def test_p1_keys_every_slot_of_a_live_link_while_the_mail_is_saved(tmp_path, monkeypatch, seconds):
    disk, made, sent, delivered = SlowDisk(monkeypatch, seconds), {}, [], []
    box = tmp_path / 'mail'
    box.mkdir()
    client, tail, path = last_bytes_pending(box, sent.append)
    sent.clear()
    deliver = ptc.PtcHost.deliver

    def note(host, blob):
        deliver(host, blob)
        if made.get('host') is host:
            delivered.append(made['air'].now)
            if len(delivered) == 3:
                with disk.charging(lambda s: made['air'].spend(round(s * hold.FS))):
                    client.on_link_data(tail)
            assert disk.tick(client, made['air'].now / hold.FS) == bool(sent) == path.exists()

    monkeypatch.setattr(ptc.PtcHost, 'deliver', note)
    air, *_ = hold._session(monkeypatch, tmp_path / 'session', None, made)
    keys = [start for start, end in air.emissions if end - start < 2 * hold.FS]
    assert len(delivered) > 3 and keys[-1] > delivered[2]
    assert {b - a for a, b in zip(keys, keys[1:])} == {hold.SLOT_N}
    disk.ready.set()


@DISKS
def test_p3_answers_every_recorded_packet_while_the_mail_is_saved(
        monkeypatch, tmp_path, captured_turn, seconds):  # noqa: F811
    disk, sent, peers, seen, waited = SlowDisk(monkeypatch, seconds), [], [], [], []
    box = tmp_path / 'mail'
    box.mkdir()
    client, tail, path = last_bytes_pending(box, sent.append)
    sent.clear()
    init, on_rx_event = loop.LatePeer.__init__, onair.PtcHost.on_rx_event

    def note(self, *args, **kwargs):
        init(self, *args, **kwargs)
        peers.append(self)

    def wait(s):
        waited.append(s)
        peers[0].spend(round(s * p3.FS))

    def deliver(self, event):
        result = on_rx_event(self, event)
        if event.packet is not None and event.packet[3] and str(self.protocol).endswith('3'):
            now = peers[0].now / p3.FS
            seen.append(now)
            if len(seen) == 8:
                with disk.charging(wait):
                    client.on_link_data(tail)
            assert disk.tick(client, now) == bool(sent) == path.exists()
        return result

    monkeypatch.setattr(loop.LatePeer, '__init__', note)
    monkeypatch.setattr(onair.PtcHost, 'on_rx_event', deliver)
    scored = p3._run_captured_turn(monkeypatch, tmp_path, captured_turn, 0)
    assert all(cs == want for _, cs, want in scored), scored
    assert [cycle for cycle, _, _ in scored] == list(range(scored[0][0], 18)), scored
    assert sent == [b'FF\r'] and not waited    # this tape alone forgives 40 ms


@DISKS
def test_p4_answers_every_packet_while_the_mail_is_saved(tmp_path, monkeypatch, seconds):
    disk, sent = SlowDisk(monkeypatch, seconds), []
    client, tail, path = last_bytes_pending(tmp_path, sent.append, tail=20)
    sent.clear()
    turn, _ = irs('U27', managed_application=True)
    turn.adapter.host = SimpleNamespace(deliver=client.on_link_data, supervisor=lambda *args: None)
    held = 0
    for i in range(4):
        at, waited = 1000 + 3.75 * i, []
        due = n(at + 3.425)
        with disk.charging(waited.append):
            turn.observe(ack_frame(n(at), tail, 1, Kind.LONG), now=due - turn.lead - 1)
        assert not waited       # it would key this much past the slot
        saved = disk.tick(client, at)
        held += not saved
        assert bool(sent) == saved == path.exists()
        assert not onair._p4_mail_progress(client, turn, due - turn.lead - 1, drained=True)
        reply = turn.decide(due - turn.lead)
        assert reply.stream_sample == due and reply.word
        turn.keyed()
    assert held == 1 and sent == [b'FF\r']
