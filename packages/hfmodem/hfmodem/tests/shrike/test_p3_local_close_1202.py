# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""An exhausted P3 entry gets one guarded P1 QRT slot on local close."""
import contextlib
import io
import sys

import pytest

from hfmodem.shrike import arq, onair, pactor1, rxfront, spec
from hfmodem.tests.shrike.test_no_p3_fallback import acknowledge, cs, entered, grant
from hfmodem.tests.shrike.test_p3_entry_after_grant_1202 import gateway_wav, SLOT_N


GUARDS = ['enabled', 'disabled', 'exhausted']
MS = onair.FS // 1000


def grid():
    return onair._MasterGrid(5 * onair.FS, SLOT_N, 0, packet_n=46080,
                             cs_n=5760, d_max_n=6240)


def exhaust_entry(host):
    for _ in range(arq.UPGRADE_SILENCE_CYCLES - 1):
        grant(host)
        host.tick()


def closing(tmp_path, guard='enabled'):
    """A local close on the bench stream, one tick short of its QRT."""
    from hfmodem.tests.shrike.p3_reply_support import duplex
    host, _, _ = entered(payload=b'keep these bytes')
    exhaust_entry(host)
    g = grid()
    tx = duplex(g, tmp_path, seconds=8)
    tx.attach(host)
    host.peer = tx
    tx.sessrx = onair._SessionRx(host)
    tx.aim(g, 0)
    tx.qrm_guard = guard != 'disabled'
    tx.guard_drops = onair.GUARD_MAX_DROPS + 1 if guard == 'exhausted' else 0
    host.arq.on_host_disconnect()
    assert host.arq.role == arq.ISS and host.arq._entry_local_close
    return host, tx, g


def decode(tx, g, at, protocol, word):
    event = rxfront.Event(at / onair.FS, 'cs', 'decoded control',
                          protocol=protocol, cs=word)
    tx.sessrx._on(event, anchored=True)
    onair._forecast_next_key(tx.sessrx, tx, g, at)
    assert g.peer_cs is not None and g.peer_cs.at == at


def spend_the_slot(host, tx, g, *, keyed, slot=0):
    """The QRT slot and the close behind it: PTT, audio and ARQ agree."""
    a = host.arq
    edges, bursts = ([True, False], 1) if keyed else ([], 0)
    tx.aim(g, slot)
    host.tick()
    assert tx.refused is not keyed and a.said_goodbye is keyed
    assert tx.rig.edges == edges and len(tx.live.emissions) == bursts
    if keyed:
        assert tx.tx_audio_start == g.boundary(slot)
    tx.aim(g, slot + 1)
    host.tick()
    assert a.state is arq.State.DISCONNECTED and a.goodbye_unplaceable is not keyed
    assert tx.rig.edges == edges and len(tx.live.emissions) == bursts
    assert a.transfer_unconfirmed is not None


@pytest.mark.parametrize('protocol', [spec.Protocol.PACTOR1, spec.Protocol.PACTOR3])
@pytest.mark.parametrize('lead_ms', [220, 830, 850, 980])
@pytest.mark.parametrize('guard', GUARDS)
def test_local_close_never_keys_beside_a_decoded_changeover(tmp_path, protocol, lead_ms, guard):
    """A changeover packet under our audio, under our PTT lead (P1 at -980 ms,
    P3 at -830 ms), or repeating on its raster under either, refuses the QRT."""
    host, tx, g = closing(tmp_path, guard)
    decode(tx, g, g.boundary(0) - lead_ms * MS, protocol, pactor1.CS_CHANGEOVER)
    spend_the_slot(host, tx, g, keyed=False)


@pytest.mark.parametrize('case,keyed', [
    ('clear', True),
    ('ends as PTT comes up', True),
    ('under the PTT lead', False),
    ('repeat under the audio', False),
    ('repeat under the PTT tail', False),
    ('repeat begins as PTT drops', True),
])
@pytest.mark.parametrize('guard', GUARDS)
def test_local_close_clears_its_whole_keyed_envelope(tmp_path, case, keyed, guard):
    """PTT up to PTT down against a 120 ms control and its next repeat."""
    probe, measured, _ = closing(tmp_path / 'measure')
    probe.tick()
    keyed_n = measured.tx_end - measured.tx_audio_start
    assert measured.rig.edges == [True, False] and keyed_n > 46080
    host, tx, g = closing(tmp_path, guard)
    ptt_up, ptt_down = g.boundary(0) - 40 * MS, g.boundary(0) + keyed_n
    at = {
        'clear': ptt_up - 5760 - 40 * MS,
        'ends as PTT comes up': ptt_up - 5760,
        'under the PTT lead': ptt_up - 5760 + 1,
        'repeat under the audio': g.boundary(0) + 100 * MS - g.cycle_n,
        'repeat under the PTT tail': ptt_down - 1 - g.cycle_n,
        'repeat begins as PTT drops': ptt_down - g.cycle_n,
    }[case]
    decode(tx, g, at, spec.Protocol.PACTOR1, pactor1.CS_ACK_A)
    spend_the_slot(host, tx, g, keyed=keyed)


@pytest.mark.parametrize('guard', GUARDS)
def test_a_later_word_does_not_erase_an_unexpired_changeover(tmp_path, guard):
    """CS3 at -1900 ms, then an ACK at -200 ms: the packet's repeat is under the QRT."""
    host, tx, g = closing(tmp_path, guard)
    decode(tx, g, g.boundary(0) - 1900 * MS, spec.Protocol.PACTOR1, pactor1.CS_CHANGEOVER)
    decode(tx, g, g.boundary(0) - 200 * MS, spec.Protocol.PACTOR1, pactor1.CS_ACK_A)
    spend_the_slot(host, tx, g, keyed=False)


@pytest.mark.parametrize('guard', GUARDS)
@pytest.mark.parametrize('forecast', [False, True])
def test_every_decoded_word_is_evidence_at_its_decode(tmp_path, guard, forecast):
    """CS3 at 3.105 s and an ACK at 4.805 s out of the decoder before one
    forecast, or before none: the QRT at 4.96-5.97 s lies 355 ms into the
    changeover's repeat."""
    host, tx, g = closing(tmp_path, guard)
    assert g.boundary(0) == 5 * onair.FS
    for t, word in ((3.105, pactor1.CS_CHANGEOVER), (4.805, pactor1.CS_ACK_A)):
        tx.sessrx._on(rxfront.Event(t, 'cs', 'decoded control',
                                    protocol=spec.Protocol.PACTOR1, cs=word),
                      anchored=True)
    if forecast:
        onair._forecast_next_key(tx.sessrx, tx, g, round(3.105 * onair.FS))
    assert [(a / onair.FS, w) for a, w, *_ in g.peer_air()] == [(3.105, 46080), (4.805, 5760)]
    spend_the_slot(host, tx, g, keyed=False)


@pytest.mark.parametrize('guard', GUARDS)
def test_a_word_the_duplicate_filter_drops_is_still_evidence(tmp_path, guard):
    """An anchored ACK at 4.805 s, then a swept CS3 at 4.985 s the event filter
    takes for the same transmission: the QRT at 6.25 s lies across its repeat."""
    host, tx, g = closing(tmp_path, guard)
    for t, word, anchored in ((4.805, pactor1.CS_ACK_A, True),
                              (4.985, pactor1.CS_CHANGEOVER, False)):
        tx.sessrx._on(rxfront.Event(t, 'cs', 'decoded control',
                                    protocol=spec.Protocol.PACTOR1, cs=word),
                      anchored=anchored)
    assert len(tx.sessrx.cs_log) == 1
    assert [(a / onair.FS, w) for a, w, *_ in g.peer_air()] == [(4.805, 5760), (4.985, 46080)]
    assert g.boundary(1) == 6.25 * onair.FS
    spend_the_slot(host, tx, g, keyed=False, slot=1)


@pytest.mark.parametrize('guard', GUARDS)
def test_selecting_p1_does_not_erase_a_decoded_p2_packet(tmp_path, guard):
    """A CRC-valid P2 packet at -1100 ms repeats under the QRT after the close picks P1."""
    host, tx, g = closing(tmp_path, guard)
    g.note_p2_packet(g.boundary(0) - 1100 * MS)
    onair._reverse_before_key(g, host, tx, 0)
    assert g._p2_peer is None
    spend_the_slot(host, tx, g, keyed=False)


def test_peer_evidence_accumulates_until_each_item_expires():
    g = grid()
    at = g.anchor
    g.note_peer_codeword(at, 5760, 'CS3/break-in', 'peer', protocol=spec.Protocol.PACTOR1)
    g.note_p2_packet(at + 100)
    g._p3_peer_confirmed = True
    g.note_p3_packet(at + 200, 39120, g.cycle_n)
    g.cycles += 1
    g.note_peer_codeword(at + 300, 5760, 'CS1/ack', 'peer', protocol=spec.Protocol.PACTOR1)
    g.peer_cs = g._p2_peer = g._p3_peer = g.peer_onset = None
    g.protocol = spec.Protocol.PACTOR1
    assert [(a, w) for a, w, *_ in g.peer_air()] == [
        (at, 46080), (at + 100, onair.P2_PACKET_N), (at + 200, 39120), (at + 300, 5760)]
    g.cycles += 1          # packets live one cycle past their own
    assert [a for a, *_ in g.peer_air()] == [at, at + 300]
    g.cycles += 2          # words live ISS_GUARD_CYCLES
    assert [a for a, *_ in g.peer_air()] == [at + 300]
    # ...and by the sample clock where the cycle count has stopped.
    g.forget_stale(at + 300 + onair.ISS_GUARD_CYCLES * g.cycle_n + 5760 + 1)
    assert g.peer_air() == []


def evidence(g, kind, at):
    """Give the grid one kind of peer evidence at `at`; return its occupancy."""
    if kind == 'word':
        g.note_peer_codeword(at, 5760, 'CS1/ack', 'peer', protocol=spec.Protocol.PACTOR1)
        return 5760
    if kind == 'changeover':
        g.note_peer_codeword(at, 5760, 'CS3/break-in', 'peer',
                             protocol=spec.Protocol.PACTOR1)
        return 46080
    if kind == 'p3 packet':
        g.note_p3_packet(at, 39120, g.cycle_n)
        return 39120
    g.peer_onset = at
    return 5760 if g.sending else g.data_n


@pytest.mark.parametrize('sending', [False, True])
@pytest.mark.parametrize('kind', ['word', 'changeover', 'p3 packet', 'onset'])
def test_envelope_is_refused_by_every_kind_of_peer_evidence_in_either_role(sending, kind):
    g = grid()
    g.sending = sending
    at = g.anchor
    width = evidence(g, kind, at)
    assert [(a, w) for a, w, *_ in g.peer_air()] == [(at, width)]
    inside = g.envelope_refusal(at + width - 1, 1)
    assert inside is not None and inside.kind == 'observed'
    assert g.envelope_refusal(at + width, 1) is None
    # The keyed tail may touch the burst's first sample and not cover it.
    assert g.envelope_refusal(at - 480, 480) is None
    assert g.envelope_refusal(at - 480, 481).kind == 'observed'
    # Its next repeat on the peer's raster is held clear the same way.
    assert g.envelope_refusal(at + g.cycle_n - 480, 480) is None
    assert g.envelope_refusal(at + g.cycle_n - 480, 481).kind == 'projected'
    g.cycles += onair.ISS_GUARD_CYCLES + 1
    assert g.peer_air() == []


@pytest.mark.parametrize('sending', [False, True])
def test_envelope_reads_all_the_evidence_and_not_the_latest(sending):
    """A newer word does not hide a packet still on the air, nor a P3 link a P1 word."""
    g = grid()
    g.sending, g.protocol, g._p3_peer_confirmed = sending, spec.Protocol.PACTOR3, True
    at = g.anchor
    g.note_p3_packet(at, 39120, g.cycle_n)
    g.note_peer_codeword(at + 48000, 5760, 'CS1/ack', 'peer', protocol=spec.Protocol.PACTOR1)
    assert 'P3 packet' in g.envelope_refusal(at + 39119, 1)
    assert 'CS1/ack' in g.envelope_refusal(at + 48000, 1)
    assert g.envelope_refusal(at + 39120, 1) is None


@pytest.mark.parametrize('local_protocol', [spec.Protocol.PACTOR1, spec.Protocol.PACTOR3])
@pytest.mark.parametrize('long_cycle', [False, True])
@pytest.mark.parametrize('sending', [False, True])
@pytest.mark.parametrize('peer_protocol,name,width_ms', [
    (spec.Protocol.PACTOR1, 'CS3/break-in', 960),
    (spec.Protocol.PACTOR2, 'BREAK-IN', 800),
    (spec.Protocol.PACTOR3, 'BREAK-IN', 810),
])
def test_decoded_changeover_occupancy_follows_peer_kind(
        local_protocol, long_cycle, sending, peer_protocol, name, width_ms):
    """A changeover stays short even on our long cycle or after a mode switch."""
    g = onair._MasterGrid(5 * onair.FS, SLOT_N, 0, packet_n=46080,
                         cs_n=5760, d_max_n=6240)
    g.protocol, g.cycle_long, g.sending = local_protocol, long_cycle, sending
    at = g.anchor
    head_n = round((.120 if peer_protocol is spec.Protocol.PACTOR1 else .210) * onair.FS)
    g.note_peer_codeword(at, head_n, name, 'peer', protocol=peer_protocol)
    g.peer_onset, g.peer_onset_cycle = at, g.cycles
    width = round(width_ms / 1000 * onair.FS)
    assert g._peer_air_evidence()[1] == width
    for changeover in (False, True):
        why = g.key_refusal(at + width - 1, 1, changeover=changeover)
        assert why is not None and why.kind == 'observed'
        assert g.key_refusal(at + width, 1, changeover=changeover) is None
    # Sample ageing must retain the same complete burst as the keying guard.
    limit = onair.ISS_GUARD_CYCLES * g.cycle_n + width
    g.forget_stale(at + limit)
    assert g.peer_cs is not None
    g.forget_stale(at + limit + 1)
    assert g.peer_cs is None


@pytest.mark.parametrize('fallback', [False, True])
def test_confirmed_p3_disconnect_handshake_is_unchanged(fallback):
    """Confirmed P3 retains its repeated P3 QRT/ACK handshake, beyond one slot."""
    host, tx, _ = entered(enabled=not fallback)
    for _ in range(10):
        acknowledge(host)
        if host._txbuf == 0:
            break
    a = host.arq
    assert host._txbuf == 0 and a._p3_entry_confirmed and not a.entry_pending
    mark = len(tx.emissions)
    idle = a._inflight
    a.on_host_disconnect()
    assert host.protocol is spec.Protocol.PACTOR3
    assert not a._entry_local_close and not a._entry_p1_close
    assert a._inflight is idle and not idle.payload
    acknowledge(host)
    for _ in range(2):
        host.tick()
        assert a.state is arq.State.DISCONNECTING and a.said_goodbye
    qrts = tx.emissions[mark:]
    assert len(qrts) == 3
    assert all(row == qrts[0] for row in qrts)
    assert qrts[0][0:2] == (spec.Protocol.PACTOR3, 'packet')
    assert qrts[0][3] & spec.STATUS_QRT
    acknowledge(host)
    assert a.goodbye_acked and a.state is arq.State.DISCONNECTED
    assert a.transfer_unconfirmed is None


@pytest.mark.parametrize('command', ['D', '#D'])
def test_serial_host_close_and_crc_retry_owe_only_one_qrt(command):
    from hfhost import ptc
    from hfmodem.shrike.ptc import PtcHost
    from hfmodem.tests.shrike.test_no_p3_fallback import Recorder
    from hfmodem.tests.shrike.test_ptc_compatibility import Client
    tx = Recorder()
    host = PtcHost(peer=tx, mycall='W9SSJ')
    host.enable_owner()
    client = Client(host)
    host.p1_grant_only = True
    host.arq.on_host_connect('W9SSJ', 'WS8EOC')
    host.on_rx_event(cs(pactor1.CS_SPEED, spec.Protocol.PACTOR1))
    host.tick()
    host.arq.on_host_data(b'retained application bytes')
    grant(host)
    host.tick()
    exhaust_entry(host)
    mark = len(tx.emissions)
    assert client.cmd(command).code == ptc.OK
    assert client.retry().code == ptc.OK
    assert client.exchange(b'late host write', False).code == ptc.FAIL
    host.tick()
    assert host.arq.state is arq.State.DISCONNECTING
    assert tx.emissions[mark:][0][:3] == (
        spec.Protocol.PACTOR1, 'packet', pactor1.qrt_field('WS8EOC', host.p1_baud))
    assert client.cmd('L').data.split()[-1] == b'3'
    grant(host)
    host.tick()
    assert host.arq.state is arq.State.DISCONNECTED
    assert len(tx.emissions) == mark + 1


@pytest.mark.parametrize('fallback', [False, True])
@pytest.mark.parametrize('evidence', ['initial', 'current', 'stale', 'truncated'])
@pytest.mark.parametrize('reply', ['none', 'grant', 'ack', 'breakin', 'packet'])
def test_host_close_spends_one_slot_without_sending_retained_data(fallback, evidence, reply):
    host, tx, _ = entered(enabled=not fallback, payload=b'never deliver these bytes')
    a = host.arq
    if evidence != 'initial':
        grant(host)
        host.tick()
    if evidence == 'stale':
        host.tick(elapsed_ticks=3)
    elif evidence == 'truncated':
        a.note_entry_window_truncated()
    wire = a._inflight.payload + bytes(a._outbuf)
    sent, mark, counter = host.sent_total, len(tx.emissions), a.tx_seq
    a.on_host_disconnect()
    assert a.terminal_pending
    if evidence in ('initial', 'current'):
        for _ in range(arq.UPGRADE_SILENCE_CYCLES + 1 - a._inflight.sent_at_level):
            host.tick()
            assert tx.emissions[mark] == tx.emissions[mark - 1]
            mark += 1
    else:
        assert host.protocol is spec.Protocol.PACTOR1
    host.tick()
    assert not a.on_host_data(b'late bytes', before_qrt=True)
    assert a.state is arq.State.DISCONNECTING and a.said_goodbye
    assert tx.emissions[mark:] == [
        (spec.Protocol.PACTOR1, 'packet', pactor1.qrt_field('WS8EOC', host.p1_baud), counter)]
    if reply == 'grant':
        grant(host)
    elif reply == 'packet':
        a.on_rx_packet(1, b'peer traffic', spec.STATUS_QRT, True,
                       protocol=spec.Protocol.PACTOR1)
    elif reply != 'none':
        host.on_rx_event(cs((pactor1.CS_ACK_B if counter & 1 else pactor1.CS_ACK_A)
                            if reply == 'ack' else pactor1.CS_CHANGEOVER,
                            spec.Protocol.PACTOR1))
    assert a.state is arq.State.DISCONNECTING  # The slot still belongs to QRT.
    a.on_host_disconnect()  # Repeated intent cannot buy another slot.
    host.tick()
    assert a.state is arq.State.DISCONNECTED and not a.goodbye_acked
    assert host.sent_total == sent and len(tx.emissions) == mark + 1
    assert a.transfer_unconfirmed['field'] + a.transfer_unconfirmed['suffix'] == wire + b'late bytes'
    for _ in range(3):
        host.tick()
    assert len(tx.emissions) == mark + 1


@pytest.mark.parametrize('overlap', [False, True])
def test_host_close_uses_grid_and_never_stands_down(tmp_path, monkeypatch, overlap):
    from hfmodem.tests.shrike.p3_reply_support import duplex
    host, _, _ = entered(payload=b'retained host data')
    exhaust_entry(host)
    a = host.arq
    wire = a._inflight.payload + bytes(a._outbuf)
    g = onair._MasterGrid(5 * onair.FS, SLOT_N, 0, packet_n=46080,
                         cs_n=5760, d_max_n=6240)
    tx = duplex(g, tmp_path, seconds=8)
    tx.attach(host)
    host.peer = tx
    tx.aim(g, 0)
    tx.qrm_guard = False
    tx.guard_drops = onair.GUARD_MAX_DROPS + 1
    if overlap:
        g.peer_onset, g.peer_onset_cycle = g.anchor, g.cycles
        g.note_peer_codeword(g.anchor, 5760, '0x59A', 'peer',
                             protocol=spec.Protocol.PACTOR1)
    log = []
    monkeypatch.setattr(host, 'log', log.append)
    a.on_host_disconnect()
    host.tick()
    assert a.state is arq.State.DISCONNECTING
    assert a.said_goodbye is not overlap
    assert len(tx.live.emissions) == (0 if overlap else 1)
    if not overlap:
        assert tx.tx_audio_start == g.boundary(0)
        assert tx.rig.edges == [True, False]
    tx.aim(g, 1)
    host.tick()
    assert a.state is arq.State.DISCONNECTED and a.goodbye_unplaceable is overlap
    assert a.transfer_unconfirmed['field'] + a.transfer_unconfirmed['suffix'] == wire
    assert any('closed locally after one slot' in line for line in log)
    assert len(tx.live.emissions) == (0 if overlap else 1)


@pytest.mark.parametrize('overlap', [False, True])
def test_driver_ceiling_spends_one_guarded_qrt_slot(tmp_path, monkeypatch, overlap):
    wav = tmp_path / 'gateway.wav'
    gateway_wav(wav, 60)
    air, refused, closed = [], [], []
    transmit, finish = onair.RadioTx._tx, arq.PactorArq._finish_disconnected
    budget_init = onair._HoldBudget.__init__

    def short_ceiling(self, *args, **kwargs):
        kwargs['ceiling'] = 3  # slots since the last byte: inside entry, before the three-copy fail-down
        budget_init(self, *args, **kwargs)

    def keyed(self, audio, what, *args, **kwargs):
        if 'QRT' in what and overlap:
            g = self.raster
            g.peer_onset, g.peer_onset_cycle = self.boundary, g.cycles
            g.note_peer_codeword(self.boundary, 5760, '0x59A', 'peer',
                                 protocol=spec.Protocol.PACTOR1)
            # Previous refusals must never make this terminal QRT stand down.
            self.guard_drops = onair.GUARD_MAX_DROPS + 1
            self.qrm_guard = False
        result = transmit(self, audio, what, *args, **kwargs)
        (refused if self.refused else air).append((what, self.boundary))
        return result

    def disconnected(self):
        closed.append((self.state, self.said_goodbye, self.goodbye_unplaceable))
        return finish(self)

    monkeypatch.setattr(onair._HoldBudget, '__init__', short_ceiling)
    monkeypatch.setattr(onair.RadioTx, '_tx', keyed)
    monkeypatch.setattr(arq.PactorArq, '_finish_disconnected', disconnected)
    monkeypatch.setattr(onair, '_save_capture_async', lambda *a, **kw: None)
    monkeypatch.setattr(sys, 'argv', [
        'shrike.onair', '--replay', str(wav), '--hold', '24', '--max-cycles', '8',
        '--mycall', 'W9SSJ', '--dxcall', 'K7ABC', '--dial', '7100000',
        '--outdir', str(tmp_path / 'out'), '--message', 'unsent message ' * 20, '--p1-grant-only'])
    log = io.StringIO()
    with contextlib.redirect_stdout(log), contextlib.suppress(SystemExit):
        onair.main()
    entries = [at for what, at in air if 'ENTRY' in what]
    qrts = [at for what, at in air + refused if 'QRT' in what]
    assert len(qrts) == 1, log.getvalue()[-4000:]
    # ENTRY retains its +234-sample placement; the goodbye uses the P1 boundary.
    assert qrts[0] == entries[-1] - 234 + SLOT_N and qrts[0] % SLOT_N == 0
    assert all(at <= qrts[0] for _, at in air + refused if at is not None)
    assert len(closed) == 1 and closed[0][1:] == (not overlap, overlap)
    assert (tmp_path / 'out' / 'p3-transfer-unconfirmed.bin').read_bytes().endswith(b'unsent message ')
    assert 'closed locally' in log.getvalue()
    if overlap:
        assert 'no stand-down for a terminal P1 QRT' in log.getvalue()
        assert 'QRT unplaceable' in log.getvalue()
