# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""SCS `U` [6.100] and listen-mode unproto [6.49] on the PTC emulator."""
import numpy as np
import pytest

from hfhost import ptc
from hfmodem.shrike import onair, pactor1, unproto
from hfmodem.shrike.arq import State
from hfmodem.shrike.ptc import PtcHost, SimPeer
from hfmodem.tests.shrike.test_ptc_compatibility import Client

ENVELOPE = b'<2|N0CALL|||)>'
FEC = 0b100


def station(peer=None):
    peer = SimPeer() if peer is None else peer
    host = PtcHost(peer, mycall='N0CALL')
    client = Client(host)
    assert client.cmd('%L 1').code == ptc.OK
    return host, client, peer


def mode(client):
    return (client.cmd('G0', channel=254).data[0] >> 4) & 7


def decoded(audio):
    collector = unproto.Collector()
    events = collector.push(np.r_[audio, np.zeros(4 * pactor1.FS)], 0) + collector.flush()
    return b''.join(e.data for e in events if e.kind == 'text')


def test_u_1_sends_the_hosts_bytes_at_100_bd_twice_and_goes_idle():
    host, client, peer = station()
    assert client.cmd('U 1').code == ptc.OK
    assert mode(client) == FEC and client.cmd('G0', channel=254).data[0] & 0b1000
    assert client.exchange(ENVELOPE, command=False).code == ptc.OK
    assert client.cmd('L').text.split()[2] == '1'
    assert client.cmd('D').code == ptc.OK
    assert peer.unproto == []
    host.tick()
    assert peer.unproto == [(ENVELOPE, 100, 2)]
    assert mode(client) != FEC and client.cmd('L').text.split()[2:] == ['0', '0', '0', '0']
    assert client.cmd('%T').text == str(len(ENVELOPE))


@pytest.mark.parametrize('commands, sent', [
    (['U *3', 'U 2'], (200, 3)), (['U 2', 'DD', 'U'], (200, 2)), (['U *1', 'U'], (100, 1))])
def test_copies_and_mode_persist_and_bare_u_starts_the_last_mode(commands, sent):
    host, client, peer = station()
    for command in commands:
        assert client.cmd(command).code == ptc.OK
    assert host.unproto_job is not None
    client.exchange(b'x', command=False)
    client.cmd('D')
    host.tick()
    assert peer.unproto == [(b'x', *sent)]


@pytest.mark.parametrize('command', ['U 3', 'U 30', 'U 401', 'U *6', 'U *0', 'U x'])
def test_unsupported_modes_and_copies_fail_without_starting(command):
    host, client, _ = station()
    assert client.cmd(command).code == ptc.FAIL
    assert host.unproto_job is None and host.unproto_copies == 2


def test_dd_drops_the_job_unsent():
    host, client, peer = station()
    client.cmd('U 1')
    client.exchange(ENVELOPE, command=False)
    assert client.cmd('DD').code == ptc.OK
    host.tick()
    assert peer.unproto == [] and host.unproto_job is None and mode(client) != FEC


def test_no_call_and_no_second_job_while_one_is_open():
    host, client, _ = station()
    client.cmd('U 1')
    assert client.cmd('C N0DX').code == ptc.FAIL
    assert client.cmd('U 1').code == ptc.FAIL
    assert host.arq.state == State.LISTENING


def test_no_unproto_on_a_link_or_without_a_transmitter():
    host, client, _ = station()
    host.arq.state = State.CONNECTED
    assert client.cmd('U 1').code == ptc.FAIL
    bare = PtcHost(mycall='N0CALL')
    assert 'NOT SUPPORTED' in Client(bare).cmd('U 1').text


def test_an_open_job_ends_itself_after_four_idle_minutes():
    now = [0.0]
    peer = SimPeer()
    host = PtcHost(peer, mycall='N0CALL', clock=lambda: now[0])
    client = Client(host)
    client.cmd('U 1')
    client.exchange(ENVELOPE, command=False)
    now[0] = host.UNPROTO_IDLE_S - 1
    host.tick()
    assert peer.unproto == []
    now[0] = host.UNPROTO_IDLE_S
    host.tick()
    assert peer.unproto == [(ENVELOPE, 100, 2)]


def test_terminal_u_converses_until_the_qrt_character():
    peer = SimPeer()
    host = PtcHost(peer, mycall='N0CALL')
    assert b'ERROR' not in host.feed(b'U 1\r')
    host.feed(b'CQ CQ\r\x04')
    host.tick()
    assert peer.unproto == [(b'CQ CQ\r', 100, 2)]
    assert b'ERROR' not in host.feed(b'MYcall\r')


def test_a_job_longer_than_the_key_is_refused_at_admission(tmp_path):
    from hfmodem.station.arbiter import longest_burst_s
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path, max_key=10)
    tx.unproto_burst_s = longest_burst_s(10)
    host, client, _ = station(tx)
    client.cmd('U 1')
    assert client.exchange(b'x' * 7, command=False).code == ptc.OK
    reply = client.exchange(b'x' * 32, command=False)
    assert reply.code == ptc.FAIL and 'TRANSMIT BUFFER FULL' in reply.text


def test_the_radio_keys_the_job_once_and_our_receiver_reads_it(tmp_path, monkeypatch):
    keyed = []
    monkeypatch.setattr(onair.session, 'write_wav', lambda path, audio: keyed.append(np.asarray(audio)))
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path)
    host, client, _ = station(tx)
    client.cmd('U 1')
    client.exchange(ENVELOPE, command=False)
    client.cmd('D')
    host.tick()
    audio, = keyed
    assert decoded(audio) == ENVELOPE
    assert len(audio) / onair.FS == pytest.approx(unproto.seconds(ENVELOPE), abs=.02)



def test_a_pchat_beacon_keys_its_rup_beacon_the_gap_then_the_envelope(tmp_path, monkeypatch):
    from hfmodem.shrike import rup, pchat_unproto as sc
    keyed = []
    monkeypatch.setattr(onair.session, 'write_wav', lambda path, audio: keyed.append(np.asarray(audio)))
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path, p1_drive=.5)
    host, client, _ = station(tx)
    beacon = sc.envelope(1, 'N0CALL', '0A', 'EN52WX')
    client.cmd('U 1')
    client.exchange(beacon, command=False)
    client.cmd('D')
    host.tick()
    audio, = keyed
    head = round(rup.SECONDS * onair.FS)
    gap = round(rup.GAP_S * onair.FS)
    obs, = rup.observe(np.r_[np.zeros(4800), audio[:head], np.zeros(9600)], onair.FS)
    assert (obs.call, obs.tag.raw, obs.locator, obs.x) == ('N0CALL', '0A', 'EN52WX', rup.X)
    assert obs.first_sample == pytest.approx(4800, abs=24)
    end = np.flatnonzero(audio[:head])[-1] + 1
    start = end + np.flatnonzero(audio[end:])[0]
    assert head - end < 24 and start - end == pytest.approx(gap, abs=48)
    assert decoded(audio[start:]) == decoded(audio) == beacon
    # Each part at its own transmit level, neither above the station's drive.
    assert np.abs(audio[:end]).max() == pytest.approx(tx._psk_drive, rel=1e-3)
    assert np.abs(audio[start:]).max() == pytest.approx(tx._fsk_drive, rel=1e-3)
    assert len(audio) / onair.FS == pytest.approx(rup.SECONDS + rup.GAP_S + unproto.seconds(beacon), abs=.02)


def test_admission_counts_the_rup_beacon_ahead_of_a_pchat_beacon(tmp_path):
    from hfmodem.shrike import pchat_unproto as sc
    from hfmodem.station.arbiter import longest_burst_s
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path, max_key=15)
    tx.unproto_burst_s = longest_burst_s(15)
    host, client, _ = station(tx)
    client.cmd('U 1')
    reply = client.exchange(sc.envelope(1, 'N0CALL', '0A', 'EN52WX'), command=False)
    assert reply.code == ptc.FAIL and 'TRANSMIT BUFFER FULL' in reply.text
    assert client.exchange(sc.envelope(2, 'N0CALL'), command=False).code == ptc.OK


def heard_host(listen='1'):
    host, client, _ = station()
    client.cmd(f'%L {listen}')
    audio = np.r_[np.zeros(4800), unproto.signal(ENVELOPE), np.zeros(4 * pactor1.FS)]
    for at in range(0, len(audio), 12000):
        host.hear(audio[at:at + 12000], at)
    return host, client


def test_listen_delivers_heard_unproto_as_channel_data_without_holding_contacts():
    host, client = heard_host()
    assert host.contact_ready()
    assert 32 in client.cmd('G', channel=255).data
    reply = client.cmd('G')
    assert (reply.code, reply.data) == (ptc.DATA, ENVELOPE)
    assert client.cmd('G').code == ptc.OK


def test_listen_off_hears_nothing():
    host, client = heard_host('0')
    assert client.cmd('G').code == ptc.OK


def test_heard_text_is_never_a_contacts_text():
    host, client = heard_host()
    host.arq.state = State.CONNECTED
    assert client.cmd('G').code == ptc.OK


def test_with_listen_off_nothing_is_decoded(monkeypatch):
    host, client, _ = station()
    client.cmd('%L 0')
    monkeypatch.setattr(host._listener, 'push', lambda *a: pytest.fail('decoded with listen off'))
    host.hear(np.zeros(12000), 0)


def test_a_job_is_bounded_by_the_longest_burst_the_station_admits(tmp_path):
    from hfmodem.station.arbiter import longest_burst_s
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path, max_key=40, settle=.04)
    assert tx.unproto_max_s is None
    tx.unproto_burst_s = longest_burst_s(40, .04)
    assert tx.unproto_max_s < longest_burst_s(40, .04) <= 32
    host, client, _ = station(tx)
    client.cmd('U 1')
    data = b''
    while unproto.seconds(data + b'x' * 8) <= tx.unproto_max_s:
        data += b'x' * 8
    assert client.exchange(data, command=False).code == ptc.OK
    assert client.exchange(b'x' * 8, command=False).code == ptc.FAIL


def test_a_refused_job_is_reported_on_the_channel():
    host, client, _ = station()
    host.unproto_failed('complete keyed interval exceeds max_key_s')
    assert client.cmd('G').text == '(31) UNPROTO NOT SENT: complete keyed interval exceeds max_key_s'


def test_a_job_the_station_does_not_admit_ends_with_not_sent():
    from types import SimpleNamespace
    from hfmodem.shrike.station_runtime import StationPtcRuntime
    host = PtcHost(SimPeer(), mycall='N0CALL')
    host.unproto_job = object()
    StationPtcRuntime._unproto(SimpleNamespace(host=host, _port=None, contact=SimpleNamespace(admit=lambda: False)))
    assert host.unproto_job is None
    assert host.channel(host.ptchn).link == [f'({host.ptchn}) UNPROTO NOT SENT: the station admitted no transmission']
