# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import struct
from urllib.parse import parse_qs, urlsplit

import pytest

from hfmodem.tests.timing import within

from hfmodem import __version__
from hfmodem.contact.hop_score import spotted
from hfmodem.core import config
from hfmodem.station.pskreporter import (PARSE_SLICE, QUERY_INTERVAL, QUERY_MARGIN_S, QUERY_URL, QUERY_WINDOW_S,
                                         MEASURED_TEMPLATE,
                                         Config, Encoder, HeardUs, QueryGate, Reporter, Sighting, Spot, SpotWatch, reporter)


def test_official_complete_packet_fixture():
    # pskdev's public Homebrew v5.6 packet, with sequence explicitly set to one.
    encoder = Encoder('N1DQ', 'FN42hn', software='Homebrew v5.6', domain=0)
    encoder.sequence = 1
    packet = encoder.packet([
        Spot('N1DQ', 14070567, 0x47953254, 'cq', 'PSK'),
        Spot('KB1MBX', 14070987, 0x47953268, 'beacon', 'PSK'),
    ], now=0x47953272)
    expected = bytes.fromhex('''
        000a00ac479532720000000100000000
        000300249992000300018002ffff0000768f8004ffff0000768f8008ffff0000768f0000
        0002002c999300058001ffff0000768f800500040000768f800affff0000768f800b00010000768f00960004
        99920020044e31445106464e3432686e0d486f6d65627265772076352e360000
        9993002c044e31445100d6b3270350534b0147953254064b42314d425800d6b4cb0350534b01479532680000
    ''')
    # The one packet form serves every mode, so the template with an SNR goes along.
    assert MEASURED_TEMPLATE in packet
    packet = packet.replace(MEASURED_TEMPLATE, b'')
    assert packet[:2] + struct.pack('!H', len(packet)) + packet[4:] == expected


class UDP:
    def __init__(self):
        self.packets = []
        self.fail = False
        self.closed = False

    def settimeout(self, value):
        assert value == 2

    def sendto(self, packet, address):
        assert address == ('127.0.0.1', 4739)
        if self.fail:
            raise OSError('fake network down')
        self.packets.append(packet)
        return len(packet)

    def close(self):
        self.closed = True


def fixture(enabled=True, capacity=256):
    now = [0.0]
    udp = UDP()
    calls = []

    def resolve(host, port, **kwargs):
        calls.append((host, port))
        return [(2, 2, 17, '', ('127.0.0.1', 4739))]

    reporter = Reporter(Config('W9SSJ', 'EN61', enabled, capacity),
                        clock=lambda: now[0], wall=lambda: 1700000000 + now[0],
                        resolver=resolve, socket_factory=lambda *args: udp,
                        start_worker=False)
    return reporter, now, udp, calls


def spot(call='K1ABC'):
    return Spot(call, 14106500, 1700000000, 'beacon')


def test_disabled_never_resolves_or_creates_socket():
    r, now, udp, calls = fixture(False)
    assert not r.offer(spot())
    now[0] = 10000
    r._batch()
    r.stop()
    assert calls == [] and udp.packets == []


def test_batch_dedupe_own_call_and_stable_socket():
    r, now, udp, calls = fixture()
    assert not r.offer(spot('W9SSJ'))
    assert r.offer(spot())
    assert not r.offer(spot())
    r._batch()
    assert udp.packets == []
    for i in range(4):
        now[0] = 300 * (i + 1)
        if i:
            assert r.offer(spot())
        r._batch()
    assert len(calls) == 1 and len(udp.packets) == 4
    assert [struct.unpack('!I', p[8:12])[0] for p in udp.packets] == [0, 1, 2, 3]
    assert all(p[16:18] == b'\x00\x03' for p in udp.packets[:3])
    assert udp.packets[3][16:18] == b'\x99\x92'
    assert b'VARAC' in udp.packets[0] and f'hfmodem {__version__}'.encode() in udp.packets[0]
    now[0] = 4500
    r.offer(spot())
    r._batch()
    assert udp.packets[-1][16:18] == b'\x00\x03'


def test_a_measured_report_carries_the_snr_and_the_senders_locator():
    encoder = Encoder('W9SSJ', 'EN61', software='x', domain=0)
    packet = encoder.packet([Spot('K1ABC', 14075500, 1700000000, 'decode', 'FT8', 'FN42', -14.6)], now=0)
    assert bytes.fromhex('0002003c99940007') in packet
    record = (b'\x05K1ABC' + struct.pack('!I', 14075500) + struct.pack('!b', -15) + b'\x03FT8\x01'
              + b'\x04FN42' + struct.pack('!I', 1700000000))
    at = packet.index(record)
    assert packet[at - 4:at] == struct.pack('!HH', 0x9994, 4 + len(record) + -len(record) % 4)


def test_one_packet_carries_the_reports_of_every_mode():
    chat = Spot('K1ABC', 14106500, 1700000000, 'cq')
    ft8 = Spot('K2DEF', 14075500, 1700000000, 'decode', 'FT8', 'FN42', -9)
    packet = Encoder('W9SSJ', 'EN61', software='x', domain=0).packet([ft8, chat], now=0, templates=False)
    assert packet.count(b'\x99\x93') == packet.count(b'\x99\x94') == 1
    assert b'\x05K1ABC' in packet and b'\x05K2DEF' in packet


def test_an_antenna_goes_in_the_receivers_own_descriptor():
    packet = Encoder('W9SSJ', 'EN61', software='x', domain=0, antenna='EFHW').packet([spot()], now=0)
    assert bytes.fromhex('0003002c99950004 0001 8002ffff0000768f 8004ffff0000768f 8008ffff0000768f 8009ffff0000768f 0000') in packet
    assert b'\x05W9SSJ\x04EN61\x01x\x04EFHW' in packet


@pytest.mark.parametrize('blank', ['', '  '])
def test_a_blank_antenna_is_no_field_and_a_blank_program_is_ours(blank):
    packet = Encoder('W9SSJ', 'EN61', software=blank, domain=0, antenna=blank).packet([spot()], now=0)
    name = f'hfmodem {__version__}'.encode()
    assert b'\x05W9SSJ\x04EN61' + bytes([len(name)]) + name in packet
    assert b'\x80\x09' not in packet and b'\x99\x95' not in packet


def test_the_station_files_program_name_is_sent_as_written():
    made = []
    reporter(station(dict(report=True, software='My shack 2 ')), make=made.append, say=lambda line: None)
    packet = Reporter(made[0], start_worker=False)._encoder.packet([spot()], now=0)
    assert b'\x05W9SSJ\x04EN61\x0bMy shack 2 ' in packet and b'hfmodem' not in packet


def test_the_same_station_on_another_band_is_a_new_report():
    r, *_ = fixture()
    assert r.offer(Spot('K1ABC', 14075500, 1700000000, 'decode', 'FT8'))
    assert not r.offer(Spot('K1ABC', 14075900, 1700000030, 'decode', 'FT8'))
    assert r.offer(Spot('K1ABC', 7075500, 1700000060, 'decode', 'FT8'))


def test_a_full_packet_goes_without_waiting_and_the_last_part_waits():
    r, now, udp, _ = fixture()
    for n in range(100):
        assert r.offer(spot(f'K{n % 10}A{chr(65 + n // 10)}'))
    now[0] = 300
    while r._batch():
        pass
    assert len(udp.packets) == 2 and r.status()['submitted'] == 100
    assert all(len(p) <= 1200 for p in udp.packets)
    r.offer(spot('K1ZZZ'))
    assert not r._batch()


def test_queue_cap_failure_retry_and_stop_no_flush():
    r, now, udp, calls = fixture(capacity=1)
    assert r.offer(spot())
    assert not r.offer(spot('K2ABC'))
    udp.fail = True
    now[0] = 300
    r._batch()
    assert r.status()['queued'] == 1 and r.status()['error']
    udp.fail = False
    now[0] = 600
    r._batch()
    assert r.status()['submitted'] == 1 and r.status()['error'] is None
    assert r.offer(spot('K2ABC'))
    r.stop()
    now[0] = 900
    r._batch()
    assert len(udp.packets) == 1 and udp.closed


def test_live_provenance_and_frequency_required():
    r, _, _, _ = fixture()
    record = dict(call='K1ABC', rf_source='cq', rx_frequency_hz=14106500,
                  received_unix=1700000000, dial_hz=14105750)
    assert not r.accept_heard(record)
    assert not r.accept_heard({**record, 'rf_source': 'text'}, live=True)
    assert not r.accept_heard({k: v for k, v in record.items() if k != 'rx_frequency_hz'}, live=True)
    assert r.accept_heard(record, live=True)
    assert r._queue[0].frequency_hz == 14106500


@pytest.mark.parametrize('call', ['UNKNOWN', 'K1ABC\n', '<K1ABC>', 'X-W9SSJ'])
def test_invalid_calls_rejected(call):
    with pytest.raises(ValueError):
        spot(call)


def test_mtu_bounded_and_sequence_counts_reports():
    r, now, udp, _ = fixture()
    for i in range(100):
        r.offer(spot(f'K{i}ABC'))
    now[0] = 300
    r._batch()
    submitted = r.status()['submitted']
    assert 1 < submitted < 100 and len(udp.packets[0]) <= 1200
    now[0] = 600
    r._batch()
    assert struct.unpack('!I', udp.packets[1][8:12])[0] == submitted


def test_stop_during_dns_prevents_later_send():
    import threading
    r, now, udp, _ = fixture()
    entered, release = threading.Event(), threading.Event()
    original = r._resolver
    def resolve(*args, **kwargs):
        entered.set()
        assert release.wait(20)
        return original(*args, **kwargs)
    r._resolver = resolve
    r.offer(spot())
    now[0] = 300
    worker = threading.Thread(target=r._batch)
    worker.start()
    assert entered.wait(20)
    r.stop()
    release.set()
    worker.join(20)
    assert not worker.is_alive()
    assert udp.packets == [] and r.status()['queued'] == 0
    assert not r.status()['stopping']
    r.stop()  # Close the fake-only socket; production worker finally owns close.


def test_stop_reports_already_admitted_send_and_discards_unsent_queue():
    import threading
    r, now, udp, _ = fixture()
    entered, release = threading.Event(), threading.Event()
    original = udp.sendto
    def send(*args):
        entered.set()
        assert release.wait(20)
        return original(*args)
    udp.sendto = send
    r.offer(spot())
    now[0] = 300
    worker = threading.Thread(target=r._batch)
    worker.start()
    assert entered.wait(20)
    r.stop()
    assert r.status()['stopping'] and not r.status()['enabled']
    assert r.status()['queued'] == 0
    release.set()
    worker.join(20)
    assert not worker.is_alive()
    assert not r.status()['stopping'] and r.status()['submitted'] == 1
    assert not r.offer(spot('K2ABC'))
    r.stop()


def test_failed_queued_call_is_not_duplicated_after_dedupe_window():
    r, now, udp, _ = fixture()
    r.offer(spot())
    udp.fail = True
    now[0] = 300
    r._batch()
    now[0] = 600
    assert not r.offer(spot())
    assert r.status()['queued'] == 1


def test_status_countdown_explains_wait_and_retry_without_changing_schedule():
    r, now, udp, calls = fixture()
    assert r.status()['next_upload_seconds'] is None
    r.offer(spot())
    assert r.status()['next_upload_seconds'] == 300
    now[0] = 74.2
    assert r.status()['next_upload_seconds'] == 226
    assert not calls
    now[0] = 300
    udp.fail = True
    r._batch()
    assert r.status()['next_upload_seconds'] == 300
    assert r.status()['queued'] == 1 and r.status()['error']
    now[0] = 600
    udp.fail = False
    r._batch()
    assert r.status()['next_upload_seconds'] is None
    assert r.status()['submitted'] == 1
    r.offer(spot('K2ABC'))
    assert r.status()['next_upload_seconds'] == 300
    r.stop()
    assert r.status()['next_upload_seconds'] is None
    assert r.status()['worker_state'] == 'off'


def test_status_distinguishes_active_upload_from_future_batch():
    r, now, udp, _ = fixture()
    r.offer(spot())
    now[0] = 300
    original = udp.sendto
    def send(packet, address):
        status = r.status()
        assert status['worker_state'] == 'uploading'
        assert status['next_upload_seconds'] is None
        return original(packet, address)
    udp.sendto = send
    r._batch()
    assert r.status()['submitted'] == 1


def test_normal_shutdown_flushes_all_datagrams_without_waiting_for_batch_timer():
    r, now, udp, calls = fixture()
    for i in range(100):
        r.offer(spot(f'K{i}ABC'))
    result = r.close()
    assert result['submitted'] == 100 and result['unsent_at_shutdown'] == 0
    assert result['inflight_at_shutdown'] == 0 and now[0] == 0
    assert len(udp.packets) > 1 and len(calls) == 1
    assert all(len(packet) <= 1200 for packet in udp.packets)
    sequences = [struct.unpack('!I', packet[8:12])[0] for packet in udp.packets]
    assert sequences[0] == 0 and sequences == sorted(set(sequences))
    r.close()
    assert result['submitted'] == r.status()['submitted']


def test_shutdown_failure_is_one_attempt_and_reports_unsent():
    r, _, udp, _ = fixture()
    r.offer(spot())
    udp.fail = True
    result = r.close()
    assert result['submitted'] == 0 and result['unsent_at_shutdown'] == 1
    assert result['error'] == 'fake network down'
    assert result['queued'] == 0


def test_explicit_off_never_flushes_even_when_normal_close_follows():
    r, _, udp, calls = fixture()
    r.offer(spot())
    r.stop()
    r.close()
    assert not calls and not udp.packets


@pytest.mark.wall_clock
def test_shutdown_dns_deadline_prevents_later_upload():
    import threading
    import time
    r, _, udp, _ = fixture()
    entered, release = threading.Event(), threading.Event()
    original = r._resolver
    def resolve(*args, **kwargs):
        entered.set()
        assert release.wait(20)
        return original(*args, **kwargs)
    r._resolver = resolve
    r.offer(spot())
    start = time.monotonic()
    result = r.close(timeout=.02)
    assert entered.is_set()
    within(time.monotonic() - start, 'shutdown dns deadline prevents later upload',
           at_most=0.5)
    assert result['unsent_at_shutdown'] == 1 and result['inflight_at_shutdown'] == 0
    release.set()
    r._worker.join(20)
    assert not r._worker.is_alive() and not udp.packets


def test_shutdown_during_admitted_send_counts_unknown_separately_and_never_duplicates():
    import threading
    r, now, udp, _ = fixture()
    entered, release = threading.Event(), threading.Event()
    original = udp.sendto
    def send(*args):
        entered.set()
        assert release.wait(20)
        return original(*args)
    udp.sendto = send
    for i in range(100):
        r.offer(spot(f'K{i}ABC'))
    now[0] = 300
    r._worker = threading.Thread(target=r._run, daemon=True)
    r._worker.start()
    assert entered.wait(20)
    result = r.close(timeout=.01)
    active = result['inflight_at_shutdown']
    assert active > 0 and result['unsent_at_shutdown'] + active == 100
    assert not r.offer(spot('K9ZZZ'))
    release.set()
    r._worker.join(20)
    assert len(udp.packets) == 1 and r.status()['submitted'] == active


def test_completion_accounting_is_atomic_with_shutdown_snapshot():
    import threading
    r, now, udp, _ = fixture()
    entered, release, returned = threading.Event(), threading.Event(), threading.Event()
    original = udp.sendto
    def send(*args):
        entered.set()
        assert release.wait(20)
        count = original(*args)
        returned.set()
        return count
    udp.sendto = send
    r.offer(spot())
    now[0] = 300
    r._worker = threading.Thread(target=r._run, daemon=True)
    r._worker.start()
    assert entered.wait(20)
    with r._condition:
        release.set()
        assert returned.wait(20)
        # UDP has returned, but the worker cannot yet commit its accounting.
        result = r.close(timeout=0)
        assert result['unsent_at_shutdown'] == 0
        assert result['inflight_at_shutdown'] == 1
    r._worker.join(20)
    assert r.status()['submitted'] == 1 and len(udp.packets) == 1


def test_a_pchat_beacon_is_reported_as_pactor_chat_on_its_dial():
    encoder = Encoder('W9SSJ', 'EN61', software='hfmodem 0.4.0', domain=0)
    packet = encoder.packet([Spot('K1ABC', 7_121_500, 1700000000, 'beacon', 'SAFECOM')],
                            now=1700000000, templates=False)
    assert packet == bytes.fromhex('''
        000a004c6553f1000000000000000000
        99920020 05573953534a 04454e3631 0d68666d6f64656d20302e342e30 000000
        9993001c 054b31414243 006ca480 0753414645434f4d 01 6553f100 00
    ''')


def test_the_same_call_heard_in_each_mode_is_two_reports():
    r, now, udp, _ = fixture()
    record = dict(call='K1ABC', rf_source='beacon', rx_frequency_hz=7121500, received_unix=1700000000)
    assert r.accept_heard(record, live=True, mode='SAFECOM')
    assert not r.accept_heard(record, live=True, mode='SAFECOM')
    assert r.accept_heard(record, live=True)
    now[0] = 300
    r._batch()
    packet, = udp.packets
    assert packet.count(b'\x07SAFECOM\x01') == 1 and packet.count(b'\x05VARAC\x01') == 1
    # Each reports its dial, 7120 kHz, as VARA chat and PACTOR chat spots do.
    assert b'\x05K1ABC\x00\x6c\xa4\x80\x05VARAC' in packet and b'\x05K1ABC\x00\x6c\xa4\x80\x07SAFECOM' in packet


WALL = 1_800_000_000
#: The shape of PSKReporter's reply to a senderCallsign query: reports of us,
#: our own self-report, an older copy of one, and the active receivers of every mode.
VARAC_REPLY = f'''<?xml version="1.0"?>
<receptionReports currentSeconds="{WALL}.5">
  <activeReceiver callsign="K1ABC" locator="FN42" frequency="14105000" decoderSoftware="VarAC" mode="VARAC" />
  <activeReceiver callsign="K2ABC" locator="FN31" frequency="7105000" mode="VARAC" />
  <activeReceiver callsign="K3ABC" locator="FN20" frequency="3573000" mode="FT8" />
  <receptionReport receiverCallsign="K1ABC" receiverLocator="FN42" senderCallsign="W9SSJ" senderLocator="EN52" frequency="14106500" flowStartSeconds="{WALL - 600}" mode="VARAC" />
  <receptionReport receiverCallsign="k4abc" receiverLocator="EM73" senderCallsign="w9ssj" frequency="14106500" flowStartSeconds="{WALL - 300}" mode="VARAC" />
  <receptionReport receiverCallsign="W9SSJ" receiverLocator="EN52" senderCallsign="W9SSJ" frequency="7106500" flowStartSeconds="{WALL - 60}" mode="VARAC" />
  <receptionReport receiverCallsign="K5ABC" senderCallsign="W9SSJ" frequency="14106500" flowStartSeconds="{WALL - 90000}" mode="VARAC" />
  <activeCallsign callsign="W9SSJ" reports="3" frequency="14106500"/>
</receptionReports>'''.encode()
SAFECOM_REPLY = f'''<?xml version="1.0"?>
<receptionReports currentSeconds="{WALL}.5">
  <activeReceiver callsign="K6ABC" locator="DM79" frequency="7120000" decoderSoftware="SafecomLink PACTOR V17.3.0/Rptr V1.9" mode="SAFECOM" />
  <activeReceiver callsign="K1ABC" locator="FN42" frequency="14105000" mode="VARAC" />
</receptionReports>'''.encode()


@pytest.fixture(autouse=True)
def query_limit(tmp_path, monkeypatch):
    from hfmodem.core import claim
    monkeypatch.setattr(claim, 'state_dir', lambda: tmp_path)


def watch(replies):
    asked, now = [], [0.0]

    def fetch(url):
        asked.append(url)
        reply = replies[len(asked) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply
    return SpotWatch('W9SSJ', fetch=fetch, clock=lambda: now[0], wall=lambda: WALL + now[0]), asked, now


def test_spots_of_us_per_mode_and_the_bands_each_mode_is_received_on():
    w, asked, now = watch([VARAC_REPLY, SAFECOM_REPLY])
    assert w.poll('VARAC') == [Sighting(WALL - 600, 'VARAC', 20, 'spot', 'K1ABC', 'FN42'),
                               Sighting(WALL - 300, 'VARAC', 20, 'spot', 'K4ABC', 'EM73'),
                               Sighting(WALL, 'VARAC', 20, 'receivers'),
                               Sighting(WALL, 'VARAC', 40, 'receivers')]
    # The two modes share one limit.
    assert w.poll('SAFECOM') == [] and w.wait_s() == QUERY_INTERVAL
    now[0] = QUERY_INTERVAL
    assert w.poll('SAFECOM') == [Sighting(WALL + QUERY_INTERVAL, 'SAFECOM', 40, 'receivers')]
    assert asked == [f'{QUERY_URL}?senderCallsign=W9SSJ&mode=VARAC&flowStartSeconds=-86400',
                     f'{QUERY_URL}?senderCallsign=W9SSJ&mode=SAFECOM&flowStartSeconds=-86400']


def test_psk_reporter_is_asked_at_most_once_per_five_minutes_and_spots_are_new_once():
    w, asked, now = watch([VARAC_REPLY, OSError('fake network down'), VARAC_REPLY])
    assert len(w.poll('VARAC')) == 4
    now[0] = QUERY_INTERVAL - 1
    assert w.poll('VARAC') == [] and len(asked) == 1
    now[0] = QUERY_INTERVAL
    assert w.poll('VARAC') == [] and w.error == 'fake network down'
    now[0] = QUERY_INTERVAL + 1
    assert w.poll('VARAC') == [] and len(asked) == 2
    now[0] = 2 * QUERY_INTERVAL
    again = w.poll('VARAC')
    assert w.error is None and len(asked) == 3
    assert [s.kind for s in again] == ['receivers', 'receivers']


def test_a_garbled_reply_is_an_error_not_a_sighting():
    w, _, _ = watch([b'<receptionReports><receptionReport'])
    assert w.poll('SAFECOM') == [] and w.error


@pytest.mark.parametrize('call, mode', [('X-W9SSJ', 'VARAC'), ('W9SSJ', 'FT8')])
def test_spotwatch_asks_only_of_our_own_call_in_a_chat_mode(call, mode):
    with pytest.raises(ValueError):
        SpotWatch(call, fetch=None).poll(mode)


def test_a_follow_up_asks_only_for_what_is_new_and_the_days_spots_persist():
    later = f'''<receptionReports currentSeconds="{WALL + 300}">
      <lastSequenceNumber value="1002"/>
      <receptionReport receiverCallsign="K7ABC" senderCallsign="W9SSJ" frequency="3586500"
        flowStartSeconds="{WALL + 200}" mode="VARAC" />
    </receptionReports>'''.encode()
    first = VARAC_REPLY.replace(b'<activeCallsign', b'<lastSequenceNumber value="1001"/><activeCallsign')
    w, asked, now = watch([first, later])
    assert len(w.poll('VARAC')) == 4
    now[0] = QUERY_INTERVAL
    assert w.poll('VARAC') == [Sighting(WALL + 200, 'VARAC', 80, 'spot', 'K7ABC'),
                               Sighting(WALL + 300, 'VARAC', 20, 'receivers'),
                               Sighting(WALL + 300, 'VARAC', 80, 'receivers')]
    window = int(QUERY_INTERVAL) + QUERY_MARGIN_S
    assert asked[1] == f'{QUERY_URL}?senderCallsign=W9SSJ&mode=VARAC&flowStartSeconds=-{window}&lastseqno=1001'


def test_incremental_polls_give_the_evidence_of_one_full_window_poll(tmp_path):
    # (sequence, receiver, heard at, uploaded at): uploads lag receptions by up to five
    # minutes, and PSKReporter numbers reports as they are uploaded.
    heard = [(-3000, 0), (100, 280), (250, 30), (590, 290), (600, 10), (1290, 295), (1300, 0), (2000, 120)]
    reports = [(seq, f'K{seq}ABC', at, at + lag)
               for seq, (at, lag) in enumerate(sorted(heard, key=lambda h: sum(h)), 1)]
    hz = {0: 7106500, 1: 14106500, 2: 3586500}
    # Every reply lists every mode's active receivers, larger than one parse slice.
    others = ''.join(f'<activeReceiver callsign="F{n}XYZ" frequency="7074000" mode="FT8" />'
                     for n in range(PARSE_SLICE // 40))

    def server(clock):
        def fetch(url):
            query = {k: int(v[0]) for k, v in parse_qs(urlsplit(url).query).items() if k != 'senderCallsign'
                     and k != 'mode'}
            wall = WALL + clock[0]
            visible = [r for r in reports if r[3] <= wall - WALL]
            rows = ''.join(f'<receptionReport receiverCallsign="{call}" senderCallsign="W9SSJ" '
                           f'frequency="{hz[seq % 3]}" flowStartSeconds="{WALL + at}" mode="VARAC" />'
                           for seq, call, at, _ in visible
                           if WALL + at >= wall + query['flowStartSeconds'] and seq > query.get('lastseqno', 0))
            last = max((r[0] for r in visible), default=0)
            return (f'<receptionReports><lastSequenceNumber value="{last}"/>{others}'
                    f'<activeReceiver callsign="K1ABC" frequency="28105000" mode="VARAC" />{rows}'
                    '</receptionReports>').encode()
        return fetch

    clock = [0.0]
    incremental = SpotWatch('W9SSJ', fetch=server(clock), clock=lambda: clock[0], wall=lambda: WALL + clock[0])
    polls = []
    for step in range(9):
        clock[0] = step * QUERY_INTERVAL
        polls.append(incremental.poll('VARAC'))
    full = SpotWatch('W9SSJ', fetch=server(clock), clock=lambda: clock[0], wall=lambda: WALL + clock[0],
                     gate=QueryGate(tmp_path / 'another-computer'))
    once = full.poll('VARAC')

    def evidence(sightings):
        return sorted(spotted(sightings, lambda mode, band: f'{mode} {band}'), key=repr)
    spots = [s for poll in polls for s in poll if s.kind == 'spot']
    assert len(spots) == len({s.peer for s in spots}) == len(reports)
    assert evidence(spots + [s for s in polls[-1] if s.kind == 'receivers']) == evidence(once)
    assert QUERY_WINDOW_S > clock[0] + 3000


HEARD_REPLY = f'''<?xml version="1.0"?>
<receptionReports currentSeconds="{WALL}">
  <activeReceiver callsign="K3ABC" locator="FN20" frequency="3573000" mode="FT8" />
  <activeReceiver callsign="K9ABC" locator="EN61" mode="FT8" />
  <receptionReport receiverCallsign="k1abc" receiverLocator="FN42" senderCallsign="N0CALL" frequency="7075500" flowStartSeconds="{WALL - 60}" mode="FT8" sNR="-12" />
  <receptionReport receiverCallsign="K4ABC" receiverLocator="EM73" senderCallsign="N0CALL" frequency="7075500" flowStartSeconds="{WALL - 900}" mode="FT8" sNR="3" />
  <receptionReport receiverCallsign="N0CALL" senderCallsign="N0CALL" frequency="7075500" flowStartSeconds="{WALL - 60}" mode="FT8" />
  <receptionReport receiverCallsign="K5ABC" senderCallsign="K6ABC" frequency="7075500" flowStartSeconds="{WALL - 60}" mode="FT8" />
</receptionReports>'''.encode()


def test_heard_us_reads_every_mode_in_one_query_and_waits_between_queries():
    from datetime import datetime, timezone
    asked, now = [], [0.0]
    heard = HeardUs('N0CALL', fetch=lambda url: asked.append(url) or HEARD_REPLY,
                    clock=lambda: now[0], wall=lambda: WALL + now[0])
    began = datetime.fromtimestamp(WALL - 120, timezone.utc)
    [only] = heard.since(began)
    assert (only.call, only.band_m, only.mode, only.grid, only.snr_db) == ('K1ABC', 40, 'FT8', 'FN42', -12.0)
    assert heard.listening == {('FT8', 80)}
    assert asked == [f'{QUERY_URL}?senderCallsign=N0CALL&flowStartSeconds=-120']
    now[0] = QUERY_INTERVAL - 1
    assert heard.since(began) is None and heard.wait_s() == 1 and len(asked) == 1
    now[0] = QUERY_INTERVAL
    assert len(heard.since(began)) == 1 and len(asked) == 2


@pytest.mark.parametrize('snr', ['nan', 'inf', '-inf'])
def test_a_strength_that_is_no_number_is_left_out_of_its_report(snr):
    from datetime import datetime, timezone
    reply = HEARD_REPLY.replace(b'sNR="-12"', f'sNR="{snr}"'.encode())
    [only] = HeardUs('N0CALL', fetch=lambda url: reply, wall=lambda: WALL).since(
        datetime.fromtimestamp(WALL - 120, timezone.utc))
    assert only.call == 'K1ABC' and only.snr_db is None


def test_a_failed_heard_us_query_is_unknown_and_not_silence():
    def down(url):
        raise OSError('no route')
    heard = HeardUs('N0CALL', fetch=down)
    from datetime import datetime, timezone
    assert heard.since(datetime.now(timezone.utc)) is None and heard.error == 'no route'


def test_the_query_limit_holds_across_readers_and_programs(tmp_path):
    from datetime import datetime, timezone
    asked, now, began = [], [1000.0], datetime.fromtimestamp(WALL - 120, timezone.utc)

    def reader():
        return HeardUs('N0CALL', fetch=lambda url: asked.append(url) or HEARD_REPLY,
                       clock=lambda: now[0], wall=lambda: WALL)
    first, second = reader(), reader()
    assert first.since(began) and second.since(began) is None
    assert SpotWatch('N0CALL', fetch=asked.append, clock=lambda: now[0]).poll('VARAC') == []
    assert len(asked) == 1 and second.wait_s() == QUERY_INTERVAL
    # Another program shares only the file.
    assert not QueryGate(tmp_path / 'pskreporter.query').take(1001.0)
    # A start of the computer restarts the clock, and leaves a time that is still to come.
    now[0] = 5.0
    assert second.since(began)


def test_without_a_place_to_keep_the_limit_nothing_is_asked(tmp_path):
    (tmp_path / 'file').write_text('')
    from datetime import datetime, timezone
    heard = HeardUs('N0CALL', fetch=lambda url: pytest.fail('asked'), gate=QueryGate(tmp_path / 'file' / 'gate'))
    assert heard.since(datetime.now(timezone.utc)) is None and 'could not be kept' in heard.error


@pytest.mark.parametrize('bad', ['9' * 20, '-1', str(WALL + 86400), 'nan'])
def test_a_report_with_an_impossible_time_is_left_out(bad):
    from datetime import datetime, timezone
    reply = HEARD_REPLY.replace(f'"{WALL - 900}"'.encode(), f'"{bad}"'.encode())
    heard = HeardUs('N0CALL', fetch=lambda url: reply, wall=lambda: WALL)
    assert [r.call for r in heard.since(datetime.fromtimestamp(WALL - 3600, timezone.utc))] == ['K1ABC']


def station(section=None, *, input='USB Audio', **changes):
    return config.parse(dict(
        schema=1, station=dict(mycall='W9SSJ', grid='EN61', control='local', regulatory='unregulated', because='test') | changes,
        rig=dict(model='ft891'), audio=dict(input=input, output='USB Audio'),
        **(dict(pskreporter=section) if section is not None else {})), environ={})


@pytest.mark.parametrize('section, choice, on', [
    (None, None, False), (dict(report=False), None, False), (dict(report=True), None, True),
    (dict(report=True), False, False), (None, True, True)])
def test_the_station_file_decides_and_the_launch_may_choose_otherwise(section, choice, on):
    made, said = [], []
    reporter(station(section), choice, make=made.append, say=said.append)
    assert [c.call for c in made] == ['W9SSJ'] * on
    assert len(said) == on and all('as W9SSJ in EN61' in line for line in said)


@pytest.mark.parametrize('changes, why', [
    (dict(grid=''), '[station] grid'), (dict(input='replay:heard.wav'), 'a recording'), (dict(mycall='W9SSJ-1'), 'callsign')])
def test_reports_that_cannot_be_made_are_said_once_and_nothing_stops(changes, why):
    said = []
    assert reporter(station(dict(report=True), **changes), make=pytest.fail, say=said.append) is None
    assert len(said) == 1 and why in said[0]


@pytest.mark.parametrize('section', [dict(report='yes'), dict(report=1), dict(antenna=5), dict(antenna='a\nb'),
                                     dict(antenna='x' * 255), dict(software=5), dict(software='x' * 255), dict(grid='EN61')])
def test_a_wrong_setting_is_named(section):
    with pytest.raises(config.ConfigError, match='pskreporter'):
        station(section)


def test_the_antenna_is_sent_and_a_portable_locator_stands_in():
    made = []
    reporter(station(dict(report=True, antenna='EFHW')), locator='EN52', make=made.append, say=lambda line: None)
    [settings] = made
    assert (settings.antenna, settings.locator, settings.enabled) == ('EFHW', 'EN52', True)
