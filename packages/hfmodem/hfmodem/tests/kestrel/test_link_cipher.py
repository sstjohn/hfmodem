# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A link-setup announcing encryption: refused without a provider or the
operator's consent to answer it, and carried through the provider's payload
hooks otherwise."""
import socket
import types

import pytest

from hfmodem.contact import slots as S, vchat as v
from hfmodem.kestrel.arq import phy
from hfmodem.kestrel.host.server import HostSession
from hfmodem.kestrel.host.vara_modem import VaraHostModem
from hfmodem.kestrel.vara import cipher as CIPHER
from hfmodem.kestrel.vara import compression as C
from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F
from .test_bw500_setup_classification import FRAME as KR7V_SETUP
from .test_compression import IO, commit_bodies
from .test_pending_retirement import incoming as incoming  # noqa: F401
from .test_vara_host_modem import Observer

LOOKUP = CIPHER.provider

DECLINED = 'declined {kind} link request from KR7V: answering {kind} links is not enabled'
UNSUPPORTED = 'this version of hfmodem does not support {kind} transmission'


def announcing(mode, frame=KR7V_SETUP):
    body = bytearray(frame[:-2])
    body[7] = body[7] & 0xcf | mode << 4
    return bytes(body) + F.crc16_genibus(bytes(body)).to_bytes(2, 'big')


def xor(data):
    return bytes(b ^ 0xff for b in data)


class Xor:
    def __init__(self, calls):
        self.calls = calls

    def encrypt(self, payload, link):
        self.calls.append(('encrypt', bytes(payload), link))
        return xor(payload)

    def decrypt(self, payload, link):
        self.calls.append(('decrypt', bytes(payload), link))
        return xor(payload)


class Provider:
    def __init__(self, offered=0, serves=(1, 2)):
        self.offered, self.serves = offered, serves
        self.opened, self.calls, self.offers = [], [], 0
        self.cipher = Xor

    def offered_mode(self, link):
        assert link.mode == 0
        self.offers += 1
        if isinstance(self.offered, Exception):
            raise self.offered
        return self.offered

    def open(self, link):
        self.opened.append(link)
        if isinstance(self.serves, Exception):
            raise self.serves
        return self.cipher(self.calls) if link.mode in self.serves else None


class Raising(Xor):
    def encrypt(self, payload, link):
        raise RuntimeError('key schedule lost')

    decrypt = encrypt


class Short(Xor):
    def encrypt(self, payload, link):
        return payload[:-1]

    decrypt = encrypt


@pytest.fixture(autouse=True)
def no_provider(monkeypatch):
    monkeypatch.setattr(CIPHER, 'provider', lambda: None)


@pytest.fixture
def provider(monkeypatch):
    installed = Provider()
    monkeypatch.setattr(CIPHER, 'provider', lambda: installed)
    return installed


class LogIO(IO):
    def __init__(self):
        super().__init__()
        self.msgs, self.warned = [], []

    def log(self, message):
        self.msgs.append(message)

    def warning(self, message):
        self.warned.append(message)


def answerer(monkeypatch, answer='none', regulatory=''):
    io = LogIO()
    hs = A.VaraStationHandshake(['W9SSJ'], io, bw='500', high_speed=True,
                                answer_cipher_modes=answer, regulatory=regulatory)
    hs.role, hs.called = 'responder', 'W9SSJ'
    hs.state = A.VaraState.CONNECTING
    acks = []
    monkeypatch.setattr(hs, '_tx_connected_ack', lambda: acks.append(1) or True)
    return hs, io, acks


def caller(monkeypatch, regulatory=''):
    io = LogIO()
    hs = A.VaraStationHandshake(['W9SSJ'], io, high_speed=True, regulatory=regulatory)
    monkeypatch.setattr(hs, '_send_burst', lambda *a, **kw: True)
    return hs, io


def kind(mode):
    return 'obfuscated' if mode == 1 else 'encrypted'


def test_recorded_setup_decodes_its_encryption_mode():
    assert F.is_link_setup(KR7V_SETUP) and F.link_setup_encryption(KR7V_SETUP) == 0
    for mode in (1, 2, 3):
        frame = announcing(mode)
        assert F.is_link_setup(frame) and F.caller_from_link_setup(frame) == 'KR7V'
        assert F.link_setup_encryption(frame) == mode
        assert F.link_setup_compression(frame) == 'TEXT'


@pytest.mark.parametrize('marked,compression,marker', [
    (False, 'OFF', 0x90), (True, 'OFF', 0x91), (True, 'TEXT', 0x93), (True, 'FILES', 0x95)])
def test_identity_byte_carries_the_mode(marked, compression, marker):
    frame = F.link_setup_frame('W9SSJ', high_speed=marked, compression=compression, encryption=1)
    assert frame[7] == marker and frame[7] + 0x10 == F.link_setup_frame(
        'W9SSJ', high_speed=marked, compression=compression, encryption=2)[7]
    assert F.is_link_setup(frame) and F.link_setup_encryption(frame) == 1


@pytest.fixture
def fresh_lookup(monkeypatch):
    LOOKUP.cache_clear()
    monkeypatch.setattr(CIPHER, 'provider', LOOKUP)
    yield
    LOOKUP.cache_clear()


def test_lookup_loads_the_one_registered_provider_once(monkeypatch, fresh_lookup):
    sentinel, scans = object(), []

    def entry_points(group):
        scans.append(group)
        return [types.SimpleNamespace(load=lambda: sentinel)]
    monkeypatch.setattr(CIPHER, 'entry_points', entry_points)
    assert CIPHER.provider() is sentinel and CIPHER.provider() is sentinel
    assert scans == ['hfmodem.vara.cipher']


def test_no_provider_is_also_looked_up_once(monkeypatch, fresh_lookup):
    scans = []
    monkeypatch.setattr(CIPHER, 'entry_points', lambda group: scans.append(group) or [])
    assert CIPHER.provider() is None and CIPHER.provider() is None
    assert len(scans) == 1


@pytest.mark.parametrize('mode', [1, 2])
@pytest.mark.parametrize('answer', ['none', 'all'])
def test_without_a_provider_the_call_is_dropped(monkeypatch, mode, answer):
    hs, io, acks = answerer(monkeypatch, answer)
    assert not hs._take_link_setup(announcing(mode))
    assert not acks and hs.state == A.VaraState.DISCONNECTED
    assert io.warned == [f'link request from KR7V: {UNSUPPORTED.format(kind=kind(mode))}']


@pytest.mark.parametrize('answer', ['none', 'obfuscated', 'all'])
def test_plain_setup_is_untouched(monkeypatch, provider, answer):
    hs, io, acks = answerer(monkeypatch, answer, 'part97')
    assert hs._take_link_setup(KR7V_SETUP)
    assert acks and hs.state == A.VaraState.CONNECTED and hs._cipher is None
    assert not io.warned and not provider.opened


@pytest.mark.parametrize('answer,mode,accepted', [
    ('none', 1, False), ('none', 2, False),
    ('obfuscated', 1, True), ('obfuscated', 2, False),
    ('all', 1, True), ('all', 2, True)])
def test_answering_follows_the_operators_setting(monkeypatch, provider, answer, mode, accepted):
    hs, io, acks = answerer(monkeypatch, answer)
    assert hs._take_link_setup(announcing(mode)) is accepted
    if accepted:
        assert acks and hs.state == A.VaraState.CONNECTED and not io.warned
        assert provider.opened == [CIPHER.LinkContext(mode, 'KR7V', 'W9SSJ', 500, 2, False, False)]
    else:
        assert not acks and hs.state == A.VaraState.DISCONNECTED
        assert io.warned == [DECLINED.format(kind=kind(mode))] and not provider.opened


def test_a_mode_the_provider_cannot_serve_is_refused(monkeypatch, provider):
    provider.serves = (1,)
    hs, io, acks = answerer(monkeypatch, 'all')
    assert not hs._take_link_setup(announcing(2))
    assert not acks and hs.state == A.VaraState.DISCONNECTED
    assert io.warned == [f'link request from KR7V: {UNSUPPORTED.format(kind="encrypted")}']


def test_an_unknown_answer_setting_is_refused():
    with pytest.raises(ValueError):
        A.VaraStationHandshake(['W9SSJ'], IO(), answer_cipher_modes='yes')


@pytest.mark.parametrize('mode', [1, 2])
def test_host_sees_the_pending_cancelled_and_listening_resumes(incoming, mode):  # noqa: F811
    modem, observer = incoming
    assert not modem.station._take_link_setup(announcing(mode))
    modem.poll()
    modem.poll()
    assert observer.pending_events == [False, True]
    assert observer.closes == 0
    assert modem.station.state == A.VaraState.LISTENING


def test_host_client_reads_pending_then_cancelpending(monkeypatch):
    monkeypatch.setattr(A.VaraStationHandshake, '_send_burst', lambda *a: True)
    modem = VaraHostModem(IO(), bandwidth='500')
    command, peer = socket.socketpair()
    data, data_peer = socket.socketpair()
    peer.settimeout(.05)
    session = HostSession(command, data, modem)
    try:
        modem.start(session)
        session._dispatch('MYCALL W9SSJ')
        session._dispatch('LISTEN ON')
        modem.poll()
        kind_ = F.for_bw(F.connect_request('500'), '500')
        modem.station.on_rx_tones(F.handshake_tones('W9SSJ', kind_), F.connect_request('500'))
        assert not modem.station._take_link_setup(announcing(2))
        modem.poll()
        modem.poll()
        wire = bytearray()
        while True:
            try:
                wire.extend(peer.recv(4096))
            except socket.timeout:
                break
        assert wire.split(b'\r') == [b'OK', b'OK',
                                     b'PENDING', b'CANCELPENDING', b'']
    finally:
        session.close()
        modem.poll()
        session.ensure_retired()
        peer.close()
        data_peer.close()


def linked(mode, compression):
    io = LogIO()
    hs = A.VaraStationHandshake(['W9SSJ'], io, high_speed=True)
    hs.role, hs.caller, hs.called = 'responder', 'KR7V', 'W9SSJ'
    hs.state = A.VaraState.CONNECTING
    hs._start_compression(compression)
    calls = []
    hs._cipher_mode, hs._cipher = mode, Xor(calls)
    return hs, io, calls


def test_receive_decrypts_after_length_recovery_and_before_decompression():
    hs, io, calls = linked(2, 'TEXT')
    text = b'hello world'
    wire = xor(C.encode_text(text, first=True))
    body = phy.vara_body(wire, hs.caller, tail=0x81)
    commit_bodies(hs, [body[:-1] + bytes([body[-1] | C.TEXT_FLAG])])
    assert io.data_received == [text] and not io.warnings
    (op, payload, link), = calls
    assert op == 'decrypt' and payload == wire
    assert link == CIPHER.LinkContext(2, 'KR7V', 'W9SSJ', 2300, hs._rx_read[0], False, False)


def test_files_receive_decrypts_the_container():
    hs, io, calls = linked(1, 'FILES')
    commit_bodies(hs, [phy.vara_body(xor(C.encode_files(b'abc' * 9)), hs.caller)])
    assert io.data_received == [b'abc' * 9] and not io.warnings


def test_transmit_encrypts_after_compression_and_before_framing(monkeypatch):
    hs, io, calls = linked(1, 'TEXT')
    payload = b'the quick brown fox jumps over the lazy dog ' * 4
    level = phy.base_level(hs.bw)
    size = phy.body_size(hs.bw, level)
    body = hs._tx_body(payload[:size - 1], body_len=size)
    packed = C.encode_text(payload[:size - 1])
    assert body[-1] & C.TEXT_FLAG and body[:len(packed)] == packed
    framed = []
    monkeypatch.setattr(A.OF, 'data_over_tx', lambda bodies, **kw: framed.append(bodies))
    hs._render_over([body], 1, level, None)
    (sent,), = framed
    assert sent == xor(packed) + body[len(packed):]
    (op, plain, link), = calls
    assert op == 'encrypt' and plain == packed
    assert link == CIPHER.LinkContext(1, 'KR7V', 'W9SSJ', 2300, phy.host_level(hs.bw, level),
                                      False, False)
    assert hs._tx_payload(body) == payload[:size - 1]


def test_files_transmit_encrypts_the_compressed_container(monkeypatch):
    hs, io, calls = linked(1, 'FILES')
    hs.send(b'abcde' * 40)
    block = hs._txq[0]
    assert block == C.encode_files(b'abcde' * 40)
    body = hs._tx_body(block)
    framed = []
    monkeypatch.setattr(A.OF, 'data_over_tx', lambda bodies, **kw: framed.append(bodies))
    hs._render_over([body], 1, hs._tx_level, None)
    assert phy.vara_payload(framed[0][0], caller=hs.caller) == xor(block)


def test_plain_transmit_is_untouched(monkeypatch):
    hs = A.VaraStationHandshake(['W9SSJ'], LogIO())
    hs._start_compression('OFF')
    body = hs._tx_body(b'plain')
    framed = []
    monkeypatch.setattr(A.OF, 'data_over_tx', lambda bodies, **kw: framed.append(bodies))
    hs._render_over([body], 1, hs._tx_level, None)
    assert framed == [[phy.vara_body(b'plain', hs.caller)]]


@pytest.mark.parametrize('cipher', [Raising, Short])
def test_a_failing_encrypt_drops_the_link_without_keying(monkeypatch, cipher):
    hs, io, calls = linked(1, 'OFF')
    hs.state = A.VaraState.CONNECTED
    hs._cipher = cipher(calls)
    hs.send(b'plain')
    keyed = []
    monkeypatch.setattr(hs, '_key', keyed.append)
    assert hs._tx_data_over()
    assert not keyed and hs.state == A.VaraState.DISCONNECTED
    assert len(io.warned) == 1 and io.warned[0].startswith(
        'link with KR7V: the payload cipher failed (')


@pytest.mark.parametrize('cipher,error', [(Raising, 'RuntimeError'), (Short, 'ValueError')])
def test_a_failing_decrypt_drops_the_link_and_keys_nothing(monkeypatch, cipher, error):
    hs, io, calls = linked(2, 'OFF')
    hs.state = A.VaraState.CONNECTED
    hs._cipher = cipher(calls)
    hs.send(b'queued reply')
    keyed = []
    monkeypatch.setattr(hs, '_key', keyed.append)
    monkeypatch.setattr(hs, '_send_burst', lambda *a, **kw: keyed.append(a) or True)
    commit_bodies(hs, [phy.vara_body(b'hello', hs.caller)])
    assert not keyed and hs.turn == A._TURN_PEER
    assert not io.data_received and hs.state == A.VaraState.DISCONNECTED
    assert io.warned == [f'link with KR7V: the payload cipher failed ({error}); dropping the link']


def test_receive_decrypts_at_the_windows_own_level():
    hs, io, calls = linked(2, 'OFF')
    hs._rx_read = (2, None)
    hs._deliver([phy.vara_body(xor(b'hello'), hs.caller)])
    hs._rx_read = (5, None)
    hs._finish_delivery_window()
    assert io.data_received == [b'hello'] and calls[0][2].level == 2


@pytest.mark.parametrize('offered', [1, 2])
def test_outgoing_setup_announces_the_providers_mode(monkeypatch, provider, offered):
    provider.offered = offered
    hs, io = caller(monkeypatch)
    assert hs.originate('WI9YZA')
    assert provider.opened == [CIPHER.LinkContext(offered, 'W9SSJ', 'WI9YZA', 2300, 4, True, False)]
    seen = []
    monkeypatch.setattr(A.OF, 'link_setup_tx', lambda *a, **kw: seen.append(kw))
    hs._tx_link_setup()
    assert seen[0]['encryption'] == offered and not io.warned


@pytest.mark.parametrize('installed', [False, True])
def test_outgoing_setup_is_plain_unless_offered(monkeypatch, installed):
    quiet = Provider()
    if installed:
        monkeypatch.setattr(CIPHER, 'provider', lambda: quiet)
    hs, io = caller(monkeypatch, 'part97')
    assert hs.originate('WI9YZA')
    seen = []
    monkeypatch.setattr(A.OF, 'link_setup_tx', lambda *a, **kw: seen.append(kw))
    hs._tx_link_setup()
    assert seen[0]['encryption'] == 0 and not quiet.opened and not io.warned


def test_an_offer_the_provider_cannot_open_places_no_call(monkeypatch, provider):
    provider.offered, provider.serves = 2, ()
    hs, io = caller(monkeypatch)
    assert not hs.originate('WI9YZA')
    assert hs.state == A.VaraState.DISCONNECTED
    assert io.warned == [f'call to WI9YZA: {UNSUPPORTED.format(kind="encrypted")}']


def test_part97_notice_on_an_outgoing_encrypted_link(monkeypatch, provider):
    provider.offered = 2
    hs, io = caller(monkeypatch, 'part97')
    assert hs.originate('WI9YZA') and hs.state == A.VaraState.CONNECTING
    assert io.warned == ['part97 profile selected: this link to WI9YZA is encrypted (shared password)']


def test_part97_notice_on_an_accepted_inbound_link(monkeypatch, provider):
    hs, io, acks = answerer(monkeypatch, 'all', 'part97')
    assert hs._take_link_setup(announcing(1)) and hs.state == A.VaraState.CONNECTED
    assert io.warned == ['part97 profile selected: this link to KR7V is obfuscated '
                         '(key derived from callsign and link parameters)']


def test_no_part97_notice_on_a_declined_request(monkeypatch, provider):
    hs, io, acks = answerer(monkeypatch, 'none', 'part97')
    assert not hs._take_link_setup(announcing(2))
    assert io.warned == [DECLINED.format(kind='encrypted')]


def test_no_notice_without_the_part97_profile(monkeypatch, provider):
    hs, io, acks = answerer(monkeypatch, 'all')
    assert hs._take_link_setup(announcing(2)) and not io.warned


def monitor(monkeypatch):
    m = S.SlotMonitor(v.CALLING_HZ[40], v.CALLING_HZ[40], mycall='N0CALL')
    ch = m._channels[0]
    ev = m._evidence.setdefault(ch.slot, S._Evidence())
    monkeypatch.setattr(S.B, 'parse_payload', lambda body: None)
    monkeypatch.setattr(S.UI, 'is_broadcast_frame', lambda frame: False)
    m.samples = 100 * S.FS
    ev.called = ev.called_heard = 'W9SSJ'
    return m, ch, ev


def frame(body, level=4):
    crc = F.crc16_genibus(body).to_bytes(2, 'big')
    return types.SimpleNamespace(is_connect=False, frame_bytes=body + crc, level=level, crc_ok=True)


def setup(mode, body=None, level=2):
    """A link-setup as the BW500 receiver hands it over; KR7V's is level 2."""
    return types.SimpleNamespace(is_connect=True, frame_bytes=body or announcing(mode),
                                 level=level, crc_ok=True)


def said(lines, kind_):
    return [r[2].text for r in lines if r[0] == 'qso' and r[2].kind == kind_]


def test_monitor_without_a_provider_warns_once_and_shows_no_text(monkeypatch):
    m, ch, ev = monitor(monkeypatch)
    out = m._frame(ch, ev, setup(2)) + m._frame(ch, ev, setup(2))
    assert said(out, 'warning') == [f'KR7V ↔ W9SSJ: {UNSUPPORTED.format(kind="encrypted")}']
    out = m._frame(ch, ev, frame(phy.vara_body(xor(b'hello there'), 'KR7V', body_len=44)))
    assert not said(out, 'text')
    assert said(out, 'payload') == ['encrypted payload (11 bytes), not decrypted']


def test_monitor_decrypts_both_stations_whatever_the_answer_setting(monkeypatch, provider):
    m, ch, ev = monitor(monkeypatch)
    out = m._frame(ch, ev, setup(1))
    assert not said(out, 'warning')
    assert provider.opened == [CIPHER.LinkContext(1, 'KR7V', 'W9SSJ', 500, 2, False, True)]
    out = m._frame(ch, ev, frame(phy.vara_body(xor(b'hello W9SSJ'), 'KR7V', body_len=44)))
    out += m._frame(ch, ev, frame(phy.vara_body(xor(b'hi KR7V'), 'KR7V', body_len=44)))
    assert said(out, 'text') == ['hello W9SSJ', 'hi KR7V']
    assert [op for op, *_ in provider.calls] == ['decrypt', 'decrypt']
    assert len(provider.opened) == 1


def test_monitor_reports_a_mode_the_provider_cannot_open(monkeypatch, provider):
    provider.serves = ()
    m, ch, ev = monitor(monkeypatch)
    assert said(m._frame(ch, ev, setup(1)), 'warning') == [
        f'KR7V ↔ W9SSJ: {UNSUPPORTED.format(kind="obfuscated")}']


def test_monitor_warning_reaches_the_console_unfollowed():
    line = v.follow_line(S.Said(1, 0., 'warning', 'KR7V ↔ W9SSJ: x'))
    assert line.endswith('warning: KR7V ↔ W9SSJ: x')


def test_a_provider_that_raises_on_open_is_a_refusal(monkeypatch, provider):
    provider.serves = RuntimeError('SECRET')
    hs, io, acks = answerer(monkeypatch, 'all')
    assert not hs._take_link_setup(announcing(2))
    assert not acks and hs.state == A.VaraState.DISCONNECTED
    assert io.warned == ["link request from KR7V: this version of hfmodem does not support "
                         "encrypted transmission (the payload cipher failed to open: "
                         "RuntimeError)"]


@pytest.mark.parametrize('where', ['offered_mode', 'open'])
def test_a_provider_that_raises_places_no_call(monkeypatch, provider, where):
    if where == 'offered_mode':
        provider.offered = KeyError('SECRET')
    else:
        provider.offered, provider.serves = 1, KeyError('SECRET')
    hs, io = caller(monkeypatch)
    assert not hs.originate('WI9YZA')
    assert hs.state == A.VaraState.DISCONNECTED
    assert len(io.warned) == 1 and io.warned[0].startswith('call to WI9YZA: ')
    assert 'KeyError' in io.warned[0] and 'SECRET' not in io.warned[0]


def test_an_mfsk_only_call_never_asks_for_a_mode(monkeypatch, provider):
    provider.offered = 1
    io = LogIO()
    hs = A.VaraStationHandshake(['W9SSJ'], io, mfsk_only=True)
    monkeypatch.setattr(hs, '_send_burst', lambda *a, **kw: True)
    hs.originate('WI9YZA')
    assert provider.offers == 0 and hs._cipher_mode == 0 and hs._cipher is None


@pytest.mark.parametrize('installed', [False, True])
@pytest.mark.parametrize('answer', ['none', 'all'])
def test_mode_3_is_never_answered(monkeypatch, provider, installed, answer):
    if not installed:
        monkeypatch.setattr(CIPHER, 'provider', lambda: None)
    provider.serves = (1, 2, 3)
    hs, io, acks = answerer(monkeypatch, answer)
    assert not hs._take_link_setup(announcing(3))
    assert not acks and hs.state == A.VaraState.DISCONNECTED and not provider.opened
    assert io.warned == ['declined link request from KR7V: unsupported encryption mode 3']


def test_a_provider_that_fails_to_load_places_no_call_in_the_clear(monkeypatch, fresh_lookup, caplog):
    def broken():
        raise ImportError('password=hunter2')
    monkeypatch.setattr(CIPHER, 'entry_points',
                        lambda group: [types.SimpleNamespace(name='xor', load=broken)])
    why = "the payload cipher 'xor' could not be loaded (ImportError)"
    hs, io = caller(monkeypatch)
    assert not hs.originate('WI9YZA') and hs.state == A.VaraState.DISCONNECTED
    assert io.warned == [f'call to WI9YZA: {why}']
    hs, io, acks = answerer(monkeypatch, 'all')
    assert not hs._take_link_setup(announcing(1))
    assert io.warned == [f'link request from KR7V: {why}']
    assert [r.message for r in caplog.records if 'cipher' in r.message] == [f'VARA: {why}']
    assert 'hunter2' not in caplog.text


def test_a_provider_that_fails_to_load_is_said_at_startup_and_on_each_answered_call(
        monkeypatch, fresh_lookup, caplog):
    def broken():
        raise KeyError('SECRET')
    monkeypatch.setattr(CIPHER, 'entry_points',
                        lambda group: [types.SimpleNamespace(name='xor', load=broken)])
    why = "the payload cipher 'xor' could not be loaded (KeyError)"
    VaraHostModem(LogIO()).start(Observer())
    assert [r.message for r in caplog.records] == [f'VARA: {why}']
    for answer in ('none', 'all'):
        hs, io, acks = answerer(monkeypatch, answer)
        hs._take_link_setup(KR7V_SETUP)
        assert acks and io.warned == [f'link with KR7V is not encrypted: {why}']
    assert len(caplog.records) == 1


def test_a_refused_call_keeps_the_hosts_pending_data(monkeypatch, provider):
    provider.offered, provider.serves = 2, ()
    monkeypatch.setattr(A.VaraStationHandshake, '_send_burst', lambda *a: True)
    modem = VaraHostModem(IO(), bandwidth='500')
    observer = Observer()
    modem.start(observer)
    modem.set_mycall(['W9SSJ'])
    modem.poll()
    modem.transmit(b'outbound mail')
    modem.connect('W9SSJ', 'WI9YZA')
    modem.poll()
    assert observer.closes == 1 and not modem.connected
    assert modem.station.preconnect_data == (b'outbound mail',)
    assert modem.discarded_total == 0


def test_a_refused_call_reaches_the_host_client_as_disconnected(monkeypatch, provider):
    provider.offered, provider.serves = 2, ()
    monkeypatch.setattr(A.VaraStationHandshake, '_send_burst', lambda *a: True)
    modem = VaraHostModem(IO(), bandwidth='500')
    command, peer = socket.socketpair()
    data, data_peer = socket.socketpair()
    peer.settimeout(.05)
    session = HostSession(command, data, modem)

    def read():
        wire = bytearray()
        while True:
            try:
                wire.extend(peer.recv(4096))
            except socket.timeout:
                return wire.split(b'\r')
    try:
        modem.start(session)
        session._dispatch('MYCALL W9SSJ')
        modem.poll()
        read()
        session._dispatch('CONNECT W9SSJ WI9YZA')
        modem.poll()
        modem.poll()
        assert b'DISCONNECTED' in read()
        provider.offered = 0
        session._dispatch('CONNECT W9SSJ WI9YZA')
        modem.poll()
        assert modem.station.state == A.VaraState.CONNECTING
        assert b'DISCONNECTED' not in read()
    finally:
        session.close()
        modem.poll()
        session.ensure_retired()
        peer.close()
        data_peer.close()


def test_the_station_runtime_takes_its_policy_from_the_station_file():
    from hfmodem.kestrel.host.station_runtime import StationVaraRuntime
    cfg = types.SimpleNamespace(protocols={'vara': types.SimpleNamespace(answer_cipher_modes='all')},
                                station=types.SimpleNamespace(regulatory='part97'))
    runtime = StationVaraRuntime(types.SimpleNamespace(
        station=types.SimpleNamespace(cfg=cfg, arbiter=None)))
    assert (runtime.owner.answer_cipher_modes, runtime.owner.regulatory) == ('all', 'part97')
    station = VaraHostModem(IO(), answer_cipher_modes='all', regulatory='part97').station
    assert station._answered_cipher_modes == {1, 2} and station.regulatory == 'part97'


@pytest.mark.parametrize('level', [1, 2, 3, 4])
def test_monitor_opens_at_the_level_of_the_link_setup_itself(monkeypatch, provider, level):
    m, ch, ev = monitor(monkeypatch)
    keyed = F.link_setup_frame('KR7V', '500', level=level, encryption=1)
    assert len(keyed) == (12, 25, 37, 46)[level - 1]
    m._frame(ch, ev, setup(1, keyed, level=4))
    m._frame(ch, ev, frame(phy.vara_body(xor(b'hello'), 'KR7V', body_len=44), 3))
    assert provider.opened[0].level == level and provider.calls[0][2].level == 3


def test_monitor_reopens_when_the_link_setup_steps_down(monkeypatch, provider):
    m, ch, ev = monitor(monkeypatch)
    for level in (4, 4, 2):
        m._frame(ch, ev, setup(1, F.link_setup_frame('KR7V', '500', level=level, encryption=1), 4))
    assert [link.level for link in provider.opened] == [4, 2]


def test_both_ends_and_the_monitor_agree_at_bw500_below_level_4(monkeypatch, provider):
    keyed = F.link_setup_frame('KR7V', '500', level=3, encryption=1)
    answer, io, acks = answerer(monkeypatch, 'obfuscated')
    assert answer._take_link_setup(keyed)
    m, ch, ev = monitor(monkeypatch)
    m._frame(ch, ev, setup(1, keyed, level=4))
    assert [link.level for link in provider.opened] == [3, 3]


def test_monitor_clears_the_cipher_on_a_plain_link_whose_request_was_missed(monkeypatch, provider):
    m, ch, ev = monitor(monkeypatch)
    m._frame(ch, ev, setup(1))
    m._frame(ch, ev, setup(0, KR7V_SETUP))
    out = m._frame(ch, ev, frame(phy.vara_body(b'plain text', 'KR7V', body_len=44)))
    assert said(out, 'text') == ['plain text'] and len(provider.calls) == 0


def test_monitor_reopens_for_the_same_mode_from_another_caller(monkeypatch, provider):
    m, ch, ev = monitor(monkeypatch)
    m._frame(ch, ev, setup(1))
    m._frame(ch, ev, setup(1, F.link_setup_frame('N0ZZZ', '500', level=2, high_speed=True,
                                                 encryption=1)))
    assert [(c.calling, c.called) for c in provider.opened] == [('KR7V', 'W9SSJ'), ('N0ZZZ', 'W9SSJ')]


def test_monitor_contains_a_provider_that_raises(monkeypatch, provider):
    provider.serves = RuntimeError('bad password')
    m, ch, ev = monitor(monkeypatch)
    (warning,) = said(m._frame(ch, ev, setup(2)), 'warning')
    assert 'bad password' in warning
    out = m._frame(ch, ev, frame(phy.vara_body(xor(b'hello'), 'KR7V', body_len=44)))
    assert said(out, 'payload') == ['encrypted payload (5 bytes), not decrypted']


@pytest.mark.parametrize('cipher', [Raising, Short])
def test_monitor_contains_a_failing_decrypt(monkeypatch, provider, cipher):
    provider.cipher = cipher
    m, ch, ev = monitor(monkeypatch)
    m._frame(ch, ev, setup(1))
    out = m._frame(ch, ev, frame(phy.vara_body(xor(b'hello'), 'KR7V', body_len=44)))
    assert not said(out, 'text') and len(said(out, 'warning')) == 1
    assert said(out, 'payload') == ['obfuscated payload (5 bytes), not decrypted']


def test_monitor_warns_once_for_a_failing_decrypt(monkeypatch, provider):
    provider.cipher = Raising
    m, ch, ev = monitor(monkeypatch)
    m._frame(ch, ev, setup(1))
    out = []
    for text in (b'first', b'second'):
        out += m._frame(ch, ev, frame(phy.vara_body(xor(text), 'KR7V', body_len=44)))
    assert len(said(out, 'warning')) == 1
    assert said(out, 'payload') == ['obfuscated payload (5 bytes), not decrypted',
                                    'obfuscated payload (6 bytes), not decrypted']


@pytest.mark.parametrize('setup_level', [1, 2, 3, 4])
def test_both_ends_open_at_the_link_setups_level(monkeypatch, provider, setup_level):
    provider.offered = 1
    io = LogIO()
    hs = A.VaraStationHandshake(['W9SSJ'], io, bw='2750', tx_level=2)
    monkeypatch.setattr(hs, '_send_burst', lambda *a, **kw: True)
    monkeypatch.setattr(hs, '_transmit_audio', lambda *a, **kw: True)
    monkeypatch.setattr(hs, '_greeting_ask', lambda measure=True: (4, 0x80))
    assert hs.originate('WI9YZA')
    hs._setup_level = setup_level
    hs._tx_link_setup()
    keyed = F.link_setup_frame('W9SSJ', bw='2750', level=setup_level, encryption=1)
    answer = A.VaraStationHandshake(['WI9YZA'], LogIO(), bw='2750',
                                    answer_cipher_modes='obfuscated')
    answer.role, answer.called, answer.state = 'responder', 'WI9YZA', A.VaraState.CONNECTING
    monkeypatch.setattr(answer, '_tx_connected_ack', lambda: True)
    assert answer._take_link_setup(keyed)
    caller_link, answerer_link = provider.opened[-2], provider.opened[-1]
    assert caller_link.level == answerer_link.level == setup_level
    assert (caller_link.calling, caller_link.called) == (answerer_link.calling, answerer_link.called)
    assert hs._cipher_level == setup_level


def test_a_link_setup_not_sent_keeps_the_cipher_it_had(monkeypatch, provider):
    provider.offered = 1
    hs, io = caller(monkeypatch)
    assert hs.originate('WI9YZA')
    opened = hs._cipher
    monkeypatch.setattr(hs, '_transmit_audio', lambda *a, **kw: False)
    monkeypatch.setattr(hs, '_greeting_ask', lambda measure=True: (4, 0x80))
    hs._setup_level = 2
    assert not hs._tx_link_setup()
    assert hs._cipher is opened and hs._cipher_level == 4


def test_a_link_setup_level_the_provider_cannot_open_is_not_keyed(monkeypatch, provider):
    provider.offered = 1
    hs, io = caller(monkeypatch)
    assert hs.originate('WI9YZA')
    provider.serves = ()
    keyed = []
    monkeypatch.setattr(hs, '_transmit_audio', lambda *a, **kw: keyed.append(a) or True)
    monkeypatch.setattr(hs, '_greeting_ask', lambda measure=True: (4, 0x80))
    hs._setup_level = 3
    assert not hs._tx_link_setup() and not keyed
    assert io.warned == [f'call to WI9YZA: {UNSUPPORTED.format(kind="obfuscated")}']


def test_monitor_names_a_caller_the_callsign_pattern_would_not(monkeypatch, provider):
    m, ch, ev = monitor(monkeypatch)
    m._frame(ch, ev, setup(1, F.link_setup_frame('ABCD', '500', encryption=1), 4))
    assert [(c.calling, c.called) for c in provider.opened] == [('ABCD', 'W9SSJ')]
    out = m._frame(ch, ev, frame(phy.vara_body(xor(b'hello'), 'ABCD', body_len=44)))
    assert said(out, 'text') == ['hello']


def test_monitor_opens_without_a_called_station_it_did_not_hear(monkeypatch, provider):
    m, ch, ev = monitor(monkeypatch)
    ev.called = ev.called_heard = ''
    out = m._frame(ch, ev, setup(1)) + m._frame(ch, ev, setup(1))
    assert not said(out, 'warning')
    assert provider.opened == [CIPHER.LinkContext(1, 'KR7V', '', 500, 2, False, True)]
    out = m._frame(ch, ev, frame(phy.vara_body(xor(b'hello'), 'KR7V', body_len=44)))
    assert said(out, 'text') == ['hello']


def test_monitor_does_not_open_without_a_named_caller(monkeypatch, provider):
    m, ch, ev = monitor(monkeypatch)
    monkeypatch.setattr(S.VF, 'caller_from_link_setup', lambda body: '')
    out = m._frame(ch, ev, setup(2))
    assert not said(out, 'warning')
    assert not any(line.startswith('link up') for line in said(out, 'stage'))
    assert not provider.opened


def test_a_refused_step_down_ends_the_call_and_retires_the_hosts_data(monkeypatch, provider):
    provider.offered = 1
    monkeypatch.setattr(A.VaraStationHandshake, '_send_burst', lambda *a: True)
    modem = VaraHostModem(IO(), bandwidth='500')
    observer = Observer()
    modem.start(observer)
    modem.set_mycall(['W9SSJ'])
    modem.poll()
    modem.transmit(b'outbound mail')
    modem.connect('W9SSJ', 'WI9YZA')
    modem.poll()
    hs = modem.station
    assert hs.state == A.VaraState.CONNECTING and observer.closes == 0
    provider.serves = ()
    warned = []
    monkeypatch.setattr(hs.io, 'warning', warned.append, raising=False)
    monkeypatch.setattr(hs, '_greeting_ask', lambda measure=True: (2, 0x40))
    hs.step = A._I_CR_SENT
    hs._accept_connect_response(2)
    assert hs.state == A.VaraState.DISCONNECTED and hs.step == A._I_CR_SENT
    assert warned == [f'call to WI9YZA: {UNSUPPORTED.format(kind="obfuscated")}']
    modem.poll()
    assert observer.closes == 1 and not modem.connected
    assert modem.retired[-1]['unconfirmed'] == b'outbound mail'
    assert modem.discarded_total == len(b'outbound mail') and not modem.station.data_pending


def test_offer_and_open_see_the_same_setup_level(monkeypatch, provider):
    offered = []
    provider.offered_mode = lambda link: offered.append(link.level) or 1
    io = LogIO()
    hs = A.VaraStationHandshake(['W9SSJ'], io, bw='2750', tx_level=2)
    monkeypatch.setattr(hs, '_send_burst', lambda *a, **kw: True)
    assert hs.originate('WI9YZA')
    assert offered == [4] and provider.opened[0].level == 4


def test_monitor_link_up_line_names_the_link_setups_level(monkeypatch):
    m, ch, ev = monitor(monkeypatch)
    out = m._frame(ch, ev, setup(0, F.link_setup_frame('KR7V', '500', level=3), level=4))
    assert said(out, 'stage') == ['link up: KR7V calling W9SSJ, level 3, OFF mode, requested level 4']


def test_monitor_warns_once_across_stepped_down_link_setups(monkeypatch):
    m, ch, ev = monitor(monkeypatch)
    out = []
    for level in (4, 3, 2):
        out += m._frame(ch, ev, setup(1, F.link_setup_frame('KR7V', '500', level=level,
                                                             encryption=1), 4))
    assert said(out, 'warning') == [f'KR7V ↔ W9SSJ: {UNSUPPORTED.format(kind="obfuscated")}']


def padded(frame):
    """A link-setup two fill bytes longer than any form, CRC recomputed."""
    body = frame[:-4] + bytes(2) + frame[-4:-2]
    return body + F.crc16_genibus(body).to_bytes(2, 'big')


def test_monitor_declines_a_link_setup_of_no_known_length(monkeypatch, provider):
    m, ch, ev = monitor(monkeypatch)
    odd = padded(F.link_setup_frame('KR7V', '500', level=4, encryption=1))
    assert F.is_link_setup(odd)
    out = m._frame(ch, ev, setup(1, odd, level=4))
    assert said(out, 'warning') == ['KR7V ↔ W9SSJ: obfuscated link-setup of 48 bytes matches '
                                    'no link-setup form: not decrypted']
    assert not provider.opened


@pytest.mark.parametrize('bw', ['500', '2300'])
def test_a_link_setup_of_no_known_length_raises(bw):
    with pytest.raises(ValueError):
        F.link_setup_level(bytes(31), bw)


def test_an_answer_to_a_link_setup_of_no_known_length_is_refused(monkeypatch, provider):
    hs, io, acks = answerer(monkeypatch, 'all')
    odd = padded(F.link_setup_frame('KR7V', '500', level=4, encryption=1))
    assert not hs._take_link_setup(odd)
    assert not acks and hs.state == A.VaraState.DISCONNECTED and not provider.opened
    assert io.warned == ['link request from KR7V: obfuscated link-setup of 48 bytes matches '
                         'no link-setup form; the payload cipher is not opened']


def test_a_plain_link_setup_of_no_known_length_still_connects(monkeypatch):
    hs, io, acks = answerer(monkeypatch)
    assert hs._take_link_setup(padded(F.link_setup_frame('KR7V', '500', level=4)))
    assert acks and hs.state == A.VaraState.CONNECTED and not io.warned


def test_monitor_level_changes_follow_the_receivers_numbering(monkeypatch):
    m, ch, ev = monitor(monkeypatch)
    m._frame(ch, ev, setup(0, KR7V_SETUP, level=4))
    out = m._frame(ch, ev, frame(phy.vara_body(b'plain text', 'KR7V', body_len=44), 4))
    assert not said(out, 'level') and said(out, 'text') == ['plain text']
