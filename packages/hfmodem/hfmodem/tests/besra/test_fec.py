# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import struct

import numpy as np
import pytest

from hfmodem.besra.arq.modem import BesraModem
from hfmodem.besra.host.server import HostServer
from hfmodem.besra.host.protocol import ArdopState
from hfmodem.besra.phy.demodulator import decode, DecodedFrame


MODES = ('4FSK.500.100', '4FSK.500.100S', '4PSK.500.100', '4FSK.200.50S')


def modem_host():
    modem = BesraModem(threaded=False)
    host = HostServer(modem, quiet=True)
    lines, blocks, audio = [], [], []
    host._send_cmd = lines.append
    host._send_data = lambda kind, data: blocks.append((kind, data))
    modem.audio_out = audio.append
    modem.start(host, threaded=False)
    host._dispatch('MYCALL N0CALL')
    host._dispatch('GRIDSQUARE EN51')
    host._dispatch('PROTOCOLMODE FEC')
    return modem, host, lines, blocks, audio


def drain(modem):
    for n in range(100):
        modem.tick(n * 20)
        if modem.state == ArdopState.DISC:
            return
    raise AssertionError('FEC did not finish')


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('repeats', [0, 2])
def test_host_fec_broadcast_roundtrip(mode, repeats):
    sender, host, lines, _, audio = modem_host()
    receiver, _, _, received, _ = modem_host()
    payload = bytes(range(140)) + b'\x00\xff'
    host._dispatch('FECMODE ' + mode)
    host._dispatch(f'FECREPEATS {repeats}')
    sender.transmit(payload)
    host._dispatch('FECSEND TRUE')
    assert lines[-1] == 'FECSEND now TRUE'
    assert sender.state == ArdopState.FECSEND
    drain(sender)
    frames = []
    for samples in audio:
        decoded = decode(np.pad(samples, (2400, 4800)))
        assert len(decoded) == 1 and decoded[0].ok
        frames.extend(decoded)
        receiver.receive_frames(decoded)
    assert all(f.session_id == 0xFF for f in frames)
    types = [f.type for f in frames]
    for start in range(0, len(types), repeats + 1):
        assert len(set(types[start:start + repeats + 1])) == 1
        if start:
            assert types[start] == types[start - repeats - 1] ^ 1
    assert b''.join(data for kind, data in received if kind == 'FEC') == payload
    assert len(audio) == len(received) * (repeats + 1)
    assert sender.queued == 0 and 'BUFFER 0' in lines
    assert sender._session.confirmed_total == 0
    assert sender._session.broadcast_total == len(payload)


def test_fecid_appends_decodable_id_after_the_data():
    sender, host, _, _, audio = modem_host()
    host._dispatch('FECID TRUE')
    sender.transmit(b'CQ N0CALL')
    host._dispatch('FECSEND TRUE')
    drain(sender)
    frames = [decode(np.pad(samples, (2400, 4800)))[0] for samples in audio]
    assert [f.name for f in frames] == ['4FSK.500.100.E', 'IDFrame']
    assert all(f.ok and f.session_id == 0xFF for f in frames)
    assert frames[-1].caller == 'N0CALL' and frames[-1].grid == 'EN51'
    receiver, _, _, received, _ = modem_host()
    receiver.receive_frames(frames)
    assert received == [('FEC', b'CQ N0CALL'), ('IDF', b' N0CALL:[EN51] ')]


def test_fecsend_waits_for_data_and_false_stops_repeats_without_losing_queue():
    sender, host, lines, _, audio = modem_host()
    host._dispatch('FECREPEATS 5')
    host._dispatch('FECSEND TRUE')
    sender.tick(0)
    assert not audio and sender.state == ArdopState.FECSEND
    sender.transmit(b'queued')
    sender.tick(1)
    assert len(audio) == 1 and sender.queued == 6
    host._dispatch('FECSEND FALSE')
    sender.tick(50)
    assert sender.state == ArdopState.DISC and len(audio) == 1
    assert sender.queued == 6 and lines[-1] == 'FECSEND now FALSE'


def test_bad_repeat_does_not_hide_the_later_good_copy_or_emit_arq_ack():
    receiver, _, _, received, audio = modem_host()
    receiver.receive_frames([DecodedFrame(0x4A, 0xFF, False),
                             DecodedFrame(0x4A, 0xFF, True, b'first'),
                             DecodedFrame(0x4A, 0xFF, True, b'first'),
                             DecodedFrame(0x4B, 0xFF, False),
                             DecodedFrame(0x4A, 0xFF, True, b'first')])
    assert received == [('FEC', b'first'), ('FEC', b'first')]
    assert not audio


def test_fec_output_uses_host_tagged_binary_framing():
    host = HostServer(quiet=True)
    wire = []
    class Sink:
        send_bounded = staticmethod(wire.append)
    host._data_sock = Sink()
    host.modem_data_received('FEC', b'\x00\xffCQ')
    assert wire == [struct.pack('>H', 7) + b'FEC\x00\xffCQ']
