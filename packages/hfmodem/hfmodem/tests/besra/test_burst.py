# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Besra-only burst tests; no third-party decoder, recording or radio."""
import hashlib
import struct

import numpy as np
import pytest

from hfmodem.besra.arq.modem import BesraModem
from hfmodem.besra.burst.code import control_code, data_code, PlaceholderIRA
from hfmodem.besra.burst.link import ANSWER, SoftWords, mark, seal, unseal
from hfmodem.besra.burst.waveform import (CARRIERS, FFT, GUARD, SAMPLE_RATE, Waveform,
    capacity, checked_bits, checked_body, word_bits, word_body)
from hfmodem.besra.host.run_server import parser
from hfmodem.besra.host.server import HostServer
from hfmodem.besra.sim.air import StepAir
from hfmodem.besra.sim.channel import add_awgn
from .test_integration import Recorder


def pair(flags=(True, True), snr=None, discovery=True, bandwidth=500):
    rng = np.random.default_rng(17)
    channel = None if snr is None else lambda samples: add_awgn(
        samples, snr, seed=int(rng.integers(2**31)))
    air = StepAir(channel)
    a, b = [BesraModem(burst=flag, bandwidth=bandwidth) for flag in flags]
    a.set_mycall('W9SSJ')
    b.set_mycall('K7ABC')
    b.set_listen(True)
    ao, bo = Recorder('a'), Recorder('b')
    a.start(ao)
    b.start(bo)
    air.join(a)
    air.join(b)
    if not discovery:
        a.burst_peer_signal = b.burst_peer_signal = None
    a.connect('K7ABC')
    air.run(max_time=60, quiet_ticks=80)
    assert a.connected and b.connected
    return air, a, b, ao, bo


@pytest.mark.parametrize('rate', range(4))
def test_generated_code_corrects_errors(rate):
    code = data_code(rate)
    bits = np.random.default_rng(3).integers(0, 2, code.k, dtype=np.uint8)
    encoded = code.encode(bits)
    assert len(encoded) == 6480
    assert np.array_equal(encoded, PlaceholderIRA(code.n, code.k).encode(bits))
    llr = 8 * (1 - 2 * encoded.astype(float))
    llr[::91] *= -.2
    assert np.array_equal(code.decode(llr), bits)


def test_control_container_and_sha_framing():
    assert ANSWER.size == 18
    body = ANSWER.pack(-7, (1 << 64) - 1, 3, 123456, 42)
    bits = checked_bits(body, control_code())
    assert len(bits) == 704
    assert checked_body(1 - 2 * bits.astype(float), control_code()) == body
    assert unseal(seal(body), 18) == body
    assert unseal(seal(body)[:-1] + b'x', 18) is None
    assert mark(b'1234')[:4] == b'1234'


@pytest.mark.parametrize('width', CARRIERS)
def test_grid_and_waveform(width):
    wave = Waveform(width)
    assert SAMPLE_RATE / FFT == 23.4375
    assert GUARD / SAMPLE_RATE == .005
    assert len(wave.bins) == CARRIERS[width]
    assert np.mean(wave.bins) * SAMPLE_RATE / FFT == 1500
    stream = hashlib.sha256(b'stream').digest()
    bits = word_bits(0, b'grid', 0, stream)
    samples = wave.render(2, 0, 1, 0, [bits], stream)
    packet = wave.read(add_awgn(samples, 8, seed=8), stream)
    assert packet is not None
    assert word_body(packet.words[0], 0, stream) == (0, b'grid')
    assert wave.read(samples, b'wrong stream') is None
    assert wave.read(samples[:-1], stream) is None
    assert wave.read(np.zeros_like(samples), stream) is None


def test_soft_combining_recovers_complementary_erasure_and_bounds_memory():
    stream = b'stream'
    bits = word_bits(0, b'combined', 0, stream)
    original = 12 * (1 - 2 * bits.astype(float))
    first, second = original.copy(), original.copy()
    first[:4000] = 0
    second[4000:] = 0
    decode = lambda x: word_body(x, 0, stream)
    assert decode(first) is None and decode(second) is None
    memory = SoftWords()
    assert memory.receive((0, 0, 0), first, decode) is None
    assert memory.receive((0, 0, 1), second, decode) is None
    assert memory.receive((0, 0, 0), second, decode) == (0, b'combined')
    assert (0, 0, 0) not in memory.failed
    for i in range(100):
        memory.receive((1, i, 0), first, lambda _: None)
    assert len(memory.failed) == 64


@pytest.mark.parametrize('snr', [8, 15])
def test_burst_self_pair_round_trip(snr):
    air, a, b, ao, bo = pair(snr=snr)
    assert a._burst.phase == 'active'
    assert b._burst.phase == 'ready'
    payload = bytes(range(256)) * 4
    a.transmit(payload)
    air.run(max_time=100, quiet_ticks=100)
    assert bytes(bo.rx) == payload
    assert a.queued == 0
    assert b._burst.phase == 'active'
    assert a._burst.stream == b._burst.stream
    assert a._session.confirmed_total == len(payload)
    b.transmit(payload[::-1])
    air.run(max_time=160, quiet_ticks=160)
    assert bytes(ao.rx) == payload[::-1]
    assert b.queued == 0
    assert any(kind == 2 and mask.bit_count() > 1 for kind, _, mask in a._burst.events)
    a.abort()
    b.abort()
    assert not a._burst.memory.failed and not b._burst.received


@pytest.mark.parametrize('flags,discovery', [((False, False), True),
    ((True, False), True), ((False, True), True), ((True, True), False)])
def test_no_mark_offer_or_answer_without_opted_in_peer(flags, discovery):
    air, a, b, _, bo = pair(flags, discovery=discovery)
    for modem in (a, b):
        if modem._burst is not None:
            assert modem._burst.offer is None
            assert modem._burst.acceptance is None
            assert modem._burst.wave is None
            assert modem._burst.events == []
    a.transmit(b'legacy only')
    air.run(max_time=100, quiet_ticks=100)
    assert bytes(bo.rx) == b'legacy only'
    assert a.queued == 0


def test_single_flag_cli_host_and_idle_guard():
    assert not parser().parse_args([]).burst
    assert parser().parse_args(['--burst']).burst
    modem = BesraModem()
    host = HostServer(modem, quiet=True)
    assert host._cfg['BESRABURST'] == 'FALSE'
    events = []
    host._send_cmd = events.append
    host._dispatch('BESRABURST TRUE')
    assert events[-1] == 'BESRABURST now TRUE'
    host._dispatch('BESRABURST')
    assert events[-1] == 'BESRABURST TRUE'
    assert modem.burst
    air, a, b, _, _ = pair()
    with pytest.raises(ValueError, match='idle'):
        a.set_burst(False)
    a.abort()
    b.abort()
    a.set_burst(False)
    assert a._burst is None and a._session.burst is None


def test_selective_repeat_lost_answer_and_full_64_word_map():
    air, a, b, _, bo = pair(bandwidth=2000)
    a.set_arqtimeout(500)
    b.set_arqtimeout(500)
    original_emit = b._burst._emit
    answers = []
    def drop_first_answer(kind, number, mask, rate, words):
        if kind == 3:
            answers.append(number)
            if len(answers) == 1:
                return .1
        return original_emit(kind, number, mask, rate, words)
    b._burst._emit = drop_first_answer
    payload = b'x' * (64 * capacity(0))
    a.transmit(payload)
    air.run(max_time=240, quiet_ticks=3000)
    assert bytes(bo.rx) == payload
    assert a.queued == 0
    assert len(answers) >= 2
    assert any(mask == (1 << 64) - 1 for kind, _, mask in a._burst.events if kind == 2)


def test_word_size_and_position_checks():
    with pytest.raises(ValueError):
        word_bits(0, b'x' * (capacity(0) + 1), 0, b'')
    malformed = checked_bits(struct.pack('>IH', 0, 0), data_code())
    assert word_body(1 - 2 * malformed.astype(float), 0, b'') is None


def test_only_missing_word_is_resent_and_delivery_stays_ordered():
    air, a, b, _, bo = pair()
    original = a._burst._emit
    sent = []
    def damage_middle(kind, number, mask, rate, words):
        if kind == 2:
            sent.append(mask)
            if len(sent) == 1:
                words = list(words)
                words[1] = np.zeros(6480, dtype=np.uint8)
        return original(kind, number, mask, rate, words)
    a._burst._emit = damage_middle
    payload = bytes(range(256)) * 3
    a.transmit(payload)
    air.run(max_time=100, quiet_ticks=100)
    assert bytes(bo.rx) == payload
    assert a.queued == 0
    assert sent == [15, 2]
    assert not b._burst.memory.failed
    a.transmit(b'next turn')
    air.run(max_time=110, quiet_ticks=100)
    assert bytes(bo.rx) == payload + b'next turn'
    assert a._burst.tx_number == 2


def test_offer_timeout_falls_back_with_original_queue():
    air, a, b, _, bo = pair(discovery=False)
    from hfmodem.besra.sim.air import _peer_signal
    a.burst_peer_signal = lambda remote, sid, nonce: _peer_signal([a, b], a, remote, sid, nonce)
    # This peer has the same capability signal but never answers the offer.
    a._burst.established('K7ABC', 500)
    a.transmit(b'fallback')
    air.run(max_time=air.clock + 30, quiet_ticks=600)
    assert a._burst.phase == 'legacy'
    assert bytes(bo.rx) == b'fallback'
    assert a.queued == 0
    assert b._burst.events == []


def test_stale_connection_signal_and_offer_do_not_arm_new_connection():
    air, a, b, _, _ = pair()
    old_stream = a._burst.stream
    old_signal = b._burst.capability('W9SSJ', a._session.expected_session, a._burst.nonce)
    a.abort()
    b.abort()
    # Discovery must answer this connection's nonce, not replay an old proof.
    a.burst_peer_signal = lambda *_: old_signal
    a.connect('K7ABC')
    air.run(max_time=air.clock + 30, quiet_ticks=600)
    assert a._burst.phase == 'legacy'
    assert b._burst.acceptance is None
    assert a._burst.events == [] and a._burst.offer is None
    assert a._burst.stream != old_stream


def test_forged_control_cannot_confirm_queued_bytes():
    air, a, b, _, _ = pair()
    original = b._burst._emit
    b._burst._emit = lambda *args: .1
    a.transmit(b'not acknowledged')
    air.run(max_time=20)
    assert a.queued == len(b'not acknowledged')
    # A valid local control codeword with a foreign stream check is insufficient.
    body = ANSWER.pack(20, 1, 0, a.queued, 0)
    samples = a._burst.wave.render(3, 0, 1, 0,
        [checked_bits(body, control_code(), b'foreign')], a._burst.context)
    a.receive_audio(samples)
    assert a.queued == len(b'not acknowledged')
    b._burst._emit = original
    a.abort()
    b.abort()


def test_inconsistent_full_map_and_break_leave_pending_words_retriable():
    from hfmodem.besra.arq import session as S
    air, a, b, _, _ = pair()
    b._burst._emit = lambda *args: .1
    a.transmit(b'awaiting a checked answer')
    air.run(max_time=air.clock + .2)
    pending = a._session._in_process
    body = ANSWER.pack(20, 1, 0, 0, 0)  # full map but no delivered bytes
    samples = a._burst.wave.render(3, 0, 1, 0,
        [checked_bits(body, control_code(), a._burst.stream)], a._burst.context)
    a.receive_audio(samples)
    assert a._burst.acked == 0
    a._session.on_receive(S.BREAK, b'', a._session.expected_session, True)
    assert a._session._in_process == pending
    assert a.state == 'ISS'
    a._burst._send_pending()
    assert a.queued == pending
    a.abort()
    b.abort()


def test_prequeued_data_and_repeated_turnovers_use_burst():
    air = StepAir()
    a, b = BesraModem(burst=True), BesraModem(burst=True)
    a.set_mycall('W9SSJ')
    b.set_mycall('K7ABC')
    b.set_listen(True)
    ao, bo = Recorder('a'), Recorder('b')
    a.start(ao)
    b.start(bo)
    air.join(a)
    air.join(b)
    a.transmit(b'prequeued')
    a.connect('K7ABC')
    air.run(max_time=20, quiet_ticks=100)
    assert bytes(bo.rx) == b'prequeued'
    for i, (src, dest) in enumerate(((b, ao), (a, bo), (b, ao), (a, bo))):
        previous = bytes(dest.rx)
        blob = bytes([i]) * 250
        src.transmit(blob)
        air.run(max_time=air.clock + 10, quiet_ticks=100)
        assert bytes(dest.rx) == previous + blob
        assert src.queued == 0
    assert a._burst.tx_number == 3 and b._burst.tx_number == 2
    a.disconnect()
    air.run(max_time=air.clock + 20, quiet_ticks=300)
    assert not a.connected and not b.connected


def test_nonfinite_and_oversize_waveforms_are_rejected():
    wave = Waveform(2400)
    size = 572 * 30
    assert wave.read(np.full(size, np.nan)) is None
    assert wave.read(np.zeros(572 * 2500)) is None
    assert wave.read(np.zeros((size, 1))) is None


def test_cli_does_not_silently_enable_burst_on_dummy_backend(monkeypatch, capsys):
    from hfmodem.besra.host.run_server import main
    monkeypatch.setattr('sys.argv', ['besra-modem', '--burst'])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert '--burst requires --modem besra' in capsys.readouterr().err


def test_invalid_code_parameters_do_not_generate_a_graph():
    with pytest.raises(ValueError):
        PlaceholderIRA(4, 2)
    with pytest.raises(ValueError):
        data_code(-1)


def test_no_mark_function_is_called_without_besra_peer_evidence(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('capability mark used without besra peer evidence')
    monkeypatch.setattr('hfmodem.besra.burst.link.mark', forbidden)
    for flags in ((False, False), (True, False), (False, True)):
        pair(flags)
    pair(discovery=False)
