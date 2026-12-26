# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Two decoders can see the same DATA frame on one capture clock."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.fft import next_fast_len
from scipy.signal import hilbert

from hfmodem.bateleur import sim
from hfmodem.kestrel.arq import phy
from hfmodem.kestrel.vara import vara_arq as A
from hfmodem.tests.contact.test_kestrel_pair import Channel, Transport
from hfmodem.tests.evidence import TREE
from . import corpora
from .receive_window_helpers import (
    burst, full_body, index_window, station, tone_window, top_window, window,
)
from .test_answerer_greets_first import CALLER, CALLEE, Host
from .test_idle_poll import clock, _Clock  # noqa: F401
from .test_two_over_window import TAPE121


def faded(samples, margin, rng, preset='moderate'):
    x = np.asarray(samples, float)
    on = np.flatnonzero(np.abs(x) > 1e-9)
    if on.size:
        x = x / np.sqrt(np.mean(x[on[0]:on[-1] + 1] ** 2))
        analytic = hilbert(x, next_fast_len(len(x)))[:len(x)]
        x = np.zeros_like(x)
        seconds = np.arange(len(x)) / 48000
        step = sim.FS // 100
        for delay, spread in sim.PRESETS[preset]:
            d = round(delay * 48000)
            taps = sim._fading(int(len(x) * sim.FS / 48000) + 2 * step, spread, rng)[::step]
            gain = np.interp(seconds, np.arange(len(taps)) / 100, taps)
            x[d:] += (gain[d:] * analytic[:len(x) - d]).real
        x /= np.sqrt(2)
    sigma = np.sqrt(8 / 10 ** ((margin - 3) / 10))
    return .1 * (x + rng.normal(0, sigma, len(x)))


def fading_write(monkeypatch, margin, seed):
    paths = [np.random.default_rng(k) for k in np.random.SeedSequence(seed).spawn(2)]
    tx = Transport.tx

    def transmit(link, samples):
        tx(link, faded(samples, margin, paths[link.index]))

    channel = Channel(None, 65536)
    monkeypatch.setattr(Transport, 'tx', transmit)
    monkeypatch.setattr(A, 'time', SimpleNamespace(monotonic=channel.clock))
    sender, receiver = [Host(channel, call, '500') for call in (CALLER, CALLEE)]
    for host in (sender, receiver):
        host.command('COMPRESSION TEXT')
        host.command('CHAT ON')
    receiver.command('LISTEN ON')
    sender.command(f'CONNECT {sender.call} {receiver.call}')
    channel.until(lambda: sender.connected_at and receiver.connected_at, 'connect', seconds=60)
    text = b' '.join((TREE / 'tools/consolelib/lorem-body.txt').read_bytes().split())[:3000]
    sender.write(text)
    return channel, sender, receiver, text


@pytest.mark.parametrize('margin', [12, 21])
def test_level_three_retry_is_delivered_once(monkeypatch, margin):
    channel, _, receiver, text = fading_write(monkeypatch, margin, 1)
    channel.until(lambda: receiver.received, 'first retry', seconds=16)
    assert receiver.received == text[:34]
    assert receiver.modem.station._rx_window.K.level == 3


START = 100000


def hold_head(h, x, level, cut, start=START):
    head = x[:cut]
    read = phy.decode_level(head, h.bw, level, context=h.capture_context(start))
    assert read and len(read.frames) == 1
    h._lv_buf, h._lv_start, h._lv_heard = head, start, cut
    _Clock.t += cut / 48000
    assert not h._take_expected_read(read, head, _Clock.t, False, False, cut)
    assert h._lv_registered == 1


@corpora.requires_fetch_two_block
def test_stream_head_and_recorded_two_frame_bracket():
    h, io = station('2300', 'initiator')
    h.called = 'W1AW'
    a, b, _ = corpora.FETCH_TWO_BLOCK_AT
    x = np.asarray(corpora.wav_mono(corpora.FETCH_TWO_BLOCK)[int(a * 48000):int(b * 48000)], float)
    hold_head(h, x, 4, round(4.7 * 48000))
    assert not io.host and not io.sent
    h.on_rx_audio(x[137:], sample_start=START + 137)
    assert b''.join(io.host) == TAPE121
    assert len(io.sent) == 1


@pytest.mark.parametrize('bw', ['2300', '2750'])
@pytest.mark.parametrize('companion_only', [False, True])
def test_equal_frames_in_a_pair(bw, companion_only):
    h, io = station(bw, 'initiator')
    line = b'a' * 89
    x = np.r_[np.zeros(24000), window(bw, line, line), np.zeros(12000)]
    cut = 24000 + phy.burst_samples(bw, 4)
    hold_head(h, x, 4, cut)
    start = cut if companion_only else 137
    h.on_rx_audio(x[start:], sample_start=START + start)
    assert b''.join(io.host) == line * 2
    assert len(io.sent) == 1


@pytest.mark.parametrize('via', ['stream', 'bracket'])
@pytest.mark.parametrize('mode', ['OFF', 'FILES'])
def test_bracket_first_and_equal_line_in_next_over(via, mode):
    h, io = station('2300', 'initiator')
    h._start_compression(mode)
    line = bytes(range(87)) if mode == 'FILES' else b'a' * 89
    data = A.COMP.encode_files(line) if mode == 'FILES' else line
    x = np.r_[np.zeros(24000), window('2300', data), np.zeros(12000)]

    def check_received(count):
        assert len(io.sent) == count
        if mode == 'FILES':
            assert not io.host
            assert [block.data for block in h._rx_window.files.blocks] == [line] * count
        else:
            assert b''.join(io.host) == line * count

    h.on_rx_audio(x, sample_start=START)
    check_received(1)
    if via == 'stream':
        read = phy.decode_level(x, h.bw, 4, context=h.capture_context(START))
        h._take_expected_read(read, x, _Clock.t, True, True, len(x))
    else:
        h.on_rx_audio(x[137:], sample_start=START + 137)
    check_received(1)
    _Clock.t += 6
    h.on_rx_audio(x, sample_start=START + 288000)
    check_received(2)
    if mode == 'FILES':
        close = index_window(h.bw, 4, [phy.vara_body(b'', h.caller)])
        _Clock.t += 6
        h.on_rx_audio(close, sample_start=START + 576000)
        assert b''.join(io.host) == line * 2 and len(io.sent) == 3


@pytest.mark.parametrize('role', ['initiator', 'responder'])
@pytest.mark.parametrize('level', [5, 13])
def test_indexed_level_read_of_a_closed_window(role, level):
    h, io = station('500', role)
    h._link_high_speed = True
    h._expect_level = level
    size = phy.body_size(h.bw, phy.level_key(h.bw, level))
    line = b'x' * (size - 1)
    if level == 5:
        wave = tone_window(h.bw, level, [full_body(line, h.caller, size)])
        x = np.r_[np.zeros(24000), wave]
    else:
        x = top_window(h, line)
    x = np.r_[x, np.zeros(12000)]
    for crop in (0, 137):
        read = phy.decode_level(x[crop:], h.bw, level, context=h.capture_context(START + crop))
        assert read and read.frames
        h._take_expected_read(read, x[crop:], _Clock.t, True, True, len(x) - crop)
        assert b''.join(io.host) == line and len(io.sent) == 1


def test_late_bracket_cannot_end_the_next_window():
    h, io = station('2300', 'initiator')
    line = b'a' * 89
    x = np.r_[np.zeros(24000), window(h.bw, line), np.zeros(12000)]
    h.on_rx_audio(x, sample_start=START)
    assert b''.join(io.host) == line
    second = START + 288000
    hold_head(h, x, 4, 24000 + phy.burst_samples(h.bw, 4), second)
    h.on_rx_audio(x, sample_start=START)
    assert b''.join(io.host) == line and len(io.sent) == 1
    h.on_rx_audio(x, sample_start=second)
    assert b''.join(io.host) == line * 2 and len(io.sent) == 2


def test_repeated_narrow_bracket_counts_once_toward_pair_prediction():
    h, io = station('500', 'initiator')
    line = b'a' * 43
    x = burst(4, line)
    h.on_rx_audio(x, sample_start=START)
    assert b''.join(io.host) == line and h._peer_run_500 == 1
    h.on_rx_audio(x[137:], sample_start=START + 137)
    assert b''.join(io.host) == line and h._peer_run_500 == 1
    assert len(io.sent) == 1
    _Clock.t += 6
    h.on_rx_audio(x, sample_start=START + 288000)
    assert b''.join(io.host) == line * 2 and h._peer_run_500 == 2
    assert len(io.sent) == 2


@pytest.mark.parametrize('seed', [55, 68, 76, 146, 171])
def test_delayed_path_changes_alignment_of_one_frame(seed):
    h, io = station('500', 'initiator')
    data = b'x' * 43
    wave = burst(4, data)
    x = faded(np.r_[np.zeros(24000), wave, np.zeros(16000)],
              12 if seed % 2 else 21, np.random.default_rng(seed), 'poor')
    h.on_rx_audio(x, sample_start=START)
    assert io.host == [data]
    h.on_rx_audio(x[137:-6400], sample_start=START + 137)
    assert io.host == [data] and len(io.sent) == 1


@pytest.mark.parametrize('bw', ['2300', '2750'])
def test_bracket_locates_a_hole_before_the_held_companion(bw):
    h, io = station(bw, 'initiator')
    wave = window(bw, b'a' * 89, b'b' * 89)
    first = phy.burst_samples(bw, 4)
    stride = len(wave) - first
    noise = np.random.default_rng(1).normal(0, np.std(wave[:first]), stride)
    x = np.r_[np.zeros(24000), noise, wave[stride:], np.zeros(12000)]
    hold_head(h, x, 4, len(x) - 9000)
    assert h._rx_window.W.frames[0].body[:-1] == b'b' * 89
    for crop in (137, 2000):
        h.on_rx_audio(x[crop:], sample_start=START + crop)
        assert not io.host and h._rx_window.W is None
        assert h._rx_window.A.kind == 'nak' and not h._rx_window.closed
    assert len(io.sent) == (1 if bw == '2300' else 0)


@pytest.mark.parametrize('bw,level', [(bw, lv) for bw, top in phy.TOP.items()
                                      for lv in range(1, top + 1)])
def test_companion_spacing_and_reread_tolerance(bw, level):
    h, _ = station(bw, 'initiator')
    first = phy.burst_samples(bw, level)
    stride = phy.burst_samples(bw, level, 2) - first
    size = phy.body_size(bw, phy.level_key(bw, level))
    body = full_body(b'x' * (size - 1), h.caller, size)

    def extent(count):
        if level > 4:
            return len(phy.render_level([body] * count, bw, level, A.VB6Rnd(43)))
        if bw == '500':
            return len(burst(level, *([body[:-1]] * count)))
        return len(index_window(bw, level, [body] * count))

    single = extent(1)
    companion = extent(2) - single
    origin = h.capture_context(START).origin(0, first, level, int(bw))
    h._remember_data([origin])
    for offset, same in [(stride // 4, True), (companion, False), (single, False)]:
        later = h.capture_context(START + offset).origin(0, first, level, int(bw))
        assert h._entered_frame(later) is same
