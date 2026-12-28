# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The numpy layers, and the receiver and sender around them, on made-up weights."""
import numpy as np

from hfmodem.caracara import speech
from hfmodem.caracara.net import both_ways, dense, recur
from hfmodem.caracara.receiver import Receiver
from hfmodem.caracara.sender import Sender, confine
from hfmodem.caracara.sync import overs
from hfmodem.caracara.waveform import modulate


def layer(draw, name, inputs, outputs):
    return {f'{name}.weight': draw.normal(size=(outputs, inputs)) * .1, f'{name}.bias': draw.normal(size=outputs) * .1}


def unit(draw, name, inputs, width, ways=('',)):
    return {f'{name}.{kind}_l0{way}': draw.normal(size=shape) * .1 for way in ways for kind, shape in (
        ('weight_ih', (3 * width, inputs)), ('weight_hh', (3 * width, width)),
        ('bias_ih', 3 * width), ('bias_hh', 3 * width))}


def test_a_recurrent_step_is_reset_update_and_blend():
    draw = np.random.default_rng(0)
    w = unit(draw, 'g', 3, 2, ('', '_reverse'))
    x = draw.normal(size=(2, 3))
    state = np.zeros(2)
    for row in x:
        ahead = w['g.weight_ih_l0'] @ row + w['g.bias_ih_l0']
        back = w['g.weight_hh_l0'] @ state + w['g.bias_hh_l0']
        reset, keep = 1 / (1 + np.exp(-(ahead + back)[:2])), 1 / (1 + np.exp(-(ahead + back)[2:4]))
        state = keep * state + (1 - keep) * np.tanh(ahead[4:] + reset * back[4:])
    assert np.allclose(recur(w, 'g', x)[-1], state, atol=1e-6)
    both = both_ways(w, 'g', x)
    assert both.shape == (2, 4) and np.allclose(both[:, :2], recur(w, 'g', x), atol=1e-6)


def test_a_dense_layer_is_a_product_and_a_sum():
    w = {'d.weight': np.array([[1., 2.]]), 'd.bias': np.array([3.])}
    assert np.allclose(dense(w, 'd', np.array([[4., 5.]])), [[17.]])


def test_what_is_sent_is_found_and_read_frame_for_frame(monkeypatch):
    monkeypatch.setattr('hfmodem.caracara.text.decode', lambda llr, code: f'{len(llr)} frames')
    monkeypatch.setattr('hfmodem.caracara.receiver._STANDS_OUT', 0)
    draw = np.random.default_rng(1)
    sender = Sender({**layer(draw, 'tx.inp', speech.ROW + 1, 16), **unit(draw, 'tx.rnn.0', 16, 16), **layer(draw, 'tx.out', 32, 56), 'tx.scale': 1.})
    x = np.concatenate([np.zeros(4000), sender.send(draw.normal(size=96000) * .1, 'W9SSJ'), np.zeros(6000)])
    receiver = Receiver({
        **layer(draw, 'rx.inp', 57, 8), **unit(draw, 'rx.rnn.0', 8, 8, ('', '_reverse')), **layer(draw, 'rx.mix', 24, 16), **layer(draw, 'rx.out', 16, 593),
        **layer(draw, 'al.net.0', 112, 8), **layer(draw, 'al.net.2', 8, 8), **layer(draw, 'al.net.4', 8, 1)})
    [over] = overs(x)
    [heard] = receiver.hear(x)
    frames = len(heard.features) // 4
    assert heard.ended and abs(frames - 150) <= 4 and heard.text == f'{frames} frames'
    assert heard.features.shape == (4 * frames, 20) and heard.spectrum.shape == (4 * frames, 128)
    assert abs(heard.start - .5) < .1 and abs(len(over.symbols) - 2 * frames) <= 2


def test_the_signal_keeps_its_band_and_its_peaks():
    draw = np.random.default_rng(2)
    x = confine(modulate(draw.normal(size=(400, 28, 2)) @ np.array([1, 1j])))
    level = np.abs(x) ** 2
    assert np.percentile(level, 99.9) / level.mean() < 10 ** .45                # 8 dB before
    power = np.abs(np.fft.fft(x)) ** 2
    hz = np.fft.fftfreq(len(x), 1 / 8000)
    assert power[abs(hz - 1468.75) > 750].sum() < 1e-4 * power.sum()
