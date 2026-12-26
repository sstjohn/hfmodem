# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A Burst link as a third station hears it, put together from rendered frames."""
import numpy as np

from hfmodem.besra import crc
from hfmodem.besra.burst import wire
from hfmodem.besra.burst.demod import analytic
from hfmodem.besra.burst.formats import CALL, SAMPLE_RATE, format_at
from hfmodem.besra.burst.waveform import render

PAIR = 'W9SSJ', 'K7ABC'
TEXT = ((0, b'good evening '), (1, b'hello, 73 '), (0, b'and to you '), (1, b'see you '))


def frame(fid, width, session, raw):
    fmt = format_at(fid, width)
    audio = render(fmt, session, fid & 31, [wire.word_bits(raw)])
    return audio / np.sqrt(np.mean(audio ** 2))


def burst_link(width=500, turns=TEXT, *, hz=(0., 6.), encryption=0, noise=.15):
    """12 kHz audio, its full scale 32768, and where each part begins, in samples."""
    number = crc.session_id(*PAIR)
    offer = wire.Capsule(wire.OFFER, wire.mark(b'abcd'))
    answer = wire.Capsule(wire.ANSWER, offer.caller, wire.mark(b'efgh'))
    session = wire.session_value(wire.stream_name(answer, min(width, 2000), number, *PAIR))
    call = wire.pack_burst_call(*PAIR, offer.caller, offer.kind)
    parts = [np.zeros(SAMPLE_RATE)]
    marks = {}

    def key(name, sender, *frames):
        marks[name] = sum(map(len, parts))
        audio = np.concatenate([*frames, np.zeros(5000)])
        turn = np.exp(2j * np.pi * hz[sender] * np.arange(len(audio)) / SAMPLE_RATE)
        parts.append((analytic(audio) * turn).real)

    def control(kind, sender, sent, **kw):
        word = wire.Control(kind, in_order=sent[1 - sender], encryption=encryption, **kw).pack()
        return frame(17, width, session, wire.pack_control(word, session))

    key('offer', 0, frame(CALL, width, wire.CALLING, wire.pack_control(call, wire.CALLING)))
    reply = wire.reply_value(number, *PAIR)
    key('answer', 1, frame(18, width, reply, wire.pack_control(answer.pack(), reply)))
    sent = [0, 0]
    for n, (sender, text) in enumerate(turns):
        data = wire.pack_data(format_at(14, width), wire.DataWord(sent[sender], text), session)
        key(n, sender, control(wire.ANSWERING, sender, sent, joined=True,
                               transmission=n - 1 & 0xffff), frame(14, width, session, data))
        sent[sender] += len(text)
    ends = dict(sent_digest=bytes(4), received_digest=bytes(4))
    key('closing', 0, control(wire.CLOSING, 0, sent, **ends))
    key('closed', 1, control(wire.CLOSED, 1, sent, **ends))
    audio = np.concatenate([*parts, np.zeros(SAMPLE_RATE)])
    audio += np.random.default_rng(1).normal(0, noise, len(audio))
    return (6000 * audio).astype(np.float32), marks
