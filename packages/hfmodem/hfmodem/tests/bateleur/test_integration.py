# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Receiver ownership and SIS queue accounting across the integrated fixes."""
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.bateleur import mil110, spec, stream
from hfmodem.bateleur.modem import BateleurModem, Mode, Observer
from hfmodem.bateleur.s5066 import primitives as P
from hfmodem.bateleur.s5066.node import Node, Timing
from hfmodem.tests.bateleur.s5066.ether import Client


def test_failed_receive_owner_ends_before_another_waveform_delivers():
    events = []
    observer = Observer()
    observer.rx_started = lambda standard, *args: events.append(("start", standard))
    observer.rx_data = lambda data: events.append(("data", data))
    observer.rx_ended = lambda complete, snr, why: events.append(("end", complete, why))
    modem = BateleurModem(lambda *_: "", card_rate=spec.FS, max_key_s=30,
                         observer=observer)
    modem._rx110.push = lambda _: [stream.Started("110", "600S", 0, 0)]
    modem._rx4539.push = lambda _: []
    modem._rx39.push = lambda _: []
    modem._audio(np.zeros(1024))

    def fail(_):
        raise ValueError("receive failure")

    modem._rx110.push = fail
    modem._rx4539.push = lambda _: [stream.Started("4539", "3200S", 0, 0),
                                    stream.Data(b"overlap")]
    modem._audio(np.zeros(1024))
    assert events == [("start", "110"), ("end", False, "receiver reset")]
    modem._rx110.push = lambda _: []
    modem._audio(np.zeros(1024))
    assert events[-2:] == [("start", "4539"), ("data", b"overlap")]


class _Log(Observer):
    def __init__(self):
        self.events = []

    def rx_started(self, standard, mode, freq_hz):
        self.events.append(("start", standard, bytearray()))

    def rx_data(self, data):
        [e for e in self.events if e[0] == "start"][-1][2].extend(data)

    def rx_faded(self):
        self.events.append(("fade",))

    def rx_returned(self):
        self.events.append(("return",))

    def rx_ended(self, complete, snr_db, why):
        self.events.append(("end", complete, snr_db))


def _through_a_modem(audio, mode=None):
    log = _Log()
    modem = BateleurModem(lambda *_: "", card_rate=spec.FS, max_key_s=30, observer=log)
    if mode is not None:
        modem.set_mode(mode)
    x = np.r_[np.zeros(4000), audio, np.zeros(12 * spec.FS)]
    x = x + np.random.default_rng(4).normal(0, 0.03, x.size)
    for i in range(0, x.size, 1024):
        modem._audio(x[i:i + 1024])
    return log.events


@pytest.mark.parametrize("gap_s", [0.5, 3.0, 9.0])
@pytest.mark.parametrize("standard,name", [
    ("4539", "3200S"), ("WBHF", "3200S"), ("4285", "600S"), ("39", "600/33/A10.8")])
def test_another_waveform_during_the_wait_for_a_faded_one_is_received(standard, name, gap_s):
    first = bytes(range(256)) * 2
    second = b"another station, another waveform " * 6
    mode = Mode.parse(standard, name)
    events = _through_a_modem(np.r_[mil110.transmit(first, "600S")[:5 * spec.FS],
                                    np.zeros(int(gap_s * spec.FS)), mode.render(second)], mode)
    kinds = [e[:2] for e in events if e[0] != "fade"]
    assert kinds[:3] == [("start", "110"), ("end", False), ("start", standard)]
    got = bytes(next(e for e in events if e[0] == "start")[2])
    assert len(got) > 200 and got == first[:len(got)]
    assert second in bytes(events[-2][2])


def test_a_fade_is_reported_with_its_return_and_leaves_the_s_n_alone():
    data = bytes(range(256)) * 3
    x = mil110.transmit(data, "600S")
    whole = _through_a_modem(x)
    x[4 * spec.FS:8 * spec.FS] = 0
    faded = _through_a_modem(x)
    assert [e[0] for e in faded] == ["start", "fade", "return", "end"]
    assert faded[-1][1] and faded[-1][2] == pytest.approx(whole[-1][2], abs=1.5)


def test_unbind_purges_waiting_data_but_counts_an_active_transmit_window():
    node = Node(1, Timing(1200), segment=16)
    node.sis.max_queued = 1
    node.dts.connection_made(2)
    node.cas.made = lambda remote: True
    old = Client(node)
    old.bind(6, confirm=P.CONFIRM_NONE)
    old.unidata(2, 6, bytes(100))
    node.sis.tick(0)
    active = node.sis.awaiting[0]
    assert node.dts.compose(0, 50)
    assert node.dts.links[2].arq.frames
    old.att.close()
    assert node.sis.awaiting == [active]
    new = Client(node)
    new.bind(6)
    new.unidata(2, 6, b"blocked")
    assert new.of(P.UNIDATA_REQUEST_REJECTED)
    node.sis.spdu_rejected(active, "link lost")
    assert not node.sis.awaiting
    new.unidata(2, 6, b"queued")
    node.sis.tick(1)
    assert node.dts.links[2].arq.pending
    new.att.close()
    assert not node.dts.links[2].arq.pending
    assert not node.sis.awaiting


def test_abort_survives_rendered_size_reduction():
    rendered, sent = [], []
    modem = BateleurModem(lambda *_: "", card_rate=spec.FS, max_key_s=1)

    def render(piece, *args):
        rendered.append(piece)
        return np.zeros(24000 if len(piece) > 2 else 120)

    def send(*args):
        sent.append(args)
        modem.abort()
        return ""

    modem.mode = SimpleNamespace(most_bytes=lambda _: 4, render=render)
    modem._send = send
    modem.transmit(b"abcdefgh")
    assert rendered == [b"abcd", b"ab"]
    assert len(sent) == 1
