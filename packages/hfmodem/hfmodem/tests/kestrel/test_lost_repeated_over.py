# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A caller sends repeated text after the answerer's greeting."""
from functools import partial

import numpy as np
import pytest

from hfmodem.tests.contact.test_kestrel_pair import Channel

from . import test_answerer_greets_first as hosts
from .test_ask_behind_unread_over import FS, OVER_S, UnreadOver, meet


@pytest.mark.parametrize('text', [b'001 002 00', b'a' * 22])
def test_lost_first_and_third_overs_deliver_the_whole_message(monkeypatch, text):
    channel = UnreadOver(1, lambda peer: None)
    sender, receiver = meet(monkeypatch, '500', False, 'caller', channel, text, handover=True)

    def settled():
        if channel.overs == 1:
            channel.n = 3
        assert sender.modem.confirmed_total <= len(receiver.received), '\n'.join(channel.trace)
        assert text.startswith(receiver.received)
        return sender.settled()

    channel.until(settled, 'the caller message')
    assert channel.overs >= 4 and receiver.received == text


class LostContinue(Channel):
    def __init__(self, target):
        super().__init__(None, 65536)
        self.sender = None
        self.overs = 0
        self.target = target
        self.missed = 0

    def receive(self, start, samples):
        if self.sender is not None and self.active != self.sender and len(samples) > OVER_S * FS:
            self.overs += 1
        elif self.overs == self.target and self.missed < 3:
            # The receiver keys the continue, then the sender asks twice.
            if self.active == (self.sender if not self.missed else 1 - self.sender):
                self.missed += 1
                self.advance(start + len(samples))
                return
        super().receive(start, samples)


@pytest.mark.parametrize('target', [2, 4])
def test_answerer_continues_after_two_erased_queries(monkeypatch, target):
    text = bytes(np.random.default_rng(1).integers(32, 127, 450, dtype=np.uint8))
    monkeypatch.setattr(hosts, 'AudioHostRuntime', partial(hosts.AudioHostRuntime, high_speed=False))
    channel = LostContinue(target)
    sender, receiver = meet(monkeypatch, '500', False, 'answerer', channel, text)

    def settled():
        assert text.startswith(receiver.received)
        assert sender.modem.confirmed_total <= len(receiver.received)
        return sender.settled()

    channel.until(settled, 'the answerer message', seconds=600)
    assert channel.missed == 3 and receiver.received == text
