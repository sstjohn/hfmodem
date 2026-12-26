# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Two stations at +25 dB: one over is spoiled and the sender misses our first two NAKs."""
import numpy as np
import pytest

from hfmodem.kestrel.host.staged_runtime import StagedHostRuntime
from hfmodem.kestrel.vara import vara_arq as VA
from .two_stations import carry

SPOILED = 7


@pytest.mark.parametrize('bw', ['2300', '2750'])
def test_the_resend_a_late_nak_draws_carries_the_contact_on(monkeypatch, bw):
    render, transmit = VA.OF.data_over_tx, VA.VaraStationHandshake._transmit_audio
    overs, wiped = [], []

    def spoil(*args, **kwargs):
        pcm = np.array(render(*args, **kwargs))
        overs.append(len(pcm))
        if len(overs) == SPOILED + 1:
            cut = len(pcm) // 5
            pcm[cut:] = np.random.default_rng(5).normal(size=len(pcm) - cut) * np.std(pcm)
        return pcm

    def lose(station, audio, *args, **kwargs):
        if len(overs) > SPOILED and len(wiped) < 2 and 'nak' in str(kwargs.get('packet_kind')):
            wiped.append(kwargs['packet_kind'])
            audio = np.zeros_like(audio)
        return transmit(station, audio, *args, **kwargs)

    monkeypatch.setattr(VA.OF, 'data_over_tx', spoil)
    monkeypatch.setattr(VA.VaraStationHandshake, '_transmit_audio', lose)
    rng = np.random.default_rng(1)
    data = rng.bytes(20000)
    ends = [StagedHostRuntime(mycall=call, bandwidth=bw) for call in ('W9SSJ', 'W1AW')]
    got = carry(ends, data, rng, seconds=150)
    assert len(wiped) == 2
    assert got == data


@pytest.mark.parametrize('missed', [0, 1])
def test_a_responder_repeats_the_over_its_caller_refuses(monkeypatch, missed):
    """The caller refuses one wide over it had whole, on its eight-symbol NAK."""
    admit, nak = VA.VaraStationHandshake._admit_receive_observation, VA.VaraStationHandshake._tx_nak
    refused, naks = [], []

    def refuse(station, seen, **kwargs):
        if seen.origin.level and seen.origin.level > 4 and not naks:
            refused.append(seen.body)
            return 'X'
        return admit(station, seen, **kwargs)

    def count(station):
        naks.append(station.role)
        if len(naks) <= missed:
            transmit = station._transmit_audio
            station._transmit_audio = lambda audio, *a, **k: transmit(np.zeros_like(audio), *a, **k)
            try:
                return nak(station)
            finally:
                del station._transmit_audio
        return nak(station)

    monkeypatch.setattr(VA.VaraStationHandshake, '_admit_receive_observation', refuse)
    monkeypatch.setattr(VA.VaraStationHandshake, '_tx_nak', count)
    rng = np.random.default_rng(1)
    data = rng.bytes(3000)
    ends = [StagedHostRuntime(mycall=call, bandwidth='2300') for call in ('W9SSJ', 'W1AW')]
    assert carry(ends, data, rng, seconds=60, sender=1) == data
    assert refused and naks == ['initiator'] * (1 + missed)


def test_a_responder_resends_lower_when_its_resend_is_refused_too(monkeypatch):
    """The caller refuses a resend on a sixteen-symbol NAK. Unread, it left the two ends
    a level apart, and the next over arrived whole where nobody looked for it."""
    render, overs = VA.OF.data_over_tx, []

    def spoil(*args, **kwargs):
        pcm = np.array(render(*args, **kwargs))
        overs.append(len(pcm))
        if 3 <= len(overs) <= 5:
            cut = len(pcm) // 5
            pcm[cut:] = np.random.default_rng(5).normal(size=len(pcm) - cut) * np.std(pcm)
        return pcm

    monkeypatch.setattr(VA.OF, 'data_over_tx', spoil)
    rng = np.random.default_rng(1)
    data = rng.bytes(2500)
    ends = [StagedHostRuntime(mycall=call, bandwidth='2750') for call in ('W9SSJ', 'W1AW')]
    assert carry(ends, data, rng, seconds=90, sender=1) == data
