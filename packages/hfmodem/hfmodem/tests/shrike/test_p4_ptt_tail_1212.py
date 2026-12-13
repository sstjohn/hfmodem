# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""PTT on a P4 burst drops once its audio has left the rig.

A third-party receiver heard the last ~10 ms of every burst we keyed in the
2026-12-12 flights about 16 dB down, and none of the gateways' bursts:
PTT fell at the DAC while the burst was still in the codec and rig. A P4 key
holds PTT for the output latency the link knows, lead included, and 15 ms
more; every other protocol still drops at the DAC."""
import pytest

from hfmodem.shrike import onair
from hfmodem.tests.shrike.test_tx_event_outcome import _completed

FS = 48000


def released(monkeypatch, tmp_path, capsys, *, tail_n, latency_n=144):
    def arming(live):
        live.tx_latency_n = latency_n
        live.ptt_tail_n = tail_n

    (event,), tx, live, failure = _completed(monkeypatch, tmp_path, capsys, arming=arming)
    return event, live, failure


def test_a_p4_key_holds_ptt_past_the_audio_by_the_output_latency_and_15_ms(
        monkeypatch, tmp_path, capsys):
    sleeps = []
    original = onair._LiveInput._key

    def key(self, b, **kw):
        sleep = self._sleep_until
        self._sleep_until = lambda t: (sleeps.append((t, self._tx_end_time)), sleep(t))[1]
        try:
            return original(self, b, **kw)
        finally:
            self._sleep_until = sleep

    monkeypatch.setattr(onair._LiveInput, '_key', key)
    event, live, failure = released(monkeypatch, tmp_path, capsys,
                                    tail_n=round(onair.P4_PTT_TAIL_S * FS), latency_n=1776)
    assert failure is None
    release, audio_end = sleeps[-1]
    assert release - audio_end == pytest.approx((1776 + 720) / FS, abs=1e-9)
    # The hold is the plan, not an overrun of the audio.
    assert event['outcome'] == 'sent'


def test_without_the_p4_tail_ptt_drops_at_the_dac(monkeypatch, tmp_path, capsys):
    sleeps = []
    original = onair._LiveInput._key

    def key(self, b, **kw):
        sleep = self._sleep_until
        self._sleep_until = lambda t: (sleeps.append((t, self._tx_end_time)), sleep(t))[1]
        try:
            return original(self, b, **kw)
        finally:
            self._sleep_until = sleep

    monkeypatch.setattr(onair._LiveInput, '_key', key)
    event, _, failure = released(monkeypatch, tmp_path, capsys, tail_n=0)
    assert failure is None
    release, audio_end = sleeps[-1]
    assert release == audio_end
    assert event['outcome'] == 'sent'


def test_the_p4_link_scope_sets_the_tail_and_restores_it():
    class Live:
        tx_latency_n = 336

    class Tx:
        p4_link_options = None

    seen = []

    @onair._p4_answer_timing_scope
    def run(tx, live, raster):
        seen.append(live.ptt_tail_n)

    live = Live()
    run(Tx(), live, None)
    assert seen == [round(.015 * FS)]
    assert live.ptt_tail_n == 0
