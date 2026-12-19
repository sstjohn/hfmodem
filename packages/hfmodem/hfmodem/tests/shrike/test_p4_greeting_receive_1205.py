# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Recover the actual SL8 source; retain CRC, status and work-budget gates."""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.core import wav
from hfmodem.shrike import p4short, p4shortlevels as levels
from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
from hfmodem.tests.evidence import OPERATOR_DATA, require_input, require_one_input
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import tape
from hfmodem.tests.shrike.test_p4_greeting_resegment_1010 import recording, receive, stream
from hfmodem.shrike.p4observation import Kind

FS = 48000
FULL = (b'115 daily minutes remaining with WS8EOC (EN72QQ)\r'
        b'[WL2K-5.0-B2FWIHJM$]\r;PQ: 21938386\rCMS via WS8EOC >\r').ljust(128, b'\x1e')


@lru_cache(None)
def audio(tag, witness=False):
    import json
    cap = require_one_input(OPERATOR_DATA/'captures', '*'+tag+'*')
    if not witness:
        return tape(cap)
    meta = json.loads(require_input(cap/'witness/receive.json').read_text())
    segment = next(iter(meta['segment_artifacts'].values()))
    return wav.read(require_input((cap/'witness'/segment['wav']).resolve()), FS)


def test_missing_private_capture_skips_before_reading(monkeypatch, tmp_path):
    monkeypatch.setitem(globals(), 'OPERATOR_DATA', tmp_path)
    with pytest.raises(pytest.skip.Exception, match='unavailable recording input'):
        audio.__wrapped__('missing')


def test_ambiguous_private_capture_remains_an_error(monkeypatch, tmp_path):
    monkeypatch.setitem(globals(), 'OPERATOR_DATA', tmp_path)
    for name in ('one-duplicate', 'two-duplicate'):
        (tmp_path/'captures'/name).mkdir(parents=True)
    with pytest.raises(ValueError, match='too many values to unpack'):
        audio.__wrapped__('duplicate')


def reader(onset, cfo):
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.enable_hold()
    rx.peer_onset = onset
    rx.clock = Clock(Expect.PACKET, onset, .330, 1.25, cfo)
    return rx


def read(rx, samples, onset):
    lo = onset-96000
    return rx._normal(samples[lo:onset+96000], lo)


@pytest.mark.parametrize('onset,limit,expected_at', [(588366, 684366, 588536),
                                                    (588473, 627353, 588533)])
def test_local_missed_sl8_matches_independent_witness_and_delivers_full_source(monkeypatch, onset, limit, expected_at):
    samples = audio('26d85339')[:limit]
    original = levels.FadingShortDecode
    monkeypatch.setattr(levels, 'FadingShortDecode', lambda primary, *args: primary)
    baseline = read(reader(onset, 19.168306766972268), samples, onset)
    assert baseline is not None and baseline.frame is None
    monkeypatch.setattr(levels, 'FadingShortDecode', original)
    rx = reader(onset, 19.168306766972268)
    recovered = read(rx, samples, onset)
    assert recovered.stream_sample == expected_at
    assert recovered.form == 'normal-short/SL8'
    assert recovered.frame.status.byte == 1 and recovered.frame.data == FULL
    assert len(recovered.frame.data) == 128
    assert any(e['event'] == 'normal-equalizer-retry' for e in rx.hold.events)
    witness = read(reader(702960, 19.1683), audio('26d85339', True), 702960)
    assert witness.frame is not None and witness.frame.data == FULL
    assert witness.frame.status.byte == recovered.frame.status.byte
    # Source coverage survives the actual shorter c1 retry, without duplication.
    m, events = recording()
    receive(m, Kind.BODY, 528473/FS, 0, b'RMS Trimode 1.4.4.0\r\nW9SSJ has ')
    answer = receive(m, Kind.NORMAL, recovered.stream_sample/FS, 1, recovered.frame.data)
    assert answer.word == 'V27'
    retry = read(reader(648446, 19.06830676697227), audio('26d85339'), 648446)
    assert retry.frame.data == FULL[:40]
    # Row 33: the shorter SL5 field has different bytes from the
    # preceding SL8 field, so the same counter needs a new taking word.
    assert receive(m, Kind.NORMAL, retry.stream_sample/FS, 1, retry.frame.data).word == 'X27'
    assert stream(events) == b'RMS Trimode 1.4.4.0\r\nW9SSJ has '+FULL.rstrip(b'\x1e')


def test_ve3kpg_remains_exact_partial_source_without_invented_suffix():
    obs = read(reader(1308485, -7.253237929908614), audio('0de921a0'), 1308485)
    assert obs.frame.status.byte == 1
    assert obs.frame.data == b'117 daily minutes remaining with VE3KPG '
    assert obs.stream_sample == 1308672 and len(obs.frame.data) == 40


@lru_cache(None)
def retry_work():
    onset = 588366
    rx = reader(onset, 19.168306766972268)
    read(rx, audio('26d85339'), onset)
    z, origin, nominal = rx._normal_baseband
    _, start, cfo = p4short.place_short(z, nominal, rx.clock.cfo_hz, acquisition=True)
    return z, start, cfo


def decoder(clock, status_ok=lambda *a, **k: True):
    primary = levels.ShortDecode([], costs={i: [] for i in (1, 2, 3)}, events=[],
                                 at=588536, status_ok=status_ok, now=lambda: clock[0])
    return levels.FadingShortDecode(primary, *retry_work())


def test_equalizer_and_iterations_defer_without_discarding_or_publishing_late(monkeypatch):
    clock = [0.]
    work = decoder(clock)
    original = p4short.fading_symbols
    def slow(*args, **kwargs):
        result = original(*args, **kwargs)
        clock[0] += .020
        return result
    monkeypatch.setattr(p4short, 'fading_symbols', slow)
    assert work.decode(.005) is None and work.work is not None  # reserve admission
    assert work.decode(.015) is None and work.work is None     # crossed deadline
    assert not work.done and work.retry is not None
    frame = work.decode(.5)
    assert frame is not None and frame.data == FULL
    assert len([e for e in work.primary.events if e['event'] == 'normal-equalizer-retry']) == 1


def test_retry_never_publishes_when_status_is_rejected():
    work = decoder([0.], lambda *a, **k: False)
    assert work.decode() is None and work.done


def test_primary_success_and_ambiguity_do_not_invoke_another_equalizer(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('primary result must not enter fallback')
    monkeypatch.setattr(p4short, 'fading_symbols', forbidden)
    for valid in (True, False):
        frame = object() if valid else None
        primary = SimpleNamespace(now=lambda: 0., decode=lambda deadline: frame,
                                  width=3, done=True, crc_valid={1, 2})
        work = levels.FadingShortDecode(primary, None, 0, 0.)
        assert work.decode() is frame and work.done and work.work is None


def test_silent_input_has_no_equalizer_evidence():
    assert p4short.fading_symbols(np.zeros(30000, complex),
                                 first_training_start=2548, frequency_offset=0.) is None
