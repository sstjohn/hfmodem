# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One reader names every control frame of a link, whatever the link expects."""
import numpy as np
import pytest

from hfmodem.kestrel.host.staged_runtime import StagedHostRuntime
from hfmodem.kestrel.rx.bw500_features import FeatureTrack
from hfmodem.kestrel.rx.control_track import ControlTrack
from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M
from hfmodem.kestrel.vara.vara_reader import LinkReader, TABLE
from .two_stations import FS, exchange

CALLER, CALLED = 'W9SSJ', 'W1AW'
WIDTHS = ['500', '2300', '2750']


def kinds(bw):
    held = {(k.seed_off, k.preadv, k.n_payload): k for k in vars(F).values() if isinstance(k, F.BurstKind)}
    held |= {(k.seed_off, k.preadv, k.n_payload): k for k in A._CALLER_QUERY_ANSWERS.values()}
    request = {'500': F.CR500, '2300': F.CR, '2750': F.CR2750}[bw]
    return [F.for_bw(k, bw) for _, k in sorted(held.items())
            if not k.name.endswith('-retry') and (k.seed_off not in (50, 57, 58) or k is request)
            and (k.seed_off != 579 or bw == '2750')]


def hear(x, bw, calls=(CALLER, CALLED), *, offset=0, block=1024):
    front, reader = FeatureTrack(stage='front'), LinkReader(calls, bw, delay=ControlTrack.FIR_DELAY)
    reader.offset = offset
    out = []
    for at in range(0, len(x), block):
        front.feed(x[at:at + block])
        out += reader.feed(front.last_low)
    return out


def tape(bursts, rng, noise=0.003):
    """``bursts`` a second apart in band noise, 25 dB over it in their own bins."""
    x = rng.normal(size=(2 + 2 * len(bursts)) * FS) * noise
    for i, pcm in enumerate(bursts):
        x[(1 + 2 * i) * FS:(1 + 2 * i) * FS + len(pcm)] += pcm * 0.2
    return x


@pytest.mark.parametrize('bw', WIDTHS)
def test_every_single_tone_frame_of_both_ends_is_named_once_and_exact(bw):
    held = kinds(bw)
    key = lambda k: CALLED if k.keyed_by == 'called' else CALLER
    got = hear(tape([M.synth_burst(key(k), k) for k in held], np.random.default_rng(1)), bw)
    assert [(h.seed_off, h.position, h.of, h.call) for h in got] == [
        (k.seed_off, k.preadv, k.n_payload, key(k)) for k in held]
    assert all(h.exact and h.shape == 'tone' and h.slot_hz == 0 for h in got)
    assert all(k.name in h.name.split('/') for h, k in zip(got, held))
    assert [round(h.start / FS) for h in got] == [1 + 2 * i for i in range(len(held))]


@pytest.mark.parametrize('bw', WIDTHS)
def test_every_two_tone_frame_is_named_with_its_length(bw):
    frames = {'continue-8': F.over_continue(CALLED, bw), 'nak-8': F.nak(CALLED, bw),
              'over-poll-8': F.over_poll(CALLED, bw),
              'control-ack-11': F.control_bursts(CALLER, bw, 0), 'control-poll-11': F.control_bursts(CALLER, bw, 1),
              'turn-grant-11': (F.caller_turn_grant(CALLED, bw), F.turn_grant(CALLED, bw))}
    for end, role in enumerate(('caller', 'answerer')):
        got = hear(tape([M.synth_tone_pairs(pairs[end]) for pairs in frames.values()],
                        np.random.default_rng(2)), bw)
        assert [(h.name, h.role) for h in got] == [(name, role) for name in frames]
        assert all(h.whole and h.hits >= 12 and h.shape == 'pair' for h in got)


@pytest.mark.parametrize('bw', WIDTHS)
def test_noise_and_another_link_name_nothing(bw):
    rng = np.random.default_rng(3)
    assert hear(rng.normal(size=60 * FS) * 0.05, bw) == []
    theirs = [M.synth_burst('K1ABC' if k.keyed_by == 'called' else 'VE7XYZ', k) for k in kinds(bw)]
    theirs += [M.synth_tone_pairs(p) for f in range(3) for p in F.control_bursts('VE7XYZ', bw, f)]
    assert hear(tape(theirs, rng), bw) == []


def test_a_station_off_our_grid_is_read_at_its_offset():
    kind = F.for_bw(F.SESSION_TURN_IDLE_RESPONDER, '500')
    tones = [t + 2 for t in F.handshake_tones(CALLER, kind)]
    x = tape([M.synth_tones(tones)], np.random.default_rng(4))
    assert hear(x, '500') == []
    got, = hear(x, '500', offset=2)
    assert kind.name in got.name and got.exact


def test_a_frame_a_slot_away_is_named_with_its_slot():
    kind = F.for_bw(F.SESSION_TURN_IDLE_RESPONDER, '500')
    tones = [t + 32 for t in F.handshake_tones(CALLER, kind)]
    got, = hear(tape([M.synth_tones(tones)], np.random.default_rng(5)), '500')
    assert kind.name in got.name and got.slot_hz == 750


def test_a_frame_our_keying_cuts_into_is_named_on_what_arrived():
    kind = F.for_bw(F.SESSION_TURN_IDLE_RESPONDER, '500')
    x = tape([M.synth_burst(CALLER, kind)], np.random.default_rng(6))
    front, reader = FeatureTrack(stage='front'), LinkReader((CALLER, CALLED), '500')
    out = []
    for at in range(0, FS + 30 * M.HOP, 1024):
        front.feed(x[at:at + 1024])
        out += reader.feed(front.last_low)
    assert out == []
    got, = reader.cut()
    assert kind.name in got.name and not got.exact and got.hits >= 26
    assert reader.cut() == []


def test_a_weak_frame_is_named_with_the_tones_that_stood():
    kind = F.for_bw(F.SESSION_TURN_IDLE_RESPONDER, '500')
    x = tape([M.synth_burst(CALLER, kind) * 0.02], np.random.default_rng(7))
    got, = hear(x, '500')
    assert kind.name in got.name and got.db < 14 and got.hits >= 28


def contact(bw, monkeypatch=None, deaf=False):
    if deaf:
        monkeypatch.setattr(A.VaraStationHandshake, '_reader_for_link', lambda self: None)
    rng = np.random.default_rng(1)
    ends = [StagedHostRuntime(mycall=c, bandwidth=bw, chat=bw == '500') for c in (CALLER, CALLED)]
    heard, keyed, sent = [[], []], [], []

    def observe(i, ack):
        heard[i] += [str(args[0]) for _, name, args, _ in ack.callbacks
                     if name == 'log' and str(args[0]).startswith('heard ')]
        keyed.extend((i, tx.start_sample, tx.end_sample) for tx in ack.transmissions)

    def commands(host, at, got):
        if not sent and all(end.modem.connected for end in ends):
            sent.append(at)
            host(1, at, 'send', b'hello there how are you\r')
        return False

    got = exchange(ends, rng, commands, seconds=32, observe=observe)
    return heard, keyed, got


@pytest.mark.parametrize('bw', WIDTHS)
def test_a_link_logs_each_frame_of_the_other_station_and_keys_what_it_did(bw, monkeypatch):
    heard, keyed, got = contact(bw)
    assert bytes(got[0]) == b'hello there how are you\r'
    caller, answerer = (' | '.join(h) for h in heard)
    assert 'connect-response' in caller and 'control-ack-11 (1080/0)' in caller
    assert 'session-idle-response (288/1241)' in caller
    assert 'control-poll-11 (852/1)' in answerer
    assert ('session-turn-release (61/391)' if bw == '500' else '(1551/') in answerer
    # Nothing of the station's own.
    assert '(852/' not in caller and '(1080/' not in answerer and '(288/' not in answerer
    assert contact(bw, monkeypatch, deaf=True)[1] == keyed


def test_table_names_the_forms_the_link_derives():
    assert 'session-caller-query-answer-5' in TABLE[60, 311, 31]
    assert F.SESSION_DATA_NAK_CALLER_QUERY.name in TABLE[60, 63, 31]


def logged(ends, rng, commands, *, seconds, channel=None):
    logs, keyed = [[], []], [[], []]

    def observe(i, ack):
        logs[i] += [(at / FS, str(args[0])) for at, name, args, _ in ack.callbacks if name == 'log']
        keyed[i] += [(tx.start_sample / FS, tx.end_sample / FS) for tx in ack.transmissions]

    exchange(ends, rng, commands, seconds=seconds, channel=channel, observe=observe)
    return logs, keyed


def test_a_station_that_keys_behind_our_close_is_still_named():
    """Our disconnect request never reaches the other station, which polls
    again. The link is closed and nothing is keyed at it; the poll is logged."""
    ends = [StagedHostRuntime(mycall=c, bandwidth='500', chat=True) for c in (CALLER, CALLED)]
    mark = {}

    def channel(i, tx, pcm):
        return np.zeros_like(pcm) if i == 0 and 'closing' in mark else pcm

    def commands(host, at, got):
        if all(end.modem.connected for end in ends):
            mark.setdefault('up', at)
        if 'closing' not in mark and at > mark.get('up', at) + 6 * FS:
            mark['closing'] = at
            host(0, at, 'disconnect')
        return False

    (ours, _), (keyed, _) = logged(ends, np.random.default_rng(1), commands, seconds=34, channel=channel)
    closed = next(at for at, line in ours if 'session closed' in line)
    behind = [at for at, line in ours if line.startswith('heard ') and line.endswith('behind the close')]
    assert behind and closed < behind[0] < closed + A._CLOSE_READ_S
    assert not [start for start, _ in keyed if start > closed]
