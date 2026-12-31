# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The slot watch over several modes at once, over a PACTOR-1 plan, and over wide slots."""
import base64
from collections import deque
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from dataclasses import replace

import numpy as np
import pytest
from scipy.signal import butter, firwin, oaconvolve, resample_poly, sosfilt

from hfmodem.besra import crc
from hfmodem.besra.frame.frame import FRAMES
from hfmodem.besra.phy.modulator import render_frame
from hfmodem.contact import slots as S, vchat as v
from hfmodem.contact.chat_channels import Channel, Channels, pchat_channel, vara_channel
from hfmodem.contact.slot_readers import Found
from hfmodem.kestrel.rx.cq import CQResult
from hfmodem.kestrel.tx.beacon import synth_beacon
from hfmodem.kestrel.tx.cq import synth_cq
from hfmodem.station.listener_chat import hand_slots, plan, show_slots
from hfmodem.shrike import pactor1, unproto
from hfmodem.shrike.pchat_unproto import envelope
from hfmodem.tests.besra.burst_link import burst_link
from hfmodem.tests.contact.test_slots import CF, receiver_noise, recording, said, states
from hfmodem.tests.contact.test_vchat import Desk

CF20 = v.CALLING_HZ[20]
TYPES = {frame.name: kind for kind, frame in FRAMES.items()}
#: A plan no station uses: 500 Hz slots that carry PACTOR-1 alone.
P1_PLAN = Channel('p1-slots', 'pactor', 40, CF, CF, 'pchat', slots=vara_channel(40).slots,
                  slot_width_hz=500, spacing_hz=750, slot_modes=('pactor',))


def ardop(name, payload=b'', session=0xFF, **meta):
    return resample_poly(render_frame(TYPES[name], payload, session, **meta).astype(float), S.FS // 12000, 1)


def on_air(seconds, *bursts):
    """Receiver noise with `(seconds, audio Hz, burst)` in it."""
    x = receiver_noise(seconds)
    for at, hz, burst in bursts:
        moved = S.shift_burst(burst / np.max(np.abs(burst)), hz - S.CENTRE_HZ)
        x[int(at * S.FS):int(at * S.FS) + len(moved)] += .2 * moved
    return x


def watch(x, plan=CF, **monitor):
    m = S.SlotMonitor(CF, plan, mycall='W9SSJ', **monitor)
    return m, [record for i in range(0, len(x), 4800) for record in m.feed(x[i:i + 4800])]


def heard(found):
    return [(kind, slot, item.mode or 'vara', item.frame or 'broadcast',
             item.entry.call if item.entry else item.message.source) if kind == 'heard' else
            (kind, slot, getattr(item, 'call', None) or item.text)
            for kind, slot, item in found if kind in ('heard', 'cq', 'beacon', 'broadcast')]


def test_vara_and_ardop_are_read_in_every_slot_at_once():
    session = crc.session_id('K1ABC', 'W1AW')
    text = '4FSK.500.100'
    m, found = watch(on_air(
        60,
        (5, 750, synth_cq('W5EI-2', 500)),
        (5, 2250, ardop('ConReq500M', caller='K1ABC', target='W1AW')),
        (5.5, 1500, ardop('IDFrame', caller='N0XYZ', grid='EN34')),
        (8, 2250, ardop('ConAck500', session=session, timing=20)),
        (11, 2250, ardop(text + '.E', b'de K1ABC <R-05>', session)),
        (12, 750, ardop(text + '.E', b'20VEN63bbN9ABC')),
        (15, 2250, ardop('DATAACK', session=session)),
        (18, 2250, ardop(text + '.O', b'good morning', session)),
        (24, 2250, ardop(text + '.O', b'good morning', session)),
        (20, 750, synth_beacon('20VEN63bbK7QB')),
        (31, 750, ardop(text + '.E', envelope(3, 'N9ABC', 'ALL', base64.b64encode(b'hello').decode()))),
        (36, 2250, ardop('DISC', session=session))))
    assert heard(found) == [('heard', None, 'ardop', 'id', 'N0XYZ'), ('cq', 1, 'W5EI-2'), ('heard', 1, 'ardop', 'beacon', 'N9ABC'),
                            ('beacon', 1, '20VEN63bbK7QB'), ('heard', 1, 'ardop', 'broadcast', 'N9ABC')]
    lines = [line for line in said(found, 11) if line.kind != 'coverage']
    assert {line.mode for line in lines} == {'ardop'}
    assert [(line.text, line.station) for line in lines if line.kind != 'level'] == [
        ('connect request: K1ABC calling W1AW', ''), ('link up: K1ABC calling W1AW', ''),
        ('de K1ABC <R-05>', 'K1ABC'), ('good morning', ''), ('closing', '')]
    assert [line.text for line in said(found, None)] == ['ID N0XYZ']
    busy = next(a for a in states(found, 11) if a.state == 'busy')
    assert (busy.state, busy.mode, busy.caller, busy.called) == ('busy', 'ardop', 'K1ABC', 'W1AW')
    assert v.slot_line(busy).startswith('slot 11 busy: ARDOP K1ABC ↔ W1AW')
    assert not any(a.state == 'busy' for slot in (1, None) for a in states(found, slot))


@pytest.mark.parametrize('begins', ['offer', 1])
def test_a_burst_link_in_a_slot_is_read_from_its_call_or_from_the_middle(begins):
    audio, marks = burst_link(noise=0)
    audio = resample_poly(audio[marks[begins]:].astype(float), S.FS // 12000, 1)
    m, found = watch(on_air(len(audio) // S.FS + 10, (5, 2250, audio)))
    lines = [line for line in said(found, 11) if line.kind != 'coverage']
    assert {line.mode for line in lines} == {'ardop'}
    text = [line.text for line in lines if line.kind == 'text']
    stages = [line.text for line in lines if line.kind == 'stage']
    if begins == 'offer':
        assert text == ['good evening', 'hello, 73', 'and to you', 'see you']
        assert stages == ['connect request: W9SSJ calling K7ABC', 'link up: W9SSJ calling K7ABC', 'closing']
    else:
        assert text == ['hello, 73', 'and to you', 'see you']
        assert stages == ['link heard in Burst', 'closing']
    assert not any(a.state == 'busy' for slot in (1, None) for a in states(found, slot))


def test_a_pactor_1_plan_is_watched_with_the_pactor_1_reader():
    beacon = unproto.signal(envelope(1, 'N9ABC', '1B', 'EN63bb'))
    link = [(6 + 1.25 * n, 2250, pactor1.packet_signal(f'line {n}\r'.encode(), packet_count=n % 4,
                                                       lead_s=0, tail_s=0))
            for n in range(6)]
    m, found = watch(on_air(40, (5, 750, beacon), (20, 1500, pactor1.connect_signal('W1AW')), *link), P1_PLAN)
    assert not any(ch.vara for ch in m._channels)
    assert heard(found) == [('heard', 1, 'pactor', 'beacon', 'N9ABC')]
    assert 'connect request: ? calling W1AW' in [line.text for line in said(found, None)]
    text = [line.text for line in said(found, 11) if line.kind == 'text']
    assert text[-1] == 'line 5' and {line.mode for line in said(found, 11)} == {'pactor'}
    assert next(a for a in states(found, 11) if a.state == 'busy').mode == 'pactor'
    assert not any(a.state == 'busy' for a in states(found, 1))


def test_the_passband_decides_how_many_slots_are_watched():
    assert [slot for slot, _ in S.channels(CF, P1_PLAN)] == [1, None, 11]
    plan = pchat_channel(40)
    wide = S.SlotMonitor(plan.calling_hz, plan)
    assert [(a.slot, a.audio_hz, a.home) for a in wide.table()] == [(None, 1500, True)]
    # The tuned slot is watched through a filter that cuts into it.
    narrow = S.SlotMonitor(CF, CF, passband=(1300, 1700))
    assert [(a.slot, a.home) for a in narrow.table()] == [(None, True)]


def test_follow_all_on_wide_slots_says_only_the_tuned_one_fits():
    desk = Desk()
    plan = replace(pchat_channel(20), dial_hz=CF20, calling_hz=CF20)
    table = S.SlotMonitor(CF20, plan).table()

    class Watch:
        def table(self):
            return table, 0.

        def poll(self):
            return []
    desk.session.slots = Watch()
    desk.said.clear()
    desk.session.command('/follow all')
    assert desk.said == ["only the tuned slot fits the receiver's passband; following CF, 14105.000 kHz"]
    assert desk.session.following == 'all'


def test_an_entry_in_another_mode_is_listed_with_its_slot_dial():
    _, found = watch(on_air(20, (5, 750, ardop('4FSK.500.100.E', b'20VEN63bbN9ABC'))))
    desk = Desk()

    class Watch:
        def table(self):
            return [], 0.

        def poll(self):
            return [record for record in found if record[0] == 'heard']
    desk.session.slots = Watch()
    desk.session._slots_tick()
    entry, = desk.session.heard
    assert (entry.call, entry.slot, entry.observation.protocol, entry.observation.dial_hz) == \
        ('N9ABC', 1, 'ardop', CF20 - 750)
    assert any('N9ABC' in line and 'ARDOP beacon 14104.250 kHz' in line and 'slot 1' in line for line in desk.said)


def test_the_saved_plan_names_its_slot_modes(tmp_path):
    assert vara_channel(40).slot_modes == ('vara', 'ardop')
    store = Channels(tmp_path / 'channels.json')
    store.save(P1_PLAN)
    assert Channels(tmp_path / 'channels.json').entries['p1-slots'] == P1_PLAN
    with pytest.raises(ValueError, match='slot mode'):
        Channel('x', 'vara', 40, CF, CF, 'vchat', slot_modes=('morse',))


class Watch:
    """What a session asks of a SlotWatch, with `found` to hand it."""

    def __init__(self, *found):
        self.found, self.moves = list(found), []

    def table(self):
        return [], 0.

    def poll(self):
        found, self.found = self.found, []
        return found

    def heard(self, call, slot=None):
        pass

    def engaged(self):
        return False

    def retune(self, *to):
        self.moves.append(to)


def cq(mode, call):
    entry = v.Heard.parse(0, f'CQFRAME {call} 500', None, 0.)
    return Found('heard', mode=mode, entry=entry, frame='cq', check='application check valid', evidence='')


def answered(tmp_path, channel, mode, slot, width):
    """The dial `/answer 1` tunes to for a CQ the watch heard in `slot`."""
    from hfmodem.contact.wire_profile import ArdopWireProfile, PchatWireProfile
    desk = Desk(mailbox=tmp_path)
    flow = desk.flow
    flow.client.bandwidth = width
    flow.wire_profile = {'ardop': ArdopWireProfile, 'pactor': PchatWireProfile}[mode]()
    flow.band, flow.dial, flow._channel = channel.band, channel.calling_hz, plan(channel, mode)
    link = desk.session.link
    link.profile, link.channel = flow.wire_profile, flow.channel_plan
    desk.session.slots = Watch(('heard', slot, cq(mode, 'N9ABC')))
    desk.session._slots_tick()
    desk.session.answer(1)
    desk.tick()
    return desk


@pytest.mark.parametrize('mode', ['ardop', 'pactor'])
@pytest.mark.parametrize('width', [500, 2000])
def test_an_answer_goes_to_the_dial_the_cq_was_heard_on(tmp_path, mode, width, monkeypatch):
    monkeypatch.setattr(v.Client, 'set_bandwidth', lambda self, bw: None)
    channel = replace(P1_PLAN, slot_modes=('pactor', 'ardop'))
    desk = answered(tmp_path, channel, mode, 1, width)
    assert desk.tunes == [CF - 750]
    assert not any('unverified' in line for line in desk.said)


@pytest.mark.parametrize('mode', ['vara', 'ardop', 'pactor'])
def test_a_plans_own_slot_dials_reach_the_watch_whichever_mode_shows_it(mode):
    close = Channel('close', 'vara', 40, CF, CF, 'vchat', slots=((1, CF - 600), (11, CF + 600)),
                    slot_modes=('vara', 'ardop', 'pactor'))
    assert plan(close, mode).slot_dials == close.slots
    assert [slot for slot, _ in S.channels(CF, plan(close, mode))] == [1, None, 11]


def test_a_handed_over_watch_goes_on_and_a_cq_keeps_the_mode_it_was_heard_in(tmp_path):
    from hfmodem.contact.wire_profile import ArdopWireProfile
    vara, ardop = Desk(mailbox=tmp_path / 'vara').session, Desk(mailbox=tmp_path / 'ardop').session
    ardop.flow.wire_profile = ArdopWireProfile()
    ardop.link.profile = ardop.flow.wire_profile
    shared = ardop.heard = vara.heard
    records = []
    ardop.emit = lambda kind, **record: records.append((kind, record))
    slots = Watch()
    show_slots(slots, [vara, ardop])
    assert vara.slots is slots and ardop.slots is None
    vara.command('/follow all')
    hand_slots(slots, vara, [ardop])
    assert ardop.slots is slots and vara.slots is None and ardop.following == 'all'
    ardop.receiving = lambda: {'ardop'}
    slots.found = [('cq', 1, CQResult(b'', 'K7QB', 500, sn=-3.))]
    ardop._slots_tick()
    obs = shared[0].observation
    assert (obs.protocol, obs.profile, obs.dial_hz) == ('vara', 'vchat', CF20 - 750)
    assert next(record for kind, record in records if kind == 'heard')['mode'] == 'VARAC'
    # VARA is back: the entry is its own to answer, and ARDOP keeps the watch.
    show_slots(slots, [ardop, vara])
    assert ardop.slots is slots and vara.slots is None
    vara.client.bridge = None
    assert vara.check_answer(1) is shared[0]


@pytest.mark.parametrize('receiving, listed', [(None, ['N9ABC']), (lambda: {'vara', 'ardop'}, [])])
def test_an_ardop_beacon_on_our_own_channel_is_listed_once(receiving, listed):
    _, found = watch(on_air(20, (5, 1500, ardop('4FSK.500.100.E', b'20VEN63bbN9ABC'))))
    desk = Desk()
    desk.session.receiving = receiving
    desk.session.slots = Watch(*[record for record in found if record[0] == 'heard'])
    desk.session._slots_tick()
    assert [entry.call for entry in desk.session.heard] == listed


def test_ardop_text_on_a_busy_link_shows_as_each_frame_is_read():
    session = crc.session_id('K1ABC', 'W1AW')
    bursts, at = [], 3.
    for n in range(8):
        burst = ardop(f'4FSK.500.100.{"EO"[n % 2]}', f'line {n}'.encode(), session)
        bursts.append((at, 1500, burst))
        at += len(burst) / S.FS + .3
    _, found = watch(on_air(int(at) + 8, *bursts))
    shown = {line.text: line.at for line in said(found, None) if line.kind == 'text'}
    assert list(shown) == [f'line {n}' for n in range(8)]
    late = [shown[f'line {n}'] - (start + len(burst) / S.FS) for n, (start, _, burst) in enumerate(bursts)]
    assert max(late) < 5


def measured(x):
    """The slots a monitor watched while it heard `x`, and each passband it reported, with no decoder running."""
    m = S.SlotMonitor(CF, replace(S.Plan.of(CF), modes=()))
    slots, said = set(), []
    for i in range(0, len(x), 4800):
        said += [record[2] for record in m.feed(x[i:i + 4800]) if record[0] == 'passband']
        slots.add(tuple(a.slot for a in m.table()))
    return slots, said


def wide_signal(seconds, low, high, level):
    rng = np.random.default_rng(4)
    return sosfilt(butter(8, (low, high), 'bandpass', fs=S.FS, output='sos'), rng.normal(0, level, seconds * S.FS))


@pytest.mark.parametrize('low, high', [(1250, 1750), (1300, 2950), (100, 1800), (2550, 2950)])
@pytest.mark.parametrize('level', [.2, 1.])
def test_a_signal_of_any_width_and_length_does_not_narrow_the_watch(low, high, level):
    slots, said = measured(receiver_noise(400) + wide_signal(400, low, high, level))
    assert all({1, None, 11} <= set(held) for held in slots)
    assert all(one.passband.edges[6][1] > 2900 for one in said)


@pytest.mark.parametrize('level', [.02, .2])
def test_a_signal_over_received_noise_does_not_narrow_the_watch(level):
    x = recording('noise-width3000')
    slots, _ = measured(x + wide_signal(len(x) // S.FS, 1300, 2700, level * np.std(x) / .05))
    assert all({1, None, 11} <= set(held) for held in slots)


@pytest.mark.parametrize('floor_db', [-15, -40, None])
@pytest.mark.parametrize('low, high, watched', [(300, 1800, (1, None)), (1250, 1750, (None,))])
def test_a_filter_narrowed_by_hand_narrows_the_watch_at_the_next_measurement(low, high, watched, floor_db):
    x = receiver_noise(S.MEASURE_S)
    narrowed = oaconvolve(x, firwin(2001, (low, high), pass_zero=False, fs=S.FS), mode='same')
    if floor_db is not None:
        level = np.std(x) * np.sqrt(S.FS / 2 / 2850) * 10 ** (floor_db / 20)
        narrowed += np.random.default_rng(6).normal(0, level, len(x))
    slots, said = measured(narrowed)
    assert [one.slots for one in said] == [watched]


def test_the_watch_process_ends_when_its_parent_is_killed(tmp_path):
    script = tmp_path / 'parent.py'
    script.write_text('import time\nfrom hfmodem.contact.slots import SlotWatch\n'
                      "if __name__ == '__main__':\n"
                      '    watch = SlotWatch(14105000, 14105000)\n'
                      '    while not watch.table()[1]:\n'
                      '        watch.put(__import__("numpy").zeros(24000, "f4")); time.sleep(.2)\n'
                      '    print(watch._process.pid, flush=True)\n    time.sleep(120)\n')
    parent = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True,
                              cwd=Path(S.__file__).parents[2])
    child = int(parent.stdout.readline())
    os.kill(child, 0)
    parent.kill()
    parent.wait()
    end = time.monotonic() + 10
    try:
        while time.monotonic() < end:
            os.kill(child, 0)
            time.sleep(.1)
        os.kill(child, signal.SIGKILL)
        pytest.fail('the watch outlived its parent')
    except ProcessLookupError:
        pass


def test_shed_slots_come_back_one_by_one_once_there_is_room(monkeypatch):
    clock, each = [0.], [.1]
    monkeypatch.setattr(S, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(S, '_lower_priority', lambda increment: None)

    def feed(self, samples):
        clock[0] += each[0] * (len(self._channels) - len(self._shed)) * len(samples) / S.FS
        self.samples += len(samples)
        return []
    monkeypatch.setattr(S.SlotMonitor, 'feed', feed)
    items = [np.zeros(S.BLOCK, np.float32)] * 840 + [None]

    def get():
        each[0] = {801: .5, 401: .22}.get(len(items), each[0])
        return items.pop(0)
    out = []
    S._watch(SimpleNamespace(get=get), SimpleNamespace(put=out.append), CF, CF, {})
    notes = [(r[1], r[2].text, r[2].at) for _, r in out if r[0] == 'qso']
    assert [note[:2] for note in notes] == [(11, S.SHED), (1, S.SHED), (1, S.RESUMED), (11, S.RESUMED)]
    assert notes[2][2] > 200 and notes[3][2] - notes[2][2] >= S.BALANCE_S


def test_an_answer_leaves_the_followed_dial_for_the_calling_frequency():
    desk = Desk()
    desk.session.slots = Watch()
    desk.hear('CQFRAME K7QB 500')
    desk.do('/follow 14108')
    assert desk.tunes[-1] == 14_108_000
    desk.session.answer(1)
    desk.tick()
    assert desk.tunes[-1] == CF20 and desk.sent[-1].startswith('CONNECT')
    assert any('answering K7QB on the calling frequency' in line for line in desk.said)


def test_an_answer_returns_to_the_followed_dial_a_plain_cq_was_heard_on():
    desk = Desk()
    desk.session.slots = Watch()
    desk.do('/follow 14108')
    desk.hear('CQFRAME K7QB 500')
    desk.do('/follow cf')
    assert desk.tunes[-1] == CF20
    desk.session.answer(1)
    desk.tick()
    assert desk.tunes[-1] == 14_108_000


def test_a_cq_naming_a_slot_outside_the_plan_is_listed_and_says_so(tmp_path):
    close = Channel('close', 'vara', 20, CF20, CF20, 'vchat', slots=((1, CF20 - 750), (11, CF20 + 750)),
                    slot_modes=('vara', 'ardop'))
    desk = Desk(mailbox=tmp_path)
    desk.flow._channel = desk.session.link.channel = close
    ardop_cq = Found('heard', mode='ardop', entry=v.Heard.parse(0, 'CQFRAME N9ABC-14 500', None, 0.), frame='cq',
                     check='FEC decoded', evidence='')
    desk.session.slots = Watch(('cq', None, CQResult(b'', 'K7QB-14', 500, sn=-3.)), ('heard', 1, ardop_cq))
    desk.flow.dial = CF20 + 750
    desk.tick()
    desk.hear('CQFRAME K4ABC-14 500')
    rows = desk.session.heard
    assert [(row.call, row.slot, row.observation.dial_hz) for row in rows] == [
        ('K7QB', 14, None), ('N9ABC', 14, None), ('K4ABC', 14, None)]
    assert sum('not in this plan' in line for line in desk.said) == 3
    before = list(desk.tunes)
    with pytest.raises(ValueError, match='slot is not in the active channel plan'):
        desk.session.answer(1)
    assert desk.tunes == before


def test_the_watch_reads_nothing_through_a_contact_and_goes_on_after_it():
    watch, engaged = S.SlotWatch.__new__(S.SlotWatch), [False]
    watch.engaged = lambda: engaged[0]
    watch._dropped, watch._gap_pending = 0, False
    watch._in, watch._resting = queue.Queue(), threading.Event()
    watch._commands, watch._command_lock = deque(), threading.Lock()
    block = np.zeros(4800, np.float32)
    watch.put(block)
    engaged[0] = True
    for _ in range(30):
        watch.put(block)
    assert watch._in.qsize() == 1 and watch._resting.is_set()
    engaged[0] = False
    watch.put(block)
    assert not watch._resting.is_set()
    assert [item if isinstance(item, tuple) else len(item) for item in watch._in.queue] == [
        4800, ('rest', 30 * 4800), 4800]


def test_audio_still_queued_when_a_contact_begins_is_not_read(monkeypatch):
    monkeypatch.setattr(S, '_lower_priority', lambda increment: None)
    resting, out = threading.Event(), []
    items = [np.zeros(S.FS, np.float32)] * 4 + [('gap', 5 * S.FS), np.zeros(S.FS, np.float32), None]

    def get():
        if len(items) == 5:
            resting.set()
        elif len(items) == 3:
            resting.clear()
        return items.pop(0)
    S._watch(SimpleNamespace(get=get), SimpleNamespace(put=out.append), CF, CF, {}, resting)
    times = [record[2] for _, record in out if record[0] == 'table']
    assert times == [1., 2., 10.]


@pytest.mark.parametrize('mode', ['ardop', 'pactor'])
@pytest.mark.parametrize('heard_on, tuned', [(14_108_000, 14_108_000), (14_108_000, CF20), (CF20 - 750, CF20 - 750),
                                             (CF20 - 750, CF20), (CF20, 14_108_000), (CF20, CF20)])
def test_a_cq_our_own_receiver_heard_is_answered_on_the_dial_it_was_heard_on(tmp_path, monkeypatch, mode, heard_on, tuned):
    from hfmodem.contact.wire_profile import ArdopWireProfile, PchatWireProfile
    from hfmodem.station.listener import Listener
    monkeypatch.setattr(v.Client, 'set_bandwidth', lambda self, bw: None)
    desk = Desk(mailbox=tmp_path)
    session, flow = desk.session, desk.flow
    here = replace(vara_channel(20), id='shared')
    flow.wire_profile = {'ardop': ArdopWireProfile, 'pactor': PchatWireProfile}[mode]()
    flow._channel = plan(here, mode)
    session.link.profile, session.link.channel = flow.wire_profile, flow.channel_plan
    flow.dial = heard_on
    if mode == 'ardop':
        listener = Listener.__new__(Listener)
        listener.channel, listener.heard = here, session.heard
        listener.clock = desk.host.client.clock
        desk.host.client.bridge = None
        monkeypatch.setattr(Listener, 'dial_hz', heard_on, raising=False)
        assert listener._fec(mode, b'CQFRAME N9ABC 500').observation.dial_hz == heard_on
    else:
        raw = envelope('2', 'N9ABC').hex()
        record = dict(monitor=dict(unproto=True, event='envelope', raw=raw, first_heard=1, last_heard=1, source='ptc'))
        assert session.ingest_monitor(record, channel=here.id, band=20, dial_hz=heard_on).observation.dial_hz == heard_on
    flow.dial = tuned
    session.answer(1)
    desk.tick()
    assert (desk.tunes or [tuned])[-1] == flow.dial == heard_on
    assert flow.state is v.State.CONNECTING


def quiet_then(seconds, *bursts):
    """Noise long enough for every slot to sleep, then `(seconds, audio Hz, burst, dB over the
    noise in 500 Hz)`."""
    x = receiver_noise(seconds)
    for at, hz, burst, level in bursts:
        moved = S.shift_burst(burst, hz - S.CENTRE_HZ)
        power = np.mean(moved[len(moved) // 4:3 * len(moved) // 4] ** 2)
        moved = moved * np.sqrt(.05 ** 2 * 500 / (S.FS / 2) * 10 ** (level / 10) / power)
        x[int(at * S.FS):int(at * S.FS) + len(moved)] += moved
    return x


@pytest.mark.parametrize('vara, fec', [(10, 10), (-4, 2)])
def test_a_sleeping_slot_wakes_in_time_for_a_whole_frame(vara, fec):
    found = watch(quiet_then(110, (72.3, 750, synth_cq('W5EI-2', 500), vara),
                             (87.1, 2250, ardop('4FSK.500.100.E', b'20VEN63bbN9ABC'), fec)))[1]
    assert heard(found) == [('cq', 1, 'W5EI-2'), ('heard', 11, 'ardop', 'beacon', 'N9ABC')]


def test_no_decoder_runs_in_band_noise(monkeypatch):
    m = S.SlotMonitor(CF, CF)
    noise = receiver_noise(90)
    m.feed(noise[:62 * S.FS])
    monkeypatch.setattr(S.SlotMonitor, '_decode', lambda *a: pytest.fail('a decoder ran'))
    m.feed(noise[62 * S.FS:])


def test_a_beacon_repeated_after_a_sleep_is_listed_again():
    beacon = ardop('4FSK.500.100.E', b'20VEN63bbN9ABC')
    found = watch(quiet_then(130, (65, 750, beacon, 10), (71, 750, beacon, 10), (110, 750, beacon, 10)))[1]
    assert heard(found) == [('heard', 1, 'ardop', 'beacon', 'N9ABC')] * 2


def test_the_station_channel_is_read_first_and_the_others_as_the_computer_has_room(monkeypatch):
    clock, each = [0.], [.1]
    monkeypatch.setattr(S, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(S, '_lower_priority', lambda increment: None)

    def feed(self, samples):
        clock[0] += each[0] * self.reading * len(samples) / S.FS
        self.samples += len(samples)
        return []
    monkeypatch.setattr(S.SlotMonitor, 'feed', feed)
    for each[0], reading in ((.1, [{None}, {None, 1}, {None, 1, 11}]), (.4, [{None}])):
        items = [np.zeros(S.BLOCK, np.float32)] * 40 + [None]
        out = []
        S._watch(SimpleNamespace(get=lambda: items.pop(0)), SimpleNamespace(put=out.append), CF, CF, {})
        assert not [r for _, r in out if r[0] == 'qso']
        tables = [{a.slot for a in r[1] if a.read} for _, r in out if r[0] == 'table']
        assert [t for i, t in enumerate(tables) if not i or t != tables[i - 1]] == reading


def test_status_says_which_slots_are_read():
    desk = Desk()
    rows = [S.Activity(1, 750), S.Activity(None, 1500, home=True), S.Activity(11, 2250, read=False)]
    desk.session.slots = Watch()
    desk.session.slots.table = lambda: (rows, 0.)
    desk.do('/status')
    assert 'Slot monitor: reading slot 1, CF for VARA and ARDOP; slot 11 when the computer has room' in desk.said
    desk.session.slots.engaged = lambda: True
    desk.do('/status')
    assert 'Slot monitor: resting during the contact' in desk.said
