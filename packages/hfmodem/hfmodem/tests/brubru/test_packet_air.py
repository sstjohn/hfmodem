# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Two stations at 300 baud, keying a simulated channel in real time."""
import importlib.util
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hfhost.config import ConfigError
from hfmodem.brubru import fsk
from hfmodem.core.audio import Block
from hfmodem.station.link import PacketLink

AIR = Path(__file__).resolve().parents[5] / 'tools/compatibility/pat_rpr_air.py'
if not AIR.exists():
    pytest.skip(f'{AIR} is not in this tree: the simulated medium ships from the repo, '
                'not the package', allow_module_level=True)
BOARD = 'N0BBS-1'


def until(done, timeout):
    end = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < end, 'nothing came'
        time.sleep(.02)


@pytest.fixture
def air():
    spec = importlib.util.spec_from_file_location('packet_air_fixture', AIR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ours, theirs = stations = [module.station(call, PacketLink) for call in ('W9SSJ', 'N0BBS')]
    stop, failed, noise = threading.Event(), [], np.random.default_rng(7)

    def medium():
        at = time.monotonic()
        while not stop.is_set():
            played = [st.audio.play(at) for st in stations]
            for st, (n, _), (_, sound) in zip(stations, played, reversed(played)):
                st.link.lane.push(Block(at, n, (sound + noise.normal(0, .02, len(sound))).astype(np.float32)))
            at += .01
            stop.wait(max(0, at - time.monotonic()))

    def decode():
        while not stop.wait(.01):
            for st in stations:
                st.link.poll()

    def guard(run):
        try:
            run()
        except Exception as error:
            failed.append(error)
            stop.set()
    threads = [threading.Thread(target=guard, args=(run,), daemon=True) for run in (medium, decode)]
    ours.packet.start()
    theirs.server.start()
    for st in stations:
        st.link.start()
    for thread in threads:
        thread.start()
    yield ours, theirs
    ours.packet.stop()
    theirs.server.stop()
    for st in stations:
        st.link.stop()
    stop.set()
    for thread in threads:
        thread.join(5)
    for st in stations:
        st.arbiter.close(timeout=5)
        st.audio._stream = None
        st.audio.close()
        assert not st.rig.keyed and not st.rig.retired
    assert not failed


def test_a_caller_reaches_the_board_plays_a_game_and_leaves(air, tmp_path):
    from hfmodem.bbs.config import BBSConfig
    from hfmodem.bbs.frontends.agwpe import AgwpeEntrance
    from hfmodem.bbs.service import Service
    from hfmodem.station.bbs import StationBBS
    from hfmodem.tests.bbs.test_core import Game

    ours, theirs = air
    lines, heard = [], bytearray()

    def event(kind, value):
        lines.append(value) if kind == 'line' else heard.extend(value) if kind == 'data' else None
    host = ours.packet.attach('chat', event).host

    def do(work, *args):
        ours.packet._call(lambda: work(*args))
    config = BBSConfig(state_root=tmp_path / 'state')
    owner = StationBBS(opener=lambda: Service(config, games={'zork': Game}))
    entrance = AgwpeEntrance(owner, '127.0.0.1', theirs.server.port, BOARD)
    try:
        assert entrance.ready.wait(5) and entrance.failure is None
        do(host.command, f'CONNECT W9SSJ {BOARD}')
        until(lambda: f'CONNECTED W9SSJ {BOARD} 500' in lines, 30)
        until(lambda: b'? help' in heard, 60)
        do(host.write, b'PLAY zork\r')
        until(lambda: b'A room.' in heard, 60)
        do(host.write, b'look\r')
        until(lambda: b'You moved.' in heard, 60)
        do(host.command, 'DISCONNECT')
        until(lambda: 'DISCONNECTED' in lines, 30)
    finally:
        entrance.close(deadline=time.monotonic() + 5)
        owner.close()
    assert ours.packet.engine.delivered == len(b'PLAY zork\rlook\r')


def test_an_aprs_message_crosses_and_its_acknowledgement_comes_back(air):
    from hfmodem.station.aprs import Desk

    desks, said = [], [[], []]
    for st, call, lines in zip(air, ('W9SSJ', 'N0BBS'), said):
        st.cfg.station = SimpleNamespace(mycall=call)
        st.lanes, st._stop = {'packet': st.link}, threading.Event()
        desks.append(Desk(st, say=lines.append, acknowledge=True))
    listening = threading.Thread(target=desks[1].listen, args=(60, lambda: False), daemon=True)
    listening.start()
    try:
        assert desks[0].message('N0BBS', 'Hello', '41')
    finally:
        air[1]._stop.set()
        listening.join(5)
    assert said[0][-1] == 'N0BBS has it'
    assert said[1] == ['heard    W9SSJ     to N0BBS: Hello  (message 41)', 'acknowledging message 41 from W9SSJ']


def link(**options):
    station = SimpleNamespace(cfg=SimpleNamespace(protocols={'packet': SimpleNamespace(options=options)}),
                              audio=None, rig=None, arbiter=None)
    return PacketLink(station)


@pytest.mark.parametrize('form', fsk.FORMS)
def test_a_frame_goes_out_after_the_transmit_delay_in_the_form_chosen(form):
    from hfmodem.ax25.connected import ui_frame
    raw = ui_frame('W9SSJ', 'BEACON', b'hello')
    lane = link(form=form, txdelay=500)
    audio = lane._audio(raw, .1, 20, .1)
    got, = fsk.receive(audio, fsk.RATE)
    # An FX.25 frame is plain AX.25 inside, and is read as that when nothing is damaged.
    assert got.form == ('ax25' if form == 'fx25' else form) and got.frames == (raw,)
    sooner = link(form=form, txdelay=300)._audio(raw, .1, 20, .1)
    assert len(audio) - len(sooner) == pytest.approx(.2 * fsk.RATE, abs=8 * fsk.SPS)     # whole flags
    with pytest.raises(ValueError, match='max_key_s'):
        lane._audio(raw, .1, 1, .1)


def test_the_connection_over_it_waits_for_one_short_frame_at_a_time():
    engine = link().runtime(mycall='W9SSJ').engine
    assert (engine.window, engine.paclen, engine.mode) == (1, 64, 'packet')
    # The longest frame and its answer both fit before it is asked about.
    frame = fsk.modulate(fsk.line(engine._frame(0, True, bytes(engine.paclen), remote='N0BBS', via=()), 'ax25'))
    assert len(frame) / fsk.RATE + engine.t2 + 1 < 2 * engine.rtt


@pytest.mark.parametrize('options, why', [({'form': 'ax26'}, 'form'), ({'level': 1}, 'unknown packet options'),
                                          ({'txdelay': 2560}, 'packet txdelay')])
def test_options_a_station_file_may_not_set_are_named(options, why):
    with pytest.raises(ConfigError, match=why):
        PacketLink.validate_options(options)
