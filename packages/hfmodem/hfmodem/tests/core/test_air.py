# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Sabir through the station stream, replay card and transmit arbiter."""
from __future__ import annotations

import time
import tomllib
from pathlib import Path

import numpy as np
import pytest

from hfmodem.core import config
from hfmodem.sabir.arq.fsm import ArqConfig, SessionState
from hfmodem.sabir.arq.modem import LinkModem
from hfmodem.sabir.host import SabirModem
from hfmodem.sabir.offair import to_real
from hfmodem.station.process import Station
from hfmodem.tests.core.test_cat_keying_policy import radio as radio

CALL = "N0CALL"
PEER = "N1CALL"
FS = 48000


def _repo() -> Path:
    return Path(__file__).resolve().parents[5]


def _peer_burst(*, connect_to: str = CALL) -> np.ndarray:
    """What another sabir station would put on the air, calling us."""
    a = LinkModem(ArqConfig(callsign=PEER), clock=lambda: 0.0)
    a.fsm.on_host_connect(connect_to)
    assert a.outbox, "the peer composed nothing to transmit"
    # The outbox is the analytic signal; a transmitter emits its real part,
    # and a recording is what a receiver would have captured.
    return to_real(np.concatenate(a.outbox))


def _recording(burst: np.ndarray, *, snr_scale: float = 0.25,
               noise: float = 0.01, lead_s: float = 2.0,
               tail_s: float = 2.0) -> np.ndarray:
    """A burst inside a channel, at card scale.

    The lead is not padding: the segmenter's floor is learned from idle frames,
    and a recording that opens mid-burst teaches it that a burst is the floor.
    """
    rng = np.random.default_rng(20260730)
    n = int(lead_s * FS) + burst.size + int(tail_s * FS)
    x = rng.normal(0.0, noise, n)
    at = int(lead_s * FS)
    x[at:at + burst.size] += burst * snr_scale
    return np.clip(x, -1.0, 1.0)


def _station(recording: np.ndarray, captures) -> Station:
    raw = tomllib.loads((_repo() / "examples" / "station.toml").read_text())
    raw["station"]["mycall"] = CALL
    raw["audio"]["capture_dir"] = str(captures)
    raw["protocols"] = {"sabir": dict(raw["protocols"]["sabir"], enabled=True)}
    st = Station(config.parse(raw), replay=recording)
    st.open_audio()
    from hfmodem.station.link import SabirLink
    link = st.lanes["sabir"] = SabirLink(st)
    st.audio.subscribe(link.lane)
    link.start()
    return st


def _connected(air) -> bool:
    return (air._end is not None
            and air._end.link.fsm.state == SessionState.CONNECTED)


def _run(st: Station, *, seconds: float = 10.0, until=lambda air: air.refused or _connected(air)) -> None:
    """Replay to exhaustion, then let the air thread finish with it.

    `until` is what the caller is actually waiting for. Returning on the session
    alone raced every consequence of it: the answer the endpoint composes is
    submitted on the air thread *after* the state changes, so a test asserting on
    the answer failed two runs in five.
    """
    while st.audio.pump(64):
        st.lanes["sabir"].poll()
    deadline = time.monotonic() + seconds
    air = st.lanes["sabir"].air
    while time.monotonic() < deadline:
        st.lanes["sabir"].poll()
        if until(air):
            return
        time.sleep(0.02)


@pytest.fixture
def sabir_station(tmp_path):
    st = _station(_recording(_peer_burst()), tmp_path / "captures")
    air = st.lanes["sabir"].air
    modem = SabirModem(air, ArqConfig(callsign=CALL))
    done = []
    air.post(lambda: (modem.link.fsm.on_host_listen(True), done.append(1)))
    for _ in range(200):
        if done:
            break
        time.sleep(0.01)
    assert done, "the air thread never ran the posted command"
    yield st, air, modem
    st.lanes["sabir"].stop()
    st.audio.close()
    # Left open, the capture stores its recording after the test, through a
    # flac the guard no longer admits.
    st.capture.close()


def test_the_segmenter_finds_a_burst_in_a_recording_of_one(sabir_station):
    """Before anything about decoding: was the burst even located?

    Under simulation this question does not exist, which is why it is the first
    thing M5 has to answer. A segmenter that never opens and one that never closes
    both look like a modem that heard nothing.
    """
    st, air, _ = sabir_station
    _run(st)
    assert air.bursts == 1, f"segmented {air.bursts} bursts, expected exactly one"


def test_a_peer_connects_through_the_station_audio_path(sabir_station):
    """The claim M5 exists to make: sabir's session runs on real audio.

    The peer's CONNECT is written into a recording and replayed through the card
    interface. Nothing hands the burst over — the lane delivers a stream, the
    segmenter brackets it, and the endpoint reaches CONNECTED or it does not.
    """
    st, air, modem = sabir_station
    _run(st, until=lambda air: air.refused and modem.link.fsm.state == SessionState.LISTENING)
    assert "CONNECTED " + PEER in " ".join(modem.link.events)
    assert modem.link.fsm.state == SessionState.LISTENING, (
        f"state {modem.link.fsm.state} after {air.bursts} burst(s)")
    assert modem.link.fsm.peer == PEER


def test_the_station_answers_and_the_arbiter_is_what_refuses(sabir_station):
    """A refused answer returns to listening without announcing a link."""
    st, air, modem = sabir_station
    _run(st, until=lambda a: a.refused >= 1)
    assert modem.link.fsm.state == SessionState.LISTENING
    assert air.refused >= 1, "the endpoint never tried to answer"
    assert air.sent == 0, "a station with transmit disabled sent something"


def test_a_recording_of_noise_produces_no_session(sabir_station):
    """The negative that makes the positive mean anything.

    A segmenter with a low enough threshold finds bursts in noise, and a decoder
    that accepts anything reports a peer that is not there. Both failures pass the
    test above.
    """
    st, air, modem = sabir_station
    st.audio.samples_in = _recording(np.zeros(0), noise=0.01, lead_s=6.0)
    _run(st, seconds=2.0, until=lambda a: False)   # nothing should happen
    assert modem.link.fsm.state == SessionState.LISTENING
    assert air.bursts == 0, f"the segmenter opened {air.bursts} times on noise"


def test_air_stop_retains_a_worker_that_did_not_join():
    import threading
    from hfmodem.core.audio import StreamLane
    from hfmodem.core.operations import LeaseTimeout
    from hfmodem.station.air import StationAir

    air = StationAir(None, StreamLane(FS))
    release = threading.Event()
    worker = threading.Thread(target=release.wait)
    air._thread = worker
    worker.start()
    try:
        with pytest.raises(LeaseTimeout, match='worker did not stop'):
            air.stop(timeout=.01)
        assert air._thread is worker
    finally:
        release.set()
        air.stop(timeout=1)
    assert air._thread is None


@pytest.fixture
def owned():
    from types import SimpleNamespace as NS
    from hfmodem.station.arbiter import TxArbiter, Identity
    from hfmodem.station.link import SabirLink
    from hfmodem.tests.core.test_arbiter import Card, LineRig

    card = Card()
    rig = LineRig(card)
    rig.dial = lambda: 7105000
    arb = TxArbiter(card, rig, identity=Identity(CALL))
    station = NS(arbiter=arb, rig=rig, audio=card,
                 cfg=NS(declared_power_w=1, rig=NS(ptt=NS(settle_s=0))))
    lane = SabirLink(station)
    air = lane.air
    air.authority, air.fence = arb.authority('chat'), lambda: True
    modem = SabirModem(air, ArqConfig(callsign=CALL))
    events = []
    modem.start(NS(modem_transmission=lambda state, reason: events.append(state),
                   modem_ptt=events.append, modem_connected=lambda *a: events.append('up'),
                   modem_disconnected=lambda reason: events.append('down'),
                   modem_state_changed=lambda state: None, modem_capabilities=lambda image: None))
    arb.active_protocols = lambda: ('sabir',) if lane.active else ()
    try:
        yield modem, air, arb, events
    finally:
        air.stop()
        arb.close()


@pytest.mark.parametrize('answer', [True, False])
def test_owned_call_and_answer(owned, answer):
    from hfmodem.sabir.arq import wire
    from hfmodem.station.arbiter import Refused
    from hfmodem.tests.core.test_arbiter import req

    modem, air, arb, events = owned
    if answer:
        modem.set_listen(True)
        modem.fsm.on_control(wire.Control.connect(12, 0, PEER, destination=CALL))
    else:
        modem.connect(CALL, PEER)
    assert not events
    assert arb.contact_protocol == 'sabir'
    with pytest.raises(Refused):
        arb.submit(req())
    with pytest.raises(Refused):
        arb.submit(req(protocol='sabir'))
    assert air._transmit()
    assert arb.rig.calls[0][2]['responding'] is answer
    assert events == ['admitted', True, False] + (['up'] if answer else []) + ['sent']
    if not answer:
        modem.fsm.on_control(wire.Control.connect(modem.fsm.session, 0, PEER, ack=True, destination=CALL))
    assert modem.connected
    token = air.contact.token
    with arb.try_contact_hold('sabir', token, authority=air.authority, fence=air.fence, paused=lambda: True) as held:
        assert held
    assert arb.contact == ('sabir', token)
    modem.fsm.on_control(wire.Control.ident(wire.DISC, modem.fsm.session, PEER))
    assert arb.contact == ('sabir', token)
    air._transmit()
    assert arb.contact is None and not arb.identity.owed
    assert air.sent == 2


def test_an_answering_station_responds_with_its_own_data(owned):
    from hfmodem.sabir.arq import wire

    modem, air, arb, _ = owned
    modem.set_listen(True)
    modem.fsm.on_control(wire.Control.connect(12, 0, PEER, destination=CALL))
    assert air._transmit()
    modem.transmit(b'de W9SSJ')
    keyed = lambda: [call for call in arb.rig.calls if call[0] == 'key']
    end = time.monotonic() + 20
    while len(keyed()) < 2 and time.monotonic() < end:
        air._timers()
        air._transmit()
        time.sleep(.01)
    assert len(keyed()) == 2
    assert all(call[2]['responding'] for call in keyed())


@pytest.mark.parametrize('case', ['disabled', 'another', 'retune', 'closed', 'revoked'])
def test_sabir_refusal_has_no_key_or_completion(owned, case):
    modem, air, arb, events = owned
    if case == 'another':
        arb.claim_contact('vara')
    modem.connect(CALL, PEER)
    if case == 'disabled':
        arb.disabled.add('sabir')
    elif case == 'retune':
        with arb.try_contact_hold('sabir', air.contact.token, authority=air.authority,
                                  fence=air.fence, paused=lambda: True) as held:
            assert held
    elif case == 'closed':
        air.contact.close()
    elif case == 'revoked':
        arb.stop('chat')
    air._transmit()
    assert not arb.rig.calls and air.sent == 0 and air.refused == 1
    assert events == ['down', 'refused']
    assert arb.contact_protocol == ('vara' if case == 'another' else None)
    assert modem.fsm.next_deadline() is None


def test_sabir_delayed_key_and_close_while_keyed(owned):
    import threading
    from hfmodem.tests.core.test_arbiter import background, joined

    modem, air, arb, events = owned
    modem.connect(CALL, PEER)
    arb.rig.key_gate = threading.Event()
    arb.audio.wait_gate = threading.Event()
    worker, result = background(air._transmit)
    try:
        assert arb.rig.entered.wait(5)
        assert events == ['admitted']
        arb.rig.key_gate.set()
        assert arb.audio.wait_entered.wait(5)
        assert events == ['admitted', True]
        closing, closed = background(modem.stop)
        assert arb.contact_protocol == 'sabir' and arb.rig.keyed
    finally:
        arb.rig.key_gate.set()
        arb.audio.wait_gate.set()
        joined(worker)
    joined(closing)
    assert result == [True] and closed == [None]
    assert arb.contact is None and not arb.rig.keyed
    assert events == ['admitted', True, False, 'sent']


@pytest.mark.posix_only('Asynchronous key receipts')
@pytest.mark.parametrize('outcome', ['accepted', 'negative'])
def test_sabir_receipts_precede_id_credit(radio, outcome):
    from types import SimpleNamespace as NS
    from hfmodem.core.audio import ReplayAudio
    from hfmodem.station.arbiter import TxArbiter, Identity
    from hfmodem.station.link import SabirLink
    from hfmodem.tests.core.test_arbiter import background, joined

    rig, _, line, _ = radio
    card = ReplayAudio(np.zeros(48000 * 40, np.int16))
    arb = TxArbiter(card, rig, identity=Identity(CALL))
    arb.identity.note_transmitted(attended=True)
    station = NS(arbiter=arb, rig=rig, audio=card, cfg=NS(declared_power_w=1, rig=NS(ptt=NS(settle_s=0))))
    air = SabirLink(station).air
    modem = SabirModem(air, ArqConfig(callsign=CALL))
    events = []
    modem.start(NS(modem_ptt=events.append, modem_transmission=lambda state, why: events.append(state)))
    modem.beacon()
    worker, result = background(air._transmit)
    try:
        deadline = time.monotonic() + 4
        while (1, False) not in line.receipts and time.monotonic() < deadline:
            time.sleep(.01)
        assert events == ['admitted'] and arb.identity.unnamed
        line.receipts[1, True].update(outcome)
        line.receipts[1, False].update('accepted')
        joined(worker)
        assert result == [True]
        if outcome == 'accepted':
            assert events == ['admitted', True, False, 'sent'] and not arb.identity.unnamed
        else:
            assert events == ['admitted', 'refused'] and arb.identity.unnamed
    finally:
        for receipt in line.receipts.values():
            if not receipt.done:
                receipt.update('accepted')
        air.stop()
        arb.close()


def test_object_and_unpolled_capture_cannot_follow_a_retune(owned):
    from hfmodem.core.audio import Block

    modem, air, arb, events = owned
    modem.submit(lambda: modem.send_object(b"old", data_profile="narrow"))
    air.lane.push(Block(0., arb.audio.samples, np.zeros(480)))
    with arb.try_hold() as held:
        assert held
        arb.audio.samples += 480
    air.pump()
    assert air._audio.empty()
    air._cmds.get_nowait()()
    modem.after_step()
    assert events == ['refused'] and not air._transmit() and not arb.rig.calls


def test_an_answer_withdrawn_before_keying_is_not_connected(owned):
    from hfmodem.sabir.arq import wire

    modem, air, arb, events = owned
    modem.set_listen(True)
    modem.fsm.on_control(wire.Control.connect(12, 0, PEER, destination=CALL))
    air.permitted = lambda kind: kind != wire.CONNECT_ACK
    assert air._transmit()
    assert events == ['down', 'refused'] and not arb.rig.calls and arb.contact is None
