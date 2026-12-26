# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Host-to-wire regressions for hfinterop ardop-030 round2's five failures.

The reference peer below models only the connect handshake. Its literal table
comes from ardopcf e27af046c04f973ed8958a219844f655ead6c419,
src/common/ARQ.c:2318-2428 (IRSNegotiateBW); wire types are from ARDOPC.h.
It deliberately does not call Besra's negotiation code. This is a frame-level
reference, not a claim to execute the native receiver or its DSP.
"""
from collections import deque

import pytest

from hfmodem.besra.arq.modem import BesraModem
from hfmodem.besra.crc import session_id
from hfmodem.besra.frame.callsign import pack_callsign
from hfmodem.besra.host.server import HostServer


# Columns: ConReq200M, 500M, 1000M, 2000M, 200F, 500F, 1000F, 2000F.
POLICIES = ("200MAX", "500MAX", "1000MAX", "2000MAX",
            "200FORCED", "500FORCED", "1000FORCED", "2000FORCED")
GRANTS = {
    "200MAX":     (200, 200, 200, 200, 200, None, None, None),
    "500MAX":     (200, 500, 500, 500, 200, 500, None, None),
    "1000MAX":    (200, 500, 1000, 1000, 200, 500, 1000, None),
    "2000MAX":    (200, 500, 1000, 2000, 200, 500, 1000, 2000),
    "200FORCED":  (200, 200, 200, 200, 200, None, None, None),
    "500FORCED":  (None, 500, 500, 500, None, 500, None, None),
    "1000FORCED": (None, None, 1000, 1000, None, None, 1000, None),
    "2000FORCED": (None, None, None, 2000, None, None, None, 2000),
}
ACKS = {200: 0x39, 500: 0x3A, 1000: 0x3B, 2000: 0x3C}


class Cable:
    def __init__(self):
        self.q = deque()
        self.log = []

    def send(self, sender, ft, payload, sid):
        self.log.append((sender, ft))
        self.q.append((1 - sender, ft, payload, sid))
        return 0.0

    def pump(self, peers):
        for _ in range(20):
            if not self.q:
                return
            dest, ft, payload, sid = self.q.popleft()
            peers[dest].on_receive(ft, payload, sid, True)
        pytest.fail("connect handshake did not settle")


class ReferencePeer:
    def __init__(self, policy, send):
        self.policy, self.send = policy, send
        self.phase = "listen"
        self.connected = False
        self.grant = None

    def connect(self, target):
        self.phase = "request"
        self.send(0x31 + POLICIES.index(self.policy),
                  pack_callsign("N0AAA") + pack_callsign(target),
                  session_id("N0AAA", target))

    def on_receive(self, ft, payload, sid, ok):
        assert ok
        if self.phase == "listen" and 0x31 <= ft <= 0x38:
            self.grant = GRANTS[self.policy][ft - 0x31]
            if self.grant is None:
                self.send(0x2E, b"", sid)
            else:
                self.phase = "confirm"
                self.send(ACKS[self.grant], bytes([24]) * 3, sid)
        elif self.phase == "request" and ft in ACKS.values():
            self.grant = next(bw for bw, ack in ACKS.items() if ack == ft)
            self.phase = "ack"
            self.send(ft, bytes([24]) * 3, sid)
        elif self.phase == "confirm" and ft == ACKS[self.grant]:
            self.connected = True
            self.send(0xFF, b"", sid)
        elif self.phase == "ack" and 0xE0 <= ft <= 0xFF:
            self.connected = True


def besra(policy, call, send):
    modem = BesraModem()
    host = HostServer(modem, control_port=0, data_port=0, quiet=True)
    events = []
    host._send_cmd = events.append
    modem.start(host)
    # Keep the production host/session path, replacing only physical transport.
    modem.send = send
    host._dispatch(f"MYCALL {call}")
    host._dispatch("LISTEN TRUE")
    host._dispatch(f"ARQBW {policy}")
    assert not any(e.startswith("FAULT") for e in events)
    return modem, host, events


@pytest.mark.parametrize("native,policy_a,caller", [
    pytest.param(False, "200FORCED", "B", id="besra-besra-caller-B"),
    pytest.param(True, "200MAX", "A", id="ardopcf-besra-MAX-caller-A"),
    pytest.param(True, "200MAX", "B", id="ardopcf-besra-MAX-caller-B"),
    pytest.param(True, "200FORCED", "A", id="ardopcf-besra-FORCED-caller-A"),
    pytest.param(True, "200FORCED", "B", id="ardopcf-besra-FORCED-caller-B"),
])
def test_round2_five_forbidden_connections(native, policy_a, caller):
    cable = Cable()
    send_a = lambda *args: cable.send(0, *args)
    send_b = lambda *args: cable.send(1, *args)
    b, host_b, events_b = besra("2000FORCED", "N0BBB", send_b)
    if native:
        a = ReferencePeer(policy_a, send_a)
        host_a, events_a, session_a = None, [], a
    else:
        a, host_a, events_a = besra(policy_a, "N0AAA", send_a)
        session_a = a._session
    if caller == "A":
        if native:
            a.connect("N0BBB")
        else:
            host_a._dispatch("ARQCALL N0BBB 2")
    else:
        host_b._dispatch("ARQCALL N0AAA 2")
    cable.pump((session_a, b._session))
    assert not a.connected and not b.connected
    assert not any(e.startswith("CONNECTED ") for e in events_a + events_b)
    assert cable.log[-1][1] == 0x2E  # ConRejBW, never a confirming ConAck.
    assert any("INCOMPATIBLE BW" in e for e in events_b)


@pytest.mark.parametrize("caller", ("A", "B"))
@pytest.mark.parametrize("policy_a", POLICIES)
@pytest.mark.parametrize("policy_b", POLICIES)
def test_all_policies_follow_pinned_ardopcf_table(policy_a, policy_b, caller):
    cable = Cable()
    a, host_a, events_a = besra(policy_a, "N0AAA", lambda *x: cable.send(0, *x))
    b, host_b, events_b = besra(policy_b, "N0BBB", lambda *x: cable.send(1, *x))
    caller_policy, listener_policy = ((policy_a, policy_b) if caller == "A"
                                      else (policy_b, policy_a))
    expected = GRANTS[listener_policy][POLICIES.index(caller_policy)]
    host = host_a if caller == "A" else host_b
    host._dispatch(f"ARQCALL {'N0BBB' if caller == 'A' else 'N0AAA'} 2")
    cable.pump((a._session, b._session))
    assert cable.log[0][1] == 0x31 + POLICIES.index(caller_policy)
    assert cable.log[1][1] == (0x2E if expected is None else ACKS[expected])
    if expected is None:
        assert not a.connected and not b.connected
        assert not any(e.startswith("CONNECTED ") for e in events_a + events_b)
    else:
        assert a.connected and b.connected
        assert f"CONNECTED N0BBB {expected}" in events_a
        assert f"CONNECTED N0AAA {expected}" in events_b


@pytest.mark.parametrize("policy", POLICIES)
def test_policy_survives_session_recreation_and_can_switch_back_to_max(policy):
    modem = BesraModem()
    width = int(policy.removesuffix("MAX").removesuffix("FORCED"))
    modem.set_bandwidth(width, policy.endswith("FORCED"))
    host = HostServer(modem, control_port=0, data_port=0, quiet=True)
    host._send_cmd = lambda _: None
    modem.start(host)
    sent = []
    modem.send = lambda ft, *args: sent.append(ft) or 0.0
    host._dispatch("MYCALL N0AAA")
    host._dispatch("CODEC FALSE")
    host._dispatch("CODEC TRUE")
    original = modem._session
    modem.stop()
    modem.start(host)
    assert modem._session is not original
    host._dispatch("ARQCALL N0BBB 2")
    assert sent == [0x31 + POLICIES.index(policy)]
    host._dispatch("ABORT")
    sent.clear()
    host._dispatch(f"ARQBW {width}MAX")
    host._dispatch("ARQCALL N0BBB 2")
    assert sent == [0x31 + POLICIES.index(f"{width}MAX")]


@pytest.mark.parametrize("burst", (True, False))
@pytest.mark.parametrize("reply,word,why", [(0x2D, "REJECTEDBUSY", "REMOTE STATION BUSY"),
                                            (0x2E, "REJECTEDBW", "INCOMPATIBLE BW")])
def test_a_refused_caller_says_so_and_stops_calling(reply, word, why, burst):
    sent = []
    modem, host, events = besra("500MAX", "N0AAA", lambda ft, *_: sent.append(ft) or 1.75)
    host._dispatch(f"BESRABURST {str(burst).upper()}")
    host._dispatch("ARQCALL N0BBB 10")
    modem._session.on_receive(reply, b"", session_id("N0AAA", "N0CCC"), True)
    assert modem.state == "ISS"         # another station's refusal
    modem._session.on_receive(reply, b"", session_id("N0AAA", "N0BBB"), True)
    assert modem.state == "DISC"
    for second in range(120):
        modem.tick(float(second))
    assert len(sent) == 1
    assert f"{word} N0BBB" in events
    assert f"STATUS ARQ CONNECTION REJECTED BY N0BBB, {why}" in events
    assert not {"CONNECTED", "DISCONNECTED"} & {e.split()[0] for e in events}


def test_a_refusing_station_names_the_caller_to_its_host():
    modem, host, events = besra("2000FORCED", "N0BBB", lambda *_: 0.0)
    modem._session.on_receive(0x31, pack_callsign("N0AAA") + pack_callsign("N0BBB"), 0xFF, True)
    assert "REJECTEDBW N0AAA" in events
