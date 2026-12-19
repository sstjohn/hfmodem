# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC-40 12-19 15:30Z: the proposal was queued behind the reply to
`CMS via WS8EOC >` and never keyed. Our request at 36.936 drew the
counter at 37.860 (Y27 + c0 0x00 fill) and our data body went at 38.785;
nothing answered it, so we asked again at 40.035, 41.285 and 42.535. The
counter at 43.460 answered the 42.535 request (+0.925) with the same fill
body, byte for byte. Read, it matched the counter we had already answered
and drew the request again; its head still provisional at the decision,
nothing was selected and the key guarantee asked again too. The gateway
was not heard after that.

Row 28: a counter, its body read or not, is answered with the bytes that
wait (k0003 1460.011 -> 1460.937)."""
from dataclasses import replace

from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, body, machine, word

PROPOSAL = (b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;PR: 01966287\r; WS8EOC DE W9SSJ (EN63BC)\r'
            b'FC EM CFR9WTN4VOTE 4839 4796 0\rF> D7\r')
GREETING = b'RMS Trimode 1.4.4.0\r\nW9SSJ has '
NORMALS = ((26.011, 0x01, '3836206461696c79206d696e757465732072656d61696e696e67207769746820575338454f432028'),
           (29.761, 0x82, '010101454e37325151290d7b534649203d203836204f6e20323032362d31322d31392031343a3030'),
           (32.261, 0x03, '205554437d0d0a5b574c324b2d352e302d4232465749484a4d245d0d3b50513a2033383431383937'),
           (34.761, 0x00, '320d434d532076696120575338454f43203e0d1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e'))
W, B = Kind.WORD, Kind.BODY


def n(seconds):
    return round(seconds*FS)


class Flight:
    def __init__(self):
        self.turn, self.queue = machine(
            role='irs', data='long', long_level=3, normal_long=True, breakin='stock',
            answer_offset=.925, long_answer_offset=3.425, prekey_lead=.079,
            managed_application=True, hold_cycles=16, spug='queued', iss_u27='repeat',
            v53_hold=24, train_policy='repeat')
        self.turn._open_receive_epoch(n(18))

    def rx(self, reg, now):
        self.turn.observe(reg, now=n(now))

    def choose(self, at):
        p = self.turn.decide(n(at) - self.turn.lead)
        return p if p is not None else self.turn.held_answer(n(at))

    def key(self, at, p=None):
        p = self.choose(at) if p is None else p
        self.turn._next = replace(p, stream_sample=n(at))
        return self.turn.keyed()

    def request(self, at):
        p = self.key(at)
        assert (p.kind, p.state, p.status, p.payload) == (B, State.IRS_BREAKIN, 0x40, b''), (at, p)

    def data_body(self, p):
        assert (p.kind, p.state, p.status, p.payload, p.purpose) == (
            B, State.IRS_BREAKIN, 0x00, PROPOSAL[:31], 'counter-body'), p

    def head(self, at, *, provisional=False):
        request = self.turn.last.stream_sample
        reg = word('Y27', n(at), partial=provisional, responds_to=request, extent=.8)
        self.rx(reg, at+.3)

    def fill(self, at, now):
        """The counter's c0 0x00 body, all 0x1e, CRC valid."""
        frame = body(n(at), data=b'', status=0x00).observation
        self.rx(RegisteredObservation(frame, Registered.ENRICHED,
                                      responds_to=self.turn.last.stream_sample), now)

    def to_the_second_counter(self):
        """19.761-42.535 as flown; returns with the 42.535 request keyed."""
        for at in (19.761, 21.011, 22.261, 23.511, 24.761):
            self.rx(word('Y27', n(at), responds_to=n(at-.925) if at > 20 else 'short', extent=.8),
                    at+.25)
            frame = ack_frame(n(at), GREETING, 0, B).observation
            self.rx(RegisteredObservation(frame, Registered.ENRICHED, responds_to=n(at-.925)), at+.85)
            assert self.key(at+.925).word == 'X27'
        for at, status, field in NORMALS:
            for repeat, header in ((0, 'A'), (1.25, 'B')):
                self.rx(ack_frame(n(at+repeat), bytes.fromhex(field), status, header=header),
                        at+repeat+.85)
                if at+repeat == 36.011:
                    self.queue.on_host_data(PROPOSAL)
                    break
                assert self.key(at+repeat+.925).kind == W
        self.request(36.936)
        self.head(37.860)
        self.fill(37.860, 38.71)
        self.data_body(self.key(38.785))
        for at in (40.035, 41.285, 42.535):
            self.turn.silence(n(at-.325))
            self.request(at)


def test_a_read_counter_that_repeats_the_last_one_draws_the_data_body():
    # 43.460 + 0.925: the flight keyed the empty request again.
    flight = Flight()
    flight.to_the_second_counter()
    flight.head(43.460)
    flight.fill(43.460, 44.30)
    flight.data_body(flight.choose(44.385))


def test_a_counter_still_provisional_at_the_decision_draws_the_data_body():
    # As flown: the head was provisional at the decision and its body read
    # after it, so nothing was selected; the key guarantee owes the counter.
    flight = Flight()
    flight.to_the_second_counter()
    flight.head(43.460, provisional=True)
    assert flight.turn.decide(n(44.385) - flight.turn.lead) is None
    flight.data_body(flight.turn.held_answer(n(44.385)))


def test_the_proposal_goes_out_once_the_data_body_is_taken():
    flight = Flight()
    flight.to_the_second_counter()
    flight.head(43.460)
    flight.fill(43.460, 44.30)
    sent = [flight.key(44.385).payload]
    taking = 'X27'
    while len(b''.join(sent)) < len(PROPOSAL):
        last = flight.turn.last
        at = last.stream_sample + n(flight.turn.t[last.kind])
        flight.turn.observe(word(taking, at, responds_to=last.stream_sample, extent=.24),
                            now=at + n(.24))
        p = flight.choose((at + n(.325))/FS)
        assert p.state == State.ISS_DATA and p.payload, p
        sent.append(flight.key((at + n(.325))/FS, p).payload)
        taking = 'V27' if taking == 'X27' else 'X27'
    assert b''.join(sent) == PROPOSAL
