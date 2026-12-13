# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Packet acceptance, deadlines, and proposals versus physical emissions."""

from dataclasses import replace
import pytest
from hfmodem.shrike import arq, p4frame, compress
from hfmodem.shrike.p4host import P4Host, P4Outbox, P4StreamFailure
from hfmodem.shrike.p4receiver import (
    Kind,
    Observation,
    Registered,
    RegisteredObservation,
)
from hfmodem.shrike.p4turn import P4Turn, State

FS = 48000


class IO(arq.ArqIO):
    def __init__(self):
        self.counts = []

    def buffer(self, n):
        self.counts.append(n)


# The 11-25 entry these machine tests and their tapes were keyed with: local
# answers at 0.920 and 3.400, our own 1.25 s raster, a bare Y27 to a long peer
# and a V27 grant. The stock entry is pinned in test_p4_client_turn_1125.
ENTRY_1125 = dict(answer_offset=.920, long_answer_offset=3.4, breakin='body')
LINK_1125 = {f'p4_{name}': value for name, value in ENTRY_1125.items()}


def machine(**kwargs):
    a = arq.PactorArq(IO())
    a.state = arq.State.CONNECTED
    return P4Turn(P4Outbox(a), P4Host(), **{**ENTRY_1125, **kwargs}), a


def word(
    name,
    at,
    partial=False,
    outcome=Registered.NEW,
    replaced=None,
    answered=None,
    extent=None,
    responds_to="short",
):
    o = Observation(
        Kind.WORD,
        FS,
        0,
        at,
        at,
        0.24,
        0,
        0.9,
        word=name,
        score=.99,
        provisional=partial,
        extent_s=extent,
    )
    return RegisteredObservation(o, outcome, replaced, answered,
                                 at-round(.92*FS) if responds_to == "short" else responds_to)


def body(at, data=b"hello", status=0):
    frame = p4frame.decode_field(
        p4frame.encode_field(data.ljust(31, b"\x1e"), p4frame.Status.from_byte(status)),
        data_bytes=31,
    )
    o = Observation(Kind.BODY, FS, 0, at, at, 0.796, 0, 0.9, frame=frame, after=at)
    return RegisteredObservation(o, Registered.ENRICHED)


def test_byte_accounting_and_escape_cut():
    m, a = machine()
    a.on_host_data(b"A" * 30 + b"\x1eB")
    assert m.outbox.transfer() == b"A" * 30
    assert a._buffer_raw == 33 and len(a._outbuf) == 3
    a.on_host_data(b"C")
    m.outbox.commit()
    assert a._buffer_raw == len(a._outbuf) == 4
    assert m.outbox.transfer() == compress.transparent(b"\x1eBC")
    m.outbox.requeue()
    assert a._buffer_raw == len(a._outbuf) == 4 and a._inflight is None


def test_unsupported_stream_is_terminal_and_duplicates_keep_supervisor_state():
    h = P4Host()
    f = body(0, b"hi").observation.frame
    assert h.accept(f) == b"hi" and h.accept(f) is None
    assert h.accept(replace(f, status=p4frame.Status(1))) == b"hi"
    with pytest.raises(P4StreamFailure):
        h.accept(replace(f, status=p4frame.Status(2, source_mode=1)))
    with pytest.raises(P4StreamFailure):
        h.accept(body(0, b"after").observation.frame)


@pytest.mark.parametrize(
    "extent,accepted,grant",
    [
        (0.245, False, True),
        (0.80, True, True),
        (0.80, False, False),
        (None, False, False),
    ],
)
def test_y27_decides_once(extent, accepted, grant):
    m, a = machine()
    a.on_host_data(b"ours")
    m.outbox.transfer()
    y = FS
    early = word("Y27", y)
    m.observe(early)
    if extent is not None:
        m.observe(
            word(
                "Y27",
                y,
                outcome=Registered.EXTENDED,
                replaced=early.observation,
                extent=extent,
            )
        )
    if accepted:
        m.observe(body(y, b"", 0x40))
    due = y + round(0.92 * FS)
    decision = due - m.lead
    assert m.decide(decision - 1) is None
    p = m.decide(decision)
    assert bool(p) == grant
    if p:
        assert p.stream_sample == due and p.status == 0x40
        m.keyed()
        assert m.state == State.ISS_GRANT
    else:
        assert m.unread == 1
    m.observe(word("Y27", y, outcome=Registered.EXTENDED, extent=0.245), now=due)
    assert m.decide(due) is None
    assert m.outbox.inflight == b"ours"


@pytest.mark.parametrize(
    "resolution", [Registered.CONFIRMED, Registered.CONTRADICTED, Registered.EXPIRED]
)
def test_data_ack_admits_short_and_the_body_behind_a_ladder_commits_nothing(resolution):
    """k0003 1473.710, 1477.460: a body's bytes go again, from the first, in
    the packet its ladder announces, also when its ack is confirmed after the
    ladder's first short has keyed."""
    m, a = machine(data="chirp")
    a.on_host_data(b"payload")
    m._data(0, State.ISS_DATA_ACK, Kind.BODY)
    m.keyed()
    w = round(0.92 * FS)
    partial = word("V27", w, True)
    m.observe(partial, now=w + round(0.18 * FS))
    p = m.decide(w + round(0.256 * FS))
    assert p.value == 13 and m.outbox.inflight == b"payload"
    short = m.keyed()
    m.observe(
        word(
            "V27" if resolution == Registered.CONFIRMED else "Z27",
            w,
            outcome=resolution,
            replaced=partial.observation,
            answered=short.stream_sample,
        ),
        now=short.stream_sample + round(0.1 * FS),
    )
    if resolution == Registered.CONFIRMED:
        assert m.outbox.inflight == b"" and a._buffer_raw == 7 and a.tx_acked_bytes == 0
        assert m.state == State.ISS_LADDER and m.last == short
    else:
        assert m.outbox.inflight == b"payload"
        assert m.decide(
            short.stream_sample
        ).stream_sample == short.stream_sample + round(1.25 * FS)
        assert m.decide(short.stream_sample).kind == Kind.BODY


def test_late_decode_delivers_and_answers_once_over_an_unread_next_copy():
    m, a = machine(role="irs")
    y = FS
    m.observe(word("Y27", y, extent=0.8))
    assert m.decide(y + round(0.846 * FS)) is None
    m.observe(body(y), now=y + FS)
    assert m.decide(y + FS) is None
    y2 = y + round(1.25 * FS)
    m.observe(word("Y27", y2, extent=0.8))
    assert m.decide(y2 + round(0.846 * FS)).stream_sample == y2 + round(0.92 * FS)
    assert m.unread == 2


def test_refused_short_does_not_advance_ladder():
    m, a = machine(data="long")
    m.start(0)
    m.keyed()
    m.observe(word("X27", round(0.92 * FS)), now=round(1.1 * FS))
    assert m.decide(round(1.176 * FS)).value == 60
    m.refused("late")
    assert m.index == 0
    assert m.decide(0).stream_sample == round(2.5 * FS)


def test_refused_speculative_short_retains_body_until_resolution():
    m, a = machine(data="chirp")
    a.on_host_data(b"payload")
    m._data(0, State.ISS_DATA_ACK, Kind.BODY)
    m.keyed()
    w = round(0.92 * FS)
    early = word("V27", w, True)
    m.observe(early)
    m.refused("late")
    assert m.state == State.ISS_DATA_ACK and m.outbox.inflight == b"payload"
    m.observe(
        word("V27", w, outcome=Registered.CONFIRMED, replaced=early.observation),
        now=round(1.4 * FS),
    )
    p = m.decide(round(1.4 * FS))
    assert p.value == 13 and p.stream_sample == round(2.5 * FS)
    assert m.outbox.inflight == b""


def test_unread_y27_cancels_retransmission_and_expired_word_does_not():
    m, a = machine(data="long")
    m.start(0)
    m.keyed()
    y = round(0.92 * FS)
    early = word("Y27", y, True)
    m.observe(early)
    m.decide(y + round(0.846 * FS))
    m.silence(y + FS)
    assert m.decide(y + FS) is None
    m.observe(
        word("Y27", y, True, outcome=Registered.EXPIRED, replaced=early.observation)
    )
    m.silence(y + FS)
    assert m.decide(y + FS).value == 13


def test_v49_does_not_accept_unknown_word_and_long_data_renders():
    m, a = machine(data="chirp")
    m._short(0, 1)
    m.keyed()
    m.observe(word("UNKNOWN", round(.92 * FS)))
    assert m.decide(0).value == 49
    n, a = machine(data="long")
    a.on_host_data(b"payload")
    n._short(0, 1)
    n.keyed()
    n.observe(word("U27", round(.92 * FS)))
    assert n.decide(0).kind == Kind.LONG
    assert n.decide(0).payload == b"payload"
    n.refused("waveform not prepared")
    assert n.decide(0).kind == Kind.LONG and n.decide(0).repeat is False


def test_no_close_body_carries_inflight_bytes():
    m, a = machine(app_done=True)
    a.on_host_data(b"last")
    m._data(0)
    sent = m.keyed()
    assert sent.payload == b"last"
    m.observe(word("X27", round(0.92 * FS)), now=round(1.10 * FS))
    p = m.decide(round(1.176 * FS))
    assert p.status == 0x20 and p.payload == b"" and a._buffer_raw == 0


def packet(kind, at, value=None, partial=False):
    return RegisteredObservation(
        Observation(
            kind,
            FS,
            0,
            at,
            at,
            0.758 if kind == Kind.SHORT else 0.72,
            0,
            0.9,
            value=value,
            provisional=partial,
        ),
        Registered.NEW,
    )


def answer(m, name, at):
    m.observe(word(name, at, responds_to=m.last.stream_sample), now=at + round(0.24 * FS))
    p = m.decide(at + round(0.256 * FS))
    assert p is not None
    return m.keyed()


@pytest.mark.parametrize(
    "data", ["body", "chirp"]
)
def test_take_turn_ladder_data_and_close_trace(data):
    m, a = machine(role="irs", data=data, app_done=True)
    a.on_host_data(b"A" * 31 + b"B" * 22)
    y = 0
    m.observe(word("Y27", y, extent=0.8))
    m.observe(body(y, b"peer SID"))
    assert m.decide(round(0.846 * FS)).word == "X27"
    m.keyed()
    normal = round(1.25 * FS)
    m.observe(packet(Kind.NORMAL, normal))
    p = m.decide(normal + round(0.846 * FS))
    assert p.status == 0x40
    request = m.keyed()
    assert m.state == State.IRS_BREAKIN
    y = request.stream_sample + round(0.92 * FS)
    m.observe(word("Y27", y, extent=0.8))
    m.observe(body(y, b"", 0x40))
    p = m.decide(y + round(0.846 * FS))
    assert p.payload == b"A" * 31
    sent = m.keyed()
    assert m.state == State.ISS_DATA_ACK
    if data == "chirp":
        short = answer(m, "V27", sent.stream_sample + round(.92*FS))
        assert short.value == 13
        short = answer(m, "X27", short.stream_sample + round(.92*FS))
        assert short.value == 49
        short = answer(m, "U27", short.stream_sample + round(.92*FS))
        assert short.value == 53
        m.observe(word("U27", short.stream_sample + round(.92*FS)))
        p = m.decide(short.stream_sample + FS)
    else:
        m.observe(word("X27", sent.stream_sample + round(.92*FS)))
        p = m.decide(sent.stream_sample + FS)
    assert p.kind == (Kind.CHIRP if data == "chirp" else Kind.NORMAL)
    # k0003 1473.710, 1477.460: the packet after a ladder starts again at the
    # body's first byte; the normal short straight after the body goes on.
    assert p.payload == (b"A" * 22 if data == "chirp" else b"B" * 22)
    sent = m.keyed()
    w = sent.stream_sample + round((3.4 if data == "chirp" else 0.92) * FS)
    expected, heard = ("X27", "U27") if data == "chirp" else ("V27", "X27")
    assert not m._data_ack(word(heard, w).observation)
    close = answer(m, expected, w)
    chirps = sent.payload
    while close.kind == Kind.CHIRP:
        chirps += close.payload
        expected = "V27" if expected == "X27" else "X27"
        close = answer(m, expected, close.stream_sample + round(3.4 * FS))
    if data == "chirp":
        assert chirps.rstrip(b"\x1e") == b"A" * 31 + b"B" * 22
    assert close.status == 0x20 and close.payload == b""
    assert m.counter == (0 if data == "chirp" else 2) and a._buffer_raw == 0
    m.observe(word("X27", close.stream_sample + round(0.92 * FS)))
    assert m.decide(close.stream_sample + FS) is None
    m.silence(close.stream_sample + FS)
    qrt = m.keyed()
    assert qrt.value == 37 and qrt.header == "A"
    m.observe(word("V27", qrt.stream_sample + round(0.92 * FS)))
    assert m.state == State.DOWN and m.reason == "close acknowledged"


def test_data_rollback_ignores_the_valueless_short_answer():
    m, a = machine(data="chirp")
    a.on_host_data(b"payload")
    m._data(0, State.ISS_DATA_ACK, Kind.BODY)
    m.keyed()
    w = round(0.92 * FS)
    early = word("V27", w, True)
    m.observe(early)
    short = m.keyed()
    m.observe(
        word(
            "Z27",
            w,
            outcome=Registered.CONTRADICTED,
            replaced=early.observation,
            answered=short.stream_sample,
        )
    )
    m.observe(word("V27", short.stream_sample + round(0.92 * FS)))
    p = m.decide(short.stream_sample + FS)
    assert p.kind == Kind.BODY and p.payload == b"payload"
    assert p.stream_sample == short.stream_sample + round(1.25 * FS)
    assert a._buffer_raw == 7


def test_grant_exhaustion_requeues_before_a_fresh_ladder():
    m, a = machine(data="chirp")
    a.on_host_data(b"payload")
    m.outbox.transfer()
    m._body(0, 0x40, State.ISS_GRANT)
    m.keyed()
    for _ in range(3):
        m.silence(0)
        m.keyed()
    m.silence(0)
    p = m.decide(0)
    assert p.value == 13 and p.state == State.ISS_LADDER
    assert not m.outbox.inflight and bytes(a._outbuf) == b"payload"


def test_body_and_chirp_retransmissions_preserve_the_waveform_key():
    for kind in (Kind.BODY, Kind.CHIRP):
        m, a = machine()
        a.on_host_data(b"payload")
        m._data(0, kind=kind)
        first = m.keyed()
        m.silence(FS)
        repeat = m.decide(FS)
        assert repeat.chirp_slot == (1 if first.kind == Kind.CHIRP else 0)
        assert replace(repeat, stream_sample=0, repeat=False, chirp_slot=0) == first
        assert m.outbox.inflight == b"payload"


def test_close_retries_are_v37_and_irs_silence_requests_repeat():
    # No tape repeats a v37; its copies alternate as any robust short's do
    # (K4MSU-80 12-11 11.308, 12.558).
    m, a = machine(app_done=True)
    m._data(0)
    m.keyed()
    headers = []
    for _ in range(3):
        m.silence(FS)
        p = m.keyed()
        assert p.value == 37
        headers.append(p.header)
    assert headers == ['A', 'B', 'A']
    m.silence(FS)
    assert m.state == State.DOWN
    n, a = machine(role="irs")
    a.on_host_data(b"payload")
    n._body(0, 0x40, State.IRS_BREAKIN)
    n.keyed()
    n.observe(word("Z27", round(0.92 * FS)))
    assert n.state == State.IRS_ANSWER
    n.silence(FS)
    seed = n.decide(FS)
    assert seed.word == 'V27' and seed.purpose == 'repeat-request'
    assert seed.accepted_target is None and not seed.current_slot_accepted


def test_terminal_source_failure_never_delivers_a_later_supported_packet():
    delivered = []
    from types import SimpleNamespace

    m, a = machine(role="irs")
    m.adapter = P4Host(
        SimpleNamespace(deliver=delivered.append, supervisor=lambda *a: None)
    )
    a.on_host_data(b"not exchanged")
    m.observe(body(0, b"first"))
    bad = body(FS, b"bad", 4)
    m.observe(bad)
    assert m.state == State.IRS_CLOSE and m.adapter.failure and delivered == [b"first"]
    m.observe(body(2 * FS, b"later"))
    p = m.decide(2 * FS + round(0.846 * FS))
    assert p.status == 0x40
    m.keyed()
    assert m.state == State.IRS_BREAKIN
    y = p.stream_sample + round(0.92 * FS)
    m.observe(word("Y27", y, extent=0.8))
    m.observe(body(y, b"", 0x40))
    close = m.decide(y + round(0.846 * FS))
    assert close.status == 0x20 and close.payload == b""
    assert delivered == [b"first"] and a._buffer_raw == len(b"not exchanged")


@pytest.mark.parametrize(
    "name,outcome",
    [
        ("V27", Registered.CONFIRMED),
        ("Z27", Registered.CONTRADICTED),
        ("V27", Registered.EXPIRED),
    ],
)
def test_refused_speculation_resolves_on_the_refused_raster(name, outcome):
    m, a = machine(data="chirp")
    a.on_host_data(b"data")
    m._data(0, State.ISS_DATA_ACK, Kind.BODY)
    m.keyed()
    w = round(0.92 * FS)
    early = word("V27", w, True)
    m.observe(early)
    m.refused("deadline")
    m.observe(
        word(name, w, outcome=outcome, replaced=early.observation), now=round(1.4 * FS)
    )
    p = m.decide(round(1.4 * FS))
    assert p.stream_sample == round(2.5 * FS)
    assert m.counter == (1 if outcome == Registered.CONFIRMED else 0)
    assert p.kind == (Kind.SHORT if outcome == Registered.CONFIRMED else Kind.BODY)


def test_refused_ladder_speculation_expires_to_the_old_step():
    m, a = machine(data="long")
    m.start(0)
    m.keyed()
    w = round(0.92 * FS)
    early = word("X27", w, True)
    m.observe(early)
    assert m.decide(w).value == 60
    m.refused("deadline")
    m.observe(
        word("X27", w, True, outcome=Registered.EXPIRED, replaced=early.observation),
        now=round(1.4 * FS),
    )
    p = m.decide(round(1.4 * FS))
    assert p.value == 13 and p.header == "B" and p.stream_sample == round(2.5 * FS)


def test_speculative_shorts_do_not_reset_the_data_retry_budget():
    m, a = machine(data="chirp")
    a.on_host_data(b"data")
    m._data(0, State.ISS_DATA_ACK, Kind.BODY)
    m.keyed()
    for _ in range(7):
        w = m.last.stream_sample + round(0.92 * FS)
        early = word("V27", w, True)
        m.observe(early)
        short = m.keyed()
        m.observe(
            word(
                None,
                w,
                outcome=Registered.CONTRADICTED,
                replaced=early.observation,
                answered=short.stream_sample,
            )
        )
        m.keyed()
    assert m.data_repeats == 7
    m.silence(m.last.stream_sample + FS)
    p = m.decide(m.last.stream_sample + FS)
    assert p.kind == Kind.SHORT and p.value == 13
    assert not m.outbox.inflight and bytes(a._outbuf) == b"data"


# First ten decoded frames in data/evidence/f24ca09791be30df20855578c19db9e18c090b7845fc13e78462da20b18b9757{1151,2200}/p4-probe.json.
# Header A/B labels are from the offline reads cited in plan §3.2 and REPORT.
ACK_GREETINGS = {
    '1151': ((887736, 947733, 1007733, 1067737, 1127734, 1187753,
              1247756, 1307756, 1367756, 1427756),
             b'95 daily minutes remaining with WS8EOC (',
             b'EN72QQ)\r[WL2K-5.0-B2FWIHJM$]\r;PQ: 100167'),
    '2200': ((947828, 1007827, 1067827, 1127835, 1187842, 1247859,
              1307852, 1367852, 1427852, 1487849),
             b'112 daily minutes remaining with WS8EOC ',
             b'(EN72QQ)\r[WL2K-5.0-B2FWIHJM$]\r;PQ: 38772'),
}


def ack_frame(at, data, status, kind=Kind.NORMAL, header='A'):
    n = 31 if kind == Kind.BODY else 40
    frame = p4frame.decode_field(p4frame.encode_field(
        data.ljust(n, b'\x1e'), p4frame.Status.from_byte(status)), data_bytes=n)
    assert frame is not None
    obs = replace(body(at).observation, kind=kind, frame=frame, header=header)
    return RegisteredObservation(obs, Registered.NEW)


def ack_greeting(arm):
    times, c1, c2 = ACK_GREETINGS[arm]
    return [ack_frame(at, b'RMS Trimode 1.4.4.0\r\nW9SSJ has ', 0, Kind.BODY)
            for at in times[:5]] + [
        ack_frame(at, c1 if i < 2 else c2, 1 if i < 2 else 2,
                  header='A' if i in (0, 2) else 'B')
        for i, at in enumerate(times[5:])]


def propose_ack(m, frame):
    at = frame.observation.stream_sample
    m.observe(frame, now=at)
    return m.decide(at + round(m.t[frame.observation.kind]*FS) - m.lead)


def short(at, value):
    obs = replace(body(at).observation, kind=Kind.SHORT, frame=None, value=value)
    return RegisteredObservation(obs, Registered.NEW)


@pytest.mark.parametrize('arm', ACK_GREETINGS)
def test_every_decoded_packet_draws_a_word_we_did_not_key_last(arm):
    # A copy already answered draws the other plain word, as a new packet
    # does: mon 4064.474 X27, 4068.219 V27 to one chirp. The same word twice
    # says nothing was decoded (k0003 1526.161 V27, 1527.411 X27 to v13).
    m, _ = machine(role='irs')
    words = []
    for frame in ack_greeting(arm):
        p = propose_ack(m, frame)
        row = [e for e in m.link_events if e['event'] == 'normal-answer'][-1]
        assert row['word'] == p.word != row['register'] == m._register
        assert row['status'] == row['counter'] == frame.observation.frame.status.byte
        words.append(p.word)
        m.keyed()
        assert m._register == p.word and m.keyed_ack['register'] == row['register']
    assert words == ['X27', 'V27'] * 5


def test_a_refused_key_leaves_the_register_where_it_was():
    m, _ = machine(role='irs')
    frames = ack_greeting('2200')
    assert propose_ack(m, frames[0]).word == 'X27'
    m.refused('deadline')
    assert m._register == 'V27' and m._last_ack is None
    assert propose_ack(m, frames[1]).word == 'X27'
    m.keyed()
    assert m._register == 'X27'
    assert propose_ack(m, frames[2]).word == 'V27'


@pytest.mark.parametrize('keyed,value,expected', [
    (0, 13, 'X27'),   # k0003 1462.187: v13 behind the grant's V27
    (1, 13, 'V27'),   # S2 3.112: a rung behind X27 that asks for no change of form
    (1, 5, 'V27'),
    (0, 12, 'T27'),   # k0003 1484.310, S2 0.612, S5a 11.039
    (1, 12, 'T27'),
    (1, 10, 'T27'),   # k0003 1486.810
    (1, 60, 'U27'),   # k0003 1463.437
    (2, 61, 'U27'),   # k0003 1490.237 behind V27
    (1, 48, 'U27'),   # S3 4.350
    (1, 53, 'U27'),   # o0802 1722.410
    (1, 37, 'V27'),   # k0003 1540.461
])
def test_a_robust_short_draws_its_word_from_the_register(keyed, value, expected):
    m, _ = machine(role='irs')
    for frame in ack_greeting('1151')[:keyed]:
        propose_ack(m, frame)
        m.keyed()
    assert m._register == ('V27', 'X27', 'V27')[keyed]
    p = propose_ack(m, short(1600000, value))
    assert (p.word, p.peer_control) == (expected, value)
    m.keyed()
    assert m._register == expected


def test_a_second_copy_of_a_short_draws_a_changed_word_even_after_u27():
    # WS8EOC-80 12-11 06:02Z: U27 again to a decoded v53/B read as nothing
    # decoded, twenty-four times running.
    m, _ = machine(role='irs')
    propose_ack(m, ack_greeting('1151')[0])
    m.keyed()
    words = []
    for i, value in enumerate((13, 13, 60, 60)):
        words.append(propose_ack(m, replace_header(short(1600000 + i*60000, value), 'AB'[i % 2])).word)
        m.keyed()
    assert words == ['V27', 'X27', 'U27', 'X27']


def replace_header(registered, header):
    return RegisteredObservation(replace(registered.observation, header=header), registered.outcome)


def test_the_register_starts_again_at_v27_when_we_have_sent():
    # k0003 1474.961, S2 9.032: X27 to the first v13 of a turn we granted.
    m, _ = machine(role='irs')
    for frame in ack_greeting('2200')[:1]:
        propose_ack(m, frame)
        m.keyed()
    assert m._register == 'X27'
    p = propose_ack(m, body(2200000, b'', 0x40))
    assert p.state == State.ISS_GRANT and p.ack_reason is None
    m.keyed()
    assert m._register == 'V27'
    p = propose_ack(m, ack_frame(2300000, b'next turn', 1))
    assert p.word == 'X27'
    m.keyed()
    assert m.state == State.IRS_ANSWER


@pytest.mark.parametrize('status', (0x61, 0x62, 0x63))
def test_chirps_and_longs_draw_the_plain_words(status):
    m, _ = machine(role='irs')
    words = []
    for i, (byte, kind) in enumerate(((status, Kind.CHIRP), (status, Kind.CHIRP),
                                      (status + 1 & 0x63 | 0x60, Kind.CHIRP), (0x60, Kind.LONG))):
        p = propose_ack(m, ack_frame(1600000 + i*180000, b'RMS Trimode', byte, kind))
        words.append(p.word)
        m.keyed()
    assert words == ['X27', 'V27', 'X27', 'V27']


def test_the_acknowledgement_policies_are_gone():
    for name in ('normal_ack', 'long_ack', 'chirp_ack', 'first_ack', 'chain_reset',
                 'ack_flip', 'peer_ack', 'ladder_admit'):
        with pytest.raises(TypeError):
            machine(**{name: 'x27'})


def test_x27_to_v7_takes_it():
    # k0003 1454.737 X27: the caller goes on to v38.
    m, _ = machine()
    m.seed_opening([dict(audio_start=0, value=7)], [], values=(7, 38))
    m.observe(word('X27', round(.92 * FS), responds_to=0))
    event = [e for e in m.link_events if e['event'] == 'IssAck'][-1]
    assert (event['word'], event['heard'], event['verdict']) == ('X27', None, 'ack')
    p = m.decide(round(1.25 * FS) - m.lead)
    assert (p.kind, p.value, p.header, p.stream_sample) == (Kind.SHORT, 38, 'A', round(1.25 * FS))
    v38 = m.keyed()
    # The same word again says v38 was not decoded, and it goes again.
    m.observe(word('X27', v38.stream_sample + round(.92 * FS), responds_to=v38.stream_sample))
    event = [e for e in m.link_events if e['event'] == 'IssAck'][-1]
    assert (event['heard'], event['verdict']) == ('X27', 'repeat')
    m.silence(v38.stream_sample + round(1.25 * FS) - m.lead)
    assert (m._next.value, m._next.header, m._next.repeat) == (38, 'B', True)


@pytest.mark.parametrize('name', ['T27', 'V27', 'W27', 'U27'])
def test_v7_goes_again_until_the_callee_keys_x27(name):
    # K4MSU-80 12-10 17:28Z and 12-11 06:37Z: T27 to every v7 until X27 8.45 s
    # after the first; v38 on the first T27 drew Z27 ten times and no greeting.
    m, _ = machine()
    m.seed_opening([dict(audio_start=0, value=7)], [], values=(7, 38))
    m.observe(word(name, round(.92 * FS), responds_to=0))
    event = [e for e in m.link_events if e['event'] == 'IssAck'][-1]
    assert (event['word'], event['verdict']) == (name, 'repeat')
    p = m.decide(round(1.25 * FS) - m.lead)
    assert (p.kind, p.value, p.header, p.stream_sample) == (Kind.SHORT, 7, 'B', round(1.25 * FS))
    v7 = m.keyed()
    m.observe(word('X27', v7.stream_sample + round(.92 * FS), responds_to=v7.stream_sample))
    p = m.decide(v7.stream_sample + round(1.25 * FS) - m.lead)
    assert (p.kind, p.value, p.header) == (Kind.SHORT, 38, 'A')


@pytest.mark.parametrize('value', [7, 38])
def test_z27_to_an_opening_short_asks_for_it_again(value):
    m, _ = machine()
    m.seed_opening([dict(audio_start=0, value=value)], [], values=(value,))
    m.observe(word('Z27', round(.92 * FS), responds_to=0))
    event = [e for e in m.link_events if e['event'] == 'IssAck'][-1]
    assert (event['word'], event['verdict']) == ('Z27', 'refused')
    assert m.state == State.ISS_LADDER and m.index == 0
    m.silence(round(1.25 * FS) - m.lead)
    assert m._next.kind == Kind.SHORT and m._next.value == value


@pytest.mark.parametrize('held,header', [(False, 'B'), (True, 'A')])
def test_held_call_phase_repeats_v6a_not_v6b(held, header):
    m, _ = machine(role="iss")
    m.seed_opening([dict(audio_start=i*60000, value=v, header='A')
                    for i, v in enumerate((6, 9, 8))], [], values=(6, 9, 8))
    m.call_held = held
    m.silence(3*60000)
    assert (m._next.value, m._next.header, m._next.repeat) == (6, header, True)
