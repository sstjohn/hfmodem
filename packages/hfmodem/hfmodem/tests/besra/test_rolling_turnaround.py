# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A corrected payload does not mean the peer has finished transmitting."""

import numpy as np
import pytest

from hfmodem.besra.phy.demodulator import DecodedFrame, Demodulator, SAMPLE_RATE, frame_span
from hfmodem.besra.phy.modulator import render_frame
from hfmodem.besra.radio import RollingDecoder
from hfmodem.core.resample import to_card


@pytest.mark.parametrize("frame_type", [0x50, 0x51])
@pytest.mark.parametrize("rate", [12000, 48000])
@pytest.mark.parametrize("trailer_ms", [0, 100, 200])
@pytest.mark.parametrize("phase_ms", [0, 25, 50, 75])
@pytest.mark.parametrize("block_ms", [10, 100])
def test_correctable_truncated_data_waits_before_turnaround(
        frame_type, rate, trailer_ms, phase_ms, block_ms):
    # The 257-byte reverse transfer starts with this full 128-byte frame.
    # RS can recover its final symbols from the decoder's synthetic flush pad,
    # while the peer is still keyed and cannot hear an immediate DATAACK.
    payload = bytes(range(255, 127, -1))
    frame = render_frame(frame_type, payload=payload, session_id=0x5E,
                         trailer_ms=trailer_ms)
    lead = round((0.85 + phase_ms / 1000) * SAMPLE_RATE)
    audio = np.concatenate([np.zeros(lead), frame,
                            np.zeros(SAMPLE_RATE)]).astype("<i2")
    cut = lead + int(4.25 * SAMPLE_RATE)
    early = Demodulator().decode(np.concatenate([audio[:cut], np.zeros(4800)]))
    assert any(f.ok and f.payload == payload for f in early)
    assert cut < lead + len(frame)

    if rate != SAMPLE_RATE:
        audio = to_card(audio, SAMPLE_RATE)
    got = []
    now = 0
    receiver = RollingDecoder(
        Demodulator(), lambda pos, f: got.append((now / rate, pos, f)),
        resample=rate != SAMPLE_RATE)
    block = rate * block_ms // 1000
    for start in range(0, len(audio), block):
        chunk = audio[start:start + block]
        now = start + len(chunk)
        receiver.push(chunk)
        receiver.pump()

    assert len(got) == 1
    at, pos, decoded = got[0]
    assert decoded.ok and decoded.type == frame_type and decoded.payload == payload
    body_end = (pos + frame_span(decoded.type)) / SAMPLE_RATE
    tx_end = (lead + len(frame)) / SAMPLE_RATE
    assert at >= tx_end, "ACK would overlap the peer's TX, including its trailer"
    # Keep the settling margin after the entire transmission, allowing 10 ms
    # for header acquisition/filter alignment against the rendered sample count.
    assert at >= tx_end + RollingDecoder.FRAME_MARGIN_S - 0.01
    # An unknown peer may use the full 200 ms setting plus the mandatory symbol.
    assert at - body_end <= (0.210 + RollingDecoder.FRAME_MARGIN_S
                             + RollingDecoder.STEP_S + block / rate)


@pytest.mark.parametrize("trailer_ms", [0, 1, 100, 200, None])
@pytest.mark.parametrize("rate", [12000, 48000])
@pytest.mark.parametrize("ok", [False, True])
def test_turnaround_boundary_includes_peer_trailer(trailer_ms, rate, ok):
    # Exercise the exact sample boundary without depending on a lucky poll phase.
    # Failed frames can trigger NAKs and require the same protection as ACKs.
    frame = DecodedFrame(type=0x50, session_id=0x5E, ok=ok, offset=12000)

    class Decoded:
        def decode(self, window, at=0):
            return [frame]

    got = []
    kwargs = {} if trailer_ms is None else {"peer_trailer_ms": trailer_ms}
    rx = RollingDecoder(Decoded(), lambda pos, f: got.append(f),
                        resample=rate != SAMPLE_RATE, **kwargs)
    setting = 200 if trailer_ms is None else trailer_ms
    trailer_samples = (1 + (setting + 9) // 10) * 120
    release = (frame.offset + frame_span(frame.type) + trailer_samples
               + round(RollingDecoder.FRAME_MARGIN_S * SAMPLE_RATE)) * (rate // SAMPLE_RATE)
    rx.push(np.zeros(release - 1))
    rx.pump()
    assert not got
    rx.push(np.zeros(1))
    rx.pump()
    rx._decode()  # A poll exactly here must be safe; cadence may only add delay.
    assert got == [frame]
    rx._decode()
    assert got == [frame]


@pytest.mark.parametrize("trailer_ms", [-1, 201, 1.5])
def test_invalid_peer_trailer_is_rejected(trailer_ms):
    with pytest.raises(ValueError, match="peer trailer"):
        RollingDecoder(None, None, peer_trailer_ms=trailer_ms)


def test_late_decode_cannot_answer_inside_a_newer_frame():
    # Seeded Besra/Besra fading diagnostic, caller A: the 0x42 header at
    # 47.981 s first decodes at 54.400 s, after 0x43 was delivered at 51.145 s.
    # The peer's 0x40 DATA is on air from 52.150 through 56.585 s.
    old = DecodedFrame(type=0x42, session_id=0x5E, ok=True,
                       offset=round(47.9808333333 * SAMPLE_RATE))
    delivered = DecodedFrame(type=0x43, session_id=0x5E, ok=True,
                             offset=round(49.5358333333 * SAMPLE_RATE))
    current = DecodedFrame(type=0x40, session_id=0x5E, ok=False,
                           offset=round(52.4459166667 * SAMPLE_RATE))

    class Decoded:
        frames = [delivered]

        def decode(self, window, at=0):
            from dataclasses import replace
            return [replace(f, offset=f.offset - at) for f in self.frames]

    demod = Decoded()
    got = []
    observed = []
    rx = RollingDecoder(demod, lambda pos, f: got.append((rx._n, f.type)),
                        on_observed=lambda pos, f: observed.append((rx._n, f.type)),
                        resample=False)
    for now, frames in [(51.145, [delivered]),
                        (54.400, [old, delivered, current]),
                        (57.000, [old, delivered, current])]:
        demod.frames = frames
        rx.push(np.zeros(round(now * SAMPLE_RATE) - rx._n))
        rx.pump()
    assert got == [(round(51.145 * SAMPLE_RATE), 0x43),
                   (round(57.000 * SAMPLE_RATE), 0x40)]
    assert observed == [(round(51.145 * SAMPLE_RATE), 0x43),
                        (round(57.000 * SAMPLE_RATE), 0x42),
                        (round(57.000 * SAMPLE_RATE), 0x40)]


@pytest.mark.parametrize("reacquire", [False, True])
def test_earlier_reply_waits_for_every_acquired_frame(reacquire):
    old = DecodedFrame(type=0x24, session_id=0x5E, ok=True, offset=SAMPLE_RATE)
    current = DecodedFrame(type=0x50, session_id=0x5E, ok=False, offset=3 * SAMPLE_RATE)

    class Decoded:
        frames = [old, current]

        def decode(self, window, at=0):
            return self.frames

    demod = Decoded()
    got = []
    rx = RollingDecoder(demod, lambda pos, f: got.append(f), resample=False)
    rx.push(np.zeros(4 * SAMPLE_RATE))
    rx.pump()
    assert not got, "an old verdict must not key a reply during a newer DATA"
    demod.frames = []  # Fading can hide the acquired header in later windows.
    rx.push(np.zeros(SAMPLE_RATE))
    rx.pump()
    assert not got, "losing the header must not clear its airtime bound"
    # Only a fresh verdict with the whole body present can report the failure.
    demod.frames = [current] if reacquire else []
    rx.push(np.zeros(3 * SAMPLE_RATE))
    rx.pump()
    assert got == ([old, current] if reacquire else [old])


def test_success_during_holdback_survives_memory_reset():
    frame = DecodedFrame(type=0x50, session_id=0x5E, ok=True,
                         offset=SAMPLE_RATE, payload=b"combined")

    class Decoded:
        def decode(self, window, at=0):
            from dataclasses import replace
            # A memory-ARQ success clears its combining state. The following
            # window may therefore fail to recover the same payload.
            result = replace(frame)
            frame.ok = False
            frame.payload = b""
            return [result]

    got = []
    rx = RollingDecoder(Decoded(), lambda pos, f: got.append(f), resample=False)
    rx.push(np.zeros(5 * SAMPLE_RATE))
    rx.pump()
    assert not got
    rx.push(np.zeros(SAMPLE_RATE))
    rx.pump()
    assert len(got) == 1 and got[0].ok and got[0].payload == b"combined"


def test_failure_does_not_retire_an_earlier_success():
    # A guessed header ahead of a weak real frame must not prevent its recovery.
    early = DecodedFrame(type=0x42, session_id=0x5E, ok=True, offset=SAMPLE_RATE)
    later = DecodedFrame(type=0x43, session_id=0x5E, ok=False,
                         header_only=True, offset=3 * SAMPLE_RATE)

    class Decoded:
        frames = [later]

        def decode(self, window, at=0):
            return self.frames

    demod = Decoded()
    got = []
    rx = RollingDecoder(demod, lambda pos, f: got.append(f), resample=False)
    rx.push(np.zeros(5 * SAMPLE_RATE))
    rx.pump()
    demod.frames = [early, later]
    rx._decode()
    assert got == [later, early]


@pytest.mark.parametrize("live", [False, True])
def test_observation_keeps_late_frames_without_rewinding_arq(live):
    early = DecodedFrame(type=0x42, session_id=0x5E, ok=True,
                         offset=SAMPLE_RATE, payload=b"old")
    later = DecodedFrame(type=0x43, session_id=0x5E, ok=True,
                         offset=3 * SAMPLE_RATE, payload=b"new")

    class Decoded:
        frames = [later]

        def decode(self, window, at=0):
            return self.frames

    demod = Decoded()
    observed, answered = [], []
    rx = RollingDecoder(
        demod, (lambda pos, f: answered.append(f)) if live else None,
        on_observed=lambda pos, f: observed.append(f), resample=False)
    rx.push(np.zeros(5 * SAMPLE_RATE))
    rx.pump()
    demod.frames = [early, later]
    rx._decode()
    rx._decode()
    assert observed == [later, early], "late acquisition is still a real observation"
    assert answered == ([later] if live else []), "stale observations cannot answer ARQ"
    assert rx._frames == 2


@pytest.mark.parametrize("header_only", [False, True])
def test_partial_failure_is_not_saved_as_a_complete_verdict(header_only):
    frame = DecodedFrame(type=0x50, session_id=0x5E, ok=False,
                         header_only=header_only, offset=SAMPLE_RATE)

    class Decoded:
        frames = [frame]

        def decode(self, window, at=0):
            return self.frames

    demod = Decoded()
    observed, answered = [], []
    rx = RollingDecoder(demod, lambda pos, f: answered.append(f),
                        on_observed=lambda pos, f: observed.append(f), resample=False)
    rx.push(np.zeros(4 * SAMPLE_RATE))
    rx.pump()
    assert not observed and not answered
    demod.frames = []
    rx.push(np.zeros(2 * SAMPLE_RATE))
    rx.pump()
    assert not observed and not answered, "a cut window's failure never became a verdict"
    from dataclasses import replace
    complete = replace(frame, ok=True, header_only=False, payload=b"complete")
    demod.frames = [complete]
    rx._decode()
    rx._decode()
    assert observed == answered == [complete]


def test_complete_failure_survives_the_trailer_holdback():
    frame = DecodedFrame(type=0x50, session_id=0x5E, ok=False,
                         header_only=True, offset=SAMPLE_RATE)

    class Decoded:
        frames = [frame]

        def decode(self, window, at=0):
            return self.frames

    demod = Decoded()
    got = []
    rx = RollingDecoder(demod, lambda pos, f: got.append(f), resample=False)
    body_settled = frame.offset + frame_span(frame.type) + round(.1 * SAMPLE_RATE)
    rx.push(np.zeros(body_settled))
    rx.pump()
    assert not got, "the body is complete but the peer's trailer may still be on air"
    demod.frames = []
    rx.push(np.zeros(rx._peer_trailer_samples))
    rx.pump()
    rx._decode()
    assert got == [frame], "a complete-body failure remains valid through the trailer"


@pytest.mark.parametrize("header_only", [False, True])
@pytest.mark.parametrize("manual_break", [False, True])
@pytest.mark.parametrize("queued", [False, True])
def test_unreadable_response_survives_retirement_and_waits_for_peer(
        header_only, manual_break, queued):
    from dataclasses import replace

    from hfmodem.besra.arq import session as S
    from hfmodem.tests.besra.test_arq_robustness import Pair

    pair = Pair()
    pair.connect()
    irs = pair.responder
    old = DecodedFrame(type=0x42, session_id=irs._session, ok=True,
                       offset=SAMPLE_RATE, payload=b"stale")
    accepted = replace(old, type=0x43, offset=3 * SAMPLE_RATE, payload=b"accepted")
    unreadable = replace(old, type=0x50, offset=5 * SAMPLE_RATE,
                         payload=b"", ok=False, header_only=header_only)

    class Decoded:
        frames = [accepted]

        def decode(self, window, at=0):
            return [replace(f, offset=f.offset - at) for f in self.frames]

    def receive(pos, frame):
        irs.on_receive(frame.type, frame.payload, frame.session_id, frame.ok,
                       header_only=frame.header_only)

    demod = Decoded()
    observed = []
    rx = RollingDecoder(demod, receive, resample=False,
                        on_observed=lambda pos, f: observed.append(pos))

    def advance(to):
        rx.push(np.zeros(to - rx._n))
        rx.pump()
        rx._decode()  # Test exact boundaries independently of the poll cadence.

    advance(5 * SAMPLE_RATE)
    assert bytes(pair.obs_b.received) == b"accepted"
    before = list(pair.relay.log)
    if queued:
        irs.queue_data(b"reply waiting for IDLE")
    if manual_break:
        irs.request_break()
    assert pair.relay.log == before, "host arrival is not a response slot"

    # A late success must not answer over the current failed DATA. Acquiring
    # that DATA early holds airtime but cannot yet establish a failed body.
    demod.frames = [old, unreadable]
    advance(6 * SAMPLE_RATE)
    assert pair.relay.log == before
    body_settled = (unreadable.offset + frame_span(unreadable.type)
                    + round(rx.FRAME_MARGIN_S * SAMPLE_RATE))
    advance(body_settled)
    assert pair.relay.log == before
    # Once complete, losing the header during the trailer must not lose its NAK.
    demod.frames = []
    release = body_settled + rx._peer_trailer_samples
    advance(release - 1)
    assert pair.relay.log == before, "no response during the peer's trailer"
    advance(release)
    responses = pair.relay.log[len(before):]
    assert len(responses) == 1, "retire the stale success, answer the current failure"
    who, ft = responses[0]
    assert who == "K7ABC"
    # ardopcf's explicit pending BREAK may replace a complete DATA's NAK;
    # a guessed header never spends that request. Queued data alone cannot.
    if manual_break and not header_only:
        assert ft == S.BREAK
        assert not irs._break_requested
    else:
        assert S._is_datanak(ft)
        assert irs._break_requested == manual_break
    assert bytes(pair.obs_b.received) == b"accepted"
    assert observed == [accepted.offset, old.offset, unreadable.offset]
    rx._decode()
    assert pair.relay.log == before + responses
