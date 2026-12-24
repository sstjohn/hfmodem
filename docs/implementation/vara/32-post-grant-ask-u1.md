<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# The caller's post-grant poll window

A responder that receives a turn grant leaves room for the caller's poll before it
asks for the turn. The request is the caller-keyed 32-symbol
`SESSION_TURN_REQUEST_RESPONDER`, retries included.

## Scheduling rule

After a responder grant, a queued request waits for either a complete caller
frame-1 poll plus the normal 0.100 s turnaround, or the missing-poll window.
The latter is 1.065 s from grant completion: the 0.295 s start gap,
0.470 s for all eleven poll symbols, 0.100 s turnaround, and the 0.200 s
receive-clock allowance that the release-answer wait also uses. Expiry does
not override a live receive gate, an unfinished DATA read, or a band that has
not been quiet for the normal turnaround. Stream debt, host writes, and timer
service all use the same ask helper. This is a scheduling bound, not a VARA HF
request timer.

The connected responder feeds `_track_band` from each real receive-stream
block before servicing requests, in both normal and high-speed mode, so the quiet
guard sees a caller poll while the receive gate is closed.

The initial-turn poll reply is the eleven-symbol idle response. Its transmission
preserves the queued ask and leaves the normal gap behind that reply.

While a responder request is outstanding, the queued, post-grant `ASKED` state admits
the complete, caller-keyed frame-1 poll and its turnaround hold, then repeats the same
request. Wrong calls, frame zero, and incomplete tails are refused.

## Measured result

A seeded Kestrel/Kestrel BW500 B→A run on a filtered, noise-free channel (quarter
receive gain, 2,400-sample first-path delay, 480-sample blocks, compression OFF), at
48 kHz:

| Event at B | Samples |
|---|---|
| Grant completes, 102 blocks queued | 3,472,074 |
| Caller's delayed poll | 3,486,954–3,509,514 |
| Initial-turn idle reply | 3,512,394–3,534,954 |
| Turn request | 3,549,354–3,614,922 |
| Handover received | 3,661,290 |

Grant to handover takes **3.942 s**, and no request overlaps a caller poll.

## Recorded VARA evidence

A recorded VARA HF responder hands back after L6:
grant 40.410–40.885, caller poll 41.010–41.485,
responder burst 41.555–42.030. It establishes the post-grant poll, not an exact
queued-responder retry timer. The caller's +0.29 s re-ask in the same census
and the recorded responder turn-idle exchanges belong to other
role/release cases.

## Tests

`test_post_grant_ask_1204.py` feeds caller-poll PCM through `on_rx_stream` with the
receive gate closed. It covers normal/high-speed modes, BW500/2300/2750, and
stream-debt/timer/host-write asks, requires the complete poll's turnaround before
transmission, and compares the emitted request with the reference waveform at the
portable float tolerance. The turn replays are in
`test_responder_control_stream.py`, `test_responder_initial_greeting.py`,
`test_connected_turn_requests.py`, `test_turn_law.py`, `test_unasked_handover.py`,
`test_chat_answerer_turn_ask.py` and `test_vara_interop.py`.
