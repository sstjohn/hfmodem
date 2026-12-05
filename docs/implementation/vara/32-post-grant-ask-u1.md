<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# U1: reserve the caller's post-grant poll window

Round 2 replaces the intentionally red scheduling regression from `7083c78b6`
with a bounded peer-air exclusion rule. The responder's request remains the
same caller-keyed 32-symbol `SESSION_TURN_REQUEST_RESPONDER`, including retries.
No frame generator, receive threshold, TX exclusion, or echo guard changes.

## Scheduling rule

After a responder grant, a queued request waits for either a complete caller
frame-1 poll plus the normal 0.100 s turnaround, or the missing-poll window.
The latter is 1.065 s from grant completion: the existing 0.295 s start gap,
0.470 s for all eleven poll symbols, 0.100 s turnaround, and the 0.200 s
receive-clock allowance already used by the release-answer wait. Expiry does
not override a live receive gate, an unfinished DATA read, or a band that has
not been quiet for the normal turnaround. Stream debt, host writes, and timer
service all use the same ask helper.

The initial-turn poll reply remains the existing eleven-symbol idle response.
Its successful transmission now preserves the queued ask that generic keying
otherwise clears, and leaves the normal gap behind that reply. Without this,
the first repair avoided the collision but waited a whole idle tick to
rediscover the queue (13.642 s grant-to-handover in the diagnostic cell).

This is a scheduling bound, not a newly claimed VARA HF request timer.
The conductor authorized the universal peer-air rule without waiting for a
recording of a queued stock responder in this exact state.

## Reproduction and measured result

Original evidence: `kestrel-triage-20261204/U1-VERDICT.md` and
`u1-rerun/analysis/events-focus.jsonl`. The original source pin is `25afb7033`;
cell `939892207b0d0c3564054d0337a727aa64299e8b53341ee2af328c40cc3e9dfe`,
root seed `00000000000000000000000020261203`, replicate 0. This is the
Kestrel/Kestrel BW500 B→A filtered no-noise control, quarter receive gain,
2,400-sample first-path delay, 480-sample blocks, compression OFF, and the
original 120-second throughput budget.

At 48 kHz, B completes its grant at 3,472,074 with 102 blocks queued. A's poll
occupies [3,484,554, 3,507,114); its delayed arrival at B is
[3,486,954, 3,509,514). Previously B keyed at 3,486,474, before the poll could
open B's receive gate. The identical retry finally obtained the caller's
handover at 4,645,771: **24.452 s** after grant completion.

The final candidate keys the same request over [3,549,354, 3,614,922), after
the unchanged initial-turn idle reply [3,512,394, 3,534,954). A recognizes the
request at 3,618,762 and B receives the handover at 3,661,290. The seeded
grant-to-handover stall is **3.942 s**, down from **24.452 s**.

All 100,896 journal events before the original collision start match exactly.
All seven emitted requests are still exactly 65,568 samples; their PCM matches
the original request with `rtol=1e-10`, `atol=1e-12`. None of the pre-cutoff
requests overlaps a caller poll. The original administrative throughput
deadline remains the outcome; infrastructure and cleanup are both `ok`.
The diagnostic's derived cell ID is
`f82d97fdf32d140f78e704f7dd1134fb5de5c49b4ab9d42734ce973d4a854401`.

The diagnostic run uses a fresh directory and a private copy of the existing
staged harness. Its candidate receipt verifies the complete runtime source
fingerprint, including the working patch, before endpoint launch. It retains
the original channel seeds, channel parameters, workload, and deadlines, with
new endpoint provenance and a derived diagnostic cell ID. It does not replace
the historical result, claim a new interop admission, or regenerate references.

## Secondary receive correction

The initial-turn state previously excluded caller polls while a responder
request was outstanding: the ordinary released-turn reader excluded initial
turns, and the special initial-turn poll reader required `PEER`, not `ASKED`.
The queued, post-grant `ASKED` case now admits only the existing complete,
caller-keyed frame-1 matcher and its turnaround hold. It repeats the same
request; frame 0 is not newly admitted by that state change. Wrong calls,
frame zero, and incomplete tails remain negative tests.

This closes a concrete state-machine hole consistent with the retained run's
unrecognized eleven-symbol poll. The retained B trace did not instrument that
poll's decoder, so it cannot prove that this was its only receive impediment.
No weaker symbol threshold or broader acquisition change was made.
The retained filtered `rx-b.f64le` crop [4,014,955, 4,092,715) also passes a
reduced replay in this outstanding-request state: the identical request keys
35,520 samples into the crop, 0.120 s after the delayed poll ends. This is not
a claim to have reconstructed all historical native state.

## Recorded VARA evidence and limits

A recorded VARA HF responder hands back after L6:
grant 40.410–40.885, caller poll 41.010–41.485,
responder burst 41.555–42.030. It establishes the post-grant poll, not an exact
queued-responder retry timer. The caller's +0.29 s re-ask in the same census
and the recorded responder turn-idle exchanges belong to other
role/release cases. The implementation preserves established request forms.

The reduced U1 tests retain exact timing coordinates and queue/role state;
they are not a bit-exact channel replay. Their tick fixture now initializes
recent progress, matching the delivered DATA in U1, so a synthetic zero
progress epoch cannot substitute an inactivity close for the scheduling path.
The original artificial 60-second hold is removed.

## Validation

macOS, `nice -n 19`, one pytest process, OMP/OpenBLAS/MKL/vecLib/NumExpr/BLIS
and Numba caps all 1. Only the touched Kestrel/VARA behavior and turn replays:

- `test_post_grant_ask_1204.py`
- `test_responder_control_stream.py`
- `test_responder_initial_greeting.py`
- `test_connected_turn_requests.py`
- `test_turn_law.py`
- `test_unasked_handover.py`
- `test_chat_answerer_turn_ask.py`
- `test_vara_interop.py`

Final focused result: **249 passed, 1 skipped in 309.73 s**. The existing skip
needs a new muted-head
BW2300 recording; its witness does not support the old negative assertion.
Recorded replay and interop expectations are unchanged. No devices, on-air
work, broad suites, reference regeneration, or release qualification.

Local diagnostic evidence is retained separately under
`/tmp/hfmodem-kestrel-u1-round2-final-1204/`: `run_cell.py`, `candidate.json`,
`selection.json`, `cell/result.json`, `analysis.json`, and `secondary-poll.json`.
The focused test log is `/tmp/kestrel-u1-round2-final-tests.log`.

## Round 3: feed the responder's quiet guard

Round 2's quiet guard read band history populated only by initiators. With the
responder's receive gate closed, a caller poll arriving at +0.800 s and ending
at +1.270 s therefore did not prevent an ask at +1.070 s, after the missing-poll
deadline. The mocked-band cases exercised the guard but missed its absent input.

The connected responder now feeds `_track_band` from each real receive-stream
block before servicing requests, in both normal and high-speed mode. The round 2
timers, caller-poll matcher, initial-turn reply, and request waveform remain.

The new regression feeds caller-poll PCM through `on_rx_stream` with the receive
gate closed, without substituting band history or its quiet result. It covers
normal/high-speed modes, BW500/2300/2750, and stream-debt/timer/host-write asks.
All **18 cases failed on the collision assertion before the fix**, then passed
with it. They also require the complete poll's turnaround before transmission
and compare the emitted request with the existing waveform at the portable
float tolerance.

The same eight focused files listed above, including the recorded turn replays,
finished with **267 passed, 1 existing skip in 318.15 s** on macOS. The new
cases' red and green logs are `/tmp/kestrel-u1-round3-red.log` and
`/tmp/kestrel-u1-round3-green.log`; the full focused log is
`/tmp/kestrel-u1-round3-tests.log`.

The fresh seeded diagnostic is `/tmp/hfmodem-kestrel-u1-round3-1204/`, cell
`84532cabd227bd59cbc7fe7dc45cddd4c9b25729993dfc7d4199bf2f0c68dde7`.
It retains the round 2 **3.942 s** grant-to-handover interval, all 100,896 exact
pre-collision events, and all seven 65,568-sample requests within the unchanged
PCM tolerance. No pre-cutoff request overlaps a caller poll. The outcome remains
the original administrative deadline, with infrastructure and cleanup both
`ok`. The retained secondary poll crop also still keys the identical request
at relative sample 35,520. Receipts, selection, event/PCM analysis, and the
secondary replay result are retained in that directory. All execution used
nice 19 and single-thread numerical caps, without devices or broader suites.
