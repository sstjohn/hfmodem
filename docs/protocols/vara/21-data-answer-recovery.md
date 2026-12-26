<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# DATA acknowledgements and lost-answer recovery

Measured in peer-to-peer and Kestrel-to-peer BW2300 exchanges on 2026-09-19. Silence
after DATA is not a request to repeat it.

A missing answer is ambiguous: the peer may have received DATA and advanced, or
may still be missing it. Preserve the outstanding bytes and ask for state.
Only a decoded negative answer licenses a DATA retransmission. Energy, duration,
and a turn request alone do not establish delivery.

That is the rule for the station that sent the DATA. The station that receives must
not rely on it: a sender may take a turn request behind its DATA, or behind its query,
as the acknowledgement, and retire the bytes. Seen twice at BW500, 2026-10-21 and
2026-11-08. While DATA is due or unread a receiver therefore answers with the NAK and
asks for the turn afterwards, also when it wants the turn only to disconnect in.

With CHAT ON, the eleven-symbol control frame 0 can both acknowledge the
last over and ask for the turn. In the BW500 overlap recording of 2026-10-18,
the called station queued its data at 22.32 s, continued each full over and
sent frame 0 at 56.575 s, 0.145 s after the caller's last over. The caller
granted the turn. Kestrel accepts this combined answer only for a final over,
within two seconds of DATA or its query on both the clock and the receive stream.

In the BW500 recordings of 2026-10-21, a missed retry drew silence until
the sender queried with 289/331. The caller answered with 60/1117 before it
had read any of the delivery and 61/541 after it had read an over. In both
cases the sender repeated at level 3 after the missed level 5 transmission.

## Observed exchanges

The descriptors below use the existing `vara_frames` seed offset / preadvance
notation. These are HF observations; the VARA FM connection-request article by
Billy Penley describes a different exchange.

| Situation | Caller action | Responder answer | Result |
| --- | --- | --- | --- |
| Intact intermediate answer | Decode the eight-symbol two-tone continue | — | Retire exactly one pending block, send the next |
| Lost intermediate answer | Called-keyed 60/683 or 60/745, according to the keyed over | Called-keyed 288/1 | Pending DATA was received; advance exactly once |
| Lost intermediate answer with a speed decrease | Same phased query | Called-keyed 288/311 | Pending DATA was received; lower the next record one step and repack unsent bytes |
| DATA itself unread | Same query, pending bytes retained | Called-keyed 288/1117 (`SESSION_OVER_NAK_RESPONDER`) | Retain the block; retransmission is now justified |
| Lost short-final answer, no further blocks queued | Called-keyed 60/683 or 60/745 | Fresh caller-keyed responder turn request | Send called-keyed 60/807 (`SESSION_DRAINED`); retire pending only after that handover transmits |
| Query or its answer also unreadable | Repeat the same pending block's query, bounded | No valid positive answer | Never advance or blindly replay DATA; stop querying at the local budget and retain the link until no-decode loss |

Both wide bandwidths, 2300 and 2750, have recorded delivered-DATA and
missing-DATA evidence. A recorded BW2300 exchange with four lost answers reproduced the prior
BW2750 sequence: queries 683, 745, 683, 745; replies 1, 1, 1, 311.
The query carries the phase of the last DATA over keyed, including a short
final. The first over after a turn change has phase zero. Each subsequent
keying flips the phase. A pair counts once and a resend after a NAK counts
as a new over. Queries, refused writes and unrelated idles leave it unchanged.

| Query stream | Phase 0 | Phase 1 |
|---|---|---|
| Caller, 32 symbols | 60/683 | 60/745 |
| Answerer, 32 symbols | 288/683 | 288/745 |
| Caller, 16 symbols | 61/331 | 61/361 |
| Answerer, 16 symbols | 289/331 | 289/361 |
| Either station, 8 symbols | Frame 11 | Frame 12 |

With a synchronized count, a matching phase asks for the previous answer.
A change identifies an unread over, even when its text repeats. The BW2300
AA5AF and WC9P-10 exchanges and the BW2750 KC9GHZ exchange include 288/745
after short finals. At BW500 frame 12 can also be an idle poll outside a
continued delivery.

Both frames of a pair share a phase. At levels 1–4, a late matching
query after one full frame can also name a pair whose second frame was
silent. The receiver requests the pair and checks the retry against the
delivered prefix. A NAK ends any earlier run of known single frames.

A NAK of an answer carries no phase. Without a trusted comparison, the
receiver accepts matching retry pieces through the previous boundary,
records the undecided bytes once and delivers only the new suffix.
A shorter final can identify new text. When a retry restarts, the text must
match exactly one position, either the cursor or the restart point.
If both or neither match, the receiver closes with R8 without answering.

A recorded exchange with a lost DATA and a lost retry ACK exposed the retry case; see
[lower-record recovery](../../implementation/vara/24-lower-record-recovery.md).

On wide links the caller’s first intermediate query is due 1.8 seconds after DATA
unkey. Each reply has a 4.5-second window. At every bandwidth either station
can send up to 18 intermediate or final queries per transmitted over, or
seven in chat. The [60-second no-decode clock](20-peer-turn-measurements.md)
can close the link sooner. Decoded idles and NAKs renew that clock without
confirming DATA. Refused writes spend no transmission budget.

The first query the receiver hears for unread DATA can draw a 16-symbol
over-NAK, even when earlier queries were lost. A sender accepts this form
in any fresh query window before the first retry. The sender can retry
the same over up to 18 times. Each retry requires a fresh NAK and starts
its own query window.

Final-query confirmation retains the existing two-second wall/sample freshness
bounds and requires the raw receive stream's complete reply. A pre-query or stale
turn request can prompt a query but cannot itself retire DATA. At BW500 the
called station accepts the caller's 32-symbol request in this window and
retires the final over once its grant has gone out.

## Eight-symbol replies without their opening symbol

A whole-frame matcher, using the link's measured fractional frequency offset, reads
damaged eleven-symbol final ACKs. Eight-symbol continuation replies need a separate
matcher, because the receiver mute and the transport's post-transmit guard remove the
opening symbol. A generic shape detector correctly refuses a burst without that
symbol.

Three native KC9GHZ BW2300 reply windows from September 18 have all seven tail
pairs intact. They agree with three independently confirmed recorded replies
on September 19, and are the link's generated continue tail
([04 §4.2C](04-frame-block-formats.md), answer tails).
The matcher requires all seven tail pairs live, clear and exact,
an unavailable lead, an outstanding full intermediate block, and more queued
DATA. NAK and final-control vetoes precede it.

The receive cursor can begin after the missing lead. The matcher pads one symbol
of unavailable time before its analysis, allowing the intact tail to align; this
adds no evidence and reconstructs no received tone. Without it, the 05:29 UTC
session's third DATA reply could not align even with the correct tail.
The 23:17 and 23:50 UTC sessions also recover. Tests feed the exact transport
cursor crops through 512-, 4096- and 4800-sample callbacks and verify one distinct
next DATA frame, with no second advancement on a replayed bracket.

The exception reads only the link's own tail. Other unreadable short replies
take the query exchange instead of receiving an assumed ACK.

## Weak known eight-symbol answers (September 20)

K0SI's 15:05 UTC BW2300 session supplied all eight expected pairs after DATA
#4 and #6. The generic shape gate rejected them because the lead of #4 and
two pairs of #6 did not clear its 2 dB threshold. Each subsequent 288/1 query
answer confirmed the same pending block without a DATA retransmission.

For the link's own continue tail, a separate matcher requires all
seven tail pairs exact and live, the final pair clear, and at least six clear
pairs overall. An unclear lead can be ignored; a clear contradictory lead,
missing interior pair, or another link's tail cannot. The tail does not move with
the record, so the matcher runs at lowered records too; 12 of 13 KC9GHZ misses at
16:06 UTC on September 20 were at one. Eight consecutive
alignment offsets (5.3 ms) are required. The native #6 has nine such offsets.
Existing NAK and final-control vetoes still run first. This does not relax the
generic detector or teach unknown replies an ACK meaning.

The exact native receive-cursor crops, replay tests, and provenance ship under
`tests/kestrel/fixtures/k0si-weak-continue-0920/`.

## ACK with a speed decrease, and unnecessary idles (September 20)

KC9GHZ's 14:51 UTC BW2750 session answered DATA #3 and every query. Its
immediate short reply was damaged; the first query reply was an exact 288/311.
The receiver recognized it, but the state machine wrongly restricted acceptance
to one remaining short block. Four queued blocks therefore stalled the link.

Recorded caller behaviour establishes the missing meaning. With 438 bytes
still buffered, the first recorded 288/311 query reply
reduced `BUFFER` to 349 and selected level 3. The next native DATA frame had a valid
CRC and contained the next 47 bytes, starting at byte 178 of the queued message.
A short DOWN-pair ACK had the same result without a query.
Repeated 288/311 answers descended from level 3 to 2 at BW2750, and from levels 4 through
1 at BW2300, retiring exactly 89, 47, and 22 bytes at successive boundaries.
Thus 288/311 acknowledges the pending DATA and requests a relative speed decrease;
it is not a NAK or merely a closing-block marker.

The wideband sender repacks only the unsent current delivery, preserves later
host writes, and holds the requested lower record through that delivery. This
also honors a peer decrease when the operator requested initial level 4. Explicit
lower-target ladders keep their own behavior. A refused transmission
retains the repacked bytes and their planned records. Strict query freshness,
full-payload matching, and pending-block identity checks remain required.
The partial long-answer reader schedules its next scan at the reply's tail.

Earlier in the same session, noise behind two CRC-clean greeting blocks exceeded
the window detector's 0.4 relative spectral-peakiness threshold (about 0.53 and
0.52), falsely holding their ACKs. The gateway's first subsequent idles each fit
31/31 tones. A complete, fresh, called-keyed idle at the early cadence, before a
second DATA frame could finish, now releases the held ACK. It requires at least
24 exact clear payload tones and a clear last tone, and is limited to 3.0–3.71 s
of held audio. A partial name or later idle keeps the existing two-idle/window
protection. This reduces the observed 7/11 s delays to the first idle; it does
not claim that the initial noise-based hold has been eliminated.

Native reply fixtures and the recorded exchanges are in
`tests/kestrel/fixtures/kc9ghz-downshift-0920/`; early idle fixtures are in
`tests/kestrel/fixtures/kc9ghz-early-idle-0920/`.
The stations measured are speed limited to the four low levels; this does not
establish higher-level or BW500 downshift behavior.

## Evidence and limits

Native, shipped control-only fixtures and source sample boundaries are under
`tests/kestrel/fixtures/data-replies-0919/`. Full development artifacts
are not required at runtime.

- Recorded BW2300 clean and four-intermediate-ACK-loss recordings: 393 bytes caller to
  responder and 230 bytes back, exactly, empty buffers and clean disconnects.
- Recorded BW2300 missing-DATA recording: the responder had delivered zero payload bytes and both peers were
  connected at the intact query; its 288/1117 reply matched all 32 symbols.
  The stations recovered all bytes, initially retransmitting at a lower record.
- Recorded BW2300 short-final ACK-loss recording: damaged initial ACK, then exact
  query/request/drained controls and 79/230 exact host bytes.
- Kestrel BW2300 B2F clean and two-ACK-loss runs: 235 outgoing and 645 incoming
  message bytes, exact in both directions. Independent recording/actual-RX audit
  verifies both ACK erasures, phased queries, intact positive replies and three
  distinct CRC-clean body frames. No DATA repeats or audio errors.

The two-ACK-loss B2F run used the production CLI defaults. Existing
`--no-data-retries` and `--probe-intermediate-query` options remain accepted for
script compatibility; wideband state queries no longer require them.

These results do not cover RF fading. Recovery includes the base-record wideband
caller states measured here and the [qualified lower
records](../../implementation/vara/24-lower-record-recovery.md). Unsupported
bandwidth/record/queue states close with bytes unconfirmed rather than speculatively
retransmitting or advancing them. Fresh solicited NAKs at a full base frame can now
trigger the measured [lower-record repacketization](23-nak-repacketization.md); other
NAK retries retain the current record and block geometry.

A BW500 NAK too weak for its tones to be counted is read whole, by its power against
every other answer to the query, when the next query comes due. The retry then goes
in that query's place.
