<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# PACTOR-3 speed adaptation

## Entry and direction of speed requests

The receiver requests a higher transmit speed with CS4. Our `--p3-speed-up
auto` policy asks the peer to transmit faster after three consecutive cycles
delivering new payload; `hold` suppresses those outgoing requests. Neither
setting prevents us from following a CS4 received from the peer.

A granted P3 entry is SL1. An ordinary acknowledgment retains that level by
default; it does not authorize an unsolicited jump to SL3. An uninvited entry
retains its configured entry level after acknowledgment. The explicit
`--p3-traffic-sl` override remains available for experiments after entry.
If CS4 itself answers entry, the command takes precedence over that override:
the next packet is one level above the entry actually sent, bounded by the
configured maximum. Entry completion cannot reset the commanded level. A
payload packet sent at that higher level receives the same MAXTry protection
as a speed trial later in the transfer.

This fixes the ordering observed in `onair-0920-1024`: VE3KPG answered an SL1
entry with CS4, ARQ selected SL2, and entry completion reset it to the mail
preset's SL1 before rendering. Subsequent CS4s are still interpreted using the
ordinary policy; `--p3-tx-gear-hold` remains an opt-in experiment, not a proven
replacement for that policy.

Packet length is separate from speed level. Status bit 5 requests long packets
when application bytes remain queued; CS6 grants a cycle-length change. The
console enables long cycles with `--p3-mail` or explicit `--long-cycle`;
with `--no-long-cycle`, bit 5 is clear
and we do not grant incoming requests to enter long cycles. Received CS6 is
still followed to preserve the peer's clock. This is not a speed-up solicitation
flag, and changing it is not evidence that a peer will issue CS4.

## Trial and receive-error limits

The speed policy separates a sender's speed-up attempt from the
receiver's decision to ask for a lower speed. Both settings are exposed by
`hfmodem.shrike.onair`:

| Flag | Command | Default | Range | Meaning |
| --- | --- | --- | --- | --- |
| `--p3-max-try N` | MAXTry | 2 | 1–9 | Total emitted transmissions of the first packet at a trial speed |
| `--p3-max-down N` | MAXDown | 6 | 2–30 | Consecutive receive errors before requesting one lower level with CS5 |

Pass `--p3-max-try 2 --p3-max-down 6` to `python -m hfmodem.shrike.onair`
to select these defaults explicitly. Run the module with `--help` for the
station configuration required for an on-air session.

Each accepted changeover to the transmitting role resets P3 to the configured
minimum speed (SL1 by default). This is a conservative local policy: a speed
requested in an earlier transmit turn is not carried into the new one. The
changeover packet retains its fixed two-carrier format; subsequent data starts
at the minimum unless the peer requests a higher level with CS4. A refused
changeover does not reset the speed or take the transmitting role.
When a goodbye is queued behind data, acknowledged payload renews its placement
budget so a progressing SL1 transfer can drain; repeat requests do not.

MAXTry includes the original transmission: the default is one initial attempt
and one retransmission. After CS4 acknowledges the preceding packet and requests
a higher speed, the next packet is a trial.

The receiver says CS4 once per acknowledgment. CS4 takes the place of one
CS1/CS2 and moves its receiver to the next level, where it listens for the next
counter. It acknowledges that trial with the counter's own CS1 or CS2. A trial
it cannot read draws CS4 again, and a second failure draws the word of the
packet it holds, with its receiver back on the lower level. So a CS4 that
follows a CS4 is a repeat request on either counter, as a repeated CS1 or CS2
is, and so is any CS4 over a trial. We send the trial again at its level for as
long as the receiver says CS4; those copies spend no MAXTry. The held packet's
word returns the trial to the level it climbed from, where a CS4 that follows
it acknowledges again. A packet that did not climb is repeated the same way:
the receiver moves up on its own CS4 and does not read the lower level until
it has returned.

Of 128 trials recorded between September 20 and December 8, 2026, 91 were
acknowledged by their parity word and 34 drew CS4. Repeated at the trial level,
14 of 20 were then acknowledged and 6 drew the held packet's word, after which
5 were read at once at the lower level. The 14 we credited on the second CS4
all drew the held packet's word next and never an acknowledgment of the trial,
among them WS8EOC on December 8, whose trial carried the last 174 bytes of a
message. Three more trials went out one
cycle late and drew the held packet's word directly.

A CS4 answering a changeover packet opens the turn at SL3. Stock senders open
there with counter 1 (five recorded turns, and SL5 behind CS5), and the
receiver listens there: of 50 turns we opened at SL1 or SL2 behind that CS4,
none had its first packet acknowledged, against 274 of 430 opened at SL1
behind CS1. It says CS4 up to five more times and then the changeover's CS1,
with its receiver at SL2, so the opening trial returns one level. Our turn now
opens at SL3, or the configured top if lower, stays there through those CS4s
and returns one level on that CS1. Every recorded changeover packet carries
counter 0, so the turn opens on counter 1; an opening on any other counter is
unobserved.

The packet behind a granted entry is a separate, open case: none of 207 was
acknowledged, whether the entry drew CS1 or CS4. The gateway broke in on its
own in 72 of the 132 answered CS1 and otherwise kept asking for it. No stock
recording shows a readable packet behind an entry.

Any other acknowledgment, CS6 included, establishes the level of the packet it
answers. If the trial remains
unacknowledged after N actual transmissions, its next attempt returns to the
preceding speed with the same packet counter: three CS4s from SL1 and a failed
SL4 trial return to SL3. The lower-capacity renderer puts the unused payload
suffix back at the front of the queue. Refused transmissions spend no attempts.
Once back at the previous speed, a fresh budget of six qualified CS1/CS2
requests can trigger one further safe descent (see below). CS5 still requests
an immediate one-level drop, regardless of
MAXTry, from the level being sent; it never raises it. VE3KPG on 2026-11-07
answered our return to SL1 from a failed SL4 trial with three CS5s, which took
us up to SL3 and down again before it broke in.

MAXDown applies while receiving. Failed CRCs count toward the error run; any
valid packet, including a duplicate, clears it. In the live driver, an occupied
receive window with no CRC-valid packet also counts after all its readers finish.
Multiple failed candidates in one window count once. Skipped historical slots,
quiet windows and energy outside the expected slot do not invent received error
packets. The next available reply carries CS5 once the threshold is reached.
A refused or superseded CS5 does not spend the request; actual emission starts
a new error run. SL1 cannot request a lower P3 speed.

The driver accounting above is our mapping of observations to the documented
packet counters. The manual does not specify the peer detector or scheduling
implementation. These settings do not claim equivalence of those internals.

`--link-retries` remains the independent link timeout. P3 CRC failures use that
budget rather than the old three-bad-packet abort. A timeout shorter than MAXDown
can still end the link first; for a large MAXDown, choose a sufficient
`--link-retries` value. PACTOR-1/2 retain their existing behavior.

Sources: protocol manual, §§6.55 and 6.58
([English](https://www.scs-pactor.com/assets/downloads/SCS_Manual_PTC-IIIusb_4.1.pdf),
[German](https://www.p4dragon.com/download/SCS_Handbuch_PTC-IIIusb_4.1.pdf)).
The German MAXTry description explicitly counts how often the higher-speed packet
is transmitted in total, resolving the English word “repeats.”

An offline replay of the WS8EOC control sequence verifies bounded fallback and byte accounting, not remote acceptance of a
lower-speed retransmission that was never sent in the original recording.


### Established-level repeat recovery (December 5)

`ArqConfig.p3_established_stall_repeats` defaults to 6. While ISS with an
ordinary P3 packet at an established level, six parity-qualified CS1/CS2 repeat
replies trigger one step toward the configured minimum. Only replies to actual
emissions at that level count; refused keyings, missing/unread answers, trial
packets, entry, break-in, QRT and ambiguous CS4/CS6 holds do not spend this
budget. A new packet or level starts a fresh budget. Silence does not add
repeats and retains its independent timeout. CS3 remains break-in, CS5 remains
an immediate downshift, and MAXTry/MAXDown keep their separate meanings.

The counter, cycle, pending field and queued suffix stay pending. The existing
`_retry_level` delivery-uncertainty guard applies: an uncertain field can move
lower only if it fits whole; otherwise its current physical level is retained
and the lower requested level starts after acknowledgment. A safely shortened
field uses `_sent` to put the suffix back at the queue head; only acknowledgment
settles the transmitted prefix. No repeat count triggers QRT. The old
`p3_repeat_bound` config and CLI switch remain accepted as compatibility no-ops.

Six is a local policy, not an observed peer established-speed threshold. The
manual describes receiver MAXDown and sender trial MAXTry separately and says
requests reset MAXError. Recorded same-counter trial fallback supports the
packet form, but remote acceptance of an established-speed descent still needs
an on-air trial. Replays of the two stalled 2026-12-05 sessions step SL3 to
SL2 at 110.979 s and 168.481 s, keeping the packet counter and every byte.

### Turn cycle and stalled handover recovery (September 20)

A long receive turn does not authorize long data in our next transmit turn.
The old cycle still places outgoing changeover attempts. Once the peer
acknowledges that changeover, ordinary data starts short; a fresh CS6 enables
long data. A CS6 answering the changeover itself grants long operation from the
new turn's short baseline. CS4 changes speed without granting a long cycle.

An established speed can stall on an empty ordinary packet offering handover,
after its preceding idle packet was acknowledged. For that case we now retry
one level lower after six actual transmissions without acknowledgment at the
current level, down to the configured minimum. This is a local recovery policy,
separate from MAXTry and MAXDown. It preserves the packet counter, cycle length,
handover status, and queued bytes. Refused emissions spend no attempts. ACKs
start the next packet's count; CS5 still lowers speed immediately. The station
remains ISS until the peer actually takes the channel. Entry, CS3 changeover,
QRT, and ordinary loaded packets retain their existing policies. The independent
silence timeout still applies.

This addresses the 21:14 WS8EOC empty-handover repeat train and the 21:19 VE3KPG
long-frame transmission without an incoming CS6. Offline tests verify the new
behavior and decoded waveforms; acceptance by the remote modem still needs an
on-air trial.

### Repeated cycle grants

After accepting CS6, retain the following packet and the granted cycle length
when CS6 repeats. The repeated command may still refer to the preceding packet;
it is not independent evidence that the first frame at the new length arrived.
A distinct ACK or gear command clears this hold, as does a role change. A repeat
request alone does not. This applies in both cycle directions and also when the
first attempted transmission at the new length was refused locally.

An exhausted transmit queue needs a different recovery when a long data field
has already drawn repeat requests. On the first CS6 asking for short packets,
keep that field's counter and retry its retained bytes at the negotiated length.
Do not advance to an idle counter and later rewind it: an IRS that accepted the
idle could deliver the old data again. This applies when no earlier provisional
field remains outstanding. A fresh CS6 without repeat history still acknowledges
the preceding field normally; a queued successor keeps the existing provisional
confirmation path.

A pending host QRT also keeps that successor path: the next counter carries
the goodbye, while the ambiguous data field remains provisionally retained.
This is a terminal packet, not an idle recovery probe. Its reply still passes
the unsettled-field integrity guard; a CS2 that could answer the preceding
odd counter cannot confirm the unread even trial.

Tail recovery retries the same counter under ordinary silence and local
refusal limits until the peer answers two short copies in consecutive cycles
with CS6; a copy left unanswered or answered otherwise starts the count again.
That is the peer echoing a duplicate: it took the field, and breaks in only on
a new counter (WS8EOC 2026-12-05 sent FF right after ours; KB2PCN-8 2026-12-08
echoed until the link died, holding a message it had forwarded). The next
counter then goes out idle and the field stays unconfirmed and outstanding
to the host. Later writes wait for the peer's turn, so nothing follows a field
the peer may lack; its changeover retains both, as it does an unresolved tail. CS5
can lower the speed; no CS6 credits bytes.
A distinct positive answer can settle the original only when every emitted
recovery copy carried its entire field. An unmeasured emission cannot do so.

After a shortened retry, the same answer can mean either full acceptance of
the original or acceptance of only its prefix. Keep the original and later
host writes unconfirmed. Do not place a suffix under a fresh counter: that
could duplicate bytes already accepted by the peer.

Recovery trims a shortened field to a safe stream-escape boundary. The peer
can then take the turn and FF/FQ mail close
can finish before goodbye. This does not confirm the unresolved tail. Break-in
and teardown preserve the same byte accounting. The current tail recovery is
**not yet flown** as of December 5, 2026. Software checks include
`test_p3_tail_ff_1205.py` and `test_p3_cs6_recovery_1203.py`.

The direction and cycle semantics follow
[ITU-R M.1798-2, Annex 4 §1.6](https://www.itu.int/dms_pubrec/itu-r/rec/m/R-REC-M.1798-2-202102-I%21%21PDF-E.pdf):
CS6 is an IRS command changing packet length; it is not an ISS request. Neither
this recovery nor repeated CS6 authorizes an unsolicited speed increase or a
return to the old long raster. Tests are in `test_p3_cs6_recovery_1203.py`;
the original red run had eight failures and two passing controls.

The mail CS4 wait ends on a CS6 answering a field that requested the long
cycle: only a peer that read the field knows it asked, so the grant validates
the field and the next packet goes out long. WS8EOC on 2026-11-07 granted our
SL2 login field on every long cycle for a minute while the wait re-keyed it
short.

A repeat request for the retained counter also ends the wait: it says the peer
does not hold the field. The packet is then repeated like any other, so a trial
returns to its previous level after MAXTry and later CS5s step down. A CS5 alone
names no counter, since a peer holding the field can fail the copies after it,
so it re-keys the exact field, as a request does on a field carrying QRT,
which a later CS5 would otherwise re-cut. WS8EOC on 2026-11-08 answered an SL2 trial with
CS4, then CS1 on counter 1 and 28 CS5s while the wait kept keying it at SL2.

This is a conservative ambiguity policy prompted by three failed-login captures
(WS8EOC 20:59 and 22:07, VE3KPG 21:59). Their zero-error CS6 pairs previously
retired the 36-byte login frame and toggled short. Recorded-control replay now
preserves those bytes and retransmits the same counter at the granted length.
The replay proves byte accounting, not the peer's hidden acceptance state.
Consecutive intentional opposite cycle commands without an intervening distinct
acknowledgment remain an interoperability risk to check in on-air trials.
