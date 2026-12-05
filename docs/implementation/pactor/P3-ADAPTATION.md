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
console keeps long cycles opt-in (`--long-cycle`); without it, bit 5 is clear
and we do not grant incoming requests to enter long cycles. Received CS6 is
still followed to preserve the peer's clock. This is not a speed-up solicitation
flag, and changing it is not evidence that a peer will issue CS4.

## Trial and receive-error limits

The SCS PTC-IIIusb manual separates a sender's speed-up attempt from the
receiver's decision to ask for a lower speed. Both settings are exposed by
`hfmodem.shrike.onair`:

| Flag | SCS command | Default | Range | Meaning |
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
a higher speed, the next packet is a trial. Any acknowledgment, CS4 and CS6
included, establishes the level of the packet it answers. If the trial remains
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
packet counters. The manual does not specify SCS's internal detector or scheduling
implementation. These settings do not claim equivalence of those internals.

`--link-retries` remains the independent link timeout. P3 CRC failures use that
budget rather than the old three-bad-packet abort. A timeout shorter than MAXDown
can still end the link first; for a large MAXDown, choose a sufficient
`--link-retries` value. PACTOR-1/2 retain their existing behavior.

Sources: SCS PTC-IIIusb 4.1 manual, §§6.55 and 6.58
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

Six is a local policy, not an observed SCS established-speed threshold. The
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

The tail recovery allows six emission attempts, including locally refused
attempts. Silence, CS1/CS2 requests, CS5 and repeated CS6 cannot renew that budget.
CS5 can lower the speed; another CS6 during this unresolved recovery repeats at
the negotiated length and credits no bytes. A distinct positive answer can
settle the original only if every emitted recovery copy carried the entire
field. The transmitter's measured consumed-byte count supplies that evidence;
an unmeasured emission supplies none.

For KB5LZK `20261203T054551Z`, the original SL3 seq=3 field is 172 bytes and
SL3 short carries 59. Both an IRS that accepted all 172 bytes and one that first
accepts the 59-byte retry can answer CS2. That answer cannot establish delivery
of the omitted 113 bytes. Requeuing those bytes as seq=0 would duplicate them
for the first IRS; crediting all 172 would lose them for the second. Therefore
an answer after shortening, or exhaustion of the six attempts, ends with the
complete original and subsequent host writes retained as **unconfirmed**.
No partial field is silently placed back in the transmit queue. Break-in and
teardown preserve the same accounting. This is bounded partial recovery, not
a claim that the oversized tail can be completed safely from these answers.

The recorded log has five tail transmissions and four CS1 repeat replies
(`arm.log:740..820`), followed by the CS6 train (`:820..930`). The replay also
covers five repeat replies as requested. K4MSU `20261203T051106Z` is the
unchanged control: CS5 at `:973` cuts 171 bytes to 116 at SL2 long, leaving 55
queued; CS6, CS1, CS6, CS1 resolve the field and its suffix (`:993..1050`).
The two peer models use ordinary last-counter suppression, without assuming
hfmodem's receiver-side re-cut compensation. Further recovery of the oversized
tail requires SCS receiver evidence that distinguishes the two histories or
demonstrates compatible suffix suppression. Local PCM proves our transmission,
not the remote decoder's acceptance.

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
