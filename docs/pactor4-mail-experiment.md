<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# PACTOR-4 mail arms

Partial experimental support; no successful on-air P4 mail transfer has been
demonstrated. [Support and limits](STATUS.md#pactor-4).

The console owns the single mail preset:

```sh
tools/console pactor fly CALL --band 40 --sense --p4-mail --p4-arm replica --dry-run
```

With ordinary calling this expands to P1 then P4 opening shorts. With robust
calling, preview the separate opening:

```sh
hfmodem console pactor fly CALL --band 40 --sense --robust --p4-mail --dry-run
```

The robust preset selects `--after-robust p4-robust` and opening values `6,9,8`
instead of `7,38`. Conflicting P2/P3 bridge options are refused before devices
open. Ordinary-call fallback retains P4 entry. These corrected defaults are
**not yet flown** as of December 5, 2026.

The ordinary preset resolves to status bits45=2, stall budget
12 then opening shorts, `--p4-opening 7,38`, entry timeout 20 s, link timeout
480 s, hold 16 cycles, answer offset 0.910 s, body break-in, first ACK X27,
chain reset `turn,form`, and toggle ACKs for normal, chirp and long packets.
Data goes as SL3 robust longs after the v13/v60 ladder (`--p4-data long`,
`--p4-long-level 3`); arms `chain-a`, `chain-b` and `chain-at` send body data
instead. It selects p4-bench, long cycles, QRM guard off and the mail client
with delivery upload. Explicit console values and later `--modem-arg` values
win. The preset emits no P3 profile settings or P1 hold override.

The 12-06 VE3KPG and WS8EOC experiments support 0.910 s answers: later
V27 ACKs were taken as break-in requests, while 0.900 s lost local decode
budget. The default `--p4-breakin body` accepts WS8EOC's V27 grant and
VE3KPG's Y27 + 0x40 body grant. Long ACKs remain 3.400 s and
`--p4-turnaround` remains 0.330 s. These station defaults do not establish
successful mail upload; the combined defaults still need flight validation.

The ACK rules are:

- `--p4-normal-ack toggle|parity|x27`; `x27` acks every new packet X27 and asks a
  repeat with V27.
- `--p4-chirp-ack toggle|parity`.
- `--p4-long-ack toggle|toggle-t27|counter-even-t27`.
- `--p4-first-ack x27|v27`; `--p4-chain-reset` accepts `turn`, `form`,
  `ladder` comma lists.
- `--p4-ack-flip N` (0, off): after N repeats of a packet we acked, all
  answered with one word, we switch to the partner word and the chain follows
  it, so N more held repeats switch back.
- Modem `--p4-peer-ack V=WORD,...` overrides control replies, including
  `53=X27,53/B=V27,59=W27`. An empty table retains the default answers.

`--p4-arm` requires `--p4-mail` and defaults to `replica`. Names and questions
live in one table in `tools/consolelib/pactor.py`:

| Arm | Question / override |
|---|---|
| replica | baseline caller sequence; mail delivery unproven |
| chain-a | does the packet toggle advance at baseline timing? |
| chain-b | does keying at 0.900 s (or adding 20 ms residual) advance more packets? |
| chain-at | does T27 partner X27 on robust longs? |
| carry-turn | does the ack chain carry across peer turns? |
| sl2 | does the SL2/v49 pair admit data? |
| admit-u27 | does the last ladder rung require U27? |
| spug-off | does SPUG prevent data acceptance? |
| sl4 | does the SL4/v8,59 pair admit data? |
| u27-ack | does U27 acknowledge counted data? |
| ack-x27 | does X27 acknowledge every new normal packet at WS8EOC? |
| y27-c1 | does K4MSU take the first body after a bare Y27 as c1? |
| turn-ladder | robust-short ladder after the local hand-back body |

Arm directory names end `-p4-mail-NAME`. Dry-run prints the arm, overrides, answer offset,
TX latency and P4 residual calibration with provenance.

`chain-b` uses answer offset 0.900 s without a residual calibration. With a
nonzero station residual it keeps offset 0.910 and supplies the per-arm modem
`--p4-answer-residual-ms` override at station residual +20 ms. The modem
subtracts this correction from the local due time. Station configuration is
unchanged; its endpoint and TX latency checks still apply.

The modem has no mail preset. [Opening details](pactor4-entry.md).

## Current behavior and troubleshooting

As of December 5, 2026, greeting recovery at SL7/8 can retain a greeting across
shorter retries without erasing or duplicating it. Mail waits for a completed
greeting and eligible queued replies before asking for the turn. Repeated
valid V27 offers remain eligible. Late V27 confirmations count each received
word once and use the next legal reply slot. A prepared turn request is
revoked if its supporting evidence changes or mail loses eligibility. Ordinary
receive replies then resume. Crossing requests retain the current sender's
timing until a grant transfers the turn. These changes are **not yet flown**;
mail delivery after them remains unproven. The retained VE3KPG stall is
still unexplained.

Inspect late, missed and blocked turn decisions in the transcript. A prepared
request is not a transmission. Avoid concurrent heavy work during a contact.
A roughly 400 ms fade that hides a packet head under local TX can still cause
an early reply; this risk remains unresolved. Measured host-load values do
not predict timing on another host. Distinguish local timeout from peer close.
After an unclosed attempt, wait at least three minutes before recalling the
same peer. Keep queued or unconfirmed data separate from accepted mail.

Software checks cover [greeting and V27 recovery](../packages/hfmodem/hfmodem/tests/shrike/test_p4_greeting_v27_1205.py)
and console route selection (`tools/consolelib/test_p4_entry.py`).
