<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# PACTOR-4 mail arms

Beta; P4 mail has been sent and received through SCS gateways.
[Support](STATUS.md#pactor-4) and [limits](STATUS.md#limits).

Calls are PACTOR-3 mail unless `--p4-mail` is given. The console owns the single
PACTOR-4 mail preset:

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
open. Ordinary-call fallback retains P4 entry.

The ordinary preset resolves to status bits45=2, `--p4-opening 7,38`, entry
timeout 20 s, hold 16 cycles, answers 0.925 s after a short packet's onset and
3.425 s after a long's, and the stock turn request.
Data goes as SL3 robust longs after the v13/v60 ladder (`--p4-data long`,
`--p4-long-level 3`); arms `chain-a` and `chain-b` send body data
instead. It selects p4-bench, long cycles, QRM guard off and the mail client,
which [exchanges Winlink or RadioPost mail](CONSOLE.md#which-mail-system-a-call-uses). The link has
no fixed time limit unless `--p4-link-timeout` sets one. Once the gateway has
been read on PACTOR-4, the link ends after more than MAXError silent cycles,
default 70, a long counting as three: 71 shorts or 24 longs, 90 s. A gateway
never read on PACTOR-4 is keyed at for 16 cycles, and so is a caller of which
only the opening shorts were read. Explicit console values and later `--modem-arg`
values win. The preset emits no P3 profile settings or P1 hold override.

Answer offsets are air times. Our packets reach the air about 28 ms after
the modelled key. The preset supplies `--p4-answer-residual-ms 30` unless
the station chain carries its own residual, and the modem keys that much
earlier for the length of the P4 link: 0.895 s locally after a short packet.
As the sending station every packet
keys a whole number of cycles (1.250 s, or 3.750 s after a long or chirp)
after our own previous packet; the other station's word never moves it. The
default `--p4-breakin stock` answers every offered turn with Y27 + an idle
0x40 body in the answer slot, whether or not bytes wait. On the gateway's V27
it keys v13 in the next slot, acting on the word's first read; on the
gateway's own 0x40 body it sends the data body. Holding the turn with nothing
to send it keys v13, v12, v11, v10 and a 0x40 normal short that offers the
turn back; asked for the turn while holding nothing it answers V27.

Above SL4, a T27 steps the sender up to 203-byte normal longs and on through
SL6–SL10; both are on by default, and `--no-p4-normal-long` and
`--no-p4-speed-ladder` turn them off for one flight. A failing sender is
asked down with Z27 and W27, and our sender steps down on a received W27. The
first Z27 re-cuts a long one form lower at its own counter; the lower form is
keyed twice before the next step down. A U27 held over an announced long steps
down the same way. A refused normal short is answered with the stock
announcing pair. Ctrl-G in the flight console, or
SIGUSR2, asks for a clean close at the next slot; transmitting stops within
30 seconds either way.

One rule chooses the acknowledgement word. A decoded packet draws a word we
did not key last: X27, or V27 behind X27. T27 answers the idle rungs v12 and
v10, and U27 answers a short that announces a long and stands until that long
is read. A slot in which nothing decoded keys the last word again. As the
sending station, a word different from the last one heard takes our packet;
the same word, or none, sends it again.

`--p4-arm` requires `--p4-mail` and defaults to `replica`. Names and questions
live in one table in `tools/consolelib/pactor.py`:

| Arm | Question / override |
|---|---|
| replica | baseline caller sequence |
| chain-a | does the packet toggle advance at baseline timing? |
| chain-b | does keying 20 ms earlier advance more packets? |
| sl2 | does the SL2/v49 pair admit data? |
| spug-off | does SPUG prevent data acceptance? |
| sl4 | does the SL4/v8,59 pair admit data? |
| u27-ack | does U27 acknowledge counted data? |
| y27-c1 | does K4MSU take the first body after a bare Y27 as c1? |
| turn-ladder | robust-short ladder after the local hand-back body |

Arm directory names end `-p4-mail-NAME`. Dry-run prints the arm, overrides, answer offset,
TX latency and P4 residual calibration with provenance.

`chain-b` supplies the per-arm modem `--p4-answer-residual-ms` override at
the residual in force +20 ms. The modem subtracts this correction from the
local due time. Station configuration is unchanged; its endpoint and TX
latency checks still apply.

The modem has no mail preset. [Opening details](pactor4-entry.md).

## Mail turns and troubleshooting

Greeting recovery at SL7/8 can retain a greeting across shorter retries
without erasing or duplicating it. Mail waits for a completed greeting and
eligible queued replies before asking for the turn. Repeated valid V27 offers
remain eligible. Late V27 confirmations count each received word once and use
the next legal reply slot. A prepared turn request is revoked if its
supporting evidence changes or mail loses eligibility. Ordinary receive
replies then resume. Crossing requests retain the current sender's timing
until a grant transfers the turn.

Inspect late, missed and blocked turn decisions in the transcript. Avoid
concurrent heavy work during a contact. Distinguish local timeout from peer
close. After an unclosed attempt, wait at least three minutes before recalling
the same peer. Keep queued or unconfirmed data separate from accepted mail.

Software checks cover [greeting and V27 recovery](../packages/hfmodem/hfmodem/tests/shrike/test_p4_greeting_v27_1205.py)
and console route selection (`tools/consolelib/test_p4_entry.py`).
