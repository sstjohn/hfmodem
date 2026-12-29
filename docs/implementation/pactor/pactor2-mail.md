<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# PACTOR-2 mail

`hfmodem console pactor ... --p2-mail` runs Winlink or RadioPost mail with PACTOR-2 as the
highest generation. It is experimental.

The [protocol manual](https://www.rigpix.com/textandimaging/scs_ptcii_v4_manual.pdf),
§6.64, defines `MYLevel 2` as a level-II controller that switches to PACTOR-II
when the peer supports it. hfmodem keeps P1 setup and fallback, and holds P2 as the
ceiling in grant handling, upgrade selection and received packets and controls.

| Component | Support and evidence |
| --- | --- |
| Modulation, FEC, CRC, markers | `shrike/pactor2.py`; decoding in `p2rx.py` |
| SL1–3 transmit, short and long cycles | Payloads decoded by an independent decoder |
| SL1 entry waveform | Decoded by an independent decoder, cold and behind P1 setup |
| SL4 | Renders and self-decodes, short and long, in both carrier arrangements; the ARQ ladder uses SL1–SL3 |
| Controls and timing | HB9AK recordings carry P2 CS1/CS2; AI4Y carries CS1 and bridge entry 6. W6IDS, KC0TPS and VE3KPG answered our native P2 entries on December 7 and 8, 2026 and sent changeovers and data packets; the tests replay those recordings |
| Connected ARQ | Audio tests between two hfmodem stations cover payload, speed changes, long cycles, changeover and QRT |
| P1-to-P2 negotiation | `01` announcement, `0x6A9` response |
| Winlink mail | The B2F client runs over P2 |

## Preset

```sh
tools/console pactor fly KB5LZK --band 40 --p2-mail --sense --dry-run
```

Use `--execute` for a contact, `--send FILE|delivery` to upload as well as fetch,
and `--long-cycle` to permit extended packets. The call shows the command syntax;
some channels refuse levels below P3.

The modem preset enables mail, requests eventual changeover, announces `01`,
and accepts `0x6A9` as permission to enter P2 at SL1. `0x59A`
does not enter P3. An ordinary P1 acknowledgement accepts setup in P1 and
releases the initial changeover hold; subsequent P1 traffic clears the
capability bits. A P2 timeout or fallback keeps the ceiling. Reconnecting resets
contact state and keeps that policy. Grants cannot reopen teardown.

Console provenance records the ceiling, response word and mail settings.
Conflicting generation presets are rejected before opening hardware. P1/P2
occupancy uses 1200–1800 Hz. The power preset's `p3_watts` field also applies to
the P2 PSK phase; `p1_watts` is the setup and fallback phase.

A station listed with PACTOR-2 at most is called with this preset unless another
is named.

## Running as a PACTOR-2-only station

A peer will try to go to P3 or P4. To meet it as a PTC-II would, run
capped at P2. These three forms apply the same policy:

```sh
tools/onair.sh pactor GW 7101500 --pactor2-only        # call
tools/onair.sh pactor-answer 7101500 900 --pactor2-only  # answer
tools/console pactor fly GW --band 40 --pactor2-only --sense --execute
```

In the PTC host, `#MYL 2` sets the same policy. The setup packet announces
bits45=1 (`0x11`), never `0x31`. P2 SL1 starts only on `0x6A9` or when the
peer starts sending P2. A `0x59A` grant, P3 or P4 frames, and uninvited upgrades
are ignored. Status byte 2 reports level 2 while the link is in P2.
If the P2 entry draws no answer within its budget, the link falls back to P1.

Without the cap, a caller announcing `0x31` that draws `0x6A9` three times
resends as plain P1 and stays there. `--p2-6a9-grant` instead reads that `0x6A9`
as a P2 grant. It is off by default for an arm; the station's PTC host turns it
on at MYLevel 3. `--offer-pactor2` tries P3 first and then P2; it does not set a
ceiling.

## Entry and retries

Native P2 holds queued mail and the handover request until a P2 response
confirms entry. The selected response word (`0x6A9` for this preset,
`0x59A` normally) grants entry, within the finite `ENTRY_GRANT_CYCLES` budget.
Repeated grants do not acknowledge bytes or confirm
the upgrade; unanswered cycles still reach the silence limit. The teardown
report counts the native P2 keyings.

The P2 header's low bit follows status counter parity, as in 30 matched
CRC-valid HB9AK frames, including retransmissions.

`test_p2_granted_retry.py` replays a recorded reply sequence as decoded events and
checks the retry limit, wrong-word and silence controls, P2 confirmation,
state reset, and the P2 keying report.

## Timing

After a P2 packet, the reply reader looks at the P2 predicted instant
relative to that emission's phase reference, and keeps the separate P1
reply clock for repeated grants. HB9AK's short-cycle answers occur 892.15 ms after
the data reference; the long-cycle offset is 3.392 seconds. AI4Y's P2 CS1
and bridge entry 6 establish the control alphabet.

Native P2 uses one placement for ordinary upgrades, mail, robust bridges, data and
CS: the phase reference is 900 samples (18.75 ms) after the slot boundary at
48 kHz. The `p2sl1` compatibility entry uses it too, even while host state is P3.
P1 setup and fallback and ordinary P3 rendering have their own timing.

The IRS reply grid compensates by 900 samples so the emitted CS phase reference
answers a decoded peer packet at the 892 ms turnaround. ISS CS
reads follow the recorded emitted phase; pre-key receive deadlines reserve
only the pulse lead still ahead of the shifted grid boundary.

TX descriptions contain the exact field, marker index, carrier
arrangement and offset. P2 transmissions also save the leveled, trimmed DAC
waveform and its timing metadata. These are references, not RF measurements.

## Limits

No PACTOR-2 mail transfer is recorded. SL4 has no off-air recording or independent
decode. The meaning of `0x6A9` as a P2 grant, the 18.75 ms placement and the
long-cycle offset come from our own trials and calculation, not from a recorded
P2 link between two other stations.

See [robust operation](../../pactor-robust.md) for the P2 bridge into P3.
