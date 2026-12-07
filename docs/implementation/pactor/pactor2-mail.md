<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# PACTOR-2 mail implementation review — 2026-09-20

`tools/console pactor ... --p2-mail` now selects a PACTOR-2 ceiling through the
existing mail and radio paths. It is experimental. The maximum generation is P2; successful peer mail
interoperability remains unproven.

## Intended behavior and evidence

[Protocol manual](https://www.rigpix.com/textandimaging/scs_ptcii_v4_manual.pdf),
§6.64, defines `MYLevel 2` as a level-II controller that switches to PACTOR-II
when the peer supports it. The implementation retains P1 setup and fallback,
and enforces a maximum protocol of P2 in grant handling, upgrade selection and
received packet/control events. No new console mode is introduced.

| Component | Current evidence / limitation |
| --- | --- |
| P2 modulation, FEC, CRC, markers | Implemented in `shrike/pactor2.py`; decoding in `p2rx.py`. |
| SL1–3 transmit, short and long cycles | An independent decoder decoded the payloads in the September 17 grading. |
| P2 SL1 entry waveform | An independent decoder decoded it both cold and behind P1 setup. This establishes waveform readability, not successful negotiation. |
| SL4 | Shaped short and long renders self-decode in both carrier arrangements. No off-air SL4 recording exists; no independent decoder has positively decoded SL4; independent trials were silent and inconclusive (CANNOT SAY). The ARQ ladder caps adaptation at SL3. |
| Control signals and timing | HB9AK carries P2 CS1/CS2; AI4Y carries CS1 and bridge entry 6. A completed native P2 link with a responding peer is unrecorded. |
| Connected ARQ | Existing audio tests cover payload, speed changes, long cycles, changeover and QRT between two copies of our implementation. |
| P1-to-P2 negotiation | `01` announcement / `0x6A9` response is the local capability hypothesis. The corpus search found established P2 traffic but no captured P1-to-P2 completion. |
| Winlink mail | Existing B2F client is wired through P2. No real-peer P2 mail transfer was established in this review. |

The recorded PACTOR-1-to-PACTOR-3 completions skip Level 2; K4MCK's robust-call
bridge spends two slots in P2 before P3. No PACTOR-1-to-PACTOR-2 entry is
recorded. An independent decoder independently decoded our SL1-3 transmit fields. No
off-air SL4 recording exists; no independent decoder has positively decoded SL4;
independent trials were silent and inconclusive (CANNOT SAY). The 1990
capability digit appears as `1` in recorded P1-to-P3 sessions; it neither
expresses those stations' maximum capability nor gates their upgrade. Gateway
status-bit correlation remains a hypothesis. No arm in this review logged a live P2 upgrade.
The older `--offer-pactor2` tries P3 first and then P2; it does not implement a
level-2 ceiling. The preset enters the actual P2 protocol and ladder.

## Preset

```sh
tools/console pactor fly KB5LZK --band 40 --p2-mail --sense --dry-run
```

Use `--execute` for a contact, `--send FILE|delivery` to upload as well as fetch,
and `--long-cycle` to permit extended packets. These examples specify command
syntax, not a verified P2-serving gateway. Some channels explicitly refuse
levels below P3.

## Trials as a PACTOR-2-only station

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
as a P2 grant. It is off by default until a peer P1-to-P2 entry is recorded.

The modem preset enables mail, requests eventual changeover, announces `01`,
and accepts `0x6A9` as experimental permission to enter P2 at SL1. `0x59A`
does not enter P3. An ordinary P1 acknowledgement accepts setup in P1 and
releases the initial changeover hold; subsequent P1 traffic clears the
capability bits. P2 timeout/fallback retains the ceiling. Reconnecting resets
contact state while preserving that policy. Grants cannot reopen teardown.

Console provenance records the ceiling, response word and mail settings.
Conflicting generation presets are rejected before opening hardware. P1/P2
occupancy uses 1200–1800 Hz. The existing power preset's `p3_watts` field is
also applied to the P2 PSK phase; `p1_watts` remains the setup/fallback phase.

## Remaining interoperability work

The decisive missing evidence is a cooperating peer at `MYLevel 2`, or a
continuous recording covering its P1 call, announcement, response, P2 entry,
controls, payload exchange and disconnect. Validate the `0x6A9` interpretation
and control placement there before treating a timeout as a waveform defect or
claiming P2 mail works. Separately obtain a real SL4 positive before lifting
the existing SL3 cap.

This review and implementation used offline checks only; no RF was transmitted.

## Validation of this change

667 pytest cases passed across the console, P2 policy/audio/QSO/entry tests,
grant reconnect/teardown/changeover tests and session reporting. The standalone
arm-default and phase-power suites also passed. The console dry-run and shell
syntax check passed.

One existing test,
`test_the_pactor_campaign_line_is_the_one_the_branch_point_flew`, was excluded
from the final run after reproducing its failure with `HEAD`'s unchanged
`consolelib/pactor.py`. Its expected P3 command omits the existing
`--p3-max-try` and `--p3-max-down` arguments. That unrelated fixture is unchanged.

The new audio test injects the hypothesized grant, then carries P2 payload
through the production modulation/receive path between two local instances.
It verifies the new routing without independently verifying the grant's meaning.

## WS8EOC follow-up: repeated `0x6A9`

The operator's 2026-09-20 23:25Z contact on 40 m decoded fourteen zero-error
`0x6A9` replies after the `0x11` announcement.
The first entered native P2; four SL1 bursts went out, but subsequent replies
were incorrectly omitted from the grant-retry accounting. The modem called
that silence and fell back after four cycles. No P2 acknowledgement, greeting,
or mail was decoded.

The follow-up fix credits the selected response word (`0x6A9` for this preset,
`0x59A` normally). Granted native P2 now uses the existing finite
`ENTRY_GRANT_CYCLES` budget, independently of the flag that selects P3's
special entry waveform. Repeated grants do not acknowledge bytes or confirm
the upgrade; genuinely unanswered cycles still reach the silence limit.

The teardown report now counts actual native P2 keyings and explicitly declines
to apply the P3 entry-position diagnostic to them. It no longer says that no
entry was keyed when P2 bursts were transmitted.

`test_p2_granted_retry.py` replays the recorded reply sequence as decoded events,
checks the finite retry limit, wrong-word and silence controls, P2 confirmation,
state reset, and the P2 keying report. The correction was tested offline; it
does not establish successful entry or mail delivery against WS8EOC.

## Offline corrections after the September 20 WS8EOC attempts

Native P2 now holds queued mail and the handover request until a P2 response
confirms entry. This state is separate from the special P3 entry renderer.
Repeated FSK grants retain the existing finite retry budget and P1 fallback.
The P2 header's low bit follows status counter parity, as observed in 30 matched
CRC-valid HB9AK frames, including retransmissions.

After an emitted P2 packet, the reply reader checks the P2 predicted instant
relative to that emission's phase reference. It preserves the separate P1
reply clock for repeated grants. It does not search across the listening
window. HB9AK's short-cycle answers occur 892.15 ms after the data reference;
the long-cycle 3.392-second offset lacks a peer P2 recording. AI4Y's P2 CS1
and bridge entry 6 establish the control alphabet.

TX descriptions now contain the exact field, marker index and carrier
arrangement. Actual P2 transmissions also save the leveled, trimmed DAC waveform
and its phase-lead/timing metadata. These are references, not RF measurements.

Offline timing candidates at 0 and +18.75 ms were checked against recorded
sample indices and hashes. The +18.75 ms placement was first tried in the
`--p2-mail` preset. Native P2 now uses that single placement for ordinary
upgrades, mail, robust bridges, data, and CS. The `p2sl1` compatibility entry
uses it even while host state is P3. Its phase reference is 900 samples after
the slot boundary at 48 kHz. P1 setup and fallback and ordinary P3 rendering
retain their own timing. The finite entry retry budget is unchanged.

The IRS reply grid compensates by 900 samples so the emitted CS phase reference
still answers a decoded peer packet at the 892 ms turnaround. ISS CS
reads follow the recorded emitted phase; pre-key receive deadlines reserve
only the pulse lead still ahead of the shifted grid boundary. TX descriptions
and DAC metadata record the offset. Console plan provenance no longer has a
`p2_phase_delay_ms` adjustment. This placement remains an offline timing
hypothesis pending a completed native P2 link with a responding peer.

## Robust P3 admission boundary

November 26, 2026 robust P3 contacts moved mail. The current December 3 P2
opening/callsign bridge and entry-6 admission changes are **not yet flown**.
They do not establish robust P4 mail. The December 5 P4 default-route correction
is also **not yet flown**. See [robust operation](../../pactor-robust.md).
