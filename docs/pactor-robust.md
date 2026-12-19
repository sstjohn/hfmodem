<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Robust PACTOR connect

Robust connect is a call and setup route for connected PACTOR. It is separate
from [RUP beacon reception](pactor-unproto.md) and Robust Packet.
Use the [console setup](CONSOLE.md) first. These commands only preview calls:

```sh
hfmodem console pactor fly CALL --band 40 --robust --connect-fallback-after 3 --dry-run
hfmodem console pactor fly CALL --band 40 --robust --p3-mail --dry-run
hfmodem console pactor fly CALL --band 40 --robust --p4-mail --dry-run
```

`--p3-mail` calls robust without `--robust`; `--no-robust` restores the
ordinary PACTOR-1 upgrade call. `--connect-fallback-after N` spends N
unanswered robust calls from the total `--retries` budget. Remaining retries use ordinary calling. It does not add
retries or change the selected generation's entry route. P4 entry remains
enabled after that fallback.

| `--after-robust` | Behavior after the FSK answer |
|---|---|
| `listen` | Receive only after the answer; no setup transmission |
| `p1` | P1 opening packet with the local callsign |
| `p2` | Default outside P4; P2 opening and callsign bridge, then await P3 admission |
| `p3` | Same P2 bridge; require peer entry 6 before P3 SL1 |
| `p4-robust` | Default with `--p4-link` or `--p4-mail`; P4 opening shorts, normally 6,9,8 |

Called with a Robust Call at CONType 2 or 3, the station answers as a
PACTOR-3 PTC does: the FSK answer word until the caller's opening, P2 CS1 to
the opening, then entry 6 to the caller's callsign packet and PACTOR-3 from
its entry. A station held to PACTOR-1 or PACTOR-2 leaves robust calls
unanswered.

A robust FSK answer alone is not a P3 grant. Both P2/P3 routes finish the
P2 opening and callsign bridge and require peer entry 6 before P3 SL1.
Entry confirmation, connected traffic and mail delivery are separate outcomes.
P4 refuses conflicting P2/P3 bridge settings before devices open.
See [P4 opening](pactor4-entry.md) and [connect framing](protocols/pactor/pactor-connect-frames.md).

## Advanced setup controls

| Option | Default and units | Limit |
|---|---|---|
| `--robust-call-text` | `pmc`, compressed callsign | `ascii` is a diagnostic alternative |
| `--robust-p2-opening` | `k9` | Stops at first P2 CS1 or entry 6, at most 36 cycles |
| `--robust-p2-max` | 10 callsign slots | Separate from the opening ceiling |
| `--robust-p2-opening-cycles N` | Off; 1–36 cycles | Diagnostic fixed count ignores replies |
| `--robust-p3-without-grant K` | Off; bridge cycles | Experimental forced P3 entry; refused with explicit P3 admission policy |

## Evidence and failed attempts

November 26, 2026 robust P3 contacts moved mail, and a December 18 robust
call reached P3 through the P2 bridge. These do not establish robust P4 mail;
the December 5 P4 default-route correction is **not yet flown**. P4 mail has
since been sent and received through SCS gateways. See
[current status](STATUS.md#pactor).

An answer can leave the peer holding setup without granting P3 or P4. Inspect
bridge/no-grant and held-entry summaries. A local stop or timeout does not
prove peer shutdown. Pending data stays unconfirmed. Wait at least three
minutes before another call to the same peer after an unclosed attempt.
