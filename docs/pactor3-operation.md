<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Operating PACTOR-3

PACTOR-3 is beta. Start with [console setup](CONSOLE.md) and a saved peer.
Preview a mail call before using `--execute`:

```sh
hfmodem console pactor fly VE3KPG --band 40 --sense --p3-mail --dry-run
hfmodem console pactor fly VE3KPG --band 40 --sense --p3-mail --send message.b2f --dry-run
```

`--p3-mail` fetches mail and enables long cycles. `--send PATH` also offers an
outbound message. Check credentials and the resolved command in the preview.
The preset calls robust: the P2 bridge reaches P3 SL1 on the peer's entry 6,
without the PACTOR-1 upgrade. `--no-robust` calls with the PACTOR-1 upgrade
and starts granted P3 entry at SL1. Once the peer answers our entry in P3,
the link stays in P3. `--long-cycle` enables negotiation
of 3.75 s cycles. `--no-long-cycle` suppresses local requests for long cycles
and declines peer requests to enter them, but still obeys a peer's CS6
cycle-toggle command. It does not guarantee 1.25 s cycles. A requested cycle
or speed is not confirmed until the peer's response supports it.

`--p3-max-try N` sets speed-up trial transmissions (1–9, default 2).
`--p3-max-down N` sets consecutive receive errors before asking one level
down with CS5 (2–30, default 5). The transmitter and receiver track their levels
separately. See [adaptation](implementation/pactor/P3-ADAPTATION.md).
`--p3-repeat-bound` and `--no-p3-repeat-bound` are compatibility options with
no effect. Descent follows the per-level retries and CS5; an accepted CS5
re-cuts the outstanding data at the lower level. Silence and local
transmission refusals have independent limits.

After a break-in, the receiving station grades the changeover burst and
answers CS5 to open the turn at SL5, or CS4 for SL3, as stock stations do.
hfmodem grades a peer's burst the same way and keys its own changeover on the
narrow stock pulse so the peer can grade it for SL5. `--p3-breakin-cs5 repeat`
keys our changeover again instead of taking a CS5. Each packet at the
established or trial level is decoded in time for its own acknowledgement.

## Campaign generation selection

```sh
hfmodem console pactor campaign --band 40 --cycles 1 --pactor 3 --sense --dry-run
hfmodem console pactor campaign --band 40 --cycles 1 --pactor 3,4 --sense --dry-run
```

The roster reads `advertised_mode`, `advertised` or
`advertised_pactor_levels`, for example `"Pactor 1,3,4"` or `[1,3,4]`.
It derives `pactor_levels`; editing that derived field alone does not set the
advertisement. Peer listings show `P1,3,4` or `P?` for unknown generations. With no
explicit preset or protocol overrides, the campaign selects the highest
allowed advertised generation and its mail preset. Unknown advertisements or
no overlap use the lowest allowed generation and print a warning. P4 is
beta. A named mail preset, a generation ceiling, protocol shaping
options or `--modem-arg` disable automatic preset selection; `--pactor` then
filters peers. Read the preview's selection and warnings before execution.

## Results and closing

P3 mail has moved in both directions through several gateways, K4MSU and VE3KPG
among them; the [logbook](https://hfmodem.ssj.lol/examples/logbook/) records
each contact and how it closed. See [status](STATUS.md#pactor)
and the [recorded VE3KPG exchange](../evidence/pactor3-ve3kpg-1116/README.md).

Closing while a granted entry is unconfirmed allows one P1 goodbye clear of peer
transmissions, then closes locally. Body acceptance, a saved inbound message,
destination delivery and a confirmed link close are separate results. After a
local close or timeout, keep unconfirmed bytes for review; do not treat them as
delivered.

Use the [traffic diagnostic key](implementation/pactor/console-traffic.md)
to distinguish prepared replies from actual transmissions and to inspect
receive loss. After an attempt without confirmed peer close, wait at least
three minutes before calling the same peer again.
See also [robust connect](pactor-robust.md), [P4 experiments](pactor4-mail-experiment.md)
and [receive-only unproto](pactor-unproto.md).
