<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# PACTOR-4 opening

The P4 link opens with robust shorts. `--p4-opening V[,V...]` selects one to
four values in 0..63 (default `7,38`). Each new value uses header A; a repeated
value uses B. Packets run back to back. `--p4-entry-timeout` has one default,
20 seconds, and accepts positive values through 120 seconds.

The modem enables entry internally for `--p4-link` and for the alternate
`--connect robust --after-robust p4-robust` route. Both routes continue into the P4 turn machine. The robust route defaults to
`6,9,8`. The console selects it with `--robust --after-robust p4-robust`,
or by default when `--robust` accompanies `--p4-link` or `--p4-mail`.
The P2-to-P3 bridge (`--after-robust p2` or `p3`) cannot be combined with
P4 entry: its entry-6 grant requests P3, not the P1/P4 opening shorts.
The ordinary P1 route uses `--after-connect p1-robust` with `--p4-link`.
`--p1-robust-stall N` sends the opening shorts after N repeat requests.

The console's `--p4-link` is a bare switch. Use its `--p4-mail` preset for
explicit mail-arm settings, or override individual modem options with
`--modem-arg`. See [P4 mail experiments](pactor4-mail-experiment.md) and [robust connect](pactor-robust.md).

The December 5, 2026 corrected robust default is **not yet flown**. Conflicting
bridge options are refused before devices open. Ordinary-call fallback retains
P4 entry. A failed earlier mixed-generation attempt did not establish this path.

`p4-probe.json` records opening emissions, receive windows, link events and
the stop reason. Grant-to-chirp probes and probe-only packet schedules are
retired. Every connected IRS reply slot remains keyed on its grid.
