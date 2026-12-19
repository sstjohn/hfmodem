<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Classic bulletin board (BBS)

The station includes optional classic bulletin-board functionality: boards,
messages and a few text games, reachable over the radio entrances.
The radio entrance accepts VARA, PACTOR and ARDOP chat links.

On a calling channel, type `BBS` to arrange a move before entering. A chat
client exchanges the counted records and QSY tags. A plain modem terminal gets
a frequency in kHz USB dial and a request to type `OK` (`YES`, `QSY` or `GO`
also work, including in a short line). After the countdown message is delivered,
both stations wait ten seconds, retune and keep the ARQ link. Send any text on
the new dial to confirm arrival; the BBS menu then opens. No acceptance within
60 seconds leaves both stations on the calling dial. Failed arrival returns
our station to the calling dial and sends a plain explanation.

On a clear non-calling dial selected with `/channel`, a saved channel, `--dial`
or `/band N`, callers enter directly with `BBS`, then `PLAY zork` when that
game is installed. Automatic answering works there on all three protocols.
Beacons that carry services advertise the configured BBS. The channel table
determines whether the dial is a calling channel, regardless of the link mode.

To enable an existing board configuration, add this to `station.toml`:

```toml
[bbs]
config = "bbs.toml"
```

The path is relative to `station.toml`. An omitted or empty setting leaves the
interactive service disabled unless an explicit BBS config is supplied.
The setting selects the board configuration; it does not install games.

A board can also open callers' Post Office mailboxes. Run the mail gateway
(`python -m hfmodem.postoffice.gateway gateway.toml`) beside LinBPQ and Pat,
and set `mail_socket` under `[bbs]` in the board configuration to its socket.
Callers type `MAIL`, answer the challenge with the one-time code from their
mailbox key, then list, read and send mail. Mail goes only to the gateway's
own mailboxes and any callsigns its `recipients` list adds. Three wrong codes
end the call. The gateway module describes the configuration and the
authorization.
