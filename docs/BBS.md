<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Classic bulletin board (BBS)

The station includes optional classic bulletin-board functionality: boards,
messages and a few text games, reachable over the radio entrances. The games
Zork and LORD need a station on macOS or Linux; the rest of the board runs on
Windows too.
The radio entrance accepts callers in every connected mode: VARA, PACTOR, ARDOP,
Mercury, Data2G, Aether HF, Ion HF, JS8, Robust Packet and SITOR-A.

On a calling channel, type `BBS` to arrange a move before entering. A chat
client exchanges the counted records and QSY tags. A plain modem terminal gets
a frequency in kHz USB dial and a request to type `OK` (`YES`, `QSY` or `GO`
also work, including in a short line). After the countdown message is delivered,
both stations wait ten seconds, retune and keep the ARQ link. Send any text on
the new dial to confirm arrival, as the invitation asks; the BBS menu then opens. No acceptance within
60 seconds leaves both stations on the calling dial. Failed arrival returns
our station to the calling dial and sends a plain explanation.

On a clear non-calling dial selected with `/channel`, a saved channel, `--dial`
or `/band N`, callers enter directly with `BBS`, then `PLAY zork` when that
game is installed. Automatic answering works there on every protocol.
Beacons that carry services advertise the configured BBS. The channel table
determines whether the dial is a calling channel, regardless of the link mode.

To answer callers with the board, park the multimode console on a clear dial with
`--bbs-answer`:

```sh
hfmodem console chat --band 20 --dial 14110000 --bbs-answer
```

Add `--modes vara,ardop,pactor` to answer in those modes alone; see
[Multimode chat](CONSOLE.md#multimode-chat). Callers in every mode reach the same board, with its messages, games
and players. Chat programs on VARA, PACTOR and ARDOP can also list and download the
station's files with a checksum; see [Chat BBS files](VCHAT-BBS.md). A caller at a plain terminal gets a prompt, or simply types: the
menu opens and the line is their first command. A chat client opens chat, and
its user types `BBS`; `CHAT` leaves the board again. After three entries in
a row that it does not recognise, the board says goodbye and ends the contact. The
second is answered with a warning. A command that the board refuses does not count. To open the menu for
everyone at once, give the board an SSID, `1 = "bbs"` under
[`[listener.services]`](CONFIG.md). Typing at the console takes the link back
for ordinary chat. `/bbs answer off` leaves
entry to the caller's `BBS`, and `/bbs answer on` resumes. On a calling channel
callers still type `BBS` and move off first.

A Robust Packet caller gets the board as plain lines ending in CR, with no tags or
control codes and pages of at most 240 bytes. `B` or `BYE` ends the contact from the
menus and from the greeting. While they write a message or play a game, those words
go to the message or the game.

A SITOR-A caller gets lines of 69 characters, games included. Telex has no
underscore and shows a hyphen for it, so `AREA local-news` also opens an area
named `local_news`. Don't name two areas that differ only in that.

The board can also go and find its callers. `--advertise "40 20 every 30"`, or
`/advertise` at the console, sends the station on advertising trips from its home
dial (`--dial`, or `/home HZ`) to the calling frequencies of those bands. At each
stop it beacons and broadcasts where the board is in every mode, listens, and
returns home. A caller who answers on a calling frequency is invited to the home
dial and enters the board there. See
[Advertising trips](CONSOLE.md#advertising-trips).

To enable an existing board configuration, add this to `station.toml`:

```toml
[bbs]
config = "bbs.toml"
```

The path is relative to `station.toml`. An omitted or empty setting leaves the
interactive service disabled unless an explicit BBS config is supplied.
The setting selects the board configuration; it does not install games.
`hfmodem bbs local --config bbs.toml` opens the board in a terminal without a
radio, `hfmodem bbs doors` installs games and `hfmodem bbs messages` manages
messages.

A board can also open callers' Post Office mailboxes. Run the mail gateway
(`python -m hfmodem.postoffice.gateway gateway.toml`) beside LinBPQ and Pat,
and set `mail_socket` under `[bbs]` in the board configuration to its socket.
Callers type `MAIL`, answer the challenge with the one-time code from their
mailbox key, then list, read and send mail. Mail goes only to the gateway's
own mailboxes and any callsigns its `recipients` list adds. Three wrong codes
end the call. The gateway module describes the configuration and the
authorization.
