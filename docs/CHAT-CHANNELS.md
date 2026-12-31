<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# CHAT channels and observations

See the [CHAT specification](protocols/chat/README.md) for calling frequencies, slots and messages.

Use `/gateways` to list [mail services and listening times](mailgate.md).
A report can arrive on any calling channel. The carrier and the modes
offered for mail can differ.

`console chat` runs VARA, PACTOR, ARDOP, Mercury, Data2G, Aether HF, Ion HF, OHF 2800, MODEM73, JS8, Robust
Packet, HF packet, SITOR-A and Sabir together on one dial. `console vara chat` and `console pactor
chat` also use the line/Textual application. `--heard-events PATH` reads saved
shrike monitor JSONL events into the shared heard list. P1 and RUP observations
retain source, epoch, raw evidence, timing, validation and frequency convention.
In CHAT over PACTOR, you can answer stations heard on the calling dial whatever
their check, which the list shows; elsewhere they are receive-only. A monitor gap
marks coverage incomplete; changing band does not erase the observations. Optional
top-level `channel`, `band_m` and `dial_hz` fields identify the capture's channel.
Without them the source and RF centre remain visible.

## MODEM73

Use `console chat --modes modem73 --band 40 --dial HZ` on an agreed
wide channel. Type `/call CALL modem73` to connect or `/cq modem73`
to send an AX.25 UI frame to CQ. The listener skips MODEM73 when
`--answer-bw` is below 2400 Hz. Stay on the same dial for the contact.
Use `/beacon now modem73` to send a CHAT beacon in a UI frame to ALL.

## OHF 2800

OHF 2800 uses 500 Hz on the narrow calling channels. For a wide link, agree
on a dial and start `console chat --modes ohf2800 --dial HZ --bw 2800`.
Between hfmodem stations CHAT records travel on the byte stream. With a
native OHF 2800 chat station, type plain text.

Use `/cq ohf2800` on a calling channel and `/beacon now ohf2800` to announce
your station. For a short contact, choose `/all cf` or `/all slot N`, then
send `/all ohf2800 TEXT`. Everyone listening there can read it.

## Beacons

Use `/beacon now MODE` to send once or `/beacon 30 MODE` to send every
30 minutes on a clear channel. For example, `/beacon hop 40 20 data2g`
sends Data2G on both calling plans. The [frame](protocols/chat/README.md#public-frames)
depends on how much room the channel leaves for the signal, including
its lead and any Morse ID. If no form fits, the station skips the beacon
and says why. Even `/beacon force` keeps those limits.

Choose a narrow (500 Hz) or wide channel independently of the mode.
For example, `console pactor chat --channel vchat40` uses PACTOR-1 at
7105 kHz USB. On `pchat40` at 7120 kHz it adds a robust lead to the
beacon. Ion HF and MODEM73 need a wide channel even for a beacon.
Their beacons and gateway announcements fit on `pchat40`. For a full
link, allow 3 kHz on an agreed dial or use a saved wide channel with
3 kHz between slot centres.

## Saved channels

Use `--channels PATH --channel ID` to launch a saved channel. The version-1
JSON store contains a `channels` array. Each entry has `id`, `protocol`, `band`,
`dial_hz` (USB), nullable `calling_hz`, `profile`, `slots` (number/dial pairs),
`options` (name/value pairs), and positive `revision`. Optional `slot_width_hz`,
`spacing_hz` and `slot_modes` describe the slots; `slot_modes` lists the modes the
slot monitor reads in each: `vara`, `ardop` or `pactor` (PACTOR-1). Increment revision when
editing a channel. VARA accepts the `bandwidth` option. The multimode listener
keeps every mode on the selected dial, regardless of its default mode.

CHAT and the BBS on VARA answer callers at 500, 2300 and 2750 Hz
on the same dial. Each link uses the caller's width. The station checks the band
rules on entry and after each retune. In a 500 Hz segment it answers only 500 Hz
calls and reports wider requests. The display and contact log show the link width.

`--bw` sets the width for calls and CQ. The advanced VARA beacon uses 500 Hz. CHAT over VARA defaults to 500 Hz.
Multimode chat chooses the widest call that fits the channel's slots. The station
warns if the answer limit is narrower and keeps the selected call width.
`/call` keeps that setting even after hearing a CQ. `/answer N` uses the
width advertised in the CQ. If a host declines separate widths, chat sends
the plain call width.

All three widths are centred on 1500 Hz audio. A narrow receive filter can
cut off the edges of a wide caller's signal.

`console pactor chat --channel pchat40` runs CHAT over PACTOR. It
claims the rig, tunes it to the channel's dial in its data mode, sets the
station power, and runs shrike's PACTOR stack in-process in place of VARA.
`pchatBAND` names the wide CHAT calling dial on that band (7120 kHz USB on 40 m,
14120 on 20 m); `console chat --channel pchat40` takes the same path, as does a
saved channel with protocol `pactor` and profile `pchat` (no options).
Channel and profile spellings from before 0.9.0 are still accepted.
The rig must read back on the dial in its data mode; if it does not, the
session says so, transmits nothing and takes no calls. `/answer`, `/call`,
`/cq`, `/beacon`, `/all`, incoming calls, chat and `/bye` work as on VARA.
Either station can propose or follow QSY without disconnecting. After the
peer's `<Q>` or `<AWQ>`, `/qsy 1` proposes a move down 2500 Hz with `<QSYD>`.
The follower delivers `<QSYR>` on the old dial before moving. A peer that says
nothing within ten seconds of the delivered invitation, as an away station's
automatic QSY does, is followed to the slot. Each sends
`<TL>` on arrival and recognizes the peer's arrival controls or opening.
Refusal or failed arrival returns to the calling dial.
When a peer invites a move and leaves before our `<QSYR>` reaches it, the chat follows it:
it stops acknowledging, moves, listens for a clear dial, sends `<TL>` and waits 25 seconds. If the
peer is not found, the link ends there and the rig returns to the calling dial. A peer still heard on
the old dial is not followed. ARDOP, Mercury, Data2G and Sabir links do the same.
A linked station heard beaconing or calling CQ on the dial has left the link, so the chat ends it.
Slotted CQs use the inherited slot numbering at 2500 Hz spacing, with a warning
that the numbering is unverified for PACTOR. `--dry-run`
prints the rig, dial, mode and power without touching anything. Quitting hangs
up, ends any unproto job and releases the rig. External programs still reach
PACTOR through the station's PTC (`[protocols.pactor]` with `host = "ptc"`).

On a CHAT link over PACTOR, `/vmail collect` uses the QSY exchange, then waits for
the peer to forward mail. A `<VW>` or saved `<SMP>` notice identifies waiting
mail. Complete supported text envelopes are saved in the shared inbox before
`<SMR>` is sent; repeated mail is acknowledged without a second inbox item.
Partial and unsupported envelopes keep their raw bytes in the session log and
receive no success receipt. Peer-initiated delivery after QSY uses the same
inbox. PACTOR mail is not advertised as a service.

For example, an explicit CHAT calling frequency for VARA with no numbered slots:

```json
{"version":1,"channels":[{"id":"agreed20","protocol":"vara","band":20,
"dial_hz":14120000,"calling_hz":14120000,"profile":"vchat","slots":[],
"options":[["bandwidth","500"]],"revision":1}]}
```

`contact.chat_channels.vara_channel(band)` constructs the established CHAT slot
plan. `Channels.save` writes atomically, and `Channels.select` changes selection
without operating a modem. `ChannelSwitch.activate` is the attachment-factory
seam for either protocol: it fences admission, cancels pending operations and discards receive
assemblers, then calls the replacement factory only after successful retirement.
Disconnect an established link before replacement. Failed, cancelled or timed-out
retirement keeps the reservation. The launchers bind real owner retirement and
retune hooks; the existing presentations select saved channels at launch.

`ChatLink` scopes operations/events to attachment, channel revision and link
generation. Poll operation IDs and write results separately from bounded receive
events. A local write completion is not peer delivery. Unknown partial writes
and connected receive gaps poison the stream; they cannot trigger an automatic
retry. Retunes require a newer channel revision, confirmed identification/unkeying
and the modem owner's quiescence boundary. Retune and retirement await LISTEN OFF
acknowledgement before identifying or invoking the owner. Retune leaves automatic
answering off; configure listening explicitly after checking the actual channel.
Cancellation after movement reports
the actual dial and fences admission until recovery. Received connected QSY
continues to use the existing profile handshake and owner adapter.

Service readiness checks channel/profile, ownership, generation and exchange
state. Explicit calling dials such as 14120 kHz retain the off-calling-channel
service restrictions. Historical answers and mail routes must match the active
protocol, profile, channel, revision and exact destination.

CHAT stations on ARDOP use the same counted records and QSY tags. ARDOP accepts
counted records with or without the `~#` terminator. A linked grammar
peer can propose or follow a move while retaining ARQ. Acceptance is delivered
on the old dial, followed by a ten-second countdown and `<TL>` on arrival.
Any decoded record confirms arrival within 25 seconds of the completed retune;
failure returns through the station owner to the calling dial, including when
the failed move left the dial unconfirmed. ARDOP uses 750 Hz steps at up to
500 Hz bandwidth, bandwidth plus 500 Hz above that, or the channel's larger
spacing. VARA and PACTOR retain their existing grammar exchanges on their
built-in channels; a mode on another channel uses at least its spacing.

VMail that arrives on an ARDOP, Mercury, Data2G, Aether HF, Ion HF, OHF 2800, MODEM73 or Sabir link is saved and acknowledged as on
VARA, before or after a move. A letter for another station is held while
`/vmail parking` is on, and goes on when that station connects off the calling frequency.

On a calling channel, `BBS` chooses a free slot and arranges an in-link QSY.
Counted records or parsed chat tags on this link identify a CHAT station; plain
terminal lines identify a plain terminal. The console prints the classification
when evidence arrives, and prints an upgrade if a plain terminal later sends
grammar. A chat-client classification lasts until the link ends.

`/qsy SLOT` uses the grammar with a CHAT station. With a plain terminal it gives
a kHz USB dial and asks for `OK`, `YES`, `QSY` or `GO` within 60 seconds. A short
line containing one of those words also accepts, except a line containing a
negative or a request to wait or stop. Terminal commands end with CR or LF.
The countdown starts after delivery of the countdown text. Any decoded data
on the destination confirms arrival; a terminal need not send `<TL>`. The
arrival bound is 90 seconds on VARA and 25 seconds on PACTOR and ARDOP, starting
after the retune completes. Failure returns through the station owner to the
calling dial and explains the outcome in plain text. Neither path normally
ends ARQ or asks for a reconnect.

A non-calling dial needs no QSY: plain and grammar callers on every mode type
`BBS`, then `PLAY zork` if installed. `/auto on` answers on the parked dial.
Where the beacon format includes services, a configured board sets its BBS bit.
