<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# JS8

JS8 carries typed messages on a signal like FT8's, a few words to a slot.

| Speed | Slot | Tone spacing | Width | Text in one frame |
|---|---|---|---|---|
| slow | 30 s | 3.125 Hz | 25 Hz | 72 bits |
| normal | 15 s | 6.25 Hz | 50 Hz | 70 bits |
| fast | 10 s | 10 Hz | 80 Hz | 72 bits |
| turbo | 6 s | 20 Hz | 160 Hz | 72 bits |
| ultra | 4 s | 31.25 Hz | 250 Hz | 72 bits |

```sh
hfmodem harrier encode --mode js8 --speed normal --call K1ABC --message "W9XYZ HELLO" --out out.wav
hfmodem harrier decode --mode js8 --speed normal out.wav
```

`encode` writes as many slots as the message takes. `decode` lists each frame, then the
messages put together from them. `whole` is false where a frame was missed or the
message's own check disagrees, and an ellipsis marks the hole.

Text frames after the first do not say who sent them. Two stations on one offset are told
apart when their frequencies differ by 2 Hz or more (3 Hz at turbo, 4.7 Hz at ultra) or
their clocks by 0.2 s, and the message with a frame missing is then marked. Closer than
that, another station's frame can stand in a message unmarked, unless the message has its
own check.

## On the air

JS8 runs in `hfmodem console chat` beside VARA, PACTOR and ARDOP. Set the computer's
clock first; [`hfmodem clock`](../../clock.md) does it from WWV. `/channel js820` goes to
the 20 m JS8 calling dial, and `js8BAND` to that of any other band.

| Command | What it does |
|---|---|
| `/js8 W9XYZ HELLO` | sends one line to a station, a group or, with no callsign, to anyone |
| `/js8 CQ CQ CQ EN52` | calls CQ |
| `/call W9XYZ js8` | asks for a report, then keeps a link; type lines and `/bye` |
| `/js8 speed fast` | sets the speed we call at; answers go out at the caller's own |
| `/js8 auto on` | answers queries, relays and keeps messages for others |
| `/js8 heartbeat 30` | sends a heartbeat every 30 minutes and answers those of others |
| `/js8 info TEXT`, `/js8 status TEXT` | what `INFO?` and `STATUS?` are told |
| `/js8 inbox` | lists messages left here |

A frame is keyed whole, so each speed needs a long enough key limit. A quarter of each
frame's length is kept in hand for the transmitter's watchdog. Slow therefore needs
`max_key_s = 32` or more under `[rig]` in `station.toml`, and normal 16. The default is 30,
so slow is not offered until that is set. A caller at slow is then answered at normal. They
may have chosen slow for a weak path and not hear the answer, so the console says when this
happens.

An answer goes out on the offset where it was asked. Everything else goes to an offset where
nobody was heard in the last five minutes, near 1500 Hz, and heartbeats between 500 and
1000 Hz. A message that finds no slot is dropped after five minutes, an automatic answer
after two, and the console says which.

Automatic answers and heartbeats are off until those commands turn them on. The BBS
answer does not turn them on: with it alone, the station takes callers who type a line to
it, and leaves queries and relays alone. `/call CALL js8` begins with `SNR?`, so a BBS that
is to be called that way needs `/js8 auto on` as well.

With automatic answers on, the station answers `SNR?`, `GRID?`, `INFO?`, `STATUS?`,
`HEARING?`, `AGN?`, `QUERY CALL`, `QUERY MSGS`, `QUERY MSG n`, `MSG`, `MSG TO:CALL` and
relays with `>`. Queries to everybody are answered once in 55 minutes for each station.
One station gets at most eight automatic answers in ten minutes, and an automatic answer is
never answered. `AGN?` brings our last message again only if that message asks for nothing.
Heartbeats are answered while we send our own, with or without `/js8 auto on`.

### The BBS over JS8

A caller needs an ordinary JS8 program and nothing else. They send `W9SSJ BBS`, read the
menu, and send each choice the same way: `W9SSJ OPEN MAILBOX`. The answers come as
directed messages of whole words. A long one comes in pieces that end in `...`, with a
slot between them. `AGN?` brings the last piece again. If part of what the caller sent is
lost, the station sends `AGN?` itself. A line that arrives twice before it is answered
counts once. `SK` ends the contact.

One screen is at most 240 characters. A page takes minutes at normal speed, and the
first answer says that JS8 is slow. A caller may be silent for an hour before the link is
ended. After a contact, or after our operator sends a station a line with `/js8`, only `BBS`
alone opens the board to that station for ten minutes. On a JS8 calling dial the BBS offers to move up the band before it opens.

A station that answers with the BBS needs the word list below to read what callers type.

## The word list

JS8 stations send most text as numbers from a published list of 262,144 words. hfmodem
does not carry the list. `hfmodem console data init` fetches it once. Without it,
callsigns, locators, reports, commands and text spelled by letters still read, and
everything can still be sent, in more frames.

## The signal

79 symbols of eight tones, stepped without smoothing. Three 7-symbol Costas arrays stand
at symbols 0, 36 and 72: `4256130` three times at normal speed, and `0623541`, `1502364`,
`2506413` at the others. Each symbol between them is three bits, read as a plain binary
number. The first 29 carry parity and the last 29 the message.

The message is 72 bits, three flag bits and a 12-bit check, protected by a (174,87)
low-density parity-check code. The flags mark a transmission's first frame (1), its last
(2) and text that uses all 72 bits (4). The check is the remainder of the first 75 bits
and 13 zeros by `x^12 + 0xC06`, exclusive-or 42.

| First 3 bits | Frame | The other 69 |
|---|---|---|
| 0 | heartbeat or CQ | callsign 50, CQ flag 1, locator 15, kind 3 |
| 1 | a long callsign speaking | callsign 50, locator 16, unused 3 |
| 2 | a command to a long callsign | callsign 50, command 16, unused 3 |
| 3 | directed | from 28, to 28, command 5, `/P` flags 2, report 6 |
| 4 to 7 | text at normal speed | second bit: 0 letters, 1 words; text 70 |

Text ends with a 0 and then ones to fill the frame. The text of a stored or relayed message
or a query ends with a space and three characters of CRC-16/KERMIT in base 41.

## Measured in simulation

Frames decoded, in percent, over 40 tries. Signal-to-noise ratio in 2500 Hz, clock off by
up to half a second.

| White noise | -25 | -23 | -21 | -19 | -17 | -15 | -13 dB |
|---|---|---|---|---|---|---|---|
| slow | 10 | 85 | 100 | 100 | 100 | 100 | 100 |
| normal | 0 | 0 | 42 | 100 | 100 | 100 | 100 |
| FT8 | 0 | 0 | 38 | 100 | 100 | 100 | 100 |
| fast | 0 | 0 | 0 | 28 | 98 | 100 | 100 |
| turbo | 0 | 0 | 0 | 0 | 8 | 78 | 100 |
| ultra | 0 | 0 | 0 | 0 | 0 | 5 | 88 |

| Two paths 1 ms apart, 0.5 Hz fading | -21 | -18 | -15 | -12 | -9 | -6 dB |
|---|---|---|---|---|---|---|
| slow | 68 | 98 | 100 | 100 | 100 | 100 |
| normal | 2 | 50 | 92 | 100 | 100 | 100 |
| FT8 | 5 | 52 | 98 | 100 | 100 | 100 |
| fast | 0 | 20 | 68 | 85 | 98 | 100 |
| turbo | 0 | 0 | 38 | 62 | 92 | 100 |
| ultra | 0 | 0 | 8 | 58 | 62 | 90 |

No message was reported in 300 slots of noise alone at normal speed, nor in 300 at fast.

## Where the format comes from

JS8 has no published description of its signal. These are the sources of what
`hfmodem/harrier` uses. File names in the last column are JS8Call's, which is under the GNU
GPL, version 3.

| In harrier | Source |
|---|---|
| parity checks (`ldpc.py`) | measured from JS8 transmissions: 168 recorded frames, each checked against the 87 relations found. The last message bit is always zero, so the checks that cover it are unknown and it is not used |
| parity bits | worked out from those checks |
| 12-bit check, bit order (`js8.py`) | `JS8.cpp` |
| Costas arrays | `JS8.h` |
| slot, start and symbol times | `commons.h`, `JS8Submode.cpp` |
| frame types and flags (`js8_message.py`) | `Varicode.h` |
| commands, CQ forms, groups, letter codes, long callsigns, locators, reports, text check | `Varicode.cpp` |
| 10 Hz limit between frames of one message | `processRxActivity.cpp` |
| word numbers, short callsigns (`js8_packing.py`) | written from a description of `JSC.cpp` and `Varicode.cpp`, without seeing either |
| numbers of single characters (`js8_words.py`) | `JSC_map.cpp` |
| the word list | `JSC_map.cpp`, fetched by the operator and never shipped |
| wording of replies, relays and stored messages (`js8_station.py`) | `processCommandActivity.cpp`, `mainwindow.cpp` and the user guide |
| calling dials | the user guide |
