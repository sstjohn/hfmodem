<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# CHAT

CHAT stations find one another on a calling frequency, move to a free slot
and exchange text, mail, files and game moves. This specification defines
CHAT. A carrier supplies calls, answers, delivery progress and disconnects.
It may also carry unconnected messages. A channel selects the dial, slots
and record convention.

## CHAT calling frequencies

These are USB dial frequencies in kHz. A dash means the plan has no
default on that band. A station can use an agreed channel instead.

| Band (m) | Narrow, 750 Hz spacing | Wide, 2500 Hz spacing |
| --- | ---: | ---: |
| 160 | — | 1980 |
| 80 | 3595 | 3610 |
| 60 | — | 5360 |
| 40 | 7105 | 7120 |
| 30 | 10133 | — |
| 20 | 14105 | 14120 |
| 17 | 18107 | 18115 |
| 15 | 21105 | 21115 |
| 12 | 24927 | 24935 |
| 10 | 28105 | 28305 |
| 6 | 50330 | 50350 |

Sabir listens with the other modes. Use `--modes sabir` to listen in Sabir
alone. Sabir calls CQ, beacons and broadcasts on tones. Connected CHAT uses the fastest form both stations accept within
the channel ceiling. The plan shows the ceiling.

| Sabir form | Audio passband (Hz) |
| --- | --- |
| Tones, 46.875 baud | 1280–1720 |
| 1125 Hz OFDM | 840–2160 |
| 2625 Hz OFDM | 140–2860 |

Slot 0 is the calling dial. Slots 1 through 5 go down by one through five
spacings. Slots 11 through 15 go up by one through five. At 7105, slot 1
is 7104.250 and slot 12 is 7106.500. At 7120, slot 1 is 7117.500.
Use the channel's explicit slots when present. Check the occupied width,
band segment, station profile, control permission and channel activity before
sending. Listen on the proposed slot too. A listed dial grants no permission
to transmit. The narrow plan normally carries 500 Hz signals.

## Finding stations

A CQ names a call and may give a slot and a width. Answer the base call
on that slot at the advertised width. For example, `W9SSJ-1` at 500 Hz
invites a call to `W9SSJ` one slot below. A bare call invites a call on
the current dial. Suffix 9 marks a beacon. A beacon makes no move request.
Record the sender, dial, carrier, time, signal report when available, slot
and advertised services in the heard list. Keep the source of each report.
A replay is history and cannot authorize an automatic answer.

The advanced beacon is ASCII `2`, a rank digit (0 or 1), a service
letter, a six-character Maidenhead locator and a call. Accept lowercase
subsquare letters. Send `20AEN51AAW9SSJ` for rank 0 and VMail. A fixed
20-character field pads this with six spaces. The service letter is ASCII
64 plus the sum of the distinct service bits. VMail V is 1, email E is 2,
AI A is 4 and BBS B is 8. Cluster C has no bit. Thus VEB gives K.

A broadcast addresses ALL or one call. The body is UTF-8 text or a
specified binary message. On AX.25 use UI control 03 and PID F0. The
following hex includes KISS framing for a W9SSJ broadcast of `hello`.

```text
c00182989840404040e0ae72a6a69440406103f068656c6c6fc0
```

PACTOR unproto, Sabir tone datagrams and ARDOP FEC use `<type|sender|aux|data|check>`.
The four data fields are printable ASCII excluding angle brackets and
the vertical bar. Include the three intervening bars in the check.
Compute CRC-8 with polynomial 07, initial remainder zero, most significant
bit first, no final XOR. Reduce modulo 91 and use the zero-based character
at that index in ASCII 33 through 126 with `<`, `>` and `|` removed.
Discard a failed check as a source of automatic actions.

```text
<1|W9SSJ|0A|EN51AA|Y>
<2|W9SSJ|||H>
<2|W9SSJ-1|||j>
<3|W9SSJ|ALL|aGVsbG8=|C>
<5|W9SSJ|ALL|WL;14105;V500;24|`>
```

Type 1 gives rank, services and optional locator. Type 2 calls CQ.
Type 3 names the destination in aux and encodes the body as standard
padded Base64. Type 4 in a robust lead carries direct UTF-8 body bytes
instead of Base64, so the same body is hex `68656c6c6f`. Type 5 carries
the compact gateway report below.

## Connected records

Write the count as one to nine ASCII decimal digits, one ASCII space
and the UTF-8 body. The count excludes its own digits and the space.
Zero is legal. The maximum count is 1,000,000. Never split a Unicode
character at the end of a record. Buffer fragments until the complete
count arrives. Parse successive records even when they share a read.
Discard incomplete state on disconnect. No record crosses a contact.

| Convention | Count | Example on the wire |
| --- | --- | --- |
| VARA, Aether HF, Ion HF | UTF-16 code units, two above U+FFFF | `4 café` |
| ARDOP, Data2G, Mercury, Sabir | UTF-8 octets | `5 café` |
| PACTOR | UTF-8 octets including final `~#` | `7 café~#` |

The UTF-8 body of café is hex `636166c3a9`. Octet readers accept CR,
LF, space and `~#` between records and remove one final `~#` inside a
record. PACTOR sends at most 65,600 body bytes. Plain terminals exchange
typed text in their carrier's line convention. Do not send counted
controls to a terminal. A packet terminal takes CR-ended lines.

Inside a record, read plain text and tags in order. Names are case
sensitive. A scalar value follows the first colon and contains no angle
brackets, CR or LF. Structured messages below define their own fields.
A tag can be adjacent to text or to another tag. Show unknown or
unfinished markup verbatim and continue with the next complete item.
For example, `x<NEW:7><R+03>` shows `x<NEW:7>` and reports +3 dB.
Do not act on tags embedded in a mail body, a file or terminal text.

### Opening, services and closing

Examples below omit the count unless they start with a decimal count.

| Example | Meaning |
| --- | --- |
| `15 de W9SSJ <R-05>` | Opening with a signal report in dB. Omit the report before measurement. |
| `<R+03>` | Signed two-digit report. Round and clamp to −99 through +99. |
| `<NAME:Sam><QTH:Madison><LOC:EN53AB>` | Operator, location and grid. Extra profile lines follow with CR LF. |
| `<EM:a@example.test>`, `<FC:K1ABC/M>` | Email and callsign fields. |
| `<INFO>` | Request station information. |
| `<S:VEB>` | Offer services by letter. On PACTOR V includes attachments. |
| `<CB:DX>` | Cluster text. |
| `<LHR>`, `<LHE>`, `<LHJ>` | Request the heard list, report an empty list or decline. |
| `<VRP>`, `<VRPJ>` | Request a peek or refuse the request. |
| `<AWAY>` | Away status. The away text may follow. |
| `<SP:3>`, `<SPR>`, `<SPJ>` | Request PACTOR level 3, approve or decline. Keep the level on refusal. |
| `<IE>`, `<AE>` | Idle or away idle time is about to expire. |
| `8 73<DISC>` | Farewell and request to close. Drain outstanding data before disconnecting. |

The display tokens `<NAME>`, `<QTH>`, `<LOC>`, `<RIG>`, `<ANT>`,
`<CALL>`, `<VER>`, `<FSR>`, `<QSF>`, `<SND>`, `<SNRR>`, `<VSI>`
and `&IT&` have no automatic action. A receiver preserves their spelling.

### Changing frequency

| Example | Meaning |
| --- | --- |
| `3 <Q>`, `<AWQ>` | Ready to move, present or away respectively. |
| `7 <Q:-75>`, `<Q:75>`, `<Q:0>` | Offset in tens of Hz from the current dial. Move down 750 Hz, up 750 Hz or stay. |
| `8 <QSYD>~#`, `<QSYU>` | One spacing down or up on the directional plan. |
| `<QSYF>000007104250</QSYF>` | Invite a move to a positive absolute dial in Hz, exactly 12 digits. |
| `<QF:7104250>` | Advertise a dial in Hz in a broadcast. This alone never orders a retune. |
| `<QSYR>`, `<QSYJ>`, `<QJO>` | Accept, decline or reject a move outside the slot range. |
| `4 <TL>` | Announce arrival. |

Wait for readiness before inviting an automatic move. Check the target
and wait for delivery and a break in transmission. In the narrow VARA
exchange the inviter sends TL on the new dial and the follower answers
QSYR there. In the advance-acceptance exchange send QSYR on the old
dial and allow ten seconds for the move. A PACTOR follower may move
silently. If the invitation arrived, QSYR cannot be delivered and nothing
more is heard on the old dial, follow the inviter: stop acknowledging, move,
check that the new dial is clear, send TL and listen for 25 seconds.
Stay while the inviter is still heard on the old dial.
Send TL on arrival. Refusal cancels the move. If contact
cannot be recovered, close and return to the calling channel. Keep the
four-minute PACTOR calling-channel limit.

## Mail

A VMail is one record. Write SM, optional UTC time, original sender and
recipient, then subject and body, in this order. A missing recipient
means the connected station. Each header occurs at most once. Addresses
are printable, contain no whitespace and have at most 254 characters.
The body may span lines. Angle brackets are excluded from all fields.

```text
24 <SM><SBJ:Test><MSG:mail>
<SM><TME:2026-01-02 03:04:05><FRM:W9SSJ><TO:K1ABC><SBJ:Test><MSG:mail>
<SM><TO:a@example.test><SBJ:Test><MSG:mail><EG><RE:b@example.test>
```

Only one delivery can await a receipt at a time. A link-level
acknowledgement does not transfer custody. On interruption keep an
unconfirmed copy. A late receipt cannot confirm a different transfer.

| Example | Meaning |
| --- | --- |
| `5 <SMR>` | The receiving station took custody of the message. |
| `<SMF>`, `<SMFP>` | Refused, or parking unavailable. |
| `<VW>` | Mail is waiting on this link. |
| `<SMP>`, `<SMU>` | Directed waiting-mail notification, ordinary or urgent. |
| `<E>`, `<EA>` | Email gateway offer or availability. |
| `<EG><RE:b@example.test>` | Submit to the gateway with a reply address. The whole envelope fits in 500 bytes. |
| `<ER>`, `<EJ>` | Gateway confirmation or rejection. SMR alone only confirms custody. |

## Public frames

Send on the calling dial without opening a link. Include the preamble,
lead, identification and any copies when checking the signal against
the slot and its neighbours. Omit a wide lead or use a narrower frame
if needed. Skip the transmission if no form fits.

VARA uses its advanced beacon and UI to ALL. PACTOR, ARDOP and Sabir
use the envelopes above for beacons. Aether HF uses the native beacon
with the CHAT bit, answer flag and type 2 locator when known. Its
type 0 DATAGRAM carries a binary gateway report in one piece. OHF 2800
uses the native beacon with its locator and BBS flag, and an unacknowledged
CHAT datagram to ALL for the text gateway report.

For the following carriers, prefix the unpadded advanced beacon with
ASCII `CHAT `, as in `CHAT 20AEN51AAW9SSJ`. Use a single dash in place
of a missing locator. The call must match any sender given by the frame.
The [gateway report](#gateway-announcements) replaces the whole beacon.

| Carrier | Beacon and gateway report |
| --- | --- |
| JS8 | Send to `@ALLCALL`. Use Normal for beacons and Slow for text reports, falling back to Normal when needed. Read only complete messages. |
| Robust Packet, HF packet, MODEM73 | AX.25 UI to ALL, PID F0. Use binary reports. MODEM73 sends one R8 frame. |
| Data2G | Mode 9 or 41, public control kind 1, key and direction zero. Extension 126 alone holds the six-byte packed sender followed by the beacon or binary report. |
| Ion HF | R0 or Slice 5, session zero. Full frame kind FE hex, flags and field zero. The report is 22 bytes including its sender. |
| Mercury | N32 or MFSK, seed zero. The 98-byte payload holds E0 hex, one length byte, the six-byte packed sender and that many bytes of beacon or binary report. Pad with zeros. |
| SITOR | Use SITOR-B collective FEC. End each line with CR LF. Leave selective calls to SITOR-A. |

For short Mercury transmissions use DATAC16, seed zero. A beacon holds
E1 hex, the rank-zero service letter, the locator padded to six bytes
with spaces and the packed sender. For a report, split the 22 bytes
including sender and check into two halves. Prefix each half with E2
or E3 hex in order and both bytes of the report check. Send the two
frames in one burst. Accept the second only after a matching first on
the same dial within ten seconds. Check the reassembled report.

For SITOR-B append a space and four uppercase hex digits to the beacon.
Use the report CRC over the ASCII beacon before that space. Send reports
as `GW CALL DATA`. DATA is the binary report in uppercase Base32 without
padding. Discard incomplete lines or failed checks.

## Gateway announcements

A report is an unsigned broadcast to ALL. The sender offers the listed
services, USB dials in kHz, mode and width pairs, and listening minutes
in each hour. Commas separate list entries. The four groups use semicolons.
Use `WL` for Winlink, `RP` for RadioPost or `RP/3` for a personal SSID.
A gateway can append `C` for carriage or `CI` for carriage with Internet
access, then [routes](../../mailgate.md#wire-format) such as `O1ABCD/5`.
Use `24` for continuous listening or half-open minute ranges such as
`00-15,30-45`. GWM lists calls with mail waiting at this gateway.

```text
<GW:WL;14105.0;V500;24>
<GW:RP,WL;7105.0,14105.0;V500,P;00-15,30-45><GWM:K1ABC,W9SSJ>
WL;14105;V500;24
```

Compact text drops the GW wrapper and trailing .0 and appends
`;GWM:K1ABC,W9SSJ` when present. Text reports fit in 90 bytes.
A mode letter followed by width in Hz selects a form. Bare P means P2500.

| Letter | Carrier | Widths in Hz |
| --- | --- | --- |
| A | Aether | 500, 2300 |
| B | BURST | 500, 1000, 2000, 2400 |
| D | Data2G | 500, 1200, 2300 |
| H | Packet | 500 |
| I | Ion | 2450 |
| M | Mercury | 500, 2300, 2750 |
| P | PACTOR | 500, 2500 |
| R | Robust Packet | 500 |
| T | ARDOP | 200, 500, 1000, 2000 |
| V | VARA | 500, 2300, 2750 |
| S | Sabir | 500, 1500, 2750 |

Binary reports use big-endian integers. Read fields in order.

1. Hex 32, then version 1 in the high nibble. Bits 0 through 3 indicate
   RP, WL, minute ranges and an embedded sender respectively.
2. When bit 3 is set, read the six-byte sender. Pack a call as nine
   base-40 digits, most significant first, right padded with spaces.
   Space is 0, A through Z are 1 through 26, 0 through 9 are 27 through 36.
3. Read the personal SSID and dial count minus one as two nibbles, high
   first. The next byte holds pair count and waiting-call count likewise.
4. Read each four-byte dial in Hz. Each pair is one byte. Index the table
   above from zero in the high nibble. Index 200, 500, 1000, 1200, 2000,
   2300, 2400, 2450, 2500, 2750, 1500 from zero in the low nibble.
   Count B0 hex for `C`, B2 for `CI` and B1 followed by three tag bytes
   and one distance and age byte as extra pairs. Skip unknown codes.
   Scheduled routes in [Sabir floor blocks](../../mailgate.md#sabir-floor-block)
   use version 2.
5. For scheduled service read one byte for the range count, then a start
   byte and an end byte for each range. Read each six-byte waiting call.
6. Fixed-size reports pad with zero bytes before the checksum. Finish with
   two bytes of CRC-16, polynomial 1021 hex, initial FFFF hex, most
   significant bit first, no final XOR. Include padding in the check.

For the first report above sent by W9SSJ the short and 22-byte encodings are

```text
3212001000d739a89127d4
321a8e8715aa2000001000d739a891000000000018bc
```

## Boards, files and games

Send the text line `BBS` to enter the board. Commands and replies use
ordinary text records or terminal lines. For example, `PLAY zork` starts
an installed game. Enter the board off the calling channel.

| Example | Meaning |
| --- | --- |
| `<BLR>`, `<BLJ>` | Request a directory or decline it. |
| `<BG:abc.txt>`, `<BGJ>` | Request one named file or decline it. |
| `<SFRD>` | Ready for the offered file. |
| `<SFAB>`, `<SFFA>` | Abort or fail the transfer. |
| `<SFOK>` | Receipt after verification. |

A directory lists name, UTC date and original length in bytes per line.
A board without files answers `<BL:No file>`.
Here CR LF is written as `\r\n`. SF offers the name with a fixed suffix,
gzip length and uppercase MD5 of the compressed bytes. Substitute the
eleven ASCII bytes given in hex below for SUFFIX. SFB carries standard
Base64 in one record. A receiver takes any suffix made of a dot, letters or
digits and the five bytes `5f677a6970`. This example expands to `abc`.

```text
<BL:abc.txt|2026-01-01|3\r\n>
SUFFIX = 2e56617241435f677a6970
<SF:abc.txtSUFFIX|23|D02350DA9EEFAD364774E9B60338785D>
<SFB>H4sIAAAAAAAC/0tMSgYAwkEkNQMAAAA=
```

Two CHAT stations can also play directly.

| Example | Meaning |
| --- | --- |
| `<P:4>`, `<P:3>` | Invite to chess or Battleship. Numbers 1 and 2 identify Tic-Tac-Toe and Connect Four. |
| `<PR>`, `<PJ>` | Accept or decline. |
| `<PM:e2e4>` | Move a chess piece by source and destination. |
| `<PM:A1>`, `<PM:H>`, `<PM:M>`, `<PM:S2>` | Fire a shot, report a hit, miss or sunk ship with number 1 through 5. |
| `<PU:4,1,e2e4>` | Propose resuming a game by number, move count and last move. |
| `<PA>`, `<PE>` | End a game or propose a rematch. |

## Adding a message

Assign an unused tag or broadcast type. Define its fields, limits, sender,
recipient, legal contact states, responses and timeout. Keep previous
meanings and encodings stable. An unrecognized extension must be safe to
display and ignore. Add the reader and writer together and publish exact
vectors here. Test joined records, every split point, malformed input and
an unknown message followed by an ordinary one. Verify that two CHAT
stations agree and that the earlier vectors still pass.
