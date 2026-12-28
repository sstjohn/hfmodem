<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Data2G on HF

This modem follows the Data2G 1.0.0 protocol, which stays the same through every 1.x
release. Data2G 0.x stations use an earlier one and cannot connect.

Both stations can receive compressed text from the first burst. The modem
uses one picture to send and receive. Each dot's location gives three
letters and its colour gives up to two positions in the compression
dictionary. Turning off compression affects only what you send.

![Enlarged view of the Data2G compression constellation](qam-view.png)

In the chat console, choose the agreed channel and type `/call N0CALL-1 data2g`,
substituting the other station's callsign including its suffix. Wait for
`CONNECTED` before typing. On a station that offers a bulletin board, use
`/bbs enter`, then `PLAY zork` if the board lists that game. Follow the
console's instructions if the board asks you to move to a working channel.

The station's Data2G lane uses the command and data sockets of the VARA
host interface. For example, an answering client sends `MYCALL N0CALL-1`,
`BW500` and `LISTEN ON` as separate carriage-return-terminated commands.
A caller sets its own call and bandwidth, then sends
`CONNECT W1AW N0CALL-1`. Put the chat or mail bytes on the data socket.
Wait for `BUFFER 0` before `DISCONNECT`. The station also offers WMHI.

## What happens during a contact

The modem uses upper sideband with 8 kHz audio. The channel and the
two stations' bandwidth settings cap the link at 500, 1200 or 2300 Hz.
A call starts on ten or twenty-four parallel carriers. The caller also
tries single tones if they fit the station's keying limit. It makes up to
12 attempts about 11 to 14 seconds apart, so a gateway that scans every
54 seconds has time for two rounds. An unanswered call lasts about
2½ minutes. The operator can stop it earlier or set a shorter mail
timeout. The callsigns and a fresh call number distinguish this contact
from earlier ones.

At connection time each station tells the other whether it can receive
OFDM without the opening tones. This modem can. Skipping the tones saves
0.32 s on each OFDM data burst, answer or poll. Calls, disconnects, their
replies, station IDs and single-tone modes keep the tones.

The receiver listens for opening tones throughout the contact. It also
searches all three bandwidths for the repeated OFDM preamble and uses
the header to tell where the repeats end. It measures tuning error
against a one-sided reference so the mirror image of the signal cannot
cancel the tuning correction. Pilots track the channel
and clock drift. The opening tones use full power. In 64- and 256-point
modes the preamble matches the average data power. Other OFDM modes
use a stronger preamble. All modes keep the same 0.85 sample peak.
The receiver accounts for these levels when reporting signal quality.

Each station recommends a speed for the other direction. A receiver can
keep good blocks beyond a gap and request just the missing blocks. It
combines evidence across retransmissions, even when a block moves.
When the speed changes, the sender can repack the outstanding bytes at
the new speed, once the other station has answered the last data sent.
The receiver delivers records in order and only once.
During silence the caller polls every 15 to 30 seconds. It answers
a wake, a restart or a report of a lost reply immediately. A station
puts its callsign in front of a turn at least every ten minutes, except
while a person is at the chat keyboard, and sends it at closing.

## Pilots and point sets

The wheel includes pilot phases and five point sets measured at build time
from eight Data2G recordings. A source checkout measures them once before
the first contact and saves the result in the user cache. All 53 speeds
work offline. The fastest, 2400/14, carries 296 payload bytes per 288 ms
before burst overhead.

## Limits

The modem requests full answers.
The station keying limit applies to transmission. A peer can send a
valid tone burst longer than 30 seconds. For bursts of 27 seconds or
more the receiver requires a close match on at least half of the
header tones before waiting for the rest.

The modem drops a link after 90 seconds without a decoded reply.
It starts an orderly close after 300 seconds without data activity
if no local data is waiting. Each newly received or confirmed block
restarts that timer, even when earlier blocks are missing.

On the air it has sent mail to a Winlink gateway on 40 m
([status](../../STATUS.md#mercury-data2g-aether-hf-and-js8)). Simulated paths cover every
speed from −7 to +7 Hz of tuning error in 0.25 Hz steps, with separate
tests near ±100 Hz.
