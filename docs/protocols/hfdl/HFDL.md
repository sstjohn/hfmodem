<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# HF Data Link (HFDL)

`hfmodem.peregrine` is both ends of the data link that airliners use on HF:
an aircraft that finds a ground station, logs on and exchanges ACARS messages,
and the ground station that keeps the channel's time, shares out its slots and
serves up to 253 aircraft. It also reads the traffic of others.

This HFDL is experimental; see [Evidence](#evidence) and [Limits](#limits).

## Listening

    hfmodem console hfdl monitor --freq 8977

Dial frequencies are the published channel frequencies, on upper sideband. The
receiver looks 80 Hz either side. The monitor never transmits. It writes a line
for each squitter and for each unit in a burst:

    squitter gs 4 frame 2397 offset 1 table 52 utc yes
    aircraft 17 to gs 4: acked data acars N1TST HF0001 label H1 block 3 text HELLO

## On a station

    [protocols.hfdl]
    enabled  = true
    host     = "hfdl"
    port     = 8342
    channels = [8977000, 11384000]

    [protocols.hfdl.options]
    role         = "aircraft"
    icao         = "A00001"
    registration = "N0CALL"
    flight       = "HF0001"
    log_on       = true

| Option | Role | Meaning |
|---|---|---|
| `role` | | `"aircraft"` or `"ground"` |
| `icao` | aircraft | The 24-bit address, in hex |
| `registration`, `flight` | aircraft | Up to seven and six characters |
| `gs` | both | The ground station's number, 1 to 127. An aircraft leaves it out to take any |
| `position` | aircraft | `[latitude, longitude]` in degrees, sent in reports |
| `log_on` | aircraft | Log on as soon as a ground station is heard. The default is to wait for `LOGON` |
| `utc` | ground | Tell aircraft that this station keeps UTC. Set it when the computer's clock does |
| `offset` | ground | The slots, 0 to 12, by which this channel's frames start after the even 32 seconds |
| `frequencies` | ground | The frequencies in use, a bit for each in the order of the system table. The default is 1, the first |
| `table_version`, `stations` | ground | The system table given to aircraft: `{gs, position, frequencies = [[hz, offset], ...]}` for each station |

`channels` are dial frequencies in Hz. An aircraft tries each for 75 seconds
until it hears a squitter, and moves on from a station that leaves six logons
unanswered. Without `channels` the radio stays where it is. A ground station
never moves the radio.

A burst goes out at its slot's own time, to the sample, through the station's
arbiter. Slots are 117 ms longer than the bursts in them, and a radio is keyed
`[rig.ptt] settle_s` before each, so a `settle_s` above about 0.1 cuts into what
is heard in the slot before. Bursts in neighbouring slots are sent as one
transmission of up to 7.4 seconds.

While an aircraft is logged on, or a ground station has aircraft, the other
lanes do not transmit.

### The command port

Host connections use the
[normal host opening](../../implementation/bateleur/HOST-API.md#host-connections).
Text is ASCII on one line, with `\r`, `\n`, `\\` and `\x07` for what does not fit.

| Command | Role | |
|---|---|---|
| `STATUS`, `VERSION` | both | |
| `LOGON`, `LOGOFF` | aircraft | |
| `SEND [/<label>] <text>` | aircraft | An ACARS message, in as many blocks as it takes. The label is `H1` unless given |
| `POSITION <lat> <lon>`, `FLIGHT <id>` | aircraft | |
| `LIST` | ground | The aircraft logged on: `<number>=<address>,<registration>,<flight>` |
| `SEND <aircraft> [/<label>] <text>` | ground | The aircraft by address, registration or flight |
| `LOGOFF <aircraft>` | ground | |
| `TABLE` | both | The system table |

| Line | When |
|---|---|
| `STATE LOGGING ON`, `STATE LOGGED ON: ...`, `STATE OFF: <why>` | An aircraft's own state |
| `LOGON <address> ...`, `LOGOFF <address> ...` | An aircraft came or went |
| `MESSAGE [<address>] <registration> [<flight>] /<label> <text>` | A whole message for this station |
| `DELIVERED [<address>] <text>`, `FAILED [<address>] <text>` | What became of one sent |
| `REPORT <address> FLIGHT <flight> POSITION <lat> <lon>` | An aircraft's performance or frequency data |
| `TABLE <version>`, `CHANNEL <khz>` | An aircraft has a new table, or moved |
| `HEARD <rate> BIT/S SNR <dB> OFFSET <Hz> <what>` | Every burst read, also others' |
| `SENT <slots>`, `SEND FAILED <why>` | A transmission |

## The waveform

| Part | Where |
|---|---|
| M-PSK at 1800 baud on a carrier 1440 Hz above the dial, root-raised-cosine pulses with a rolloff of 0.31 | `phy.modulate` |
| 448 symbols of unmodulated carrier, then a preamble of 531: a 127-symbol sequence twice, a shifted one that names the mode, and training | `code.preamble` |
| 72 frames, or 168 in a double slot, of 30 data symbols and 15 known ones | `code.frame` |
| Constraint length 7, rate 1/2 code; at 300 bit/s every coded bit is sent twice | `code.encode_bits` |
| A 40-row interleaver across the burst, and a 120-bit scrambler | `code.encode_bits`, `code.scramble` |

| Bit/s | Keying | Octets in one slot | Octets in two |
|---|---|---|---|
| 300 | 2-PSK | 66 | 156 |
| 600 | 2-PSK | 134 | 314 |
| 1200 | 4-PSK | 269 | 629 |
| 1800 | 8-PSK | 404 | 944 |

A burst takes 2.344 seconds, or 4.744 in two slots. Its −26 dB band is 284 to
2596 Hz of audio.

The receiver finds the preamble, waits for the whole burst and equalizes it with
a decision-feedback filter. If the checks fail, it codes what it decoded again
and trains the filter on that, up to four times more.

## The channel

A frame is 32 seconds and 13 slots. In slot 0 the ground station sends its
squitter: the frame's number since midnight UTC, 24 acknowledgments, and who has
each of the next 12 slots. A slot is the ground station's own, open to any
aircraft, or one aircraft's.

| | |
|---|---|
| Slots 3 to 12 of this frame, 1 and 2 of the next | Assigned by the squitter |
| From slot 11 three frames ago to slot 10 of the last | Acknowledged by it: the aircraft's number and four bits |

One bit answers for each unit of a burst, or for two when there are more than
four. This aircraft sends at most four. It asks for more slots in the header of
a burst.

1. The aircraft hears a squitter and sends its address in an open slot.
2. The ground station gives it a number, which is its address from then on.
3. The aircraft sends in open slots, or in its own when it has asked for them.
   What no squitter acknowledges is sent again, up to 12 times.
4. The ground station sends one block at a time to an aircraft, until an ACARS
   acknowledgment comes back, up to six times.
5. An aircraft that has been silent for eight frames is given a slot, and
   answers with its performance data. After 40 frames it is logged off.
6. An aircraft that misses five squitters, or gets no acknowledgment for six
   bursts in a row, logs on again. Messages that waited are sent again whole.

Each end tells the other how fast to send, by the noise and fading it measures:
1800 bit/s from 15 dB in 3 kHz, 1200 from 8, 600 from 3, else 300.

The step counts and limits in this section are this implementation's choices,
not the standard's.

## Sources

The standard is ICAO Annex 10, volume III, part I, chapter 11, with the HFDL
manual (Doc 9741) and ARINC 635. This implementation is written from other
sources:

- **ITU-R M.1458**: the carrier, the symbol rate, the keying and the spectrum.
  The rolloff is worked out from its limits.
- **[dumphfdl](https://github.com/szpajder/dumphfdl)**: the
  preamble, frame, code, interleaver and scrambler, the formats of the units and
  of performance data, frequency data and the system table.
- **[fd-datalink](https://github.com/jmceara/fd-datalink)**, which
  quotes an ICAO working paper (AMCP/5-WP/72, appendix C): what the squitter's
  acknowledgments and slots refer to, and the request for slots.
- **[libacars](https://github.com/szpajder/libacars)**: the
  ACARS block.
- **Recorded traffic** published with
  [a decoder](https://github.com/darauble/HFDL-ACARS-Decoder-Seed), against which
  every format but the system table was checked. None of it is in the tree. Which slots ground stations keep, how they
  answer ACARS blocks and how they log an aircraft off is copied from there.

No code was taken from any of them. Two squitters in the tests were received by
others: one from [FlexDecoder](https://github.com/fredfeldman/FlexDecoder),
one from a recording at the Signal Identification Wiki.

## Evidence

- **dumphfdl reads hfmodem.** Version 1.7.0 read all eight modes from this
  modulator, and a simulated 15-minute contact between a ground station and
  three aircraft: squitters, logons, logoffs, messages, reports and a system
  table of 15 stations.
- **hfmodem reads aircraft and ground stations.** In about five minutes of
  published recordings it read 73 bursts with every check good, dumphfdl 59 of
  the same.
- **The formats are exact.** 549 bursts from aircraft, 131 from ground stations
  and 132 squitters from the air, decoded and encoded again, come out the same
  to the bit.
- **The two ends work together** through lost bursts, collisions and midnight,
  in octets and in audio.

Bursts read in simulation, of 40 for each figure. S/N is in 3 kHz; the fading
channel has two paths 2 ms apart, spread 1 Hz.

| Bit/s | Noise alone | Fading |
|---|---|---|
| 300 | 85% at −4 dB, 100% at −3 | 90% at 0 dB, 98% at 3 |
| 600 | 58% at −2 dB, 100% at −1 | 90% at 3 dB, 100% at 6 (two slots) |
| 1200 | 100% at 2 dB | 95% at 9 dB |
| 1800 | 100% at 8 dB | 88% at 15 dB, 90% at 18 |

## Limits

- What hfmodem sends is checked in simulation.
- The system table and its request follow dumphfdl's reading of them.
- The link service is the direct one, also for an aircraft that asks for the
  reliable one. Numbered data and ISO 8208 are read as "numbered data".
- A ground station works one frequency. It does not tell of its others in its
  squitters or move an aircraft to one, and its link with a message centre is
  the command port.
- An aircraft searches the list it is given. It does not take frequencies from
  the system table.
- Reading a badly faded burst took up to 1.2 seconds on a server processor. On
  a computer half as fast a slot after it can be missed.
