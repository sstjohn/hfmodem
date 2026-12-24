<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Maritime digital selective calling (DSC), MF and HF

`hfmodem.bateleur.dsc` reads and sends the calls that ships and coast stations
make on 2187.5, 4207.5, 6312, 8414.5, 12577 and 16804.5 kHz and on the routine
calling channels: test calls, calls to a voice frequency, position requests,
calls to a group or an area, and distress alerts.

**This is not GMDSS equipment.** It is experimental, and it must not be
anybody's means of calling for help or of hearing a call for help. A false
distress alert starts a real search and rescue.

## Listening

    hfmodem console dsc monitor --freq 8412.8

The signal is centred on 1700 Hz of audio, so the dial is 1.7 kHz below the
published channel, on upper sideband. `--audio-centre` moves the centre for a
receiver or a recording tuned otherwise. The receiver looks 60 Hz either side
of it and reads an inverted sideband too. The monitor never transmits.

    TEST SAFETY FROM 002371000 TO 538010255 IN REPLY
    CALL SAFETY FROM 002241022 TO ALL MODE J3E FREQUENCY 2123/1698

`CHECK BAD` marks a call whose error check failed or that has characters
missing. Any field of it may be wrong.

## On a station

    [protocols.dsc]
    enabled     = true
    host        = "dsc"
    port        = 8341
    addresses   = ["366999999", "036699999"]   # own MMSI, then group identities
    acknowledge = false
    emergency   = false
    invert      = false

The lane listens on whatever channel the radio is on and never moves it. Host
connections use the
[normal host opening](../../implementation/bateleur/HOST-API.md#host-connections).
Frequencies are in kHz, in steps of 0.1: what the called station is to receive
on, then what it is to send on.

| Command | What it sends |
|---|---|
| `TEST <mmsi>` | A test call that asks for an answer |
| `CALL <mmsi> <category> [<khz> [<khz>]]` | An individual call to SSB voice, category ROUTINE, SAFETY or URGENCY; only a coast station may be left to name the frequency |
| `GROUP <group mmsi> <khz> [<khz>]` | A routine call to a group |
| `AREA <north> <west> <degrees south> <degrees east> <category> <khz> [<khz>]` | A SAFETY or URGENCY call to the ships in an area, in whole degrees; south and west are negative in the corner |
| `POSREQ <mmsi>` | A request for a ship's position |
| `ACK <mmsi> [<khz> [<khz>]]` | An answer to that station's last call that asked for one. It repeats the call's frequencies unless given others, first the one this station receives on |
| `UNABLE <mmsi> <reason>` | The same, declining: `BUSY`, `NO-OPERATOR`, `CHANNEL-UNUSABLE` ... A refused position request carries no reason |
| `ARM <own mmsi>`, then `DISTRESS <code> <nature>` | A distress alert; see below |
| `CANCEL ALERT` | The call that cancels an alert this station has sent. Say so by voice too |

`POSITION <lat> <lon> [<hhmm>]` sets this station's position and its UTC time
for area calls, answers and alerts. It is forgotten after 23.5 hours. `CANCEL`
disarms and stops an alert between transmissions. `STATUS` and `VERSION` send
nothing. Every call heard is written as a `CALL` line, ending `MINE` when it is
for this station.

The `part97` profile refuses the marine channels.

## What can send a distress alert

- `transmit = false` stops everything, as in every lane.
- `emergency` is false unless the station file says otherwise. Without it
  nothing arms an alert, and urgency calls are refused.
- With it, `ARM` with this station's own MMSI returns a four-digit code. The
  code lasts 30 seconds and works once; a wrong one, or `CANCEL`, disarms.
- `DISTRESS` with the code sends the alert five times. A refused transmission
  ends it. The five run together without a break, 36 seconds, if the station may
  key that long: `[rig] max_key_s = 46` or more. At the default of 30 they go as
  three and then two. `CANCEL` cannot stop a transmission that has begun.
- `CANCEL ALERT` is refused unless this station sent an alert since it started, or
  one is waiting or on the air. It cancels the last alert that went out; one
  stopped before its first transmission needs no cancelling and none is sent.
- No other command, and no program calling the modem's ordinary `call`, sends a
  call in the distress category.
- `acknowledge` answers only an individual test call to this station whose error
  check is good. Another's distress alert is never acknowledged or relayed from
  here, by itself or by command.

## The waveform

| Part | Where |
|---|---|
| FSK, 1785 Hz for 0 and 1615 Hz for 1, 100 bits a second, phase continuous | `fsk.modulate` |
| Selcall's ten-bit character: seven bits, least significant first, then the count of 0s among them, most significant first | `selcall.code.char_bits` |
| 200 bits of dot pattern, or 20 to a coast station and in answers to individual calls | `fsk.dots_for` |
| Phasing: 125 six times in the DX position, 111 down to 104 in the RX position, the last two against the doubled format specifier | `code.air_chars` |
| Each character in the DX position, and again five characters later in the RX position | `code.air_chars` |
| Format, address, category, own MMSI, telecommands and message, an end character, the error check, the end character twice more | `code.encode` |
| The error check: the exclusive-or of the characters from one format specifier to one end character | `code.encode` |

This is the maritime layout. Land-mobile [selcall](SELCALL.md) uses other
phasing, the opposite tones and other calls.

## Evidence

- **A real transmission.** The TAOSW.DSC_Decoder project publishes 65 seconds
  of 8414 kHz upper sideband audio from March 8, 2025, in `testFiles`. It holds
  five answers to test calls from 002371000, Olympia Radio in Greece. All five read with the check good and nothing missing. Rebuilt from
  what was read, the phasing and characters agree with the received bits in all
  620 bits of each of the five. The recording is not in the tree.
- **Real symbol streams.** The same project's tests and notes list streams
  received on 2187.5 and 8414.5 kHz with what decoders made of them. Seven of
  them, among them one distress alert, read the same here and are written back
  character for character (`tests/bateleur/dsc`).
- **Real VHF calls.** Channel 70 carries the same characters at 1200 baud. Of
  five recordings in the vhf-dsc project, a distress acknowledgment, a distress
  relay and a test answer read the same here and are written back
  character for character, and two calls that name VHF channels read right. The
  relay is followed by a finer position, which the receiver passes over.
- **Simulated channels.** 100 different calls a row, S/N in 3 kHz, up to 45 Hz
  off frequency:

  | Channel | S/N | Read | Read wrongly with the check good |
  |---|---|---|---|
  | White noise | -8 dB | 60 | 0 |
  | | -7 dB | 87 | 0 |
  | | -6 dB | 96 | 0 |
  | | -4 dB | 100 | 0 |
  | ITU-R good | 0 dB | 64 | 0 |
  | | 5 dB | 91 | 0 |
  | ITU-R poor | 0 dB | 85 | 0 |
  | | 5 dB | 97 | 0 |
  | | 10 dB | 100 | 0 |

- 200 minutes of noise alone made no call.

## Sources

Fields, codes and sequences follow Recommendation ITU-R M.493-16 (December
2023). Three points of how it is applied here:

- **Calls to all ships.** On MF and HF these are for distress traffic; other
  calls go to an area. Coast stations still sent routine safety calls to all
  ships in 2025, so here they are read and not sent.
- **A distress alert or a call to all ships** counts only if its format is read
  twice.
- **The answer to a position request** ends with the time of the position. An
  answer without one is still read.

## Not verified, and not implemented

- **Not heard by a marine radio.** Nothing sent from here has been received by
  other equipment.
- **From the standard only, with no real call to compare:** groups, the answer
  to a position request, frequencies in steps of 10 Hz, automatic connection and
  semi-automatic calls with a telephone number.
- **Semi-automatic calls** (format 123) are read, not sent. The length of a
  finished one is not shown; M.493 does not say how it is coded.
- **Expansion sequences**, a finer position after a distress call or a position
  answer, are neither shown nor sent.
- **VHF channel 70**, which is 1200 baud on FM, is not received.
- **Shipboard procedures.** Nothing listens before sending, scans the six
  distress channels, repeats an unacknowledged alert after four minutes, answers
  position requests by itself after an alert, or sounds an alarm.
