<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# FT8 and WSPR

harrier reads and writes FT8 and WSPR. The console listens to either:

```sh
hfmodem console ft8 monitor --freq 14074
hfmodem console wspr monitor --freq 14095.6
hfmodem console wspr monitor --wav 261010_1916.wav
```

Each line gives the audio frequency, the callsign, the signal-to-noise ratio in
2500 Hz, how late the signal began and the message. Both modes keep to slots of the
clock, 15 seconds for FT8 and two minutes for WSPR, so set the computer's clock first;
[`hfmodem clock`](../../clock.md) does it from WWV. A saved recording is taken to begin with
a slot, and the console says so. A capture made by the monitor carries its own start time.

A callsign in angle brackets was sent as a hash. It is named once the full callsign
has been heard in the same run, and is `<...>` until then.

If signals begin at the wrong time, or can only be read outside their slots, a `CLOCK`
line says by how much the clock looks off.

FT8 carries a check in every message. WSPR has none, so a WSPR message that only just
fits its signal is marked `?`. Wait to hear it twice.

## Sending

```sh
hfmodem console ft8 send --band 20 --execute
hfmodem console wspr send --band 40 --power 5 --times 6 --execute
```

`send` takes the station, tunes to the mode's usual dial on the band and sends in the
next slot. `--dry-run` in place of `--execute` prints the plan and opens nothing. `--freq`
tunes a USB dial in kHz, and with neither the dial stays where it is. FT8 sends
`CQ`, your callsign and locator unless you give other words. WSPR sends your
callsign, locator and power. A callsign with a prefix or suffix needs two WSPR messages
to give its locator, sent in turn, so use `--times 2` or more.

`--times N` makes a series, which ends by itself after N transmissions. FT8 uses every
second slot of it and WSPR one in five, or as `--every` says. The stations heard
in the slots between are listed. Ctrl-C stops at once, also in the middle of a transmission.

What the station file has to say:

- `[station] transmit = true`, `mycall` and `grid`.
- `[rig] max_key_s = 140` for WSPR, which holds the transmitter on for 111 seconds. The
  default 30 is enough for FT8. The setting is the limit for every mode. The radio's own
  time-out timer has to allow two minutes as well.
- `[rig] power_w` for WSPR, set to the power the radio is really at, because the message states
  it. `--power W` instead sets the radio and the message together. WSPR has steps of 0, 3
  and 7 in dBm, and the nearest is sent.

FT8 and WSPR transmit at full power throughout. Turn the radio down if it is not rated for
that.

Before the station is taken, the computer's clock is checked against a time server. If it is off, the
transmission still starts at the right time, and the difference is printed; `hfmodem
clock --set` puts the clock right from WWV. `--time-server` names another
server, and `--time-server none` skips the check. With no answer the transmission goes
ahead by the computer's clock, and says so.

Your callsign goes out in every one of these messages, so no Morse identification follows. A
message that carries it only as a hash does not count, and the
[Morse one](../../IDENTIFICATION.md) follows as the station file says.

## FT8 contacts

```sh
hfmodem console ft8 qso --band 20
```

This lists who is calling CQ, finishing a contact or calling you, each with a number, and
transmits nothing until you type:

| Type | |
|---|---|
| `cq` or `cq 10` | call CQ, five times or as many as given; it stops when somebody answers |
| `3` or `K1ABC` | work the station with that number or callsign |
| `send TEXT` | send this next |
| `stop` | go off the air now, and leave the contact or the CQ |
| `log` | log the contact as it stands |
| `offset 1200` | the audio frequency to send on |
| `band 40` | go to another band |
| `all` | list everybody heard, or only those to work |
| `quit` | leave; so does the end of the input |

You choose every station, also those that answer your CQ. A contact you have begun then
goes on by itself through the locator, the reports, RR73 and 73, because each answer is
due about two seconds after the last message ends. It sends each
message five times at most, also when the other station keeps repeating, and waits up to
four minutes while they work somebody else. When
both reports are through, the contact goes into the ADIF log that `console rtty qso` also
writes; `--log` names another. Nothing begins after it.

Two callsigns that are both of a non-standard form cannot give each other reports in FT8,
and the console says so.

Unless `--offset` or `offset` sets it, the audio frequency is the middle of the widest
space between the stations heard. The key limit, the clock and `--power` are as for `send`.

## Telling PSKReporter who is heard

With [`[pskreporter] report = true`](../../CONFIG.md#pskreporter) in the station file,
`monitor`, `send`, `qso` and sounding publish who is heard on
[PSKReporter](https://pskreporter.info), under the callsign and locator in the same file.
`--no-pskreporter` turns that off for one run, and `--pskreporter` turns it on without the
setting. Each report has the station's callsign, locator,
frequency, signal-to-noise ratio and the time; the same station on the same band is reported
at most every five minutes. The console says so when it begins, and at the end how many
reports were sent.

Messages marked `?`, and callsigns that came only as a hash, are left out. The monitor
reports what your own radio hears, on the dial read from it, and leaves out a message if
the dial moved while it was arriving.

## Messages to WAV files and back

```sh
hfmodem harrier encode --mode ft8 --message "CQ K1ABC FN42" --freq 1500 --out cq.wav
hfmodem harrier decode --mode ft8 cq.wav
```

`encode` writes one slot, 12 kHz mono 16-bit, and a JSON file beside it with the packed
bits, the tones and the first and last samples of the transmission. `--bits HEX` sends
a packed message as it stands. `--start-offset` counts seconds from the usual start, half
a second into an FT8 slot and one second into a WSPR slot. `--freq` is the lowest tone
of FT8 and the middle of the four tones of WSPR.

`decode` prints JSON, or writes it with `--out`. `hashed` lists the callsigns that came
as a hash, with `null` for one not known, and `sure` is false for a WSPR message to hear
twice. `--slot-start` says how far into the file the slot begins. Neither command opens a
radio, a sound card or the network, and the same input gives the same output.

## What it reads

FT8: standard messages, `/R` and `/P`, free text, telemetry, non-standard and hashed
callsigns, and the Field Day, RTTY Roundup, DXpedition and EU VHF contest messages. A
type it does not know is listed as unread. The passband is 100 to 3500 Hz.

WSPR: all three layouts, from 1385 to 1615 Hz, up to 4 s early or 4.5 s late, with up to
4 Hz of drift. A suffix is one letter or digit, or two digits, as the WSPR 2.0 User's
Guide gives it.

## Measured in simulation

One signal in white noise; signal-to-noise ratio in 2500 Hz.

| FT8 | -18 | -19 | -20 | -21 | -22 dB |
|---|---|---|---|---|---|
| Decoded | 100% | 100% | 88% | 40% | 3% |

| WSPR | -27 | -28 | -29 | -30 | -31 dB |
|---|---|---|---|---|---|
| Decoded | 100% | 98% | 80% | 33% | 4% |

Neither mode reported a message in noise alone: 2000 slots of FT8 and 1600 of WSPR.
On an Apple silicon Mac a busy FT8 slot takes about 0.17 s of processor time, and a WSPR
slot with twelve signals about 0.5 s.

## Measured on off-air recordings

Public recordings, against the decodes published for them or the spots the receiving
station reported at the time.

| | Slots | Listed | Also read here |
|---|---|---|---|
| FT8 | 36 | 815 | 764 (94%) |
| WSPR | 88 | 881 | 775 (88%) |

The WSPR misses are mostly weak signals and signals that overlap a stronger one. Real
paths fade and spread, and cost more than the simulated curve shows. About ten more WSPR
messages were false, one in ninety of all those read, and nine of the ten were marked
`?`. Two slots are left out because the spots reported for them were not in the audio.
Signal-to-noise ratios run 2 to 4 dB below the listed ones for WSPR, and
within 1 dB for FT8.

## Sources

- S. Franke K9AN, B. Somerville G4WJS and J. Taylor K1JT, "The FT4 and FT8 Communication
  Protocols", *QEX*, July/August 2020, and its companion tables.
- A. Talbot G4JNT, "The WSPR Coding Process", June 2009.
- J. Taylor K1JT, *WSPR 2.0 User's Guide*, 2010, appendix B.
- WSJT-X, for the numbers that prefixes, suffixes and six-character locators have in WSPR,
  how 3DA0 and 3X callsigns and FT8 reports below -30 are sent, and the FT8 dials.
- [WSPRnet](https://www.wsprnet.org), for the WSPR dials.
