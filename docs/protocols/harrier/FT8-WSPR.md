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
in the slots between are listed. `--times 0` sends WSPR until Ctrl-C. Ctrl-C stops at once, also in the middle of a transmission.

The station file needs `[station] transmit = true`, `mycall` and `grid`. WSPR holds the
transmitter on for 111 seconds, so the radio's own time-out timer has to allow two minutes.

Another program can hold up the audio for a moment. The transmission then goes on,
and so does the series, and the screen says how much was lost.

Before the station is taken, the computer's clock is checked against a time server. If it is off, the
transmission still starts at the right time, and the difference is printed; `hfmodem
clock --set` puts the clock right from WWV. `--time-server` names another
server, and `--time-server none` skips the check. With no answer the transmission goes
ahead by the computer's clock, and says so.

Your callsign goes out in every one of these messages, so no Morse identification follows.
Where an FT8 message carries it only as a hash or was cut short, the
[Morse one](../../IDENTIFICATION.md) follows as the station file says.

## Band hopping

```sh
hfmodem console wspr monitor --hop
hfmodem console wspr monitor --hop 80 40 30 20
hfmodem console wspr send --hop 80 40 30 20 --tx 40 20 --dry-run
```

`--hop` spends each two-minute slot on another band, by the
[schedule that WSJT-X uses](https://wsjt.sourceforge.io/wsjtx-doc/wsjtx-main-2.7.0.html):

| Minute, and 20 and 40 later | 00 | 02 | 04 | 06 | 08 | 10 | 12 | 14 | 16 | 18 |
|---|---|---|---|---|---|---|---|---|---|---|
| Band, m | 160 | 80 | 60 | 40 | 30 | 20 | 17 | 15 | 12 | 10 |

`--hop` names the bands to listen on, and `--tx` those of them to send on, with commas or spaces. Without `--tx`,
`send` uses all the bands named. `--hop all` listens on all ten, and `send` then needs `--tx`,
which can also be `all`. `--dry-run` shows both lists and the first twenty minutes.

A run sends in one slot of five at most, or as `--every N` says from 3 up, and shares the slots
evenly between the bands. It never sends in two slots in a row, or on a band's slot in two cycles in a
row, so each band is listened to as well. It goes on until Ctrl-C, or for `--times N`
transmissions. The antenna has to suit every band you send on. If the radio
refuses a transmission or cuts it short, that band is only listened to from then on.

The slots of bands you leave out go to the bands where stations more than 3000 km away were heard
in the last three hours, and then to those that suit the height of the sun at your locator.

`--hop-order opposite` keeps off the band of the schedule, and `--hop-order mixed` sends with
the schedule and listens opposite it. The default is `with`: in WSPRnet's reports of
four days in December 2026, a band's own slot had 22 to 68% more receivers, and the same
receivers reported 1.2 to 2 times as many signals from beyond 5000 km in it.

## Power

`--power W` sets the radio, puts that power in the WSPR message, and sets the radio back
afterwards. Without it, WSPR uses `[rig] power_w` or 5 W, whichever is less. To send WSPR with
more than 5 W, raise `[rig] beacon_clamp_w`. `power_clamp_w` holds for it as well.

Many radios go no lower than 5 W. hfmodem goes on from there by lowering the audio: below ALC,
1 dB less audio is 1 dB less power. How much power a level of audio gives is measured once:

1. Tune to the band and set the data mode and output volume you always use.
2. Connect a dummy load. An antenna works too.
3. Run `hfmodem console rig drive --low-power` and follow it.
4. Send: `hfmodem console wspr send --band 20 --power 0.1 --execute`

Repeat it on each band. It sends about ten tones of 2.5 seconds, away from the frequencies of WSPR, FT8 and
other weak signals. If the dial is there, or the frequency is in use, it asks before it moves to another
in the band, and goes back afterwards. On an antenna your callsign follows in Morse.

The tones go out at up to 25 W, or `power_clamp_w` if less, where the radio's own meter is good, and then at the lowest setting, where ALC must begin at the level this predicts. The result
says how many dB the power may be off, and how low the radio can go: down to a thousandth of full
power, where carrier leakage and hum start to matter, or as far as a wattmeter showed if you type its
readings. Every reading is kept in a file that the console names. The output volume is read before each transmission and allowed for, and nothing is sent
if it cannot be read, as on Windows. A radio with finer settings, such as a QRP one, uses
those first.

### Power ramps

```sh
hfmodem console wspr send --band 20 --power 0.1 10 --execute
```

Several powers after `--power` are the turning points of a ramp, with spaces or commas between them:

| | |
|---|---|
| `--power 0.1 10` | up: 0.1, 0.2, 0.5, 1, 2, 5 and 10 W |
| `--power 10 0.1` | down |
| `--power 0.1 10 0.1` | up and down |

The steps are the powers a message can state. Each transmission goes one step on and states its own power. After the last step
the ramp begins again, until Ctrl-C or for `--times N` transmissions. With `--hop` it goes on by a step with
each transmission, whichever band that is on.

A ramp needs a radio whose power is set and read by CAT. Before anything is sent, a ramp that goes above `beacon_clamp_w` or
`power_clamp_w` is refused, and so is one with steps that the radio cannot send on the band, which are named. With `--hop`, `--tx all`
only listens on such a band.

If you type the message yourself, leave the power out of it.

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

## Telling WSPRnet who is heard

With [`[wsprnet] report = true`](../../CONFIG.md#wsprnet) in the station file, or
`--wsprnet` for one run, `wspr monitor`, `wspr send` and WSPR sounding publish the WSPR
stations heard on [WSPRnet](https://www.wsprnet.org). FT8 and OHFD do not go there.

The console says so when it begins, once if the site doesn't take the reports, and at the
end how many were sent.

Messages marked `?` are left out, and so is everything heard while a `CLOCK` line says the
clock looks off. A callsign sent as a hash is reported once its full form has been heard in the
same run.

## Who heard you

```sh
hfmodem console wspr heard
hfmodem console wspr heard --days 7 --band 40
hfmodem console wspr heard K1ABC
```

This lists who reported your WSPR in the last 24 hours, newest first:

```text
wspr.live: 3 reports of K1ABC in the last 24 hours
               UTC  band        MHz  SNR  power  listener  locator  miles
  2026-12-27 16:48  40 m   7.040150  -21    5 W  G4AAA     IO91wm   3,250
  2026-12-27 16:48  40 m   7.040152   -4    5 W  W9XYZ     EN61bw     840
  2026-12-27 16:40  20 m  14.097110  -27    5 W  VK2AAA    QF56od   9,930

  band  reports  listeners  farthest             best SNR
  40 m        2          2  G4AAA, 3,250 miles   -4 dB, W9XYZ
  20 m        1          1  VK2AAA, 9,930 miles  -27 dB, VK2AAA
```

`--hours N` or `--days N` sets how far back to look. The newest 40 reports are listed, or as many as
`--rows` says. The second table counts all of them, up to 5000.

The reports are WSPRnet's, from the public database at [wspr.live](https://wspr.live). It is asked
once each time you run the command, and is sent the callsign, the time span and the bands. No radio is needed.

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
