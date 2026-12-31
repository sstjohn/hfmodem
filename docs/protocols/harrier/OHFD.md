<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# OHFD

OHFD is Jason Milldrum NT7S's slow beacon mode. Unlike FT8 and WSPR it needs no clock: a
transmission may begin at any second. harrier sends and reads all three speeds.

| | Lasts | Tones apart | Width |
|---|---|---|---|
| OHFD30 | 27.5 s | 6.25 Hz | 50 Hz |
| OHFD60 | 55 s | 3.125 Hz | 25 Hz |
| OHFD120 | 110 s | 1.5625 Hz | 12.5 Hz |

## Listening

```sh
hfmodem console ohfd monitor --freq 14085
hfmodem console ohfd monitor --wav recording.wav
```

One monitor reads all three speeds at once. It listens where OHFD stations send, 2490 to 2710 Hz
in the audio, so the radio's filter has to pass that. `--audio-centre` moves the 220 Hz band.
Each message is printed within 10 seconds of its end, with the audio frequency of its lowest tone,
the callsign, the signal-to-noise ratio in 2500 Hz and the drift in hertz from beginning to end.

| Band | USB dial, kHz |
|---|---|
| 160 m | 1850 |
| 80 m | 3585 |
| 60 m | 5354, 5346.5 or 5371.5 |
| 40 m | 7044 |
| 30 m | 10145 |
| 20 m | 14085 |
| 17 m | 18106.2 |
| 15 m | 21085 |
| 12 m | 24926 |
| 10 m | 28105 |

## Sending

```sh
hfmodem console ohfd send --band 20 --speed 60 --times 6 --execute
hfmodem console ohfd send --band 30 --speed 120 --tag HELLO --execute
hfmodem console ohfd send --band 20 --speed 30 --power 0.1 10 --ohfd-org --execute
```

`send` takes the station, tunes to the usual dial on the band and begins at the next second.
It sends your callsign, locator and power, or a whole [message](#messages) if you type one. `--speed` is 30, 60
(the default) or 120. `--dry-run` in place of `--execute` prints the plan and opens nothing. The
audio frequency is a random one in the band, or `--offset`.

`--times N` makes a series, which ends by itself. It sends for one part in five of the time, or
as `--every` says, lists the stations heard in between, and counts its messages from `#0` to `#7`
over and over. `--times 0` goes on until Ctrl-C, which stops at once.

The station file needs `[station] transmit = true`, `mycall` and `grid`. The power, and what the
radio's own time-out has to allow, are as for [WSPR](FT8-WSPR.md#power), and so are [ramps](FT8-WSPR.md#power-ramps)
through several powers. Your callsign goes out in every message, so no Morse identification follows.

### Band hopping

```sh
hfmodem console ohfd send --hop 80 40 20 --speed 60 --power 5 --execute
hfmodem console ohfd send --hop 80 40 20 --tx 40 20 --dry-run
```

`--hop` goes round the bands you name, longest wavelength first, until Ctrl-C or for `--times N` transmissions
in all. On each band it sends once and then listens. At the end it puts the radio back on the frequency, mode and
power it was found on. `--dry-run` shows every band with its frequency.

`--every` sets how long it stays: five transmissions' time unless you say otherwise, and 10 seconds more to read the
last message heard. That is 2.5 minutes at `--speed 30`, 4.8 at 60 and 9.4 at 120.

`--tx` names the bands to send on, and the others are only listened to. `--hop all` takes all ten bands, and then needs
`--tx`, which can also be `all`. The antenna has to suit every band you send on. If the radio refuses a transmission
or cuts it short, that band is only listened to from then on.

Each band gets every piece of a `--text`, and every step of a [power ramp](FT8-WSPR.md#power-ramps), which goes on by one step
each time round.

### Text

```sh
hfmodem console ohfd send --band 20 --text "HELLO FROM MAINE" --execute
```

`--text` adds words of your own to your callsign, locator and power, 6 characters in each transmission. A longer text
is cut into pieces, and several texts can be given. They go out in turn, each once unless `--times` says
otherwise, and the plan shows the pieces. On a power ramp they go on in turn until Ctrl-C.

`--tag` adds up to 5 characters instead. A message holds one or the other. Both take letters, digits,
spaces and ``/-+.?!:#@*=_()[]<>,;^$%&'"~``.

## Messages

A message starts with the callsign. For example, this balloon reports a live GPS fix
at second 46 of the UTC minute.

```
K1ABC-11 FN42AB 10dBm #7 balloon gps=46 sub=47 alt=12360 temp=-52 volts=3.42 speed=84
```

The monitor prints the readings with their units.

```
K1ABC-11 FN42AB 10dBm #7 balloon GPS 46 s UTC grid +47 12360 m -52 °C 3.42 V 84 kt
```

| Part | Example | What to enter |
|---|---|---|
| Callsign | `K1ABC`, `K1ABC-7`, `VP2E/W1AB/P` | Up to 11 characters, optionally followed by -1 to -15 |
| Locator | `FN42AB` | Four characters are sent as the middle of the square, `MM` |
| Power | `23dBm` | -30 to 60 dBm, rounded to the nearest step ending in 0, 3 or 7 |
| Count | `#3` | 0 to 7 |
| Payload | `balloon` | One kind per message |

### What you can send

| Type | Payload | Fields |
|---|---|---|
| 0 | beacon, the default | `caps=` any of `QRP,POTA,SOTA,IGATE,BBS,WINLINK,WIDE,SPOTTER` and `tag=` up to 5 characters, last |
| 1 | `balloon` | `gps=` even second 0 to 58 or `stale`, `sub=` last two digits of an eight-character locator, `alt=` 0 to 42640 m, `temp=` -70 to 54 °C, `volts=` 1.8 to 5.52, `speed=` 0 to 168 knots |
| 2 | `weather` | `volts=` 0 to 25.2, `temp=` -45 to 82 °C, `hpa=` 930 to 1056, `humidity=` 0 to 100%, `wind=` 0 to 60 knots, `alarm=` 0 to 31 |
| 3 | `telemetry` | `a=`, `b=`, `c=`, `d=` 0 to 255 and `bits=` 0 to 63 |
| 4 | `text=` | Up to 6 characters, last. Put `category=` before it for a spot comment (1), net or emergency message (2) or custom text (3). General text is 0. |
| 6 | `position` | `lat=` and `lon=` 0 to 127 within the locator, `course=` 0 to 348 degrees, `speed=` 0 to 60 knots, `volts=` 0 to 15, `temp=` -40 to 80 °C, `status=` 0 to 8 |
| 7.2 | callsign of 9 to 11 characters | The rest of the call goes here automatically. There is room for `caps=` and `aux=` 0 to 2047. |
| 7.7 | `raw` | `bits=` up to 35 bits of clear text in hexadecimal, 0 to `7FFFFFFFF` |

Measurements go out in the nearest step. Leave out `gps=` for no fix. Balloon altitude goes
up by 20 m to 16000 m, then by 120 m. Balloon temperature goes by 2 °C and speed by 12 knots.
Weather temperature goes by half a degree. Position reports use 12 degrees for course, 2 knots
for speed, half a volt for voltage and 4 °C for temperature.

For a check-in, `position status=1` means OK. The other codes are 0 for no report, 2 camped,
3 moving, 4 delayed, 5 low battery, 6 waiting for weather, 7 needs help and 8 SOS.

### What else you can hear

```
NT7S/P CN85KC 37dBm #1 spot 14062.3 kHz CW POTA US-3186
K7ACK CN85KB 37dBm #1 page to NT7S spot accepted
W7EM-1 CN85KC 30dBm #2 emergency level 2 power out, medical help headcount code 4 12 V net 146520.0 kHz FM
```

A self-spot (5) tells you where to call. Its frequency can be on another band. Look for
a separate spot comment (4, category 1) when the mode or activity refers to text.
A page or acknowledgement (7.0) names its destination. An emergency report (7.1) gives
the severity, needs, headcount code, battery voltage and net. The headcount code stands
for a range. OHF-002 leaves the ranges unspecified.

Self-spots, pages, acknowledgements and emergency reports are receive only, even with
`harrier encode --bits`. Hearing one never keys the radio. A question mark in a reading
means the value is unknown.

The signal carries no version number. harrier reads the layouts in OHF-002 at
`6c12e65b`, so older recordings can give different readings.

## Messages to WAV files and back

```sh
hfmodem harrier encode --mode ohfd --speed 30 --message "K1ABC FN42AB 23dBm" --out beacon.wav
hfmodem harrier decode --mode ohfd beacon.wav
```

`encode` writes the transmission and a JSON file beside it. `--start-offset` puts silence before
it and `--freq` sets the lowest tone, 2600 Hz unless given. `decode` takes a recording of any
length, reads every speed in it and gives the second at which each message began.

## Telling PSKReporter who is heard

With [`[pskreporter] report = true`](../../CONFIG.md#pskreporter) in the station file, `monitor` and
`send` publish who is heard on [PSKReporter](https://pskreporter.info), as OHFD30, OHFD60 or
OHFD120. `--no-pskreporter` turns that off for one run.

## Joining the ohfd.org directory

[ohfd.org](https://ohfd.org) lists the stations that listen for OHFD and the messages they hear. To join
it, set [`[ohfd_org] report = true`](../../CONFIG.md#ohfdorg) in the station file, or give `--ohfd-org`
for one run:

```sh
hfmodem console ohfd monitor --freq 14085 --ohfd-org
```

The first line says what is published. After half a minute on a usual OHFD frequency your station is
in the site's table as online, with its band. The listing is renewed every 10 minutes while the radio
stays on one, and on a new band after about 4 minutes. Each message heard goes there within half a minute
of its end. `send` does the same while it listens between transmissions.

The site has no way to sign off. When you stop, it shows your station as online for up to 15 minutes more,
then as stale and later as offline, and takes it off the list after a week.

Reports give the frequency heard. A spot or net frequency goes with the message's other
readings. The directory gets the whole callsign or, if it cannot take that call, no report.
Nothing is sent to APRS-IS or SondeHub.

### Who heard you

When a `send` that joined the directory ends, it puts the radio back and then prints who reported it to the site:

```
ohfd.org: who reported 6 transmissions. At each power, the average SNR in dB and how many were reported
  receiver          miles   100 mW      1 W     10 W  best mi/W
  G4AAA     IO91wm  3,250      0/2  -26 1/2  -20 2/2      3,250
  W9XYZ     EN61bw    840  -24 1/2  -19 2/2   -9 2/2      8,401
```

`best mi/W` is the distance divided by the lowest power that was reported. A transmission that was cut short
is not counted. The site gives its last 500 reports on a band, so the beginning of a long run can be missing, and
the table then says how many transmissions it leaves out. The site is asked for everybody's reports, without your callsign.

## Measured in simulation

One signal in white noise; signal-to-noise ratio in 2500 Hz. 100 transmissions each.

| OHFD30 | -20 | -21 | -22 | -23 | -24 dB |
|---|---|---|---|---|---|
| Decoded | 100% | 97% | 74% | 17% | 2% |

| OHFD60 | -23 | -24 | -25 | -26 | -27 dB |
|---|---|---|---|---|---|
| Decoded | 100% | 100% | 70% | 19% | 0% |

| OHFD120 | -26 | -27 | -28 | -29 | -30 dB |
|---|---|---|---|---|---|
| Decoded | 99% | 98% | 78% | 23% | 4% |

The specification puts the 50% points at -21.8, -24.8 and -28.2 dB.

Fading costs more. On two paths 1 ms apart that each fade at 0.5 Hz, OHFD30 reads 89% at
-19.8 dB, OHFD60 82% at -22.8 dB and OHFD120 61% at -25.8 dB.

The decoder of open-hf-2800 v0.6.2-beta.3 was given the same recordings as harrier:

| | Signal | Recordings | harrier | open-hf-2800 |
|---|---|---|---|---|
| OHFD30 | -20.8 dB, white noise | 40 | 100% | 98% |
| OHFD30 | -21.8 dB, white noise | 200 | 87% | 49% |
| OHFD30 | -22.8 dB, white noise | 200 | 42% | 17% |
| OHFD60 | -23.8 dB, white noise | 40 | 98% | 98% |
| OHFD60 | -24.8 dB, white noise | 200 | 79% | 47% |
| OHFD60 | -25.8 dB, white noise | 40 | 35% | 25% |
| OHFD120 | -27.8 dB, white noise | 40 | 88% | 68% |
| OHFD120 | -28.2 dB, white noise | 160 | 72% | 33% |
| OHFD120 | -28.8 dB, white noise | 40 | 30% | 30% |
| OHFD120 | -26 dB, drifting 3.5 Hz a minute | 40 | 100% | 95% |
| OHFD30 | -19.8 dB, two paths 1 ms apart, fading at 0.5 Hz | 40 | 72% | 57% |
| OHFD60 | -22.5 dB, the same paths | 40 | 92% | 80% |
| OHFD120 | -24.5 dB, the same paths | 40 | 98% | 90% |
| OHFD30 | -18 dB, two paths 7 ms apart, fading at 3 Hz | 40 | 98% | 98% |

Both read everything the other sent at 40 dB, and at -15 dB with 3.5 Hz a minute of drift either way.
Neither gave a wrong message.

harrier gave no message in 20 hours of noise, nor in the recordings of other modes in this repository, each
read at five places in the audio, over six hours in all.

On 2026-12-27 it was used on the air on 20 m, where it heard other OHFD stations and was heard by others.

A weak transmission under a stronger one is read once the stronger is over and taken out, so one that ends
first can be missed. The monitor takes about 3% of one core of a 2.3 GHz server, as WSPR's does.

## Sources

- J. Milldrum NT7S, "OHF-002: Deep-SNR Asynchronous Narrowband Mode", version 1.0, in
  [open-hf-2800](https://github.com/NT7S/open-hf-2800), for the framing, the check, the mapping of bits to
  tones and the layout of the messages.
- open-hf-2800's skimmer guide, for the dials.

| Part | Where it comes from |
|---|---|
| Parity checks | Measured from 600 transmissions of open-hf-2800 v0.6.2-beta.3, read from their audio. Exactly 288 relations of five coded bits or fewer hold in all of them, and they are the checks. |
| Sync arrays | The first three Costas arrays of seven tones, in order, that share no more than two tones at any shift. |
| Whitening, interleaving, powers | The rules in the specification. |
| Transmissions in the tests | OHF-002 test vectors and beacons, text and telemetry sent by open-hf-2800. |
