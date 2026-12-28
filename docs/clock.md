<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# WWV time signals

`hfmodem clock` reads the date and time off WWV or WWVH and compares it with
the clock of the computer it runs on. With `--set` it corrects that clock. It is
for a station with no network and no GPS. It never transmits and never tunes.
To transmit a signal of your own, see [Sending one](#sending-one).

```sh
hfmodem clock station.toml               # listen, report how far off the clock is
sudo hfmodem clock station.toml --set    # the same, then set it
hfmodem clock --device NAME --grid EN63  # with no station file
hfmodem clock --wav recording.wav        # what a recording says; sets nothing
```

## Tuning

Use USB, 1.5 kHz **below** the station, with a normal voice filter:

| WWV | Dial | Also WWVH |
|---|---|---|
| 2.5 MHz | 2498.5 kHz | yes |
| 5 MHz | 4998.5 kHz | yes |
| 10 MHz | 9998.5 kHz | yes |
| 15 MHz | 14998.5 kHz | yes |
| 20 MHz | 19998.5 kHz | no |
| 25 MHz | 24998.5 kHz | no |

The time code is a 100 Hz tone, which a voice filter removes when the dial sits
on the station. Tuned 1.5 kHz low, the carrier becomes a 1500 Hz tone with the
code 100 Hz either side of it. The carrier may land anywhere from 300 to 2700 Hz;
near 1500 keeps the second ticks inside the filter too. AM works only if the
radio's AM audio reaches down to 100 Hz.

A steady signal takes two to four minutes. The first reading prints as soon as it
is made; nothing is set until a second one, from separate audio, agrees with it.
`--minutes` is how long to try, 15 by default.

## On the X6100

Run it on the radio itself, as root. With the `x6100_onboard` profile it reads the
codec in stereo and saves the time to `/dev/rtc1`, the battery clock that the
radio's Linux loads at the next start. With another audio setup, name them:

```sh
hfmodem clock --device NAME --rtc /dev/rtc1 --set
```

Tune WWV before the GUI steps aside; the base keeps the dial. On a computer beside
the radio the command sets the computer's clock, not the radio's.

## What the signal says and what it does not

The code carries the minute, the hour, the day of the year and the last two digits
of the year. The century is assumed to be 2000. The code has no checksum, which is
why two readings have to agree. A signal dated before 2026 is taken for a recording
and is never set. One reading that spans a leap second can be wrong, and is not set on
its own either.

The layout is the one in NIST Special Publication 250-67, *NIST Time and Frequency
Radio Stations: WWV, WWVH, and WWVB*.

## Accuracy

The second is timed from the ticks. Two delays are left:

- **The signal's travel**, 3 to 25 ms. It is taken off when the station file or
  `--grid` gives your locator, for the fewest hops off a 300 km layer.
- **The radio's own audio delay**, which the signal cannot show. Measure it once:
  while the network or a GPS keeps the clock right, run the command without
  `--set`. It will say that the clock is some milliseconds "ahead". That is the
  delay; give it as `--delay-ms` from then on. Until you do, the clock is set
  late by that much. No figure is on file for the X6100.

The battery clock keeps whole seconds, so after a restart the time is good to
about a second until it is set again.

## A clock in the console

`hfmodem console wwv monitor --freq 9998.5` prints each reading, with what else the
code says: UT1, whether US daylight saving is on or changes today, and whether a
leap second is due this month. The code has no leap-day flag, so "leap day this
year" comes from the year it sends.

After two readings agree it also prints the time every second. Those lines are
carried forward on the sound card's clock and count the seconds since the last
reading. They stop ten minutes after the last one. The console sets nothing.

To hear the announcements and ticks, turn down the radio speaker and add
`--hear` for the computer's default output or `--hear "NAME"` for a particular
one. The monitor refuses the radio's sound card for playback. If the output
is unavailable or disconnects, the monitor retries while decoding continues.

On the station page, press **Listen**. Once the receiver finds the carrier,
**AM voice** removes the whistle and the low time code. The WWV monitor
selects it automatically. Choose **As received** to hear the original audio.

## Sending one

`hfmodem wwv` sends a signal laid out like WWV's, timed by this computer's clock:

```sh
hfmodem wwv station.toml --freq 7100 --minutes 10   # USB dial, kHz
hfmodem wwv --wav wwv.wav --minutes 3               # write the audio, key nothing
```

It goes out in USB with the carrier 1.5 kHz above the dial, so a receiver tunes it as
it would WWV: `hfmodem clock` and the console read it. Without `--freq` the dial stays
where it is. It carries the ticks, the minute tone, the 500 and 600 Hz tones and the
whole time code. Four things differ from the station:

- your callsign in Morse, 46 seconds into each minute, where the station talks;
- the hour's long tone is 1000 Hz, since 1500 falls outside a voice filter;
- everything is held to 300 to 2700 Hz of audio, 2.4 kHz wide;
- UT1 is sent as +0.0 s, and no leap second is announced.

Sending goes through the station, so it needs what `hfmodem station` needs:
`transmit = true`, a rig, a frequency the station's profile allows and the native
build. `--wav` needs none of them.

The station's `[rig] max_key_s` applies as it does to every other mode. At the
default 30 seconds the signal goes out in stretches of about 22, each ending
inside a second whose code pulse is already over, and the next starts before the
following tick. The gap is about two thirds of a second and loses no tick or code
pulse. With `max_key_s = 180` the gaps come about every 140 seconds.

The second is as good as the computer's clock and the station's `tx_latency_ms`.
