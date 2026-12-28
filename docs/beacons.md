<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# NCDXF beacons

`hfmodem console beacon monitor` shows which parts of the world you hear now, and how
well. It listens for the eighteen beacons of the
[NCDXF/IARU International Beacon Project](https://www.ncdxf.org/beacon/), which take turns
on five frequencies around the clock. It never transmits.

## Listening

```sh
hfmodem console beacon monitor                 # 20 m, until Ctrl-C
hfmodem console beacon monitor --band 15       # 20, 17, 15, 12 or 10
hfmodem console beacon monitor --hop           # all five bands in turn
hfmodem console beacon monitor --hop 20 15     # these two in turn
```

The radio is tuned for you, in USB, and put back as it was at the end. All eighteen have
been on a band after three minutes. `--hop` takes bands with commas or spaces, and spends that long on each, or more with
`--rounds N`. `--minutes N` stops by itself.

Each turn gets a line:

```text
20 m, 14100 kHz
  UTC      station place                      miles  bearing   signal  lowest power heard
  08:30:20 W6WX    Mt. Umunhum, California    1,774     267°    +8 dB  1 W
  08:30:30 KH6RS   Maui, Hawaii               4,123     271°   -11 dB  10 W
  08:30:40 ZL6B    Masterton, New Zealand     8,307     240°           not heard this time
? 08:32:10 OH2B    Lohja, Finland             4,346      31°   -25 dB  possible
```

A beacon sends its callsign and a one-second dash at 100 W, then a dash each at 10 W, 1 W
and 0.1 W. The last column is the weakest of these that came through. The signal is that of
the 100 W part, in 2500 Hz, as FT8 and WSPR report it. Miles and bearing are from `grid`
in the station file.

`known by its time` marks a beacon that was too weak to read, but came at its
moment and matched its callsign better than any other.

At the end, or at Ctrl-C, a table shows the lowest power heard from each beacon on each
band. Stations that the project lists as off the air are marked. The list is fetched once a
day, and the last copy serves without a network.

## What it does for your calls

Beacons that were heard count in the plans made in the next three hours, as FT8 and WSPR
soundings do: a station near one of them, on that band, moves up. The station page shows
them on its Sounding map. A beacon that was not heard counts for nothing, because it may
be off the air.

`hfmodem console plan new --goal sound --sound hear-beacons --band 20 15` plans the listening
alone, and `--sound hear-beacons` puts it before the calls of any other plan. See
[plans](CONSOLE.md#plans).

## The clock

The beacons are told apart by time, so the computer's clock is checked against a time
server first. `--time-server none` skips that. The clock is then worked out from the
beacons if it is within 2 seconds. If it is further off, you are told by how much, and
[`hfmodem clock`](clock.md) sets it.

## Recordings

```sh
hfmodem console beacon monitor --band 20 --wav band.wav --start 2026-12-27T08:30:00
```

Without `--start`, the time within the three minutes is found from the beacons themselves,
if one is strong enough. `--tone HZ` says where in the audio they are.

## How weak

Measured on simulated signals, by a checked clock:

| Signal in 2500 Hz | Heard in one turn, steady | Heard in one turn, fading at 1 Hz |
|---|---|---|
| −16 dB | 100% | 82% |
| −18 dB | 98% | 62% |
| −20 dB | 74% | 52% |
| −22 dB | 52% | 28% |
| −24 dB | 20% | 12% |

Weaker ones are added up over as many as five rounds, which reaches a steady beacon at
about −26 dB.

In 8000 turns of noise, none was reported as heard, and one in 60 as `possible`. With
other Morse or a carrier within 200 Hz the whole time, one turn in 100 was wrongly
reported as heard.
