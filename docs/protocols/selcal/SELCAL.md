<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Aviation SELCAL

`hfmodem.peregrine` sends and receives SELCAL, the four tones by which a ground
station rings a bell in an aircraft that has its HF voice receiver turned down.
The crew answers by voice.

Its name on the console, in the station file and on the command port is
`air-selcal`. Plain `selcall` is
[another system](../bateleur/SELCALL.md), the numbered calls of land-mobile
radios. Neither hears the other.

This SELCAL is experimental; see [Limits](#limits).

## Listening

    hfmodem console air-selcal monitor --freq 8891

The dial is the voice channel's, on upper sideband. Each call gives a line with
its code and how far off frequency it was. The monitor never transmits.

## On a station

    [protocols.air-selcal]
    enabled   = true
    host      = "air-selcal"
    port      = 8343
    addresses = ["AB-CD"]

`addresses` are the codes to report as this station's own. A ground station can
leave them out. The radio stays on its channel.

Host connections use the
[normal host opening](../../implementation/bateleur/HOST-API.md#host-connections).

| Command | |
|---|---|
| `CALL <code>` | Send a call, once |
| `STATUS`, `VERSION` | |

| Line | When |
|---|---|
| `CALL <code> [OR <code> ...] [MINE] OFFSET <Hz>` | A call was heard. `MINE`: it is, or could be, one of `addresses` |
| `SENT <code>`, `SEND FAILED <code> <why>` | What became of a `CALL` |

## Codes

A code is four of 32 tones, `AB-CD`: the pair `AB` together, then the pair `CD`.
No tone appears twice. Each pair is written letters first and then digits, in
order, so `AB-CD` and `CD-AB` are two codes and `BA-CD` is none.

| | | | |
|---|---|---|---|
| A 312.6 | J 716.1 | T 329.2 | 2 754.2 |
| B 346.7 | K 794.3 | U 365.2 | 3 836.6 |
| C 384.6 | L 881.0 | V 405.0 | 4 927.9 |
| D 426.6 | M 977.2 | W 449.3 | 5 1029.2 |
| E 473.2 | P 1083.9 | X 498.3 | 6 1141.6 |
| F 524.8 | Q 1202.3 | Y 552.7 | 7 1266.2 |
| G 582.1 | R 1333.5 | Z 613.1 | 8 1404.4 |
| H 645.7 | S 1479.1 | 1 680.0 | 9 1557.8 |

A to S are the original sixteen. T to 9 were added in November 2022, and an
aircraft with an older decoder does not hear them.

Each pulse lasts one second, with 0.2 seconds between them. The receiver takes
pulses of 0.75 to 1.25 seconds and gaps of 0.1 to 0.3, as the standard allows.

## What the receiver does

A single-sideband receiver that is off frequency moves all four tones by the
same number of hertz. The receiver finds that number, up to 100 Hz either way,
together with the code, so nothing needs tuning by ear. It also allows for a
clock about half a percent wrong, as on a tape.

Low tones are 17 to 25 Hz apart, so off frequency a few codes look like others:
`AT-BU` could be `BT-CU` tuned 17 Hz away. It gives the likelier first, nearer
the dial and with fewer of the added tones, and the rest after `OR`.

A call is reported about 1.5 seconds after it ends.

| Test | Result |
|---|---|
| 85 published recordings of calls, up to 79 Hz off frequency | 84 read, 7 of them with alternatives. The other has lost one of its tones |
| 400 simulated calls on frequency, 400 up to 50 Hz off and 400 up to 100, at 20 dB in 3 kHz | All read |
| At −10 dB, and at −13 dB | All of 400, and 399 |
| Two fading paths, 2 ms and 1 Hz, at 5 dB, and at −5 dB | All of 400, and 390 |
| Two fading paths, 2 ms and 10 Hz, at 20 dB | 348 of 400 read, 5 read wrongly |
| 5.8 hours of recorded speech, mostly single words, with and without noise | No call |
| 10 hours of noise, and 10 minutes of recorded HF data modes | No call |
| 10 hours of synthetic babble: unbroken vowels at wandering pitches | 19 false calls |
| 2,000 recorded household and outdoor sounds, 2.8 hours | 5 false calls: a cow, a chainsaw, a train, a car horn and insects |

The recordings of calls are the ones collected with the `selcald` decoder.
They are not in the tree.

## Limits

- Calls sent by hfmodem are checked in simulation, with its own receiver.
- A call whose tone is missing altogether is not reported. Aircraft decoders
  would not ring either.
- Aircraft share codes, so a call for this station's code can be meant for
  another.
- The rules come from ICAO's working papers on the 2022 change and from the
  registrar's public pages, not from ICAO Annex 10 or ARINC 714A.
