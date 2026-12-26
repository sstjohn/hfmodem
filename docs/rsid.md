<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Reed-Solomon identifier (RSID)

RSID is a burst of tones, 1.4 seconds long and 172 Hz wide, that names the mode sent
after it. fldigi, Multipsk and others send it, so a receiver can pick the mode and
the frequency by itself. hfmodem reads every assigned code and sends those of RTTY
and of MIL-STD-188-110A with 8N1 characters.

It names a mode, not a station. It is not a station identification.

## Listening

```sh
hfmodem console rsid monitor
hfmodem console rsid monitor --freq 14070
hfmodem console rsid monitor --wav capture.wav
```

Each burst prints its mode, its code, its audio centre and how many of the fifteen
tones matched. The reader covers 200 to 4000 Hz at once and needs no setting.
`hfmodem console monitor`, with all decoders, reads RSID too.

A `confirmed` burst was well clear of anything noise makes. A `tentative` one is
weaker, but is still a match of at least twelve tones. `ESCAPE` means that
an extended code began and its second half could not be read. A burst sent on the other
sideband is not read.

## Sending

**RTTY terminal.** `hfmodem console rtty qso --rsid` sends the code ahead of an over
that calls CQ when it is keyed, as the F1 macro does. Other overs go out as before.
The burst and the silence after it add 1.9 seconds.

With `--rsid` the terminal also listens. A confirmed burst for the rate in use, within
250 Hz of the transmit tones, moves the receive pair to it. NET decides whether the
transmit tones follow, as it does for any other move. Other bursts are only noted.

RSID has codes for 45.45 and 50 Bd at 170 Hz shift and 75 Bd at 850 Hz shift. The
terminal refuses `--rsid` at any other rate.

**MIL-STD-188-110A.** `python -m hfmodem.bateleur.offair render 110 --async 8N1 --rsid`
puts the code ahead of the rendered file, centred on 1800 Hz.

## Which modes have a code

| hfmodem mode | RSID code | Code sent by hfmodem |
|---|---|---|
| RTTY 45.45/170, 50/170, 75/850 | 39, 40, 41 | Yes, in the terminal |
| MIL-STD-188-110A serial, 8N1 | 172 | Yes, in rendered files |
| CW | 26 | No |
| 2G ALE | 114 | No |
| SITOR-B | 42 (`AMTOR-FEC`) | No |
| PACTOR-1 unproto | 34 (`PACTOR1-FEC`) | No |

PACTOR-1 unproto itself is sent through the [PTC host's `U` command](pactor-unproto.md),
without a code.

These have no code: PACTOR in ARQ and PACTOR-2, 3 and 4; VARA; ARDOP; sabir; Robust
Packet; HF selcall; the STANAG waveforms; and the other MIL-STD-188-110 waveforms and
character formats. NAVTEX has none of its own.

## The burst

| | |
|---|---|
| Tones | 16, spaced 11025/1024 = 10.77 Hz; the eighth sits on the announced centre |
| Symbols | 15, of 1024/11025 = 92.9 ms each, phase-continuous |
| Code | 12 bits: a (15,3) Reed-Solomon word over GF(16), modulus x^4 + x^3 + 1, roots a^1 to a^12, not systematic |
| Before the mode | five symbols of silence |
| Extended codes | code 6, ten symbols of silence, then the second code |

Any two codes differ in at least thirteen of the fifteen tones.

## Evidence

Tested on simulated audio and against fldigi.

- **fldigi 4.2.03 reading hfmodem:** the right mode opened for all 151 codes that
  fldigi has a mode for, at random audio frequencies. It then read an RTTY over from
  its first character.
- **hfmodem reading fldigi 4.2.03:** 21 of 21 modes, extended codes among them, each
  placed within 1 Hz.
- **In white noise**, bursts read out of 16, signal to noise in 3 kHz:

  | | -13 dB | -14 dB | -15 dB | -16 dB |
  |---|---|---|---|---|
  | hfmodem | 16 | 16 | 16 | 15 |
  | fldigi, default setting | 16 | 11 | 5 | 4 |

- **Simulated two-path fading**, bursts read out of 60:

  | Delay, Doppler spread | 0 dB | -5 dB | -10 dB |
  |---|---|---|---|
  | 0.5 ms, 0.1 Hz | 57 | 52 | 47 |
  | 1 ms, 0.5 Hz | 60 | 60 | 55 |
  | 2 ms, 1 Hz | 60 | 60 | 54 |

- **False readings:** none in 1.4 hours of recordings of PACTOR, VARA and ARDOP
  traffic.

These are software results. The 188-110A code is read by hfmodem only, because
fldigi does not have that mode.
