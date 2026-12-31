<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# 3G ALE fast link setup (STANAG 4538 FLSU, burst waveform 5)

`hfmodem.bateleur.flsu` reads and sends the calls that third-generation ALE
radios link with: single messages and whole scanning calls. It does not link:
nothing here answers a call, scans, or carries traffic.

    hfmodem console flsu monitor --freq 15062

In the tables, **measured** means fitted to recordings, **Appendix C** means
taken from MIL-STD-188-141B Appendix C, and **inferred** means neither.

## On a station

    [protocols.flsu]
    enabled   = true
    host      = "flsu"
    port      = 8345
    addresses = ["40"]                  # your own number, 0 to 1023, then any others you answer to
    [protocols.flsu.options]
    lead_in   = "each"                  # or "once", as Harris radios do it

The lane listens on whatever channel the radio is on and never moves it.
Host connections use the [normal host opening](../../implementation/bateleur/HOST-API.md#host-connections).

| Command | What is sent |
|---|---|
| `CALL <address> [<channels> [<argument>]]` | A call to a station that scans so many channels: requests for as long as it may be away, then the one that ends the call. One channel, the default, is one request |
| `SEND <type> <address> [<argument>]` | One message: `REQUEST`, `CONFIRM`, `TERMINATE` or `ASYNC-REQUEST` |

`STATUS` and `VERSION` send nothing. Every message heard is written as a line,
ending `MINE` when it is for this station:

    HEARD ASYNC-REQUEST FROM 4 TO 33 ARGUMENT 2 FLAGS 00
    HEARD CHECK-FAILED 00110100010010101110101100001101111100010100110111

The second is a burst whose error check fails, which is how a message under
linking protection reads without the key.

A call to 28 channels keys for 40 seconds, so `[rig] max_key_s` limits how many
channels a call can cover.

## The burst

8-PSK at 2400 symbols a second on 1800 Hz, 2432 symbols, 1013.33 ms.

| Part | Symbols | Source |
|---|---|---|
| Lead-in | 256 | Measured |
| Preamble | 576 | Measured |
| Data | 1600 | Below |

The data is 25 groups of four coded bits. Each group picks one of 16 orthogonal
sequences of 16 symbols, sent four times over, and a fixed sequence is added.

| Step | Source |
|---|---|
| 16-ary Walsh sequences, repeated four times | Appendix C (BW0) |
| Added sequence of 256 symbols, repeating | Appendix C (BW0, table C-IX) |
| Rate 1/2, constraint length 7, polynomials 133 and 171, tail-biting from the first bit | Measured |
| 10 by 10 interleaver, written by rows, read by columns | Measured |

In a call, bursts follow each other without a gap. With `lead_in = "each"` every
burst has the lead-in, 1013.33 ms apart; with `"once"` only the first does, and
the rest are 906.67 ms apart.

The receiver ignores bursts with the same lead-in and preamble whose data runs on
past 25 groups. Those are other burst waveforms.

## The message

50 bits, first bit first.

| Bits | Field | Source |
|---|---|---|
| 3 | Protocol, always 1 | Measured |
| 2 | Always 0 | Measured |
| 10 | Address called | Inferred order |
| 10 | Address calling | Inferred order |
| 1 | Flag, meaning unknown | Measured |
| 1 | Flag, meaning unknown | Measured |
| 3 | Type: 0 request, 1 confirm, 2 terminate, 3 async request | 0 and 3 measured, 2 inferred, 1 a guess |
| 6 | Channel, 63 for the one in use | Inferred |
| 6 | Argument, the traffic wanted | Inferred |
| 8 | Error check, `x^8+x^7+x^4+x^3+x+1` from zero | Appendix C, measured |

A scanning call is 1.35 async requests a channel, rounded up, then one request
(measured). With the lead-in sent once, the call is counted by time (inferred).

Linking protection scrambles the last 48 bits.

## Performance

Simulated, 100 messages a row, S/N in 3 kHz, up to 70 Hz off frequency:

| Channel | S/N | Read | Read wrongly with the check good |
|---|---|---|---|
| White noise | -12 dB | 62 | 0 |
| | -10 dB | 95 | 0 |
| | -8 dB | 100 | 0 |
| ITU-R good | -5 dB | 93 | 0 |
| | 5 dB | 100 | 0 |
| ITU-R poor | -5 dB | 91 | 1 |
| | 0 dB | 100 | 0 |
| Two paths 5 ms apart, 5 Hz spread | -5 dB | 83 | 3 |
| | 0 dB | 100 | 0 |

Two hours of noise alone gave no message.

## Not known, and not implemented

- **Not heard by a radio.** Nothing sent from here has been received by a 3G
  radio.
- **The answer.** The fields of a confirm and a terminate, and the time a
  station has to answer in.
- **The unnamed bits**, and what each argument asks for.
- **Linking protection.** SoDark-6 is not implemented.
- **Everything after the link**: the other burst waveforms, traffic setup and the
  data protocols.
- **Synchronous calls**, which depend on a shared clock.
