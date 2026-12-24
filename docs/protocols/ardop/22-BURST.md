<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# ARDOP Burst in besra

Burst is the OFDM mode of ARDOP 2. Two stations that have it move data in frames of
up to 64 separately checked words, resend only the words that were missed, and close
once each has confirmed what the other sent. A station without it is worked as legacy
ARDOP.

## Turning it off

Burst is experimental; its results are from simulated audio. It is on by default. Turned
off, besra is the legacy ARDOP modem and
neither offers nor answers Burst.

| Where | How |
|---|---|
| Station configuration | `options.burst = false` for the `ardop` protocol |
| Any host | `BESRABURST FALSE`, while disconnected |
| Standalone modem | `--no-burst` |

`ARQBW` sets the width:

| `ARQBW` | Legacy ARDOP | Burst |
|---|---|---|
| `2400MAX`, accepted with Burst on | up to 2000 Hz | 2400 Hz, or 2000 Hz if the other end has no more |
| `2000MAX` | up to 2000 Hz | 2000 Hz |
| `1000MAX`, `500MAX` | up to that width | the width of the legacy link, or of the call |
| `200MAX`, any `FORCED` | as set | none |

At 2400 Hz `CONNECTED` still says 2000.

## Two ways in

- **`ARQCALL`** connects as legacy ARDOP. The caller then offers Burst, for at most 17
  seconds at 2000 Hz and 22 below it. At 2000 Hz the first offer is a short discovery
  frame and the ones after it are long and robust. If no answer comes, the link carries on
  as legacy ARDOP. The host's first data waits for that. A legacy turn from the other
  station ends the offer at once. Answering a legacy caller adds no delay.
- **`BURSTCALL <call> [<repeats>]`** opens with a Burst call, sent up to 30 times and 5 if
  no number is given. It never falls back to legacy ARDOP. A callsign that does not fit
  the six bytes a Burst call has for it is called with `ARQCALL` instead.

A listening station answers both, at the width set by its own `ARQBW`. Set to 2000 or
2400 Hz, it hears Burst calls of both widths. Set to 500 or 1000 Hz, it hears them at
that width only. A legacy call may ask for any.

A host sees the usual `CONNECTED`, `BUFFER`, `NEWSTATE` and `DISCONNECTED`, and these
lines:

```
STATUS BURST-SELECTION PROBING <zeros>  an offer follows
STATUS BURST-SELECTION ARMED <zeros>    an answer follows
STATUS BURST-SELECTION NOT ANSWERED     the link stays legacy
STATUS BURST-SELECTION BURST <id>       agreed
BW <hz>                                 the stream's width: 500, 1000, 2000 or 2400
STATUS BURST-STREAM CONNECTED <id>
STATUS BURST-STREAM CLOSED ACK=<bytes> RX=<bytes>
```

`<zeros>` is an id of all zeros: the stream has no name yet. `CONNECTED` says 2000 for a
2400 Hz stream.

If the two ends counted different bytes, the last of these ends in `DIGEST MISMATCH`, and
`FAULT BURST DIGEST MISMATCH` comes before `DISCONNECTED`.

## Signal reports

Each end picks its data format from the signal-to-noise ratio that the other reports. A
sender clips the crests of its slower formats, which a receiver would otherwise count as
noise. besra makes the same clipping again from the words it has read and leaves it out of
the ratio it reports.

A transmission whose words could not be read is reported at no more than 1 dB above what its
format needs. One whose words were sound but empty is reported at least 4 dB below that need.
Either report is marked as not measured on data.

## Format 42 at 2000 and 2400 Hz

At these widths format 42 is one word of 697 bytes in 32 tones, 28.9 seconds long. At 500 Hz
the same number is a slow carrier format, and at 1000 Hz it does not exist. A station whose
Burst dates from before field-test 614 does not hear the tones and does not answer, and
nothing it sends says which version it has.

The carrier formats are faster, and some need less signal, so a steady or slowly fading path
has no use for format 42. It is for a path that fades several times a second, where carriers
stop however strong the signal is. besra sends it when

- a carrier transmission was lost whole, and after it a sturdier one of at most 10 seconds (one
  loss right after a whole transmission counts as a passing fade; if the first loss went
  unanswered, the second format is one that reads at 0 dB),
- the best report of the contact is 3 dB or more, and
- the transmitter may stay keyed that long.

After one word in format 42 that arrives it tries carriers again, and after each further
failure of carriers it sends twice as many words before the next try, up to eight. It asks for
answers in tones meanwhile.

Until one of its words has been confirmed, a format 42 transmission that gets no answer is the
last of that contact. If the other station's poll crosses it, one more is sent. An older
station so costs one transmission of 29 seconds and its reply wait, at most two, on a path
where two others have already failed.

A station's transmitter keys for 24 seconds at the default `[rig] max_key_s = 30`, which rules
format 42 out, and besra sends its other formats instead. Set `max_key_s = 42` or more to
send it. besra puts one word in a transmission: 28.886 seconds, or up to 33.4 with an answer in
front. Two words, which another station may send, last 57.772 seconds. The standalone modem
only receives the format.

The rate for the first data comes from the level at which the call was heard, also on a
one-sided path. After a loss, small transmissions follow the same rules as large ones.

## Limits

- Burst is tested between two besra stations over simulated audio.
- A legacy station cannot say that it has no Burst, so each call to one spends the offer
  time above before data moves.
- besra has no encryption. It announces mode 0, so a link with a station that offers
  encryption runs in the clear, and one that requires encryption ends the link itself.
- Formats 25 to 37 and 39 to 41 are received and never sent. Formats 25 to 31 have data
  rows wider than the session; the others are tone formats.
- No keying is longer than 24 seconds unless `max_key_s` admits more, so that a 30-second
  watchdog does not cut it.
- The symbols have square edges. In a rendered 2400 Hz transmission 99% of the power lies
  between 300 and 2700 Hz, and the -26 dB skirts reach from about 0 to 3100 Hz.
- Burst listens to the whole capture in the session's own process.
- The station's own chat and calls go up to `2000MAX`. 2400 Hz needs a host that sets
  `ARQBW 2400MAX`.

## What has been checked

All of it is simulated audio.

| Check | Compared with | Tier |
|---|---|---|
| Contacts at 500, 1000, 2000 and 2400 Hz, with data both ways and a normal close | besra alone | [T] |
| Contacts between two besra stations with noise and lost transmissions | besra alone | [T] |
| Calls and answers at every width between a station with Burst on and one with it off | The same contact with both off | [T] |
| Format 42 frames at 2000 and 2400 Hz | The reference frames in `burst_vectors.json` | [T] |
| Contacts at 2000 and 2400 Hz on a path fading at 8 Hz, with a peer that hears format 42 and one that does not | besra alone | [T] |
| Frames of every kind read mistuned and through noise | besra's own transmitter | [T] |

`test_burst.py` and `test_burst_frames.py` hold these checks.
