<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# ARDOP Burst in besra

Burst is the OFDM mode of ARDOP 2. Two stations that have it move data in frames of
up to 64 separately checked words, resend only the words that were missed, and close
once each has confirmed what the other sent. A station without it is worked as legacy
ARDOP.

## Turning it off

Burst is experimental. It has carried Winlink mail on the air, in a [500 Hz contact with
W7OWO](https://hfmodem.ssj.lol/examples/logbook/2026-12-23-213421-w7owo-ardop-burst/)
on 20 m on 2026-12-23 and at 2000 Hz through three gateways since. It is on by default.
Turned off, besra is the legacy ARDOP modem and neither offers nor answers Burst.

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

- **`ARQCALL`** connects as legacy ARDOP. The caller normally offers Burst
  for about 19.2 seconds at 2000 or 2400 Hz, listening for five seconds after
  a short discovery frame before sending a long offer. At 500 or 1000 Hz both
  offers use the long form and take up to 22 seconds in all. If no answer comes,
  the link carries on as legacy ARDOP. The host's first data waits for that.
  A legacy turn from the other station ends the offer at once. Answering a legacy
  caller adds no delay.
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
STATUS BURST-SELECTION RETRY <call> <attempt> <total>
STATUS BURST-SELECTION RETRY-UNLISTED <call> <attempt> <total>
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

After `BURST-STREAM CONNECTED`, a line that begins `STATUS ENCRYPTION:` says whether the
link is encrypted or in the clear. The byte counts are those of the stream, so on an
encrypted link they include the preamble.

## Encryption

Byte 2 of each control word carries the station's encryption mode in its top two bits:

| Bits | Mode |
|---|---|
| `0x00` | 0, none |
| `0x40` | 1, RANDOM |
| `0x80` | 2, FIXED |

A link is encrypted if both stations announce the same mode other than 0. A station
announces its mode until it receives a control word with a different one, and 0 from then
on. It sends no host data before it knows the other's mode. Links whose modes differ run in
the clear, unless a station requires encryption: that one ends the link and has neither sent
nor delivered any data.

On an encrypted link the stream of each station begins with a preamble, in ordinary data
words, and goes on with ciphertext. The digests at the close cover the stream as sent.
Frames and timing are those of a link in the clear.

besra has no cipher. A package supplies one under the entry-point group
`hfmodem.ardop.cipher`, as an object with three methods:

| Method | Returns |
|---|---|
| `offered_mode(link)` | the mode to announce |
| `required(link)` | whether the link must be encrypted |
| `open(mode, link)` | the cipher of an agreed link, or None if it cannot serve it |

`link` has `calling`, `called`, `local_is_caller` and `monitoring`. The cipher has:

| Method | Meaning |
|---|---|
| `preamble()` | the first bytes of our stream; called once, before `encrypt` |
| `encrypt(data)` | the stream's bytes for `data`, at least one. `BlockingIOError` while the key is not known: the data is kept and offered again after the next `decrypt` |
| `decrypt(data)` | the host bytes in the next piece of the peer's stream, which begins with its preamble. `ValueError` if the preamble or key is wrong |

`offered_mode`, `required` and `open` may raise `ValueError` with a message. The call is then
not placed, or the link ends, and the message is shown. An installed cipher that does not
load has the same effect. A link also ends if the cipher fails
or the other station announces a different mode after the two had agreed.

Each link calls the provider and its cipher from one thread of its own. Keying, answers and
an abort go on meanwhile, and what a slow cipher has not finished goes out in a later
transmission. A single call may take 15 seconds; a longer one ends the link.

- A station answers encrypted links only with `answer_cipher_modes = "all"` in
  [`[protocols.ardop]`](../../CONFIG.md). Otherwise it announces 0 and asks
  the provider only `required`: if encryption is required, the station ends the link and says
  why. An error from `required` does the same.
- A station that announces a mode to one without a cipher is answered in the clear, in both
  directions. If it requires encryption, it reads mode 0 and ends the link itself.
- Older ARDOP links are never encrypted. Where encryption is required, a call that cannot
  use Burst is not placed, and a link that turns out to be an older one ends.
- hfmodem 0.9.2 ends a Burst link on which the other station announces a mode.
- If the control word before the first data is lost, besra keeps the data back and polls for
  another.

The receive-only monitors follow the Burst links they hear, whoever calls. For an encrypted one a
monitor opens one cipher for each direction, with `monitoring` true and `local_is_caller` false, and
calls only `decrypt`. Bytes that it cannot decrypt are listed as `encrypted` with their number.

Neither station names itself in the stream. A monitor tells them apart by their frequencies if those
differ by 2 Hz or more, and otherwise by whose turn it is. Once a transmission that it missed leaves
that open, it lists text under both callsigns: `W9SSJ or K7ABC: '...'`.

A link can also be joined midway. Every heading holds pairs of equal symbols that depend on 12 bits of
the 16-bit session value, the symbols after them give the other four, and the check of a control word
confirms the value. All that follows is read as on a link heard from its call. The session value comes
from random numbers in the call and its answer, so the callsigns alone do not give it, nor does it
give the callsigns. Those are found by trial if the answer was heard: the monitor tries the stations
it heard before and those of `ardop/burst.json`, at most 100, in pairs. An encrypted link needs its
beginning, and its bytes are listed as encrypted.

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

## Stations known to have Burst

`hfmodem console ardop peers` shows the date of the last Burst link with each station it
lists, for choosing whom to call. A station with an SSID has its own date. Mail runs, host
programs and chat all keep it in `ardop/burst.json` in the operator data folder.
Once per `burst.json` file, the console imports links from finished ARDOP mail logs
that show a Burst stream opened. It keeps the newest link for each station and SSID.
A call to a station on that list makes up to five offers, alternating short and long
at 2000 Hz and above. The first two offers get at least the usual reply time.
Extra offers add at most 40 seconds, for a total of up to 59.2 seconds at 2000 Hz
and above or 62 seconds below it.
Use `hfmodem console ardop fly CHANNEL --try-burst-more` for the same five offers and waits
on one call to an unlisted station (500 Hz or wider).

Use `hfmodem console ardop fly GATEWAY --burst-only` to exchange mail only over Burst.
The call starts with the usual ARDOP connection. If Burst is unavailable, the station
disconnects and keeps the mail in the outbox. The option needs at least 500 Hz. Add
`--try-burst-more` to make five offers before it closes.

## Limits

- Contacts on the air have used 500 and 2000 Hz. Sessions at 1000 and 2400 Hz are tested
  between two besra stations over simulated audio.
- A legacy station cannot say that it has no Burst, so each call to one spends the offer
  time above before data moves.
- Encryption needs an installed payload cipher; besra has none of its own.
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

The first two rows are contacts on the air; the others are simulated audio.

| Check | Compared with | Tier |
|---|---|---|
| [Winlink mail to W7OWO](https://hfmodem.ssj.lol/examples/logbook/2026-12-23-213421-w7owo-ardop-burst/) at 500 Hz, with data both ways and a confirmed close | The gateway acknowledged the data and accepted the message | [T] |
| Winlink mail through N5TW, W6IDS and NS0A at 2000 Hz on 80, 40 and 20 m, up to 42,166 bytes sent and 41,945 received | The gateways accepted the messages; the received file matches its checksum | [T] |
| Contacts at 500, 1000, 2000 and 2400 Hz, with data both ways and a normal close | besra alone | [T] |
| Contacts between two besra stations with noise and lost transmissions | besra alone | [T] |
| Calls and answers at every width between a station with Burst on and one with it off | The same contact with both off | [T] |
| Format 42 frames at 2000 and 2400 Hz | The reference frames in `burst_vectors.json` | [T] |
| Contacts at 2000 and 2400 Hz on a path fading at 8 Hz, with a peer that hears format 42 and one that does not | besra alone | [T] |
| Encrypted contacts, lost transmissions included, with a stand-in cipher | besra alone | [T] |
| The words keyed without a cipher, and when | The same script on a link without the plug-in point | [T] |
| Frames of every kind read mistuned and through noise | besra's own transmitter | [T] |

`test_burst.py`, `test_burst_frames.py` and `test_burst_cipher.py` hold the simulated checks.
