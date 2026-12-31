<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# ARDOP Burst in besra

Burst is the OFDM mode of ARDOP 2. Two stations that have it move data in frames of
up to 64 separately checked words, resend only the words that were missed, and close
once each has confirmed what the other sent. A station without it is worked as legacy
ARDOP.

## Turning it off

Burst is alpha. It has carried Winlink mail on the air, in a [500 Hz contact with
W7OWO](https://hfmodem.ssj.lol/examples/logbook/2026-12-23-213421-w7owo-ardop-burst/)
on 20 m on 2026-12-23 and at 1000 and 2000 Hz through three gateways since. It is on by default.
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

The usual ceiling is 2000 Hz. Set `bandwidth = 2400` in `[protocols.ardop]` or use
`--bw 2400` on `console ardop fly` or `console chat`. The legacy call is still at
2000 Hz. The Burst offer leaves the limited bit clear. Either end can set it to
keep the stream at 2000 Hz. At 2400 Hz `CONNECTED` still says 2000, then `BW 2400`
gives the agreed width. Chat and mail show `ARDOP Burst at 2400 Hz`.

## Two ways in

- **`ARQCALL`** connects as legacy ARDOP. The caller normally offers Burst
  for about 19.2 seconds at 2000 or 2400 Hz, listening for five seconds after
  a short discovery frame before sending a long offer. At 500 or 1000 Hz both
  offers use the long form and take up to 22 seconds in all. In a mail call the
  gateway speaks first, but not before the caller's first IDLE. If the caller still
  has nothing to send, it makes one more offer in that place. It takes about 6
  seconds at 2000 or 2400 Hz and 11 below. If no answer comes, the link carries on
  as legacy ARDOP. The host's first data waits for that.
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
STATUS <call> ended the link            the other station aborted it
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

If the signal jumps between two steady levels in a group of carrier symbols, besra
can read both parts at a common level. When all the words check, it measures the
signal and noise at the levels received.

A transmission whose words could not be read is reported at no more than 1 dB above what its
format needs. One whose words were sound but empty is reported at least 4 dB below that need.
Either report is marked as not measured on data.

Some stations report weak signals a few dB low. After two complete
deliveries with a low estimate, besra tries a faster format if it can.
An empty delivery map without a level leaves the estimate alone.

## Silence after an empty delivery map

When besra hears a data heading but reads no words, it sends an empty delivery
map. Before polling, it leaves time for the other station to try again, wait
for an answer and poll. A signal on the channel restarts the full wait.

The answerer waits longer so the caller can poll first. These times are
in seconds at 2000 Hz with the default keying limit. If besra hears VOX
tones from the other station, it allows another half second for the answer.

| Measured level | Time allowed for the retry | Caller waits | Answerer waits |
|---|---:|---:|---:|
| 3 dB or more | 23 | 39.9 | 51.8 |
| −4 dB to below 3 dB | 28 | 44.9 | 56.8 |
| Weaker, unknown or stale | 47 | 63.9 | 75.8 |

The retry allowances leave 3 dB for a drop in signal. On the air, the
longest transmission with data at 0 dB or better took 21.6 seconds.
From −5 to −1 dB none took more than 20 seconds. Both times include
the turn from one station to the other.

When besra reads any words, it keeps the ordinary wait and holds the first
poll until the channel is quiet. Later polls keep their usual timing.

## Data formats

Any station can read all of the formats in this table. besra sends these:

| Width | Carrier formats | Tone formats |
|---|---|---|
| 500 Hz | 1 to 14, 24, 42 | 33 to 37, 39 to 41 |
| 1000 Hz | 1 to 15, 24 | 33 to 37, 39 to 41 |
| 2000 and 2400 Hz | 0 to 2, 4 to 15, 19, 24 | 32 to 37, 39 to 42 |

- Short formats 50 to 52 and 54 to 63 go out at 2000 and 2400 Hz, once the other
  station has said that it takes them.
- Wide formats 25 to 31 need an [option at both ends](#wide-data).
- Format 3 carries 400 bytes or more, or data sent again after a loss.
- At 500 Hz, one transmission in format 42 that goes unanswered ends its use on that link.

Data is received in every format at every width.

besra starts on carriers. It sends about six seconds of data in a format
that has yet to deliver a word on this link. One word can take longer.
If another 1.5 seconds would finish the message, it sends the rest in the
same turn. When trying a new QAM format for a longer message or stepping
up after a delivery, it allows 5 dB to spare for 16-QAM and 7 dB for
64-QAM and 256-QAM.

If no words arrive, the next carrier transmission is short too. The sender
tries a sturdier format if one is available. It waits for two complete
deliveries before trying the failed format or one that needs more signal.
Each repeat failure adds two more deliveries to the wait. A complete
delivery with a report at least 4 dB above the one at the loss ends the
wait early. The sender usually steps up one carrier format at a time.

After a fade takes the sender down to format 24, a complete delivery with
3 dB to spare for a faster format lets it skip steps. If the next block
also arrives in full, the sender uses that measurement directly. Both
reports must be measurements on data.

## Tone formats

When a path fades several times a second, a sequence of tones can still carry data after
the carriers have stopped getting through. Formats 32 to 37 and 39 to 41 exist at every
session width. Format 38 carries control words. At 2000 and 2400 Hz, format 42 carries
697 bytes in 32 tones. At 500 Hz the same number denotes a slow carrier format, and at
1000 Hz there is no format 42.

| Data formats | Start of the word | Seconds per transmission |
|---|---|---:|
| 33 to 36 | Carrier heading | 16.1 |
| 37 | Long carrier heading | 24.5 |
| 32 | Carrier heading | 24.9 |
| 39 to 41 and wide format 42 | Synchronising tones | 28.9 |

The default `[rig] max_key_s = 30` allows about 24 seconds of transmission. That leaves
room for formats 33 to 36, which carry 188 to 330 bytes at 500 Hz, 289 to 502 at 1000 Hz
and 391 to 674 at the two wider settings. A setting of 42 seconds allows even a 28.9-second
word with an answer in front. besra sends one tone word at a time. It can receive two
consecutive words of format 42 lasting 57.772 seconds.

Tones follow a loss in two cases.

- The transmission, its retry and the polls after each all went unanswered. Any
  reply ends this case, and the next data goes on carriers.
- The path is known to fade fast. The sender takes this from the last long call or
  long control word (formats 21 and 23) that it read.

To judge the fading, it averages the power across the carriers in each symbol
and compares symbols two apart (95 ms). The path counts as fast if the mean
absolute difference exceeds half the mean power. Shorter frames of at least 24
symbols are measured the same way. Fast fading in one of them, or a tone word that
got through after a silence, makes a sender ask for its next answer in format 23.
The receiver leaves the level out of its answer after fast fading, because the
carrier tracker counts these rapid changes as noise.

The sender needs a level estimate for tones. It uses the latest reported
level with 3 dB to spare. Only when it measures fast fading itself can it keep
a better estimate through a poor carrier report. At 500 and 1000 Hz it subtracts
about 6 and 3 dB from carrier reports to compare them with tone reports, which
count the noise in 2000 Hz. A reply with no level after a loss slows the carrier
retry without changing the last estimate for tones.

The first tone word is format 39. If the key limit or the passband has no room for
it, the sender starts with a carrier-headed tone format. After 39 has got through,
it picks the most bytes per second among 39 to 42. Three words in a row in one of
them, or one in 42, earn a trial of the fastest format from 32 to 37 that needs at
most 3 dB more. If that is read, all tone formats compete.

While sending tones the station keys its own polls in tones and asks for answers in
them. After six confirmed words it tries carriers again. A failed probe can extend
the next run to 12 words and then 24. On a path known to fade fast, a report too
weak for a comfortable choice leaves the tone format that needs the least signal, and
three tone words lost in a row bring carriers back. Otherwise one lost word does.

Stations from before field test 614 understand the earlier tone formats but miss wide
format 42. Until the peer confirms a word in that format, silence after it rules out
only that format for the rest of the contact. A poll that crosses it allows one more try.

The level at which the call was heard sets the initial rate, even on a one-sided path.
After a loss, small transmissions follow the same rules as large ones.

### When tones helped

In a receiver test at 500, 1000 and 2000 Hz, carriers led on steady paths and at 0.1
and 1 Hz Doppler spread. At 2 Hz the closest result was effectively a tie at 2000 Hz
and −3 dB, with format 32 at 14.82 bytes/s and carrier format 15 at 14.79. The table
shows the results at 4 Hz where tones pulled ahead.

| Width | Signal over noise in 2000 Hz | Best carrier, bytes/s | Faster tone formats, bytes/s |
|---|---:|---:|---|
| 1000 Hz | −3 dB | 19 at 8.0 | 40 at 13.9, 32 at 11.8, 39 at 10.3 |
| 2000 Hz | −3 dB | 19 at 11.0 | 39 at 13.0, 40 at 11.6 |
| 2000 Hz | +4 dB | 15 at 26.6 | 34 at 29.9 |

Each rate counts bytes read in three frames at equal mean transmit power, allowing
1.5 seconds per turn. The test used −3, +4, +12 and +20 dB, with two Watterson paths
0.5 ms apart at 0.1 Hz and 2 ms apart at 1, 2 and 4 Hz. The best carrier could still
win at 4 Hz, so the sender waits for actual losses before switching.

The power check was tested on 512 groups at each spread and signal level, with
32 seeds, formats 4, 6, 23 and 24 and all four widths. At +12 dB in 2000 Hz it
flagged no groups at 0, 0.1, 0.5 or 1 Hz spread, 22 at 2 Hz, 481 at 4 Hz and
505 at 6 Hz. At −10 and −14 dB it flagged none at any of those spreads.
The fading paths were 2 ms apart.

### Transfer times

Seconds from the agreement on Burst to the last byte, between two besra stations.
The fading paths have two rays 2 ms apart and noise 1100, and begin to fade once
the link is up. Each figure is the mean of three channel seeds, except 5000 bytes
at 500 Hz and 4 Hz spread, which is seed 1 alone. A steady path has the noise
shown, against a transmitted peak of 30,000.

| Path | Bytes | 500 Hz | 1000 Hz | 2000 Hz | 2400 Hz |
|---|---:|---:|---:|---:|---:|
| Steady, noise 300 | 900 | 6.1 | 3.6 | 1.8 | 1.7 |
| | 5000 | 26.6 | 11.9 | 5.2 | 4.6 |
| Steady, noise 18,000 | 900 | 15.6 | 15.4 | 10.7 | 11.9 |
| | 5000 | 73.9 | 55.6 | 46.3 | 46.1 |
| Steady, noise 48,000 | 900 | 71.2 | 61.3 | 66.4 | 60.7 |
| | 5000 | 262.4 | 316.9 | 254.9 | 258.2 |
| 0.5 Hz spread | 900 | 30.0 | 3.6 | 5.3 | 5.2 |
| | 5000 | 26.6 | 20.8 | 27.9 | 36.7 |
| 1 Hz spread | 900 | 26.2 | 8.4 | 4.5 | 4.7 |
| | 5000 | 57.2 | 40.3 | 23.8 | 20.7 |
| 4 Hz spread | 900 | 197.2 | 130.0 | 74.5 | 56.6 |
| | 5000 | 702.5 | 437.4 | 187.4 | 190.8 |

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

Mail and chat open with the usual ARDOP call and offer Burst once linked.
`hfmodem console ardop fly GATEWAY --burst-call` opens with a Burst call instead, as
`BURSTCALL` does, up to five times. If none is answered, the call ends there.

## Wide data

Formats 25 through 31 keep the session heading and put data on 115 carriers
(2695 Hz). They can save time on a good path. They compete with ordinary formats
on bytes delivered per second, including the turn and the cost of the last
partly filled word. A faster ordinary format can still win.

Both stations need `--recognize --wide`, or `recognize = true` under `[station]`
with ARDOP in `mark` and `wide = true` under `[protocols.ardop]`. Wide is off by
default. At 2000 and 2400 Hz a station using recognition puts the
[phase mark](../sabir/UPGRADE.md#the-mark) on the Burst call or offer and its
answer. The fixed 511-chip code has no payload bits. Each end that wants wide
data checks the first second of the decoded opening against its own rendering.
A score of 5 or more lets it signal acceptance in the next stream control.

In control byte 2, counting from zero, bits 0–2 give the control step. The stock
wide flag in bit 3 cannot establish consent. Bit 4 offers short words and bits 6–7
carry the encryption mode. Bit 5 (`0x20`) carries wide acceptance. A sender needs
both the mark on this link and the peer's acceptance. A missed mark leaves
ordinary data in use. No entry in the station list qualifies a peer, and no
chat or mail bytes are involved. The 500 and 1000 Hz sessions never offer it.

### Transmitted widths

Each OFDM symbol starts with a raised-cosine transition from a cyclic extension
of its predecessor. The transition takes 18 guard samples, 24 at 2400 Hz.
The 115-carrier formats use 16 samples and a centred 241-tap bandpass filter.
The last pilot fades out after the receiver's FFT window. The short spread offer uses
eight guard samples for its transitions. Timing is unchanged.

These are the largest centred widths in Hz across the formats in each row.
The first measure leaves at most −26 dB of the total power outside the span,
both sides together. The second includes every frequency where density exceeds
−26 dB relative to its peak. Both use Welch spectra with a 600-sample Hann
window at 12 kHz, 30 Hz noise bandwidth and 1 Hz bins. Each format used eight
frames with the same words and crest reduction before and after shaping.

| Session and data | Total before | Total after | Density before | Density after | Declared |
|---|---:|---:|---:|---:|---:|
| 500 | 1684 | 690 | 1012 | 836 | 860 |
| 1000 | 1778 | 1076 | 1688 | 1352 | 1380 |
| 2000 | 2286 | 2030 | 2998 | 2374 | 2420 |
| 2400 | 2554 | 2394 | 3240 | 2708 | 2740 |
| 2000, wide | 2774 | 2696 | 3470 | 2782 | 2790 |
| 2400, wide | 2780 | 2696 | 3502 | 2784 | 2790 |

The station declares the measured span rounded out for the format family, centred
at dial plus 1500 Hz. A joined transmission takes the larger span. Short discovery
declares 2760 Hz. If it does not fit, the caller uses the long offer. The
`part97` profile excludes widths over 2800 Hz and checks placement. The
`unregulated` profile removes those checks. Both respect the rig's optional
`tx_passband_hz` audio limits. For example, 250–2750 Hz admits ordinary 2000 Hz
Burst but excludes 2400 Hz and wide data.

### Reading levels and delivery

The receiver needed these signal levels in dB over white noise in the session
carriers to read at least two of three words, averaged over six seeds.

| Session | 25 | 26 | 27 | 28 | 29 | 30 | 31 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2000 | 6.7 | 8.2 | 9.7 | 11.3 | 13.8 | 15.6 | 17.5 |
| 2400 | 6.0 | 7.5 | 9.0 | 10.5 | 13.0 | 14.8 | 16.7 |

The paired sweep compared formats 5 and 13 at all widths and 25–31 at both
wide settings. It used the same noise and Watterson paths before and after
shaping, with two equal Rayleigh paths 2 ms apart and 0.6 Hz Gaussian spread.
The search step was 0.039 dB. Only pairs with two readings entered the means.
At 0.6 Hz, format 13 never reached the threshold by 35 dB and format 31
missed it twice in six trials at each width, with and without shaping.
Repeating those two formats at 0.15 Hz gave readings for all pairs except
five of six for format 13 at 500 Hz. The largest increase in any measured
mean was 0.052 dB, for format 13 at 2400 Hz and 0.15 Hz spread.

Delivered bytes per second for a direct Burst call, from the first check with
both streams open to receipt of all 18,000 bytes, including retries. Both ends
used recognition. Each row is one simulated path, with noise RMS 1100, channel
seed 1 and opening seed 5. The fading runs used 0.5 Hz spread.

| Path | 2000 | 2400 | 2000 with wide | 2400 with wide |
|---|---:|---:|---:|---:|
| Steady | 714 | 711 | 833 | 826 |
| Fading from the call | 365 | 581 | 365 | 581 |
| Fading from the first data | 500 | 581 | 347 | 564 |

On the steady path wide used format 29. Fading during the call cost one mark
at 2000 Hz and led to ordinary format 8 at 2400 Hz. Fading after the call
cost repeats of the first wide transmission.

Run `python -m hfmodem.tests.besra.burst_measure spectrum` in the test environment.
Replace `spectrum` with `levels` or `rates` for the two receiver measurements.

## Limits

- Contacts on the air have used 500 and 2000 Hz. The 1000 and 2400 Hz links,
  wide data and the shaped edges have only been checked in simulation.
- A legacy station cannot decline Burst explicitly. Waiting for its answer
  still delays the first data.
- Fast fading can hide a mark or make a wide transmission slower than an ordinary one.
- besra has no built-in payload cipher.
- The modem still processes the whole capture in the session process.

## What has been checked

The first two rows are contacts on the air; the others are simulated audio.

| Check | Compared with | Tier |
|---|---|---|
| [Winlink mail to W7OWO](https://hfmodem.ssj.lol/examples/logbook/2026-12-23-213421-w7owo-ardop-burst/) at 500 Hz, with data both ways and a confirmed close | The gateway acknowledged the data and accepted the message | [T] |
| Winlink mail through N5TW, W6IDS and NS0A at 2000 Hz on 80, 40 and 20 m, up to 42,166 bytes sent and 41,945 received | The gateways accepted the messages; the received file matches its checksum | [T] |
| Contacts at 500, 1000, 2000 and 2400 Hz, with data both ways and a normal close | besra alone | [T] |
| Contacts between two besra stations with noise and lost transmissions | besra alone | [T] |
| Calls and answers at every width between a station with Burst on and one with it off | The same contact with both off | [T] |
| Data transfers at 500 and 2000 Hz with 5 Hz Doppler spread and a 24-second key limit | The same transfers with carrier data only | [T] |
| The formats sent at every width over a sweep of signal, size, losses and fading | The table under [data formats](#data-formats) | [T] |
| Format 42 frames at 2000 and 2400 Hz | The reference frames in `burst_vectors.json` | [T] |
| Contacts at 2000 and 2400 Hz on a path fading at 8 Hz, with a peer that hears format 42 and one that does not | besra alone | [T] |
| Encrypted contacts, lost transmissions included, with a stand-in cipher | besra alone | [T] |
| The words keyed without a cipher, and when | The same script with a provider that offers no cipher | [T] |
| Frames of every kind read mistuned and through noise | besra's own transmitter | [T] |

`test_burst.py`, `test_burst_choices.py`, `test_burst_frames.py`, `test_burst_wide.py`, `test_burst_edges.py`,
`test_burst_offers.py` and `test_burst_cipher.py` hold the simulated checks.
