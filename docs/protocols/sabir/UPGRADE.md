<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# How hfmodem stations know each other and change modem

Two hfmodem stations can recognize each other on ARDOP, VARA, Mercury, Data2G,
Aether HF and Ion HF.
They can then measure the path with [channel probes](SOUNDING.md) and talk through the
modem that suits it.

Each half is turned on by itself, in station.toml under `[station]` or by a flag:

| Setting | Flag | What it does |
| --- | --- | --- |
| `recognize = true` | `--recognize` | Marks connect bursts, looks for the mark, probes a station found by it, reads and answers probes |
| `upgrade = true` | `--upgrade` | Picks the modem by a probe before a call, changes it during a contact, and goes along when the other station asks |

With both off, connect bursts go out plain, received ones are not searched, and no probe
is sent or answered. `console talk --find` and `/move` still do as the operator says, and
listen for the answer to the probe they send. With `upgrade` alone, the console can pick
the first modem for a station that has answered a probe before. Automatic changes
during a contact need both settings at both ends.

This page gives what is sent, so that another program can do the same.

## The mark

The connect burst is sent with its phase swung by up to 0.1 radian along a fixed code,
which moves about 1% of its power off the tones. The frame bits, length and timing
stay the same. The peak of the audio rises by 0.11 dB in the ARDOP answer and
by at most 0.08 dB in the ARDOP call and VARA bursts measured below.

- **Code.** 511 chips from a nine-bit shift register, all ones at the start. Each step
  sends bit 0, one as −1 and zero as +1, then shifts right by one and puts the
  exclusive or of the old bits 0 and 4 in bit 8. The first 32 bits are
  `11111111100000111101111100010111`. After 511 chips the code repeats.
- **Course.** 50 chips a second. The first chip begins with the first sample of the
  burst. A chip holds its value for 10 ms and moves to the next along a raised cosine
  in the 10 ms after that.
- **Swing.** With *s*(*t*) the course, from −1 to 1, and *a*(*t*) the analytic signal of
  the burst, the station sends the real part of *a*(*t*) exp(0.1 j *s*(*t*)).

| Mode | Marked bursts | Marked unless `mark` says otherwise |
| --- | --- | --- |
| ARDOP | ConReq from the caller, first ConAck and its repeats from the answerer | Yes |
| VARA | Connect request from the caller, its first and its shorter repeated form; from the answerer the connect response, or the shorter one a chat station sends | No |
| Mercury | Call and acceptance on DATAC16, MFSK or MFSK_N32, including repeats | No |
| Data2G | CONNECT and its acceptance, including repeats on OFDM or tones | No |
| Aether HF | CONNECT_REQ on OFDM, tones or both, and ACCEPT on OFDM or tones, including repeats | No |
| Ion HF | Request and its short answer (kind 2), including repeats on R0 or R1 | No |
| PACTOR | None | No |

Recognition is off by default. With `recognize = true`, the station marks and checks
only ARDOP unless you change `mark`. The independent receiver ardopcf read marked
ARDOP bursts as well as plain ones. `mark = ["vara", "ardop"]` under
`[station]` selects those two built-in modems. The other names are `"mercury"`,
`"data2g"`, `"aether"` and `"ion"`. Mercury counts its 100 ms silent lead in the
code. Aether HF runs the code continuously across a two-frame call.

The caller's own confirming ConAck is sent plain, since it is otherwise the same burst as
the answerer's, and a receiver that hears its own transmitter could take one for the
other. An ARDOP burst begins with its leader, taken to be 240 ms long. `[station] mark` in
station.toml lists the modes that send it and look for it while `recognize` is on. The mark
says only "this station answers channel probes". It carries no text and is never shown
as such.

## Finding it

Once the link is up, the receiver renders the decoded burst again without the mark.
It uses the waveform it read. When only the Aether HF tones came through, it tries
both a tone call and one with OFDM ahead of the tones. Mercury keeps the receiver's
own window because its longest call takes over 26 s. The other modes use the last
25 s of audio. The receiver finds the burst up to 30 Hz off frequency and divides
it out. What remains is the path, which
varies slowly in time and between tones, and the mark, which follows the code. The
score is the match with the code, less the path, over the spread of the matches
with other places in the code. Without a mark it has mean 0 and a spread of about 1.
A score above 5 is a find. For bursts longer than two seconds, the receiver
aligns each section separately, adds the scores and divides by the square root
of the number of sections. `core/mark.py` has the arithmetic.

The search runs in a process of its own at low priority, after the link is made. No
modem waits for it.

## What follows a find

1. The station is remembered as marked. Nothing is sent, and the contact goes on.
2. The next `console talk` to it, or `/move` during the contact, first sends one channel
   probe. The answer says which modems the station runs, how wide a signal it may send
   there, and how it hears us. From then on it counts as answering probes.
3. An automatic search before a new talk costs one probe on one frequency. If no
   answer comes, the console forgets the mark, any earlier answer and the modem list,
   then calls as usual. A fresh mark alone cannot trigger a change in this talk.
   A probe answer enables changes again. A busy frequency leaves the record intact.

Mail never sends channel probes or consults this list. No station sends a channel
probe while a link is up. [ARDOP Burst](../ardop/22-BURST.md#wide-data) also uses
the mark on its own calls, offers and answers at 2000 and 2400 Hz. A station with
wide data enabled checks those marks during the opening, including on a mail link.
That decision lasts only for the link.

## Changing modem during a contact

The station that called decides, so that both do not move at once. It ends the link,
probes, and calls by the modem the probe picked, as [SOUNDING.md](SOUNDING.md)
describes. With `recognize` and `upgrade` on it does this by itself in two cases.
The other station must have answered a probe. A BBS keeps the same modem.

**In a pause.** The last line came from the other station, six seconds have passed, the
operator is not typing, and nothing waits to be sent. The change is made if the other
modem would save more time than the change takes, or if the one in use needs more signal
than there is and another has 3 dB to spare. The time saved is reckoned as the number of
lines heard on this link times the difference in turn time, since a talk that has gone
on for some time is likely to go on for as long again.

**For a long message.** When the operator presses Enter, the caller counts
the bytes in the line and those the modem still holds. It looks up the
[text rates](SOUNDING.md#long-messages) for the measured fading and each
modem's spare signal. The same rates tell it which modem is quickest and
how much time a change would save. They include the time spent waiting
when an answer fades.

For example, with 3,000 bytes waiting on VARA 500 at 9 dB S/N, a first change
to ARDOP Burst at 500 Hz pays for itself only with fast fading.

| Path | VARA 500 | ARDOP Burst | Time saved |
| --- | --- | --- | --- |
| Steady | 51 s | 26 s | 25 s |
| Slow fading | 92 s | 45 s | 47 s |
| Fast fading | 119 s | 34 s | 85 s |

If the saving exceeds the cost of a change, the caller holds the line and
sends it on the new link with any lines typed in the meantime. The old modem
sends what it holds before disconnecting. The caller keeps any text that does
not get through and offers it again. If the new modem fails, the text goes
by the one that worked.

A change is taken to cost 60 s, about what the simulated contacts below took. After each change the saving asked for doubles, so a
path that swings back and forth causes fewer and fewer changes.

The caller's console announces the change locally and closes the link without
adding farewell text. If the new modem does not connect, the caller
calls again by the one that worked. The change stays on the same frequency, so both
stations are always where they can hear each other. `/move auto off` stops it.

On the same frequency, `/move` names the new modem in a move probe or leaves the
choice to the answer. If the station has answered probes before, a typed move tries
twice before the console forgets it. An automatic move tries once and keeps the
record after a missed answer. A request to change frequency can be declined in
silence, so it always leaves the record intact.

The other station answers a move it accepts, shows
`Moving to ARDOP...` and holds back its CW identification until the call has come, or for
45 s. A station that missed the disconnect still holds the old link. When that
link, other than a PACTOR one, has carried nothing for 10 s and a probe comes from the
station at its other end, the link is ended there without a transmission and the probe
is answered. While a link carries traffic, probes are ignored.

With `recognize` on, the other station declines a move on the same frequency
by sending an empty modem list if either `upgrade` or auto-answer is off.
With `/auto off`, it answers only the station from its last contact, and only
if that contact ended within the past minute. It holds its CW identification
and waits up to 45 s for that station to call back. The caller resumes in the
old mode at once and makes no further automatic changes in this talk.

The caller sends no call until it knows that the old link is down at the other end too.
An answered probe shows it, and so does the frame with which ARDOP answers a disconnect. If
neither comes, it waits until the other station must have given up: 80 s after VARA, 120 s
after the others.

What the caller types during a change goes out on the next link, the old modem's if the
new one failed. What the other operator typed before the link closed is still
delivered and shown. If it did not get through, their console says so and sends it again
on the next link with the same station, within five minutes, or names the lines it gives
up. When only the receipt was lost, the line comes twice, and the second is shown with
`(again)` after the call. A line they type while no link is up is kept with those if the
station is likely to be back: something waits for it already, its call is awaited, or it
runs hfmodem and was linked in the last minute. Otherwise their console says `not sent:`
with the line.

Which end called is taken from the link itself, so that only one end decides even when
the two call each other at once.

What the other station claims is only a hint. A wrong list of modems leads to one call
that is not answered, and then to the way that worked. A modem too wide for either
station there, or not running at both ends, is left out.

The station that was called does not change modem for a long message of its own. PACTOR-4
and ARDOP Burst are reached inside PACTOR and ARDOP and need no change of
modem. The same [turn and text tables](SOUNDING.md#choice-of-modem) apply
to a move in either direction.

| Choice | Modems |
| --- | --- |
| Automatically by probe or by name | VARA, PACTOR, ARDOP, Mercury, Data2G, Aether HF, Ion HF |
| By name only | JS8, Robust Packet, SITOR-A |

For example, `/move ion` asks for Ion HF on the same dial. Its call needs
2450 Hz. An answer offering only 2300 Hz leaves the talk on the old modem.
`/move vara` asks to return to VARA. Lines typed during either change go
on the next link.

## Measurements

For Mercury, Data2G, Aether HF and Ion HF, `pytest -s tools/tests/test_mark_openings.py`
reports paired decoding thresholds and mark scores. Each trial uses the same noise
with and without the mark. The fading test adds a second path 1 ms late and
0.5 Hz off frequency at 45% of the direct path's amplitude.

The table gives the lowest score in four trials with the mark on. The answers of
Aether HF and Ion HF shown are their shortest, 0.4 s and 1.1 s.

| Burst | Steady 0 dB | Steady 12 dB | Fading 0 dB | Fading 12 dB |
| --- | --- | --- | --- | --- |
| Mercury answer, DATAC16 | 13.0 | 49.5 | 11.9 | 46.3 |
| Data2G answer, 1200 Hz | 7.8 | 36.4 | 6.6 | 15.6 |
| Aether HF answer, 500 Hz | 3.3 | 12.7 | 2.9 | 9.0 |
| Ion HF call, R1 | 12.8 | 50.9 | 4.6 | 5.8 |
| Ion HF answer, R0 | 7.6 | 33.7 | 3.6 | 6.3 |
| Ion HF answer, R1 | 7.3 | 25.2 | 1.5 | 1.9 |

The mark is not found in Ion HF's R1 answer on a fading path. The called station still
finds it in the call. The mark costs at most 0.2 dB of threshold in any of the four.

For playback, `python tools/mark_openings.py pairs --snr -6` writes plain and marked
calls and answers as 48 kHz mono WAV files at −6 dB in 3 kHz. Use `--mode mercury`
to select one modem and `--caller` and `--called` to set the callsigns. Each pair
shares its noise and gain.

The figures below come from simulated channels and recordings.
The commands are in `tools/mark_campaign.py`. Moderate is two paths 1 ms apart
with 0.5 Hz of fading, poor 2 ms and 1 Hz. S/N is in 3 kHz.

### Cost to the receiver

The same burst with and without the mark through the same noise, 300 trials at each of
three S/N around the point where half are read, 400 for PACTOR-1 in hfmodem and 200 in
the other receiver. The cost is the reads lost over the slope of the curve, with two
standard errors.

| Burst | Receiver | No fading, dB | Moderate, dB |
| --- | --- | --- | --- |
| ARDOP call | hfmodem | 0.01 ± 0.05 | −0.08 ± 0.12 |
| ARDOP call | ardopcf | −0.02 ± 0.09 | 0.09 ± 0.21 |
| ARDOP answer | hfmodem | 0.04 ± 0.04 | 0.07 ± 0.11 |
| ARDOP answer | ardopcf | −0.01 ± 0.10 | −0.08 ± 0.21 |
| VARA 2300 call | hfmodem | 0.01 ± 0.09 | 0.10 ± 0.15 |
| VARA 500 call | hfmodem | 0.02 ± 0.08 | 0.10 ± 0.16 |
| VARA 500 answer | hfmodem | 0.02 ± 0.05 | 0.01 ± 0.10 |
| VARA 500 chat answer | hfmodem | −0.01 ± 0.05 | 0.02 ± 0.11 |
| PACTOR-1 call | hfmodem | −0.04 ± 0.16 | −0.13 ± 0.20 |
| PACTOR-1 call | An independent open receiver | 0.00 ± 0.11 | 0.12 ± 0.18 |
| PACTOR-1 packet | hfmodem | 0.00 ± 0.04 | −0.03 ± 0.14 |

No loss was found. With no fading, one of more than 0.12 dB is excluded, and on the
fading channel one of more than 0.3 dB. The sidebands of the mark that fall on a
neighbouring tone come to 0.004 to 0.13 dB by calculation, the most in VARA.

### Bursts found

Fraction scoring above 5, 40 trials each. No unmarked burst in the same runs did.

| Burst | Seconds | Fading | −6 dB | −3 dB | 0 dB | 6 dB |
| --- | --- | --- | --- | --- | --- | --- |
| ARDOP call | 1.7 | none | 0.45 | 0.97 | 1.00 | 1.00 |
| ARDOP call | 1.7 | moderate | 0.38 | 0.57 | 0.85 | 1.00 |
| ARDOP call | 1.7 | poor | 0.35 | 0.62 | 0.80 | 1.00 |
| ARDOP answer | 0.7 | none | 0.03 | 0.12 | 0.53 | 1.00 |
| ARDOP answer | 0.7 | moderate | 0.07 | 0.12 | 0.42 | 0.65 |
| ARDOP answer | 0.7 | poor | 0.03 | 0.05 | 0.30 | 0.75 |
| VARA 2300 call | 1.8 | none | 0.38 | 0.93 | 1.00 | 1.00 |
| VARA 2300 call | 1.8 | moderate | 0.25 | 0.50 | 0.68 | 0.97 |
| VARA 2300 call | 1.8 | poor | 0.07 | 0.17 | 0.53 | 0.97 |
| VARA 500 call | 1.8 | none | 0.45 | 0.97 | 1.00 | 1.00 |
| VARA 500 call | 1.8 | moderate | 0.33 | 0.60 | 0.80 | 1.00 |
| VARA 500 call | 1.8 | poor | 0.12 | 0.38 | 0.55 | 0.95 |
| VARA 500 answer | 1.0 | none | 0.03 | 0.35 | 0.93 | 1.00 |
| VARA 500 answer | 1.0 | moderate | 0.03 | 0.15 | 0.40 | 0.80 |
| VARA 500 answer | 1.0 | poor | 0.03 | 0.05 | 0.15 | 0.65 |
| VARA 500 chat answer | 0.7 | none | 0.03 | 0.10 | 0.60 | 0.85 |
| VARA 500 chat answer | 0.7 | moderate | 0.03 | 0.15 | 0.20 | 0.53 |
| VARA 500 chat answer | 0.7 | poor | 0.03 | 0.03 | 0.05 | 0.30 |
| PACTOR-1 call | 1.0 | none | 0.10 | 0.40 | 0.88 | 1.00 |
| PACTOR-1 call | 1.0 | moderate | 0.15 | 0.35 | 0.42 | 0.90 |
| PACTOR-1 call | 1.0 | poor | 0.00 | 0.07 | 0.33 | 0.85 |
| PACTOR-1 packet | 1.0 | none | 0.10 | 0.42 | 0.95 | 1.00 |
| PACTOR-1 packet | 1.0 | moderate | 0.10 | 0.28 | 0.40 | 0.88 |
| PACTOR-1 packet | 1.0 | poor | 0.03 | 0.17 | 0.42 | 0.90 |

At 3 dB without fading, a radio 25 Hz off or a sample clock 200 ppm slow changed
little: at least 97% were still found. A drift of 5 Hz a second, far more than a radio
shows, left between none (VARA 500 call) and 95% (PACTOR-1 packet).

### Whole contacts

Two complete stations with their consoles, over one simulated channel without fading,
500 Hz wide, by `tools/test_marked_contact.py`. Each end knew the other by its mark
alone before anything changed.

- Called by ARDOP, `/move`: one probe each way, then PACTOR, which the probe picked. The
  new link was up 65 s after the command.
- Called by VARA with its mark turned on, `/move ardop`, the disconnect not heard: the
  probe ended the link the other end still kept, and the new link was up 67 s after the
  command.
- The probe lost: one probe sent, then back to ARDOP. Next a VARA call that nobody
  heard: back to ARDOP again.

Text went both ways before and after each change. Lines typed at both ends while the
modem changed were delivered, those typed by the caller on the next link.

### Recordings

Bursts of other stations, none marked, and the same bursts with the mark put on what
was received. ARDOP and PACTOR-1 are frames of any kind that were read, VARA the connect
bursts found by their opening tones. Some recordings are of cable links.

| Mode | Bursts | Unmarked: mean, spread | Unmarked: greatest | Marked: found |
| --- | --- | --- | --- | --- |
| ARDOP | 152 | 0.62, 1.26 | 2.6 | 90% |
| VARA | 104 | −0.05, 1.02 | 1.8 | 92% |
| PACTOR-1 | 133 | −0.15, 1.03 | 3.0 | 92% |

None of the 389 unmarked bursts came near 5, which puts the rate below about 1 in 130.

## Limits

The VARA figures are for hfmodem's own receiver.
