<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Channel probes

A channel probe asks one station whether it hears another on this frequency. The
answer carries what the path measured and which modems the station runs, so the
caller can choose a modem before it calls. A move asks the other station to wait for
a call on this frequency or another. A probe opens no session. It uses the
floor waveform and the 22-byte connectionless block of [SPEC.md](SPEC.md), and
lasts 4.52 s in 440 Hz (−26 dB).

## Block

Type 49. Integers are big-endian.

| Byte | Field |
| --- | --- |
| 0 | 49 |
| 1 | Version in the high four bits, now 1. Kind in the low four: 1 call, 2 answer, 3 move |
| 2–7 | Source callsign |
| 8–13 | Destination callsign |
| 14–15 | Modems the source runs: bit 0 VARA, 1 PACTOR, 2 ARDOP, 3 Mercury, 4 Data2G, 5 Aether HF, 6 JS8, 7 Robust Packet, 8 SITOR-A, 9 Ion HF, 10 HF packet, 11 Sabir, 12 OHF 2800, 13 MODEM73 |
| 16 | S/N at which the source heard the call, in dB in 3 kHz, signed; −128 if not measured |
| 17 | Fading on that path: 0 not measured, 1 steady, 2 slow, 3 fast |
| 18 | The widest signal the source may send here, in units of 100 Hz; 0 if not said |
| 19 | Zero |
| 20–21 | CRC-16/CCITT-FALSE over bytes 0–19 |

Each station uses only bits it knows. For instance, a station that knows bits
0–8 reads `02 04` as ARDOP. A station that knows bit 9 reads ARDOP and Ion HF.
The width is a ceiling on the available forms. At 2450 and 2750 Hz the station
sends 25 and 28 respectively, the first codes admitting those forms. At 2400
and 2700 Hz it sends 24 and 27.

In a move, bytes 14–15 name the modem the source will call in, and bytes 16–19 are
the USB dial in Hz where it will call. On the same frequency, zero in bytes 14–15
leaves the choice of modem until the answer arrives.

A callsign is up to nine characters from `A`–`Z`, `0`–`9`, `/` and `-`, padded and
packed in base 40 as `arq.wire.pack_call` defines. A receiver ignores a block with
another version, an unknown kind or fading value, or, except in a move, a nonzero
byte 19.

Test vectors:

| Probe | Bytes |
| --- | --- |
| W1AW calls K6XYZ, all three modems | `31118d44d50580004693048e20000007800000008224` |
| K6XYZ answers W1AW, VARA and ARDOP, −7 dB, slow | `31124693048e20008d44d50580000005f9020000bf7b` |
| W1AW will call K6XYZ by ARDOP on 7110 kHz | `31138d44d50580004693048e20000004006c7d70f349` |

## Exchange

1. The caller tunes to a frequency where the other station is known and listens.
   One in use is passed over.
2. It sends a call. The other station answers if it is idle, its operator has
   `recognize` and auto-answer on, and the call names it, with any SSID or none. It waits up to five
   seconds for the frequency to be clear, and does not answer if it is not. It
   answers one caller at most three times a minute.
3. The caller takes the lower S/N of the two directions and the worse fading, and
   picks the modem. It calls in that modem on the same frequency at once.
4. Without an answer in 11.5 s, an automatic search forgets the mark and any earlier
   probe answer and calls as usual. With `--find` the caller can probe once more,
   then try the next frequency, four at most. It then stops and leaves the next
   step to the operator.

Nothing further has to be agreed: the called station listens in every modem it
listed, and answers there to the callsign its answer is signed with. Both callsigns are in each probe. A station also sends its CW
identification before it leaves the frequency, or a minute after a probe that no
contact followed.

To change modem during a contact, a station ends the link and calls back. To change
frequency too, it first sends a move on the old frequency. The other station answers,
goes to the new one, waits 45 s for the call and otherwise returns. If no answer
comes, or the new way fails, the caller waits until 67 s after its last move, when
the other station is back for certain, and calls once by the way that worked.

Only a move asks for a change of modem. With `recognize` and auto-answer on but
`upgrade` off, the station answers a move on the same frequency with bytes 14–15
zero. The caller resumes in the old mode. An empty modem list in answer to a
call probe confirms reception. The caller uses the modem it would have used
without a probe.

A station follows a move to another frequency only under the conditions below.
Otherwise it stays, sends no answer and tells its operator why, at most once a
minute for each caller.

- the move comes from the station of its last contact, which ended within the past
  60 s or has carried nothing for 10 s ([UPGRADE.md](UPGRADE.md));
- `recognize`, `upgrade` and auto-answer are on, the operator is not typing, and it is not already waiting for
  such a call;
- the whole signal of the modem named fits the band it is on and the limits its
  operator selected.

A probe is not authenticated: anyone can send one under another callsign. Someone who
hears a contact end can, for 60 s, send either station a false move. It answers, sends
its CW identification, listens on a permitted dial in the same band for 45 s and
returns, so callers miss it for about a minute. A false call draws an answer, three a
minute at most for each callsign used, and marks that callsign as answering probes. It
also ends a link with that callsign that has carried nothing for 10 s; the lines left
over go out on the next one. A false answer can make a caller pick a poor modem or call a station that is not there.

Two stations that send in step do not hear each other. So the one whose callsign,
without its SSID, sorts first waits 8 s before it calls back or repeats a probe. A
station that has answered a probe waits 30 s for the call.

A station learns that another one answers probes from a probe, or from the mark on its
connect bursts ([UPGRADE.md](UPGRADE.md)). Recognition is off by default.
With `recognize = true`, the station marks and checks only ARDOP unless
`[station] mark` lists other modes. VARA, Mercury, Data2G, Aether HF and
Ion HF can also carry the mark. Chat text never tells it.

## Measurement

The receiver rebuilds the decoded probe and compares it with the audio. S/N is the
mean signal power over the noise. Fading is steady when the weakest tenth of the
probe is within 3 dB of the mean; otherwise it is slow or fast by whether a tone
still correlates with itself after 0.26 s. Delay spread is not measured.

On simulated channels S/N reads within 2 dB from −8 to +10 dB, except under fast
fading, where a strong signal reads low: 20 dB on the poor channel reads 14.

## Choice of modem

The probe can choose any of the seven modems in the table below automatically,
even if neither station marks that modem. If none fits both stations, the
caller uses Sabir when both offer it and at least 500 Hz is available.
JS8, Robust Packet, HF packet and SITOR-A can be chosen only by name.

`contact/choose.py` holds the rule. The caller uses the narrower of
its channel and the width in byte 18. A zero there leaves the local limit in
force. A modem with no form that fits is left out. Among the modems both stations run with 3 dB
to spare, the one that hands over the turn soonest is chosen. If none has 3 dB to
spare, the one that needs the least signal is.

| Modem | Turn, s | Steady | Slow | Fast |
| --- | --- | --- | --- | --- |
| PACTOR | 2.5 | 0 dB | 3 dB | 5 dB |
| ARDOP | 7.4 | −6 dB | 1 dB | 0 dB |
| VARA 500 | 6.5 | −5 dB | −3 dB | −3 dB |
| Mercury 500 | 10.5 | −12 dB | −11 dB | −9 dB |
| Data2G 500 | 7.1 | −14 dB | −10 dB | −11 dB |
| Aether HF 500 | 9.3 | −13 dB | −12 dB | −10 dB |
| Ion HF 2450 | 7.1 | −13 dB | −10 dB | −10 dB |

The needs are the S/N at which about half the modem's robust frames read. The turn
times are reckoned from frame lengths, not timed on links, except ARDOP's.

One row per modem applies at all its call widths. A saved width is kept if it fits.
Otherwise the caller takes the widest form that fits.

| Modem | Call widths, Hz | Robust frame | Short turn estimate |
| --- | --- | --- | --- |
| Mercury | 500, 2300, 2750 | DATAC16 | DATAC4 and DATAC16 with 1 s for turnaround |
| Data2G | 500, 1200, 2300 | Tone mode 1 | Mode 32 with one data word, mode 50 reply and two 1 s gaps |
| Aether HF | 500, 2300 | 24-byte tone frame | Tone data and control with 0.7 s for turnaround |
| Ion HF | 2450 | Level 0 | Three level 3 frames, a short tone reply and 0.3 s for turnaround |

PACTOR here means a link that starts at level 1 and rises to level 3 where both
ends can; chat calls do not use level 4.

ARDOP between two hfmodem stations means Burst, which both offer by default once the
legacy call connects. Its turn is the time to deliver a line of 45 bytes when the two
take turns, 6.8 to 7.9 s between two modems on simulated audio; its need is that of
the call, since Burst's robust frames read weaker signals:

| ARDOP width, lines close together | Legacy | Burst | First line after connecting, Burst |
| --- | --- | --- | --- |
| 500 Hz, as chat uses | 9.0 s | 4.8 s | 15 s |
| 2000 Hz | 7.3 s | 1.8 s | 4 s |

The 7.4 s turn used for conversation allows for the other station to reply.

### Long messages

For queued text the caller picks the shortest delivery time. It uses the weaker
S/N and the worse fading for both the need and the rate. Unknown fading counts
as slow. The columns give dB above that modem's need on that path. Each entry
is the message size in bytes divided by the mean time in seconds, including
repeats and waits for answers.

| Modem | Path | Bytes | +0 dB | +3 dB | +6 dB | +12 dB | +21 dB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PACTOR | Steady | 600 | 15.53 | 23.18 | 23.18 | 23.18 | 23.18 |
| PACTOR | Steady | 3000 | 22.28 | 56.73 | 73.38 | 73.38 | 73.38 |
| PACTOR | Slow | 600 | 12.15 | 17.45 | 21.14 | 22.63 | 23.07 |
| PACTOR | Slow | 3000 | 17.86 | 32.12 | 49.17 | 70.99 | 73.15 |
| PACTOR | Fast | 600 | 15.43 | 19.58 | 22.01 | 22.53 | 22.53 |
| PACTOR | Fast | 3000 | 25.83 | 42.47 | 58.52 | 72.05 | 71.41 |
| ARDOP Burst | Steady | 600 | 15.54 | 24.22 | 48.15 | 53.1 | 74.53 |
| ARDOP Burst | Steady | 3000 | 20.3 | 35.6 | 57.58 | 101.25 | 149.7 |
| ARDOP Burst | Slow | 600 | 20.05 | 34.66 | 36.06 | 47.81 | 52.49 |
| ARDOP Burst | Slow | 3000 | 31.79 | 41.74 | 55.82 | 89.47 | 113.9 |
| ARDOP Burst | Fast | 600 | 22.2 | 30.06 | 38.56 | 42.37 | 48.35 |
| ARDOP Burst | Fast | 3000 | 29.55 | 47.83 | 69.9 | 104.09 | 103.52 |
| VARA 500 | Steady | 600 | 3.65 | 17.58 | 19.58 | 29.39 | 29.39 |
| VARA 500 | Steady | 3000 | 12.5 | 25.72 | 26.5 | 52.23 | 80.31 |
| VARA 500 | Slow | 600 | 4.37 | 13.09 | 16.85 | 20.53 | 26.8 |
| VARA 500 | Slow | 3000 | 12.5 | 15.17 | 20.88 | 32.71 | 62.94 |
| VARA 500 | Fast | 600 | 3.39 | 7.31 | 10.5 | 18.33 | 25.38 |
| VARA 500 | Fast | 3000 | 12.5 | 14.87 | 19.07 | 25.31 | 44.09 |
| Mercury 500 | Steady | 600 | 2.94 | 2.51 | 4.05 | 9.42 | 21.6 |
| Mercury 500 | Steady | 3000 | 12.5 | 12.5 | 12.5 | 14.01 | 37.92 |
| Mercury 500 | Slow | 600 | 2.58 | 2.5 | 2.5 | 6.46 | 17.22 |
| Mercury 500 | Slow | 3000 | 12.5 | 12.5 | 12.5 | 12.55 | 24.93 |
| Mercury 500 | Fast | 600 | 2.5 | 2.5 | 4.63 | 6.7 | 10.86 |
| Mercury 500 | Fast | 3000 | 12.5 | 12.5 | 12.5 | 12.5 | 16.64 |
| Data2G 500 | Steady | 600 | 2.5 | 2.5 | 2.5 | 7.06 | 20.78 |
| Data2G 500 | Steady | 3000 | 12.5 | 12.5 | 12.5 | 12.5 | 35.28 |
| Data2G 500 | Slow | 600 | 2.5 | 2.5 | 2.5 | 8.36 | 25.12 |
| Data2G 500 | Slow | 3000 | 12.5 | 12.5 | 12.5 | 12.52 | 40.65 |
| Data2G 500 | Fast | 600 | 2.5 | 2.5 | 2.5 | 8 | 19.01 |
| Data2G 500 | Fast | 3000 | 12.5 | 12.5 | 12.5 | 13.44 | 32.1 |
| Aether HF 500 | Steady | 600 | 5.11 | 6.51 | 8.75 | 20.76 | 75.06 |
| Aether HF 500 | Steady | 3000 | 12.5 | 12.5 | 12.5 | 30.76 | 127.26 |
| Aether HF 500 | Slow | 600 | 2.5 | 3.47 | 7.41 | 12.57 | 54.29 |
| Aether HF 500 | Slow | 3000 | 12.5 | 12.5 | 12.5 | 14.21 | 63.51 |
| Aether HF 500 | Fast | 600 | 3.05 | 5.28 | 5.75 | 13.15 | 62.29 |
| Aether HF 500 | Fast | 3000 | 12.5 | 12.5 | 12.5 | 14.84 | 79.08 |
| Ion HF 2450 | Steady | 600 | 2.5 | 2.5 | 2.69 | 9.08 | 66.86 |
| Ion HF 2450 | Steady | 3000 | 12.5 | 12.5 | 12.5 | 12.5 | 134.43 |
| Ion HF 2450 | Slow | 600 | 2.5 | 2.5 | 3.08 | 7.83 | 21.72 |
| Ion HF 2450 | Slow | 3000 | 12.5 | 12.5 | 12.5 | 12.5 | 18.58 |
| Ion HF 2450 | Fast | 600 | 2.5 | 2.5 | 3.56 | 7.84 | 9.12 |
| Ion HF 2450 | Fast | 3000 | 12.5 | 12.5 | 12.5 | 12.5 | 12.69 |

For each size, read the rate along a straight line between columns, using the
nearest column outside the range. Divide the size by that rate to get seconds.
For other sizes, interpolate time from the short turn at zero bytes through
the two measured times. Above 3,000 bytes use the 3,000-byte rate.

`python tools/mark_campaign.py rates MODE 10` runs two simulated stations
for each of ten seeds per point. Use `pactor`, `ardop` or `vara`. PACTOR calls
at level 1 and can rise to 3. ARDOP negotiates Burst at 500 Hz. VARA uses
500 Hz with text compression. Both directions have independent noise and
fading, including the answers. Slow fading has two paths 1 ms apart with
0.5 Hz spread. Fast fading has two paths 2 ms apart with 1 Hz spread.

`python tools/probe_modes.py` measures Mercury, Data2G and Aether HF at
500 Hz and Ion HF at 2450 Hz. It searches for the first readable S/N in
1 dB steps with the same noise and fading at each step and up to 20 Hz of
tuning error. The median of three thresholds gives the need for each path.
The text runs use those needs and the same two directions and time limits
as `mark_campaign.py`. The tables come from
`--frames 5 --messages 5`. `--mode ion` measures one modem.

Timing starts when the caller queues the text on the link and ends when the
other station has every byte. A link that does not open within 60 s or a
message that does not arrive intact within 240 s counts as 240 s. Thus 12.5
bytes/s for 3,000 bytes can mean every trial reached the limit. The command
also gives the median and lower quartile of the ten rates and the count at
the limit. A single long wait can lower a rate even at a higher S/N.

## Compared with ALE

Fraction of frames read against S/N in 3 kHz, from
`python tools/sounding_campaign.py 24`: 24 trials at each point, the
carrier up to 20 Hz off. Moderate is two paths 1 ms apart with 0.5 Hz of
fading; poor is 2 ms and 1 Hz.

| Frame | Seconds | Fading | −12 | −9 | −6 | −3 | 0 | 3 | 6 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALE sound | 1.6 | none | 0.00 | 0.38 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ALE sound | 1.6 | moderate | 0.04 | 0.29 | 0.54 | 0.79 | 1.00 | 1.00 | 1.00 |
| ALE sound | 1.6 | poor | 0.00 | 0.12 | 0.50 | 0.92 | 1.00 | 0.96 | 1.00 |
| ALE sound, 15 s | 14.9 | none | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ALE sound, 15 s | 14.9 | moderate | 0.58 | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ALE call | 2.4 | none | 0.00 | 0.54 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ALE call | 2.4 | moderate | 0.00 | 0.33 | 0.67 | 0.79 | 1.00 | 1.00 | 1.00 |
| ALE call | 2.4 | poor | 0.04 | 0.25 | 0.50 | 0.79 | 0.92 | 0.96 | 0.96 |
| Channel probe | 4.5 | none | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Channel probe | 4.5 | moderate | 0.46 | 0.75 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Channel probe | 4.5 | poor | 0.25 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| PACTOR-1 connect | 2.0 | none | 0.00 | 0.00 | 0.12 | 0.12 | 0.58 | 0.83 | 0.96 |
| PACTOR-1 connect | 2.0 | moderate | 0.00 | 0.00 | 0.21 | 0.33 | 0.46 | 0.54 | 0.62 |
| PACTOR-1 connect | 2.0 | poor | 0.00 | 0.00 | 0.04 | 0.12 | 0.17 | 0.29 | 0.46 |
| PACTOR-1 100 Bd | 1.1 | none | 0.00 | 0.00 | 0.54 | 1.00 | 1.00 | 1.00 | 1.00 |
| PACTOR-1 100 Bd | 1.1 | moderate | 0.00 | 0.04 | 0.29 | 0.33 | 0.42 | 0.58 | 0.75 |
| PACTOR-1 100 Bd | 1.1 | poor | 0.00 | 0.00 | 0.17 | 0.17 | 0.33 | 0.50 | 0.58 |
| ARDOP connect | 1.7 | none | 0.00 | 0.00 | 0.75 | 0.88 | 0.96 | 1.00 | 1.00 |
| ARDOP connect | 1.7 | moderate | 0.00 | 0.08 | 0.12 | 0.25 | 0.42 | 0.71 | 0.83 |
| ARDOP connect | 1.7 | poor | 0.00 | 0.08 | 0.17 | 0.33 | 0.58 | 0.71 | 0.75 |
| ARDOP 4FSK.200.50S | 2.3 | none | 0.00 | 0.00 | 0.46 | 0.71 | 0.92 | 1.00 | 1.00 |
| ARDOP 4FSK.200.50S | 2.3 | moderate | 0.00 | 0.08 | 0.12 | 0.17 | 0.46 | 0.58 | 0.75 |
| ARDOP 4FSK.200.50S | 2.3 | poor | 0.00 | 0.00 | 0.00 | 0.12 | 0.25 | 0.50 | 0.75 |
| ARDOP Burst 24 | 11.9 | none | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ARDOP Burst 24 | 11.9 | moderate | 0.46 | 0.79 | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 |
| ARDOP Burst 24 | 11.9 | poor | 0.62 | 0.83 | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 |
| VARA 500 level 4 | 4.4 | none | 0.00 | 0.00 | 0.33 | 0.79 | 1.00 | 1.00 | 1.00 |
| VARA 500 level 4 | 4.4 | moderate | 0.00 | 0.00 | 0.21 | 0.54 | 0.96 | 1.00 | 1.00 |
| VARA 500 level 4 | 4.4 | poor | 0.00 | 0.00 | 0.00 | 0.50 | 0.83 | 1.00 | 1.00 |

The 14.9 s sound was not run on the poor channel. Its text is one frame repeated,
the length a scanning receiver needs.

| | ALE | Channel probe |
| --- | --- | --- |
| Reads half the time, no fading | About −9 dB (2.4 s call) | Below −12 dB |
| Reads half the time, faded | −8 to −6 dB (2.4 s call) | −12 to −10 dB |
| On the air for one try | 2.4 s, or 14.9 s to a scanning station | 4.5 s |
| Both callsigns in the frame | In a call; a sound names its sender alone | Yes |
| What the answer says of the path | Bit errors and S/N | S/N, and steady, slow or fast fading |
| Lists the modems the station runs | No | Yes |
| Read by | Any ALE station | hfmodem |

So the probe is used between hfmodem stations, where it reads a call 3 to 4 dB
weaker and settles the modem in the same exchange. ALE is the way to find a station
that does not run hfmodem, and to be found by scanning stations; it has its own
commands and `console talk` does not start it.
