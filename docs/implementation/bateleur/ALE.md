<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# 2G ALE (MIL-STD-188-141B appendix A)

`hfmodem.bateleur.ale` receives and generates 2G ALE words for monitoring
and operator-directed calls and links. The operator can enable scanning to
retune the rig through a configured channel list. Host commands and events
are in [ALE-HOST.md](ALE-HOST.md). The mail gateway uses
[in-link AMD for channel and modem agreement](../../ale-mail.md#exchange-order-wire-text).

## Interoperability evidence

| Part | Evidence |
|---|---|
| Tones, timing, Golay coding, interleaving, triple redundancy, word layout | LinuxALE 0.0.2 reads every word of 13 kinds of frame sent by this transmitter, clean and at +6 dB. openALE's transmitter and this one produce the same tones for the same seven frames, and this receiver reads all of its ten kinds of frame down to 0 dB. A public recording of another station reads without an error. |
| Reception over HF | Soundings of two other amateur stations on 7102 kHz, 48 words at 15 and 18 dB, live through a public KiwiSDR on 2026-12-22; a public recording at 21 dB; this station's 3596 kHz sounding as heard by a distant KiwiSDR, 44 of 44 words |
| Transmission over HF | The KiwiSDR's own ALE decoder read that sounding, with its address and TWAS ending |
| Calls, responses, acknowledgment, AMD, LQA | The frames as above in both directions; the exchange and its timers between two copies of this controller |
| Groups, nets, AnyCall, AllCall | Group frames as above in both directions; slot times against the example of A.5.5.4.3.7 |
| DTM | The public recording's 25-word ASCII block and its CRC |
| DBM | Local interleaving, block and ARQ tests |
| Linking protection AL-1/AL-2 | B.5.6.4 cipher examples, seed example and local exchanges |
| Selcall | Local character and waveform tests |

The public recording is `2G_ALEaudio.mp3` from
[sigidwiki.com/wiki/ALE](https://www.sigidwiki.com/wiki/ALE). LinuxALE 0.0.2
only receives; the comparison used it with a symbol-timing correction. openALE
was commit `e11225bc`, and counts as evidence about this transmitter for the
frames its receiver reads.

The capabilities report follows figure A-45's four DATA words after CMD,
rather than the five named in A.5.6.6.2.2.

## Linking on a simulated channel

Two copies of this controller, scanning ten channels, were asked for 25
three-way handshakes at each point of table A-II. The dB figures are in 3 kHz.

| Channel | Table A-II asks | Linked |
|---|---|---|
| Gaussian noise | 25% at -2.5 dB, 50% at -1.5, 85% at -0.5, 95% at 0 | 25 of 25 at each |
| CCIR good | 25% at 0.5 dB, 50% at 2.5, 85% at 5.5, 95% at 8.5 | 23 of 25, then 25 of 25 at each |
| CCIR poor | 25% at 1 dB, 50% at 3, 85% at 6, 95% at 11 | 25 of 25 at each |

The faded channels are this project's simulation, not a certified channel
simulator.

## DTM and DBM

DTM uses 21-bit data fields with alternating DATA/REP preambles. Its CMD
CRC covers whole 24-bit words, preambles included, from the CMD DTM (and any
message word ahead of it since the calling cycle or the last CMD CRC) to the
last data word, as A.5.6.1 has it for every CMD CRC: polynomial 0x1021, preset
0xFFFF, final complement, most significant bit first. ASCII stuffing is DEL;
binary stuffing is ones.

The recording above carries a DTM BASIC block whose CRC, 0x05D0, this
coverage gives and coverage of the data fields alone does not. That settles a
difference within the standard: A.5.7.3 says the "message and 'stuff' data in
the uncoded DTM data field" is what the CRC checks. The example
CRC in figure A-48 of the
[MIL-STD-188-141B text](https://www.udxf.nl/MIL-STD-188-141B.pdf), 0x2C5B,
follows from neither.

A DTM ARQ to a NULL carries KD4=1 to take part (A.5.7.3); otherwise KD4=0
acknowledges a block and 1 asks for it again. Messages end in a BASIC block;
received partial messages are also delivered on a new message sequence, NULL,
or link end.

DBM encodes 12-bit groups as Golay rows, interleaves by column, and places
the CRC in the final 16 bits of the padded data field. A foreign BASIC and
EXTENDED exchange with known bytes, depth, stuffing and ACK/NAK would settle
its wire format. Protected DBM additionally needs both endpoints' test key,
UTC and channel frequency to verify pair numbering.

Outbound DTM/DBM queues hold at most 16 messages and 65,536 bytes. Blocks
are sized to `[rig] max_key_s`, including the full source and destination
addresses. If the smallest block does not fit, the command reports an
error. A complete call, response, sound or AMD frame that exceeds the limit
is refused with its duration; it is never cut into incomplete ALE frames.
The configured channel count, address lengths and sounding duration must
therefore fit the selected limit. Retries stop after seven attempts; a
block exchange, including requested pauses, is capped at five minutes.

Reception retains DTM/DBM recognition and combining. The receiver bounds
announced blocks by its configured DTM word and DBM depth limits and drops
an unfinished block after its expected receive window. Nonfinite samples
are replaced with zero. A steady single tone does not extend ALE activity
indefinitely, and a signal-detection episode has a finite scan hold.

## Linking protection

AL-1 and AL-2 encrypt ALE words under a shared 56-bit key before Golay
coding. `[protocols.ale] lp_level` is zero by default; 1 selects AL-1 and 2
selects AL-2. `lp_key` is fourteen hexadecimal digits. Startup reports the
selected level without printing the key.

The operator's chosen `part97` station profile excludes linking protection,
regardless of channel. Under `unregulated`, startup and each transmit attempt
warn when the dial lies in an amateur band-plan range. The check uses the
same HF ranges as the logbook, including its broad 5.30–5.41 MHz 60 m range.
These are configured profile limits.

The implementation uses date, time, word number and frequency in the seed.
AL-1 uses 60-second protection intervals; AL-2 uses two seconds. The
receiver searches the current and adjacent intervals and retains protected
traffic recognition. Its candidate ranking and one-word lookahead are local
receive choices. Single-word protected detections are discarded because
they are too ambiguous under the candidate seeds.

`TIME` and `TIMECAST` exercise protected and clear time acquisition. A
foreign recording spanning an interval boundary, with known key, UTC,
frequency, clear authentication word and DBM payload, would check
the numbering and time exchange.

## On a station

    [protocols.ale]
    enabled    = true
    host       = "ale"
    port       = 8330
    addresses  = ["N0CALL"]
    channels   = [7102000, 10145500, 14109000]   # dial frequencies in Hz
    scan_rate  = 2.0
    activity_s = 30.0
    sound_s    = 1800.0
    nets       = [{address = "NET1", member = "N0CALL", slot = 2}]

Host connections use the [normal host opening](HOST-API.md#host-connections).
`sound_s` is zero to disable periodic sounding, or at least 60 seconds.
`activity_s` must be finite and nonnegative. With `conventions = "hflink"`,
the HFLINK preset supplies the activity and sounding intervals; explicit
`activity_s` and `sound_s` entries must be removed. `base` and `pilot_channels` require that
preset. The operator supplies the channel list.

ALE holds scanning while another lane reports an active link, checks that
a requested tune succeeded, and checks the dial again before sending on a
channel. On stopping, it restores the configured station centre. Tune
failures name the dial frequency and the rig error. This coordination is
within this station process. The shared rig claim excludes cooperating
processes from simultaneous hardware ownership; it does not coordinate their
channel plans or share ALE link state. See [station ownership](../../README-station.md).

Other lanes' transmissions update ALE link activity. The arbiter reserves
an active lane's link against unrelated transmit errands. Individual
calls are answered up to three times a minute for each caller on each channel,
and 64 times in all, so a caller that missed the answer is answered again.
Repeated AllCalls do not refresh an established link's activity.

The receiver currently ends an ALE frame after an empty redundant-word
slot. The response budget is 5 Tw, about 653 ms; the empty slot consumes
392 ms. Software timing tests exclude hardware PTT, device buffering and
rig settling. A synchronized recording of the incoming final tone, PTT and
outgoing first tone is required to verify turnaround on a station. No
physical turnaround measurement is established here.

Net response slots whose earlier members are unknown assume one-word
addresses. A net with longer earlier addresses needs an explicitly agreed
slot plan. Group members answer from the last address back: the last named
takes slot 1. A group whose addresses share one first word is scanned for in
THRU alone, as figure A-15 shows; openALE sends TO there.

After a TIS sound the station stays on the channel for a call, as long as it
would wait for a reply. With `sound_invites = false` it sounds TWAS and scans
on at once.

A frame to the in-link address `?@?` is taken from the station linked to and
from the other members of the group or net that made the link: AMD, DTM and DBM
are delivered, nothing is answered, and TWAS means its sender has left.

## Monitoring directory

`ale.directory` reads the community ALE user list and local CSV files of
`kind,key,agency,description`. Configure `directory = ["default", "ours.csv"]`
to load them in the background; `WHO` and first-heard events show matches.
`hfmodem ale-list` summarizes the directory, and its `fetch`, `who`, `freq`,
`agency`, `channels` and `acronym` subcommands query or refresh them. Sources
are identified on entries. A malformed refresh retains the last parseable
cache; a successful refresh replaces it atomically.

Directory, DTM/DBM and protected-traffic monitoring remain available.
Channel lists are not restricted to transmit profile segments at load;
each transmission still passes through the station's emission checks.

## Limits

- Handshakes, slotted group exchanges, DTM and DBM acknowledgments, and linking
  protection's numbering, clear authentication and time exchange are checked
  between copies of this controller.
- Response turnaround depends on the radio; see [On a station](#on-a-station).
- The M.493 comparison for selcall is in
  [SELCALL.md](../../protocols/bateleur/SELCALL.md).
- AL-3, AL-4, passive time acquisition and the second-transmission restriction within
  one AL-2 interval are not implemented.
