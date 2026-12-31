<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Listening with the console

For installation and guided radio setup, start with the [operator guide](CONSOLE.md).

`hfmodem console <mode> monitor` opens the receive audio and decodes just that
protocol. It does not call a station, answer a call, acknowledge a packet,
scan channels or transmit. With no target it uses the rig's current dial and
mode. Set the radio's sideband and filter for the signal you want to hear.
A voice passband up to 4 kHz, such as the FTDX10's wide SSB filter, is supported:
RTTY and SITOR/NAVTEX acquire tone pairs throughout that audio range. The audio
input is captured at 48 kHz without cropping it to a 3 kHz data filter. Other
waveforms use their standard audio placement; the wider radio filter does not
change the waveform's bandwidth. The monitor preserves your radio's filter.
Set `filter_hz` under `[rig]` in the station file to match your receive passband
for accurate recording metadata.

VARA, ARDOP and `pchat` monitors show [mail gateway broadcasts](mailgate.md).
List live reports with `hfmodem wl mail heard` or `hfmodem rp mail heard`.

For active ALE scanning, sounding, calls and native text, or selcall calling
and paging, use the [HFLINK console](console-hflink.md). For two-way SITOR-A, use
[`console sitor-a station`](protocols/sitor/SITOR-A.md).

```sh
hfmodem console pactor monitor
hfmodem console pchat monitor
hfmodem console pchat monitor --wav capture.wav
hfmodem console rtty monitor --freq 14080
hfmodem console vara monitor NS0A --band 40
hfmodem console ardop monitor --peer W6IDS-40m-7061500-500
hfmodem console stanag4285 monitor --mode 1200L
hfmodem console mil110 monitor --framing 7E1
hfmodem console cw monitor --audio-centre 700
hfmodem console dsc monitor --freq 8412.8
hfmodem console data2g monitor --wav calls.wav
hfmodem console mercury monitor --wav channel.wav
hfmodem console aether monitor --wav beacons.wav
hfmodem console ion monitor
hfmodem console ion monitor --wav calls.wav
hfmodem console modem73 monitor
hfmodem console modem73 monitor --wav contact.wav --json heard.jsonl
hfmodem console ohf2800 monitor
hfmodem console ohf2800 monitor --wav contact.wav --json heard.jsonl
hfmodem console selcal monitor --wav flight.wav
hfmodem console js8 monitor --wav slots.wav
hfmodem console packet monitor --band 30
hfmodem console rsid monitor
hfmodem console wwv monitor --freq 9998.5
hfmodem console beacon monitor --band 15
hfmodem console ft8 monitor --freq 14074
hfmodem console monitor --list-modes
```

`console monitor MODE` is the same command as `console MODE monitor`, and options
can come before or after the mode.

Frequencies after `--freq` are **dial frequencies in kHz**: `7104` means
7.104 MHz. An optional peer is a saved console callsign or full channel ID;
`--band` resolves callsigns listed on several bands. Multiple entries at the
same dial frequency are one listening target. If a callsign names different
frequencies, the command lists the matching IDs and asks you to choose.
The peer is a frequency shortcut: traffic from other stations on that channel
is still decoded. PACTOR, VARA and ARDOP use their own saved peer lists. Other
monitor commands can use a named channel from any of those lists. No peer
list is needed to monitor the current dial or an explicit frequency.

The console tunes **once**, before opening audio, when you supply a frequency
or peer. You can then retune with the radio's controls and keep listening.
The console never writes the frequency again or restores the starting dial
on exit. The periodic channel line shows signal level and the latest CAT
dial read. Decoded events from live rig monitoring do not attach an RF
frequency calculated from the opening dial: a receiver can still be decoding
buffered audio when you move the knob. The recording and events remain one
continuous run. Give `--dial HZ` only to label a run when CAT is unavailable;
it does not tune the radio.

## Available receivers

| Command mode | What it decodes | Receive selection |
|---|---|---|
| `pchat` | P1 beacons, CQs, broadcasts and RUP beacons | Receive only; [fields and limits](pactor-unproto.md) |
| `pactor` | PACTOR family receivers | Automatic within the PACTOR family |
| `pactor4` | PACTOR-4 alone, with the text of each packet | Automatic, within 1300 Hz of the 1500 Hz centre |
| `vara` | VARA | Automatic |
| `ardop` | ARDOP | Automatic |
| `data2g` | Data2G CQs, station IDs, connect requests and replies | Public frames, all widths |
| `mercury` | Mercury CQs, connect requests, accepts and disconnects | DATAC16, MFSK and MFSK_N32 |
| `aether` | Aether HF beacons, calls, control and data frames | Tone and OFDM frames on both bandwidths |
| `ion` | Ion HF calls, answers, acknowledgements, data counts and disconnects | 2450 Hz, tones and OFDM |
| `modem73` | AX.25 frames, packets, text, probes and [open or plain Reticulum mail](MAIL.md#private-open-and-plain-contacts) | HF ROBUST, MFSK and OFDM at 1500 Hz |
| `ohf2800` | OHF 2800 calls, answers, chat, mail, files, short contacts, beacons, IDs and disconnects | 2800 Hz wide and 500 Hz narrow together |
| `rtty` | ITA2 RTTY, 45.45 Bd, 170 Hz shift | Automatic tone-pair acquisition |
| `sitor-b` | SITOR-B text, including NAVTEX bulletins | 100 Bd, 170 Hz shift |
| `navtex` | Completed NAVTEX bulletins over SITOR-B | Bulletin headers and text |
| `sabir` | Sabir beacons and control bursts | Existing passive monitor decode path |
| `rpr` | Robust Packet AX.25 frames | Both supported levels; CRC-checked frames |
| `packet` or `aprs` | AX.25 at 300 baud, with APRS reports in words | Plain AX.25, FX.25 and IL2P; [frequencies](hf-packet.md#listen) |
| `ale` | 2G ALE words, calls and messages | Receive primitives only; no link controller |
| `selcall` | HF selcall (land mobile), pages and other supported call types | No automatic acknowledgment |
| `dsc` | Maritime digital selective calls, distress alerts among them | 1700 Hz centre, or `--audio-centre`; [dials and limits](protocols/bateleur/DSC.md) |
| `flsu` | 3G ALE fast link setup calls | Scrambled ones as bits; [limits](protocols/bateleur/FLSU.md) |
| `hfdl` | HF data link squitters, logons, reports and ACARS messages | Every rate; [limits](protocols/hfdl/HFDL.md) |
| `selcal` or `air-selcal` | Aviation SELCAL codes on HF voice channels | Up to 100 Hz off frequency; [limits](protocols/selcal/SELCAL.md) |
| `mil110` | MIL-STD-188-110 serial | Rate and interleaver from preamble |
| `stanag4285` | STANAG 4285 | `--mode 1200L` by default |
| `stanag4529` | STANAG 4529 | `--mode 600L` by default; optional carrier suffix supported by Bateleur |
| `stanag4539` | STANAG 4539 | Rate and interleaver from preamble |
| `wbhf` | MIL-STD-188-110C appendix D, 3 kHz | Waveform and interleaver from preamble |
| `tone39` | 39-tone parallel waveform | `--mode 600/33/A10.8` by default |
| `tone16` | 16-tone waveform | `--mode 1200` by default |
| `fsk` | Bateleur binary FSK | `--mode 75W` by default; e.g. `50N`, `75V3D`, or `75N85` (default 2000 Hz centre assumed; `75N85/2805` gives another) |
| `mod110` | 188-110A MOD channel bits | Output is packed channel bits |
| `cw` | Morse text | `--audio-centre 700` Hz by default |
| `rsid` | [Reed-Solomon identifiers](rsid.md) that name another mode | Every code, 200 to 4000 Hz |
| `wwv` | Date and time from WWV and WWVH, then a tick every second | USB, 1.5 kHz below the station; [time signals](clock.md) |
| `beacon` | The eighteen NCDXF beacons, how well each is heard and at what power | 20, 17, 15, 12 or 10 m; tunes the radio itself, with options of its own; [beacons](beacons.md) |
| `js8` | JS8 messages, 100 to 3500 Hz | Slow, Normal, Fast, Turbo and Ultra together |
| `ft8` | FT8 messages, 100 to 3500 Hz | 15-second slots by the computer's clock; [FT8 and WSPR](protocols/harrier/FT8-WSPR.md) |
| `wspr` | WSPR messages, 1385 to 1615 Hz | Two-minute slots by the computer's clock; [FT8 and WSPR](protocols/harrier/FT8-WSPR.md) |
| `ohfd` | OHFD30, OHFD60 and OHFD120 messages, 2490 to 2710 Hz | 2600 Hz centre, or `--audio-centre`; no clock needed; [OHFD](protocols/harrier/OHFD.md) |

Data2G and Mercury report public traffic only. A Mercury connect request
names the caller and carries a short destination address, shown in hex.
Neither monitor follows a private session. Aether shows the frame type,
the station when identified, and the session or payload when present.
Aviation `selcal` reports the four-tone code. Use `selcall` for land mobile calls.

OHF 2800 listens at 1500 Hz for wide signals and at 600, 1150, 1500, 1700 and
2250 Hz for narrow ones. Each line gives the tone, gear and signal-to-noise
ratio. A beacon gives the width, power and locator if sent. A short
acknowledgement carries no callsign.

The monitor joins chat text across bursts, reads complete Winlink and RadioPost
messages and shows a file's name and size once its contents check out. It
saves no files from a transfer. A gap can leave a message or file incomplete.
`heard, not read` means the burst failed its check or the recording ended
early. Individual parts that passed their own checks can still be read.

On your own radio, `console ohf2800 monitor` can report checked senders to
[PSKReporter](CONFIG.md#pskreporter). A dial change during a burst rules it
out. Recordings and remote receivers send no reports.

JS8 uses the computer clock live and the capture time on replay. A plain
WAV without timestamps is assumed to start on a slot boundary. The monitor
assembles consecutive frames into messages and marks incomplete messages
with `?`.

The dedicated `pactor4` receiver prints the text of a PACTOR-4 contact as it
is received: entry chirps, robust long packets, normal short and long packets
from SL5 to SL9/10, and break-in packets, at normal and long-path timing and
within 1300 Hz either side of the 1500 Hz centre. It needs no knowledge of the link
and can start in the middle of one. Each packet that passes its CRC is
`confirmed`, with its form, speed level and new text; one sent again is marked
`repeat`. A packet found but not read is tentative (`?`), and so are robust
short packets, which carry no CRC. It selects PACTOR-4 only.

`stanag` (also `stang` or `bateleur`) is a convenience spelling for selecting
one Bateleur waveform. It defaults to 4285 at 1200L; for example,
`hfmodem console stanag monitor --mode '4529 600L'` runs only 4529. The individual
commands are clearer when you know the standard. `--list-modes` also lists
aliases, including `110`, `4285`, `4529`, `4539`, `sitor`, `robust-packet`
and the modem bird names.

The waveforms with an explicit receive selection do not identify that selection
on air. Choose the correct rate, interleaver and carrier rather than assuming
the default matches the transmission. For serial waveforms, `--framing 8N1`,
`7E1` and the other supported character formats decode start-stop characters.
The default `SYNC` preserves synchronous bytes; `--bit-order lsb|msb` selects
their bit order. FSK and 39-tone have their own character framing. Receive
sub-carriers are not restricted by the station's transmit passband; for example
`--mode 75V16D` and `--mode 600L/2400` remain available when listening through a
wider filter. Binary output includes a hex representation, and terminal control
bytes are escaped.

PACTOR monitoring is passive observation of the existing receiver outputs.
For opt-in unproto subscriptions,
application verification labels, repeated copies and incomplete messages, see
[PACTOR CHAT monitor](pactor-unproto.md). Sabir's passive monitor recognizes its
beacon and control formats. MOD output is channel bits; its payload coding is
unknown.

## Sources, recordings and stopping

The monitor uses the selected station audio input; override it with
`--device NAME`. It takes the console's arm locks while reading the local
card so a console flight cannot contend for that stream. It never changes
receive gain, sideband, filter or PTT.

By default a live run saves audio segments, `events.jsonl` and provenance
under `captures` in the data directory. The monitor prints the path at startup.
Set `[audio] capture_dir` in the station file to use another folder. `--no-record`, or
`--recording off`, disables audio recording while keeping events and provenance;
`[recording] policy` in the station file sets the default. Ctrl-C stops the
source and lets the receiver drain; a second Ctrl-C stops waiting. `--minutes N`
bounds the audio duration. These commands also accept the existing monitor
sources and recording options:

```sh
hfmodem console rtty monitor --minutes 30 --no-record
hfmodem console pactor monitor --wav capture.wav
hfmodem console vara monitor --arm SAVED-ARM
hfmodem console navtex monitor --kiwi HOST --freq 518 --span 6000
hfmodem console rtty monitor --no-rtty-usos
```

`--no-rtty-usos` keeps RTTY in figures across spaces. A recording cannot be
retuned with `--freq` or a peer; use `--dial HZ` for its frequency label.
The selected receiver runs directly over the input audio, without the
multimode tracker or per-track dispatch. Use the original `hfmodem console
monitor` for track discovery and the default set of decoders listed below.
Data2G, Mercury, Aether HF, Ion HF, OHF 2800, MODEM73, JS8 and SELCAL run over the whole band and are
omitted with `--per-track` alone.

While a monitor runs in a terminal, a typed line switches its decoders without
stopping the capture or the recording. The names are `p1`, `p2`, `p3`, `p4`,
`vara`, `ardop`, `rtty`, `data2g`, `mercury`, `aether`, `ion`, `ohf2800`, `modem73`, `js8` and `selcal`
for `console monitor`. A single-mode monitor uses the names of its own
decoders, for example `p1` and `robust` for `pchat`.

```text
p4 only      PACTOR-4 alone
p3 off       everything else keeps decoding
vara         switch VARA on or off
all          every decoder back on
```

Press Enter to show the current set. The channel line also shows it. A change
takes effect at the next audio block. A decoder that is switched off reads no
audio and uses no CPU. The one exception is that PACTOR-1 connect frames and
PACTOR-3 headers share a search pass. If `p3` stays on, switching off `p1`
saves only the PACTOR-1 control-signal search. A decoder that comes back on
reads up to the last 6 seconds first, so it can decode a transmission that has
already started. Each change and its position in the audio are saved in
`provenance.json`.

Detections print in on-air order. Each decoder reads the audio in blocks of its
own length, so a line waits until every decoder has read past its time; on a
live source it waits at most 15 seconds.

`--wav` also takes a capture directory, as a monitor run or a flight writes
one, and replays it at the dial and receive window that run recorded. Add
`--exhaustive` to decode a recording with no real-time budget: the PACTOR
decoders run over the whole band and on every track the tracker finds, with
finer search steps and wider offset searches, and nothing is dropped for time.
It writes `transcript.txt` beside `events.jsonl`. Against a capture that has
its own `events.jsonl`, each detection that run did not write is marked
`(new)`, and the totals print at the end.

```sh
hfmodem console pactor monitor --wav CAPTURE-DIR --exhaustive
```

To read a recording from a program, use [`--json`](monitor-json.md).
