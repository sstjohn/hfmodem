<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# HF packet

HF packet is AX.25 at 300 baud on two tones 200 Hz apart. This page covers listening to it,
talking and calling a BBS over it, sending APRS reports, connecting other programs, and what
the modem reads.

It is experimental and has not yet been tried on the air.

## Listen

```sh
hfmodem console packet monitor --band 30
hfmodem console packet monitor --freq 10147.8
hfmodem console packet monitor --wav recording.wav
```

```text
packet    N1CALL    weather station, 43.0000 N 89.0000 W, 51 miles E (90°), 20 °F, wind 6 mph from the E, gusts 10 mph  via N2DIG
```

Each frame is shown once, with the digipeaters it came through; a star marks the last one that
repeated it. APRS reports are put in words, with miles and bearing from your station. A report
that breaks the APRS format is shown as it was sent.

`--band` tunes the first frequency listed here for that band. These are the middle of the two
tones; the USB dial is 1.5 kHz lower.

| Band | Middle of the tones | Use |
|---|---|---|
| 80 m | 3597.7 kHz | Net 80 |
| 40 m | 7102.3 kHz | Net 40 |
| | 7049.3 kHz | APRS in Europe |
| 30 m | 10149.3 kHz | APRS worldwide |
| | 10142.3 kHz | Network 30 |
| 20 m | 14103.3 kHz | Network 105 |
| | 14101.3 kHz | APRS in Europe |
| | 14098.3 kHz | APRS in Australia and New Zealand |

## Talk to a station or a BBS

HF packet runs in `hfmodem console chat` beside the other modes, on the same dial. Lines are
plain text, as any packet terminal sends.

```text
/call N0CALL-1 packet
/call N0CALL-1 packet via N0DIG,N1DIG-2
```

`packet` is this mode. Robust Packet is `rpr`.

The first line calls a station or its BBS; the second goes through digipeaters in the order named.
Type once connected, and end with `/bye`.

A station that calls you reads one line of greeting, and `BBS` opens your
[board](BBS.md), games included. Menus and pages are short, because a full screen takes minutes
at this speed.

Each transmission waits for a clear channel. One frame of up to 64 characters goes out at a
time. One that is not acknowledged is asked about again, less often each time, and the link
ends after ten tries.

## Send APRS reports

```sh
hfmodem console packet position
hfmodem console packet status "Portable in the park"
hfmodem console packet message N1ABC "Hello"
hfmodem console packet beacon --every 30
```

Each prints what it would send, in words and exactly as sent, and asks before it transmits.
`--dry-run` stops there and `--execute` sends without asking.

`position` needs nothing typed: it uses your callsign and the location in the station file. A
six-character grid square goes out as an area about 12 miles tall that contains it, and a
four-character one as the square itself. Set `latitude` and `longitude` under `[station]` to
send an exact position.

`message` is sent up to three times, until the other station acknowledges it.

`beacon` repeats the position until Ctrl-C, no more often than every 10 minutes. It asks
once, showing the text and the interval, and then shows what it hears.

With `acknowledge = true` in the `[aprs]` table, messages sent to your callsign are acknowledged
while a beacon runs or a message waits for its answer. It is off until you set it.

The [`[aprs]` table](CONFIG.md#aprs) sets the comment, symbol, digipeaters, band and interval.
hfmodem does not repeat other stations' frames or pass them to the internet.

## See stations on the map

Open the station page and press **Sounding**. Its map shows the APRS stations your receiver heard
over HF packet, Robust Packet and VARA in the monitor, in chat and while a beacon runs.

Press a station for its report, distance and bearing, time, mode and path. A dotted line is where
a moving station has been, and a dotted box is the area of a position sent without its last
digits. Stations fade as their reports age. **Age** sets how far back the map goes, and
**APRS stations** hides them. The same reports are in a table below the map.

The reports are kept in `logs/aprs-heard.jsonl` in the data directory.

## Connect other programs

```toml
[protocols.packet]
enabled = true
host = "kiss"
port = 8101
```

`hfmodem station` then serves packet programs on that TCP port. `host` takes the same values as
for [Robust Packet](CONFIG.md): `kiss`, `agwpe`, `tracker`, or `mail` for hfmodem's own Winlink
client.

## Error correction

The receiver reads three kinds of frame at once: plain AX.25, FX.25 and IL2P. It covers stations
up to 100 Hz off frequency.

It sends plain AX.25, which every packet station reads. Set `form` in
`[protocols.packet.options]` to send another: `fx25` adds correction that a plain receiver
ignores, and `il2p` is read only by stations that have IL2P.

This is how many of 100 short frames were read at each signal-to-noise ratio, measured in 3 kHz
with stations up to 100 Hz off frequency.

| Form | −5 dB | −4 dB | −3 dB | −2 dB | −1 dB |
|---|---|---|---|---|---|
| Plain AX.25 | 0 | 1 | 22 | 77 | 97 |
| FX.25 | 0 | 13 | 89 | 99 | 99 |
| IL2P | 1 | 48 | 94 | 99 | 100 |

Ten hours of simulated noise gave no false frames. A single wrong bit in a plain frame is put
right where the checksum then agrees; the events file marks those frames `repaired`.
