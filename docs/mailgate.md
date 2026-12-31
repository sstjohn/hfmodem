<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Mail gateways on CHAT channels

Listen for mail stations on the CHAT calling frequencies, check where they
answer and choose a service for a call. A station that answers mail can
announce its own dial on [advertising trips](CONSOLE.md#advertising-trips).

## Find a station

Type `/gateways` in line chat or list the reports for one mail system.

```sh
hfmodem wl mail heard
hfmodem rp mail heard
```

Each report gives the sender, services, USB dials, preferred modes and
listening times. Check when, on which band and in which mode you heard it.
Signal strength or decode quality appears when available. “Mail waiting
for you” means the station named your call. A missing name says nothing
about the queue.

Use the command printed with the report. Keep the office SSID, if any.
The dial on the command line is in Hz.

```sh
hfmodem rp mail heard W9SSJ --dial 7101000 --dry-run
hfmodem wl mail heard W9SSJ --dial 7101000 --dry-run
```

The preview selects the first advertised mode and width that fit the calls,
enabled modems and automatic control profile. Check the time and frequency.
Release the radio from chat or the monitor. Replace `--dry-run` with
`--execute` to listen for a clear channel and call once. The exchange can
send queued mail. An office still has to prove its identity at RadioPost
sign-in.

Announcements are unsigned. Only gateways set up for
[open carriage](radiopost-forwarding.md#carry-mail-without-a-partner-list)
use reports to schedule calls. Reports never add a trusted peer or start an ALE search. Chat and live monitors keep the latest report
per sender for a week, up to 4096 senders, alongside [ALE history](ale-mail.md#read-the-reports).
Recordings and saved monitor logs show reports without renewing them.

## Announce a station

Set `transmit = true` in `[station]`. You can announce under attended
or automatic control. Gateways that carry mail use [carrier beacons](#carrier-beacons).
Otherwise announcements start off. Choose a home USB dial off the calling
frequencies and stops your station profile permits. Preview the trip,
then remove `--dry-run` to start.

```sh
hfmodem rp gateway run --band 40 --dial 7101000 --advertise "20 sabir,vara every 30" --advertise-mail --dry-run
hfmodem console chat --mail --band 40 --dial 7101000 --advertise "20 sabir,vara every 30" --advertise-mail --dry-run
```

In chat, use `--rp-gateway` for office and personal mail on the registered
call, `--radiopost` for direct RadioPost mail or `--mail` for Winlink peer
mail. The mail listeners take the same trip options.

In a running multimode listener with mail answering, use
`/home 7101000`, `/advertise mail on` and `/advertise 20 sabir,vara every 30`.

The station sends one report per carrier in the order you give. The
report takes the place of the beacon and the usual advertising text.
The station listens at each stop and returns home. A band selects both
CHAT calling frequencies. To use just one, give its channel name, for
example `/advertise vchat20 sabir,vara every 30`. You can also name a
saved channel with a calling frequency or a USB dial in Hz, for example
`/advertise 7078000 sabir`.

The carriers you name are for the trip only. With no list, the station
uses the running chat modes that support broadcasts. The report lists
only modes armed to answer every listed service **at home**. To hear
reports, run the corresponding receivers in chat or the monitor. Chat
uses its idle probe reader for Sabir. The number of receivers you can
run together depends on the computer.

Each send needs a clear channel, room in the slot plan and filter,
and permission under the station control and regulatory settings. A call
or transfer holds the dial. With `--ale`, the station leaves scan
minutes out of the report and avoids starting a report across a scan.
The keying limit applies to each burst, including any Morse ID.

Waiting calls start off. Add `--advertise-names` or type
`/advertise names on` only if you want to make waiting calls public.
The station checks Winlink held mail and the outbox, personal RadioPost
recipients known from previous sessions and office copies with a known
credential. Use `/advertise names off` to omit names. Check
`/advertise status` and use `/advertise off` to stop trips. Between trips,
`/advertise mail off` stops the mail schedule and clears both mail options.

## Carrier beacons

With [open carriage](radiopost-forwarding.md#carry-mail-without-a-partner-list)
the gateway starts trips itself. It visits the home band and the bands
you name with `--advertise`. If that gives just the home band, it adds
80, 40, 30 and 20 m. For example, from a 40 m home dial,
`--advertise "20 vara" --advertise-mail` selects 40 and 20 m and adds
VARA after the narrow Sabir report.

For each mode the gateway checks the signal width, including any Morse ID,
against the station's control and regulatory settings. It uses the CHAT
calling frequency where the signal fits. Otherwise it uses the band's
separate dial if the signal fits there. Each send needs a clear channel.
Every gateway listens on both dials where there are two, even where it
cannot transmit.

| Band | CHAT calling dial, Hz USB | Separate dial, Hz USB |
| --- | ---: | ---: |
| 80 m | 3595000 | |
| 40 m | 7105000 | 7099000 |
| 30 m | 10133000 | 10139300 |
| 20 m | 14105000 | |
| 17 m | 18107000 | |
| 15 m | 21105000 | 21098000 |
| 12 m | 24927000 | |
| 10 m | 28105000 | 28130000 |
| 6 m | 50330000 | |

The separate dials are a convention. Replace the whole plan with
[`beacon_dials`](CONFIG.md) in `partners.toml`.

Trips start about every 30 minutes by default, with up to 20 percent
variation. Every beacon heard on a trip dial counts, including ordinary
CHAT beacons. Above 16 in the past hour on the busiest dial, the interval
grows in proportion. For example, 32 beacons double it.

Unless you set `[[listen]]` windows, the station spends 30 minutes of each
UTC hour at home. Its call sets the start minute. All the trip dials share
the remaining listening time.

## Choose a carrier

Every CHAT mode can carry a [public report](protocols/chat/README.md#public-frames).
The `sitor` receiver reads collective SITOR-B alongside SITOR-A. Ion HF
and MODEM73 need a wide channel. Mercury uses shorter frames when the
station's keying limit rules out the 26.54 s narrow burst.

For a short visit try `rpr` or `packet`. For a weak path try `sabir`
or `vara`. JS8 Slow takes six 30 s slots for this example. It needs
a clear channel between frames. Each 25.28 s burst needs a keying
limit of at least 31.6 s plus switching time, more with a Morse ID.
With a 30 s limit, JS8 switches to Normal in 15 s slots. PACTOR uses the robust frame where
it fits and P1 on narrow channels. Sabir has no room for waiting calls.
Choose another carrier as well if you want to include them.

The table uses the first example below. Width is the span checked
for placement, including the skirts. Seconds count keyed samples,
including the ARDOP ID and excluding any added Morse ID. The last
columns estimate the signal to noise ratio in 3 kHz for nine reports
in ten to get through. More negative values mean weaker signals.
These are simulation estimates, with 20 trials per point and a 2 dB
step. The fading case has two paths 1 ms apart with 0.5 Hz Doppler
spread. Allow a margin for different conditions.

| Trip mode | Form | Hz | Seconds | Noise, dB | Fading, dB |
| --- | --- | ---: | ---: | ---: | ---: |
| packet | FX.25 | 700 | 1.867 | −4 | +8 |
| rpr | Robust Packet level 0 | 540 | 2.300 | −4 | +2 |
| sabir | Floor | 520 | 4.517 | −12 | −8 |
| aether | Tone 36 | 750 | 5.361 | −10 | −4 |
| ardop | 4FSK.500.100 and ID | 440 | 5.530 | −4 | +8 |
| vara | UI level 2 | 740 | 6.347 | −12 | −8 |
| pactor | Robust DBPSK | 2500 | 10.253 | −12 | −6 |
| pactor | P1 100 Bd, two copies | 390 | 13.812 | −4 | +10 |
| js8 | Slow | 60 | 151.680 | −22 | −16 |

## Wire format

A report describes one station. Use the carrier's sender address or the
embedded sender, a plain call of 3 to 9 uppercase letters and digits,
including both. Respect shorter carrier address limits. The services,
modes and listening times apply to every dial listed.

```text
<GW:RP,WL;7101.0;A500,V2300;24>
<GW:RP,RP/10;14105.0,10147.5;B2400,P;00-20,40-60>
<GW:WL;7101.0;V500;24><GWM:K1ABC>
```

1. **Services** include `RP` for RadioPost on the plain call, `RP/1`
   through `RP/15` for one separate SSID and `WL` for Winlink peer
   mail on the plain call. Read `RP/0` as `RP`. After the mail services,
   `C` offers to carry RadioPost mail and `CI` also reports Internet
   access to offices. A route such as `O1ABCD/5` gives the first 18 bits
   of SHA-256 of the lowercase ASCII office domain in five uppercase
   hex digits. The decimal suffix is four times the hop count plus an
   age class. Hops run from zero (direct) to four. Classes 0 through 3
   mean under 6, 12, 24 and 48 hours respectively. Send up to four
   routes in text or one in binary. They refer to the RP SSID if
   present, otherwise the plain RP call. A tag match is only a hint.
2. **Dials** give USB dial frequencies in kHz to at most three decimal
   places. The fractional part is optional for whole kHz.
3. **Modes** give the [ALE letter and width](ale-mail.md#exchange-order-wire-text)
   in Hz, most preferred first. For example, `A500` is Aether HF at
   500 Hz. `P` abbreviates `P2500`.
4. **Listening times** use `24` for all day. Otherwise give ordered,
   nonoverlapping minute ranges of each UTC hour, start included and
   end excluded. `00-20,40-60` leaves minutes 20 through 39 out.
5. **Waiting calls** optionally list plain calls with mail at one or
   more listed services. Omission says nothing about the queue.

Reject duplicate entries, malformed fields, out-of-band dials and
failed checks. Skip unknown service codes, mode letters and widths.
Require at least one recognized service, one dial and one recognized
mode. Reports are unsigned.

### Text

Use uppercase ASCII, semicolons between fields and commas within lists,
without spaces or line endings. In chat use one `GW` tag and optionally
one adjacent `GWM` tag as above. Ignore a lone `GWM`. Skip extra nonempty
fields after the times containing only letters, digits, periods, slashes,
commas and hyphens.

PACTOR and ARDOP carry one type 5 envelope addressed to `ALL`. Put the
fields directly in the fourth envelope field. For waiting calls append
`;GWM:K1ABC,N0XYZ` there. Compute CRC-8 with polynomial 0x07, initial
value zero, no reflection or final XOR, from the 5 through the last
data byte. Reduce modulo 91 and take that zero-based character from
ASCII 33 through 126 excluding `<`, `>` and `|`.

### Binary version 1

Use big-endian unsigned integers. In order, send the following bytes.

| Bytes | Meaning |
| --- | --- |
| 1 | Type 0x32 |
| 1 | High nibble 1. Low bits 0 through 3 indicate RP, WL, explicit times and embedded sender respectively |
| 0 or 6 | Embedded sender if flagged |
| 1 | High nibble RadioPost SSID, zero if absent. Low nibble dial count minus one |
| 1 | High nibble mode count. Low nibble waiting call count |
| 4 per dial | USB dial in Hz |
| 1 per mode | High nibble indexes `ABDHIMPRTVS`. Low nibble indexes 200, 500, 1000, 1200, 2000, 2300, 2400, 2450, 2500, 2750, 1500 Hz. Both start at zero |
| Variable | If times flagged, one range count followed by one byte each for start and end per range. Otherwise all day |
| 6 per call | Waiting calls |
| Variable | Zero fill before the check on fixed-length blocks |
| 2 | CRC-16/CCITT-FALSE over all preceding bytes including fill, polynomial 0x1021, initial 0xffff, no reflection or final XOR |

OHF 2800 uses `O500` and `O2800` in text, 0xB3 and 0xB4 in binary.
MODEM73 uses `N2400` in text and 0xB5 in binary.

Count extensions as extra mode bytes. Append 0xB0 for `C` or 0xB2
for `CI`. For a route append 0xB1, three bytes of 0xC0 plus six tag
bits each, most significant first, then 0xC0 plus the decimal suffix.
Older readers skip these mode codes.

### Sabir floor block

The 22-byte block has five spare bytes with one dial, one mode and
continuous listening. Alternate the route and the carriage code.
One time range leaves two bytes and two ranges leave none.

For a scheduled route use version 2 with the sender and times flags
set. Count one mode and five extension bytes. Replace the separate
times and extensions with a single 40-bit big-endian value. From the
high end, use three zero bits, two service bits (0 neither, 1 C, 2 CI),
six bits each for start and stop minutes, 18 tag bits and five suffix
bits. Rotate through ranges if there are several. Version 1 readers
skip this block.

Pack calls as nine base-40 digits, most significant first. Right pad
with spaces. Space is zero, A through Z are 1 through 26 and 0 through
9 are 27 through 36. Reject other digits, nonzero fill, an unsupported
version or a sender that disagrees with the carrier.

### Limits and test vectors

For the first example, sender `W9SSJ`, the plain envelope has 40 bytes.
The binary report has 12 bytes or 22 with sender and padding.

```text
<5|W9SSJ|ALL|RP,WL;7101;A500,V2300;24|c>
32130020006c5a4801955922
321b8e8715aa20000020006c5a48019500000000e0b8
```

| Carrier | Payload for this example | Limit in bytes |
| --- | --- | ---: |
| VARA | Command 1 UI to ALL, header `82989840404040e0ae72a6a69440406103f0` then 12 binary bytes | 34 at level 2, subject to packetization |
| PACTOR | Plain envelope in a robust frame or P1 unproto | 40 DBPSK, 82 DQPSK or P1 |
| ARDOP | Plain envelope in a 4FSK.500.100 FEC frame | 64 |
| Sabir | 22-byte floor block above | 22 |
| Aether HF | Single DATAGRAM, packed sender, type 0, then 12 binary bytes | 25 narrow or 40 wide, less any length field |
| Mercury | MFSK binary report or two DATAC16 frames | 90 or 22 |
| Data2G | Public extension 126, sender and binary report | 26 or 34 |
| Ion HF | Full frame with the sender in the report | 22 |
| OHF 2800 | CHAT datagram to ALL | 90 tag bytes |
| MODEM73 | AX.25 UI to ALL | 90 |
| SITOR-B | Base32 binary report in a collective transmission | 90 before conversion |
| Robust Packet | Direct AX.25 UI to ALL, PID 0xf0, 12 binary bytes | 90 |
| HF packet | Same AX.25 UI in FX.25 | 90 |
| JS8 | `@ALLCALL <GW:RP,WL;7101.0;A500,V2300;24>` | 90 tag bytes |

The first line gives the direct AX.25 frame for either packet mode
without FCS. The second gives the padded Aether HF DATAGRAM payload.

```text
829898404040e0ae72a6a694406103f032130020006c5a4801955922
c1000000145e44d3280000000032130020006c5a48019559220000000000000000000000
```

Keep the tagged text within 90 bytes. Drop waiting calls from the end
first, then trailing modes. If one mode still will not fit, drop the
last dial and retry the modes. Keep all services, the complete schedule,
at least one dial and one mode. Skip the report if those will not fit.
