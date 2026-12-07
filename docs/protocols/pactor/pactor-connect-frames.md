<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# PACTOR connect frames — Normal, Longpath, Robust, Free Signal

The PACTOR connect is classified by the receiver into one of five kinds:
`Normal Call`, `Longpath Call`, `Robust Call`, `Free Signal Normal` and
`Free Signal Encrypted`. This document specifies what distinguishes them and
what a transmitter sends to select each. It is a companion to
`docs/protocols/pactor/pactor3.md`, which covers the rest of the PACTOR-1 link.

The dual-rate connect has a 100 Bd address section and a 200 Bd redundant
copy. The connect carries no generation capability field. See
[capability negotiation](pactor-capability.md) and the
[robust operator guide](../../pactor-robust.md).

---

## 1. The kind is a decode classification, not a capability field

The receiver records the kind as a small integer written by the connect parser
from how the frame decoded. There is no "which generations do you support"
capability field anywhere in the connect: the five labels are five *decode
outcomes*, a receiver-side classification rather than a negotiated capability
declaration.

| code | classification |
|---|---|
| 1, 2 | `Normal Call` |
| 3, 4 | unreachable (§2) |
| 5, 6 | `Longpath Call` |
| 7, 8 | unreachable (§2) |
| 9, 10 | `Robust Call` |
| 11, 12 | `Free Signal Normal` |
| 13, 14 | `Free Signal Encrypted` |
| 0, ≥15 (e.g. 126, 127) | no connect report |

## 2. Every code is a (kind, polarity) pair — hence the holes

Each label owns exactly **two** adjacent codes. In every case the second member
is the same frame with the whole waveform inverted, resolving the FSK polarity
ambiguity. The two holes at 3,4 and 7,8 are combinations the parser cannot
construct.

## 3. Branch A — `Normal` and `Longpath`

Branch A is entered when the rotated primary ring byte 0 is the sync byte `0x55`
(or `0xAA`). The classification is:

```
code  = 1 if sync == 0x55 else 2                  # 0xAA == whole frame inverted
code |= 4 if secondary[0] == ~primary[1]          # tested at index 0 only
```

- `primary[i]` = post-rotation image of the 9-byte 100-Bd address section.
- `secondary[i]` = post-rotation image of the 6-byte 200-Bd Memory-ARQ copy;
  the receiver requires `secondary[i] == primary[i+1]` for i = 0..5.
- At i = 0 **only**, a mismatch is tolerated if the two are bitwise complements.
  That sets bit 2, and the receiver then repairs the byte
  (`if (code & 4) payload[0] = ~payload[0]`) before the terminator scan.
- Codes 1,2 → `Normal Call`; codes 5,6 → `Longpath Call`.

**`Longpath` is signalled by transmitting the first callsign character of the
100-Bd address section bit-inverted, with the 200-Bd redundancy copy carrying the
true character.** One byte, in the address section, at a fixed position — nothing
to do with pad bytes and nothing to do with a capability list.

Two connect frames for `W1AW` whose address images begin `aa ae 62 …` and
`aa 50 63 …`, and whose 200-Bd redundancy sections are byte-identical, classify
as `Normal Call: W1AW` and `Longpath Call: W1AW` respectively.

## 4. Branch B — `Robust` and `Free Signal` (a different frame entirely)

Branch B is entered when branch A does not apply or fails. It is a **completely
different connect frame**: no `0x55` sync, no ASCII, no 200-Bd redundancy section.

Gates, all on the rotated 12-byte primary slot `a[]`:

```
a[6] == ~a[8]      a[7] == ~a[9]      a[6] == a[10]
```

then a 10-byte XOR-fold producing `b[]`:

```
b[0]=a[0]^a[6]  b[1]=a[1]^a[7]  b[2]=a[2]^a[8]  b[3]=a[3]^a[9]
b[4]=a[4]^a[6]  b[5]=a[5]^a[7]  b[6]=~a[6]      b[7]=~a[7]
```

then a **CRC-16/X-25** over `b[0..7]`, using the reflected CRC-CCITT table with
init `0xFFFF`, passing when the running value equals the residue `0xF0B8`.
`b[0..5]` is the payload, `b[6..7]` the CRC.

Six **whitening masks** are tried in order on the raw slot before folding, and
*the mask that succeeds is the kind*:

| mask | code | label |
|---|---|---|
| identity | 9 | `Robust Call` |
| complement | 10 | `Robust Call` |
| `^0x55` | 11 | `Free Signal Normal` |
| `^0xAA` | 12 | `Free Signal Normal` |
| `^0x0F` | 13 | `Free Signal Encrypted` |
| `^0xF0` | 14 | `Free Signal Encrypted` |

The address in this branch is **packed 6-bit**, not ASCII: eight characters are
read LSB-first out of `b[0..5]` as 6-bit fields, each `+0x20`
(`chars[k] = ((b as LE48) >> 6k & 0x3f) + 0x20`, giving ASCII `0x20..0x5F`).

The pairing appears again: identity/complement, `0x55`/`0xAA`, `0x0F`/`0xF0` —
each pair is one mask and its bit-inverse, i.e. the two FSK polarities of one
mask. Branch B therefore carries **three** frame types, and `Free Signal
Encrypted` differs from `Free Signal Normal` only in the whitening constant used
as its marker.

The branch-B frame carries a frame CRC-16. The `Normal` / `Longpath` connect
frame of §3 has no frame CRC. Both statements hold; they describe different
frames.

The PACTOR-1 QRT packet is separate from a connect. Its data field is `0x55`
followed by the byte-reversed callsign, status bit 7 and the ordinary packet
CRC. Five recorded QRTs from VE3KPG and WS8EOC have status 0x83.

### Branch B's on-air framing  [P+S: 8 recordings, 3 bands, 2 months]

Eleven bytes, 88 symbols at 100 Bd, 0.88 s, one rate throughout, 200 Hz shift,
keyed on the connect raster, polarity alternating burst to burst. The 200-Bd
secondary slot is never used, so branch B shares none of the dual-rate FSK
timing of the `Normal` / `Longpath` connect.

| frame | rate | length | sync | address | CRC |
|---|---|---|---|---|---|
| `Normal` / `Longpath` | 100 Bd then 200 Bd | 0.96 s | `0x55` | ASCII | none |
| `Robust` / `Free Signal` | 100 Bd throughout | 0.88 s | none, three gates | 6-bit packed | CRC-16/X-25 |

The retained Free Signal sample contains six bursts of 0.895–0.898 s, with
199.6 Hz shift. Seven robust-call recordings span three bands and seven
destinations. Bursts run 0.863–0.915 s on a 1.25 s raster. The decoded address
is the destination, not the caller. A single CRC-valid burst does not establish
a callsign or a working service.

<a id="what-scs-calls-these-frames"></a>

### Frame names

Robust Connect and Free Signal share a frame family. Their whitening masks
distinguish the frame kind. A Free Signal advertises availability; it is
separate from [RUP beacon reception](../../pactor-unproto.md). No automatic
reply or connection follows passive reception.

For connected P3, the robust answer precedes the P2 opening and callsign
bridge. Both `--after-robust p2` and `p3` require peer entry 6 before P3 SL1.
An FSK answer alone is not admission. P4 uses `p4-robust`, normally 6,9,8;
conflicting bridge options are refused before devices open. Ordinary-call
fallback retains P4 entry. The current admission and P4 defaults are **not yet
flown** as of December 5, 2026. Earlier robust P3 mail does not establish P4
mail. See [operating limits](../../pactor-robust.md).

A peer can hold setup without admitting a data generation. Local stop does
not prove peer close. Retain unconfirmed bytes and wait at least three minutes
before recalling the same peer after an unclosed attempt.

## 5. Frame constructions and the classification each produces

Each of these frames recovers the intended callsign:

| construction | code | classification |
|---|---|---|
| ordinary `Normal` connect | 1 | Normal |
| ordinary, address image byte 1 complemented | 5 | Longpath |
| ordinary, whole frame complemented | 2 | Normal |
| complemented, image byte 1 flipped back | 6 | Longpath |
| 6-bit-packed `DL6MAA`, CRC-16, fold inverted | 9 | Robust |
| …complemented | 10 | Robust |
| …`^0x55` / `^0xAA` | 11 / 12 | Free Signal Normal |
| …`^0x0F` / `^0xF0` | 13 / 14 | Free Signal Encrypted |

## 6. Which bytes of the address image are load-bearing

The 9-byte address image is `T = [0x55] + ASCII callsign + 0x0F fill`. Setting
each image byte `T[0..8]` to all 256 values, for each callsign length, gives:

| callsign | `T[1]` | `T[2..6]` | `T[7]` | `T[8]` |
|---|---|---|---|---|
| `W1AW` (4) | 254×0, 1×code1, 1×code5 | one accepted value each | 256×code1 | 256×code1 |
| `K7ABC` (5) | 254×0, 1×code1, 1×code5 | one accepted value each | 256×code1 | 256×code1 |
| `N0CAL` (5) | 254×0, 1×code1, 1×code5 | one accepted value each | 256×code1 | 256×code1 |
| `DL6MAA` (6) | 254×0, 1×code1, 1×code5 | one accepted value each | 209×0, 47×code1 (terminator) | 256×code1 |

- **The only image byte that can produce a non-`Normal` code is `T[1]`**, the
  first callsign character, and only at its single complement value. Byte
  position 1 is never a pad byte.
- **Trailing pad bytes are inert.** `T[8]` is unconditionally free for every
  callsign length: all 256 values give the identical `Normal` report with the
  identical callsign. For callsigns of ≤5 characters, `T[7]` is free too.
- For a 6-character callsign `T[7]` is the terminator and is load-bearing, but
  even so it can only produce code 0 or code 1 — never a non-`Normal` kind.
- The bytes strictly *between* the last character and index 6 are **not** free:
  branch A's comparison loop covers `primary[1..6]` and rejects the frame if a
  non-`0x0F` byte follows the terminator inside that window. The free region is
  `T[max(len+2, 7) .. 8]`, i.e. 1 byte for a 6-character call, 2 bytes for ≤5.

**Consequence for using the connect as a capability channel.** Writing the
trailing pad bytes cannot make a ordinary peer classify a connect as `Longpath` or
`Robust`, because the kind is decided by (a) the address/redundancy complement
relationship at index 0, (b) global waveform polarity, and (c) which of six
whitening masks makes a *different frame's* CRC-16 close. None of those is
reachable from a pad byte. Equally, there is no spare code point to borrow: the
kind is a decode classification, not an advertised capability, and its two free
values (3,4 and 7,8) are arithmetically unreachable rather than reserved.

One residual coupling: branch B reads slot bytes 6..10, which for a 9-byte
address image includes `T[7]`, `T[8]` and stale ring bytes. A pad-byte value can
in principle make branch B's complement gates *and* its CRC-16 close by accident;
the probability is bounded by 6 masks × 2⁻¹⁶ ≈ 1e-4 per frame. No value of any
single image byte produces one.
