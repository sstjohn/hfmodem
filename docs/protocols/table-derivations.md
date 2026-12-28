<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Constant-table generation and verification

The receiver tables use deterministic generators, closed-form expressions and
measured waveform constants. This guide describes their definitions and checks.
Comparisons cover the active receiver range; incomplete measurements are marked.

Citations use two roots:

- `gen` = the generator: `hfmodem/kestrel/rx/tablegen.py` (VARA HF / kestrel) and
  `hfmodem/shrike/tablegen.py` (PACTOR / shrike).
- `gate` = `hfmodem/tests/gates/test_tablegen.py`, which regenerates each table
  and checks it over the active receiver range.

Strength is marked per fact:

- **[computed]** — regenerated from a published algorithm, byte-identical.
- **[closed form]** — a formula, no algorithm state, byte-identical.
- **[exact floating point]** — specifies the required floating-point arithmetic.
- **[reduced]** — the active cell-selection rule reduces to a documented set of
  pilot positions, with the count asserted.
- **[designed]** — a filter of our own, computed at the point of use from a
  published waveform parameter. There is no byte claim because there are no
  bytes: nothing ships, and what the receiver runs is the design.

---

## 1. Computed from a published algorithm — the VB6 `Rnd` stream

The whiteners and all four interleavers are draws from one generator: the
documented VB6 `Rnd` generator. It is a 24-bit linear congruential
generator,

```
s  <-  (s * 0x43FD43FD + 0xC39EC3)  mod  2^24        (full period)
Rnd =  Single(s / 2^24)                              -- IEEE binary32
draw = Int(Rnd * n)                                  -- 0 .. n-1
```

The subtlety is the last line, and getting it wrong is invisible until it
desynchronises a table. `Rnd * n` is a **binary32** multiply. `s / 2^24` is exact
(a power-of-two divide of a 24-bit integer), but the product rounds to 24
significant bits, round-half-to-even, before `Int` floors it. Truncating the
exact product instead — the tempting `(s * n) >> 24` — disagrees with the runtime
about once per 100,000 draws, and each disagreement shifts every later value in
that column, desynchronising 9 of the interleaver columns. `gen`'s `draw()`
does the binary32 multiply in exact integers. **[computed]**

- **Witness.** Turbo column 7, `n = 2104`, `s = 5613669`: shift-and-truncate
  gives 703, the binary32 multiply gives 704. `gate` pins both numbers.
- **The whiteners** (`gen.whitener`): one additive pre-FEC PN sequence, `bit =
  s >> 23`, seed 29318. One sequence whitens every record at every bandwidth,
  each over its own information bits; `gen` generates the longest of them and
  `gate` matches it byte-for-byte.
- **The four interleavers** (`gen.interleaver`): each record is a rejection-sampled
  permutation whose stage-2 (turbo) draw stream *continues* from the state stage 1
  ends on, no gap. Each bandwidth uses the permutation length for its record.
  The generator reproduces the active entries at both stages.


**The interleaver seeds follow one unbroken stream**, with 36-to-419 draws
between records. Record 3's interleaver ends at state 1746102; continuing
that same stream yields the record-3 base tables — 395 allocation draws followed by
24 class draws, 419 in all — and lands exactly on state **15597635**, which is
record 4's stage-1 seed. `gen.map2_col3` raises if the stream does not close on that
number. The seed chain is continuous over the active records.

---

## 2. Derived in closed form

No algorithm state — each is a formula in an index, byte-identical under `gate`.

- **`alloc_col3`** (`gen.alloc_col3`): per-column bin-allocation offset
  `9 + (state >> 20)`, the 395 draws taken from the record-3→4 gap above. **[closed form]**
- **`map2_col3`** (`gen.map2_col3`): the reference-cell class at each of the 24 pilot
  columns, `Int(Rnd * 8)` stored as `2 * class`, the 24 draws that follow the 395 and
  close on record 4's seed. **[closed form]**
- **`map1_col3`** (`gen.map1_col3`): a 1 at each pilot column, 0 elsewhere. The pilot
  columns are `(279k + 263) // 17` for `k = 0..23` — 24 pilots Bresenham-spaced over
  the 395 columns. No PRNG. **[closed form]**
- **`gray_map`** (`gen.gray_map(bpc)`): a 2-D reflected Gray map,
  `4·gray(i>>2) + (gray(i&3) XOR 3·(gray(i>>2)&1))`, for 2, 3 and 4 bits per cell. The plain 1-D Gray code `i ^ (i>>1)` does **not** match — it gives
  `[…,6,7,5,4]` where the table has `[…,7,6,4,5]`; the row-parity reflection is
  what reproduces it. **[closed form]**
- **`hdr_raster_src`** (PACTOR header, `shrike gen.hdr_raster_src`): the source
  symbol index for each of the 288 header cells is `52 + 563·(3 - i%4) + i//4` — four
  interleaved columns 563 apart, a 4-deep block interleave written as an affine map.
  **[closed form]**

### 2a. The constellations — exact floating-point definitions

The OFDM levels key four constellations, shared by every bandwidth
(`gen.constellation(pos)`): QPSK and 8-PSK on the unit circle, a 16-QAM square and
a 32-QAM cross. **[exact floating point]**

Byte-exact generation specifies both the geometry and floating-point arithmetic. Two constants carry the near-quadrant PSK residues onto exact float32 values: the 15-significant-digit `Pi` literal (`3.14159265358979`, seven
ulp short of the true double), and the 66-bit constant the x87 `FSIN`/`FCOS` reduce
their argument against (0xC90FDAA22168C234C, taken as a fraction). Compute the PSK
phases against the true `math.pi` and the low bits differ. `gate` holds all 60
points byte-for-byte as float32 pairs.

All 32 pos-4 labels are observed in recordings. The BW2300 L16 frame at sample
3044455 in the 2026-09-26 counter65536 recording contains 183–232 data cells per
label, with a clean CRC, byte-exact delivered payload and no re-encoded bit
errors. Measured interior cells agree with their labelled points within
0.000430; see [the waveform evidence](vara/evidence/TABLE-bw2300-const.md#evidence-in-order-found).
`mx = 2` column folds onto the `|Q| = 5u` arm with the two rows in opposite order.

---

## 3. The PACTOR acquisition markers — signed Hadamard-32 rows

The 16 P2 acquisition marker words (`shrike gen.marker_codes`) are length-16 QPSK
words whose 32 bipolar chips are signed rows of a 32×32 Sylvester-Hadamard matrix
under one fixed column permutation (`_PTS`, the labeling points in F2^5). They are
**real-orthogonal**: the 16×16 Gram matrix is `32·I + i·K` with `K` integer
antisymmetric, so the real parts are exactly orthogonal — what a differential
correlator needs. Their XOR-span is the Reed–Muller code RM(1,5) up to a coordinate
permutation. The P3 `pre800` acquisition preamble is the same 32 words with the two
band halves swapped and scaled to ±800 taps. **[closed form / exact floating point]** —
`gate` checks the codes and `pre800` byte-for-byte and re-derives the `32·I` Gram.

Measure the correlation over the full length-16 word (or the 32-chip real vector),
where the orthogonality is exact; over the length-8 half-word it is not visible.

---

## 4. Reduced to a documented constant — pilot positions

The BW500 L4 receiver skips 36 pilot `(column, sub-band)` pairs.
32 pilots serve one sub-band; columns 177 and 323 serve both. 392 columns × 2
sub-bands − 36 = 748 coded cells. `gen.tone_pilots("bw500", 3)` gives the 36
pairs; `gate` holds them to the recorded cell map and the receiver skips exactly
those. The same pilot positions serve both bandwidths. **[reduced]**

---

## 5. Phase reference — `grid480`

`grid480` is the per-cell differential-phase de-rotation reference,
`exp(j·2π·k/128)` at each cell the receiver fetches. **[computed]**

The receiver fetches **939** cells — 470 columns per sub-band, with headroom
for the blind `c0` scan. The table specifies **786** cells: the 393 consecutive
columns per sub-band that one alignment consults. They are rows 0 and 1 of the
de-rotation grid ([01](vara/01-physical-layer.md)): column `c` of row `b` is draw
`1 + 411·b + c` of `Int(Rnd·129)` from the whitener's seed, 29318, modulo 128. A
BW500 SHORT burst emits only its data body. Five unrelated payloads agree with all
786 values across **714 recorded frames**.

The remaining **153** entries are unspecified and left zero. Short bursts do
not emit those columns, and one alignment does not read them. The recordings
therefore do not verify those entries. `gate` checks that all 786 specified
entries lie on the lattice and within the 939-cell range.

### 5a. BW2300's three sub-base bin tables

The three speed levels below the BW2300 base level — hosts `BITRATE (3)`, `(2)`
and `(1)`, 82 / 41 / 24 bps — place one lit bin per OFDM symbol, at
`((base + stride·gray − first_bin) mod span) + first_bin`.
Each `base` table has one number per emission column: 228, 228 and 124.
The following checks compare these constants against recorded on-air frames.

**Record 2.** Three recorded overs agree on every column they share:
**228/228 and 208/208 twice**. The table matches all three overs bin-for-bin,
228 of 228 columns. Two overs are the 37-byte tails of 126-byte transfers
recorded on 2026-08-14, with different plaintext in each direction; the third
is a link-setup over from an unrelated 2026-07 recording, checked separately.
There are 24 reference columns and 204 data columns.

Record 3's bin tables occupy the 419 `Rnd` draws between its interleaver
permutations and record 4's seed: 395 allocations + 24 reference classes (§1).
Record 2's gap contains 252 draws and ends at record 3's seed: one for each of its
228 columns, then 24 reference classes.

`tablegen.index_draws` generates all three tables from those gaps: column `i`
takes `first_bin + (p + 2·Int(Rnd*(span/2 + 1))) mod span`, `p` = 1 on even
columns and 0 on odd. It matches the recorded tables in every column. The plain
`first_bin + Int(Rnd*span)` does not.

**Training symbols, 2026-09-02.** Record 2 has 6 training symbols in the same
6144-sample span that the base level fills with 12. Its training allocation
reads the base table from index 1, with no separate allocation constants;
kestrel transmits and receives this level
(see [Record 2 preamble](vara/01-physical-layer.md)).
The count is the record's own field: 2 / 4 / 6 / 12 at records 0 / 1 / 2 / 3,
so the two lower records have 4096-sample preambles.

**Records 1 and 0, 2026-09-04 recordings.** Both use `bpc` 3 at stride 2.
An allocation reaches only 16 bins of record 0's 64 and 16 of record 1's 32.
For each column, one over is consistent with `2**bpc` base bins; the sets
across different recorded payloads share exactly one base bin. In contrast,
record 2 has 16 values at stride 2 on 32 bins, spanning a whole parity of its
comb: its three recorded frames leave **0 of 228 columns unique** under this
payload-independent check.

- The 24 reference columns agree in **11 of 11 overs** at each lower record.
  The next-best agreement is 6 at record 1 and 8 at record 0, with a median of 3.
  Record 1's 24 reference positions equal record 2's, position for position:
  `(104k+93)//11`. Record 0's are `(41k+33)//8` over its 124 columns.
- Each record frames `[payload][1 ARQ control byte][CRC-16/GENIBUS]`.
  Across 256 payload starts × 256 control bytes, the matching counter-payload
  frame agrees on **204 of 204** and **100 of 100** data columns, respectively,
  against medians of 58 and 33. Nine record-1 frames and ten record-0 frames
  agree with the same table column for column.
- At the matching alignment, each over agrees on **228 of 228** and
  **124 of 124** columns, respectively; other alignments score at chance.
  The reference columns agree **24 of 24**, independently of the payload.
  **14 of 15** record-1 overs and **49 of 51** record-0 overs decode with a clean
  CRC. A second recording from the same night, not used for the table
  measurement, independently gives the same layout: **7 of 8** and **50 of 53**
  overs score fully, respectively, with **24 of 24** reference columns matching.
- `tablegen.index_draws` matches both tables in every column, as at record 2.

---

## 6. Signal-processing kernels

The PACTOR symbol pulse and acquisition filters are generated at the point of
use.

- **The PACTOR symbol pulse** — `shrike gen.symbol_pulse`, a **root-raised cosine
  at 100 Bd, 8 samples per symbol, 31 taps, normalised to unit sum**. It is both
  ends of the chain: `shrike/modem.py` shapes with it, `shrike/rx.py` and
  `shrike/p2rx.py` match against it, and `resample_poly` carries it from 8
  samples per symbol to whatever the working rate is. Odd tap count so the group
  delay is the integer 15. **[designed]**

  **The roll-off is SCS's, not a fit of ours.** `[SCS-P4]` §11.8 prints the
  symbol filter for the PACTOR-2-derived speed level — 32 coefficients, 8 per
  symbol, normalised to unit coefficient sum — and calls it "very similar to the
  RRC pulse, but optimized concerning spectral side lobes and orthogonality". A
  true RRC at roll-off **2/3** tracks that published pulse to **3.3e-3** peak.
  The same fit run against §10.1's 129-tap 1800 Bd filter returns **0.330**
  against a printed roll-off of **0.33**, which is what says the fit is reading
  the pulse and not itself. So the design is: the shape SCS documents, computed
  from the closed form rather than transcribed.

  **And the air agrees with the spec.** Swept across roll-off against the six
  packet headers of a real PACTOR-III session (`occ15.wav`), the constant-header
  fit peaks exactly at 2/3 — **0.8510** worst and 0.8759 mean, falling away on
  both sides and down to 0.8412 by 0.4.

  It also decided against a better pulse. Truncating an RRC to 31 taps costs it
  the Nyquist property it was chosen for, and minimising out-of-band energy under
  exact orthogonality — §11.8's own two criteria — yields a pulse with a third
  less stopband energy and orthogonality at 1e-17. That pulse reads the same real
  session at **0.8481**. Better in theory, measurably worse on what SCS
  transmitters actually put on the band, so it is not what ships.

  `gate` checks 31 taps, symmetry, unit sum, and half
  amplitude at the 50 Hz Nyquist frequency (the RRC's defining property, at any
  roll-off), and a matched pair whose residual ISI at the symbol instants is
  under 1.3e-2.

- **The P2 acquisition front end** — `shrike gen.acq_lowpass` and
  `gen.acq_window`, both **[designed]**, and four configuration numbers that are
  now module constants in `shrike/p2rx.py` rather than keys in a file.

  - **The window is not the pulse.** The 32-point transform runs at 800 Hz, which
    is `symbol_pulse`'s own 8 samples per symbol, and that coincidence makes
    reuse the plausible wrong answer. It is wrong: the window is a **root-raised
    cosine at unit roll-off on 27 taps**, laid at indices 0..26 of the ring with
    its peak at 13. At β = 1 the RRC numerator collapses to `4t·cos(2πt)`, whose
    zeros are exact and land three quarters and five quarters of a symbol out —
    samples 6 and 10 either side of the peak, which is the signature that tells
    this kernel from the symbol pulse's, whose crossings sit near 7.5 and 11.5.

    The distinction is expensive and quiet. Reusing the symbol pulse here still
    recovers an off-air marker at 0.997
    while costing the P2 receive path its whole single-copy margin (decode holds
    to σ 0.60 with the right window and fails at σ 0 with the wrong one) and
    stopping burst copies summing at any noise level at all. A correlation score
    does not report that; `gate` pins the shape.

    Against `PACTOR-II_FEC.wav`, `tests/shrike/test_p2rx.py` recovers all three of
    an independent decoder's frame markers at their times and codeword indices,
    and a Hann of the same support finds **no marker at all**. The interior
    zeros are the β = 1 zeros at ±6 samples from the peak.
  - **The low-pass** carries the 9600 Hz input down by 12 to the 800 Hz analysis
    rate: `firwin(96, 400 Hz, Kaiser β = 6.5)`. Cutoff at the output Nyquist,
    β = 6.5 for about a 68 dB stopband by Kaiser's rule; the design puts the
    first band that folds into the retained one — 800 Hz up — **76 dB** down,
    and `gate` asserts 70.
  - `ACQ_FS = 9600`, `ACQ_DECIM = 12`, `ACQ_LO_HZ = 1500`, `FRAMES_PER_SYMBOL = 8`:
    the input rate, decimation factor, baseband mixing frequency, and
    differential span (8 frames = one symbol at 100 Bd against the 800 Hz frame
    rate). The transform size is the length of the window.

---

## 7. Corrections owed back to the published record

The published recurrence below needs a corrected boundary condition.

- **SCS's PACTOR interleaver recurrence.** SCS's published pseudocode reads
  `S=1; P=0; OUT[i]=P; P+=M; if P > PACKET_SIZE then P=S; S+=1`. Read literally,
  `P > PACKET_SIZE` emits index `N` and is **never a bijection**: across the 18,804
  `(N, M)` pairs the recurrence is defined over, exhaustively tested, only
  `P >= PACKET_SIZE` yields a permutation for every table. The generator uses the
  `>=` branch (`shrike gen._walk`); the published `>` is a typo that produces an
  out-of-range index wherever the two readings differ.

---

## 8. PACTOR-III interleaver recurrence

`shrike gen.INTERLEAVERS` defines eight permutations from SCS's published
recurrence: five single walks and three two-dimensional walk products.
They are generated at the point of use. Optional reference-vector checks run
when the development corpus is available.

The full-frame interleaver geometry remains unresolved
(`shrike/unknowns.py`, `U3_INTERLEAVER`). The per-speed-level data frames do not
consult these full-frame tables.

---

### Summary

Generated tables are built at the point of use:

| Constant | Definition | Held by |
|---|---|---|
| Whitener | Computed — VB6 `Rnd`, `bit=s>>23` | byte-identical over the longest information block |
| Interleavers | Computed — VB6 `Rnd` permutation stream | byte-identical over every record's permutation |
| `alloc_col3`, `map2_col3` | Closed form — draws from the record-3→4 gap | byte-identical; closes on seed 15597635 |
| `map1_col3`, `gray_map`, `hdr_raster_src` | Closed form — index formulae | byte-identical |
| `constellation` | Exact floating point — VB6 `Pi` + x87 reduction | byte-identical. All 32 pos-4 labels are observed in recordings. |
| Acquisition markers, `pre800` | Signed Hadamard-32 rows, RM(1,5) span | byte-identical; `32·I` real Gram |
| Pilot positions | Reduced — 36 pilots | matches the recorded cell map; count 36 |
| `grid480` | Computed — `Int(Rnd·129)` from seed 29318 | 786/939 on the 128-lattice; 153 unspecified |
| `symbol_pulse` | Designed — RRC at `[SCS-P4]` §11.8's roll-off, 31 taps; real-air sweep peaks there | does not ship; `gate` holds the shape and the Nyquist ISI |
| `acq_window` | Designed — RRC at unit roll-off, 27 taps, peak at 13 of 32 | does not ship; 3/3 real markers at 0.997–0.998, Hann finds none |
| `acq_lowpass` | Designed — `firwin(96, 400 Hz, Kaiser β 6.5)` | does not ship; first image band 76 dB down |
| Eight P3 interleavers | Computed — SCS's published recurrence | byte-identical against the archived bytes |


## PACTOR-4 C2 and higher normal-long geometry

Runtime C2 arrays below 4140 entries use an integer square-root column walk plus
compact, hash-pinned index swaps; SL6–10 load generated tables, packaged in wheels or cached. Twelve of the
thirteen runtime sizes come from seeded constructor sessions; the 1160-entry table
is the walk with two position cycles. The replay swaps reproduce the exact target and do not claim to
be its original swap trace. The package retains an offline constructor and verifier,
with pinned controls; see
[C2 derivation](pactor/pactor4-c2-derivation.md).

The 4968-symbol direct-gather order is the existing 24-by-207 walk product.
SL6–8 point labels invert Gray coding on PSK phase. SL9 and SL10 use quadrant
geometry, with raw signed 16-bit coordinates at scale 4096. SL10's uniform
three-decimal coordinate rounding remains a provisional compatibility rule. Complete
coordinate and symbol hashes pin label order, axes, dtype, rounding and scaling.
None of these geometric generators run the stochastic construction during
modem startup.

| Shipped binary | Category | How known |
|---|---|---|
| `c2-280.swaps.z` | Replay swaps | Exact match with the seeded constructor; offline proof command retained; resource and canonical hashes pinned |
| `c2-348.swaps.z` | Replay swaps | Exact match with the seeded constructor; offline proof command retained; resource and canonical hashes pinned |
| `c2-352.swaps.z` | Replay swaps | Exact match with the seeded constructor; offline proof command retained; resource and canonical hashes pinned |
| `c2-704.swaps.z` | Replay swaps | Exact match with the seeded constructor; offline proof command retained; resource and canonical hashes pinned |
| `c2-1056.swaps.z` | Replay swaps | Exact match with the seeded constructor; offline proof command retained; resource and canonical hashes pinned |
| `c2-1160.swaps.z` | Replay swaps | Same table as the walk with two position cycles, which the runtime builds; resource and canonical hashes pinned |
| `c2-1408.swaps.z` | Replay swaps | Exact match with the seeded constructor; offline proof command retained; resource and canonical hashes pinned |
| `c2-1656.swaps.z` | Replay swaps | Exact match with the seeded constructor; offline proof command retained; resource and canonical hashes pinned |
| `c2-4140.swaps.z` | Replay swaps | Exact match with the seeded constructor; offline proof command retained; resource and canonical hashes pinned |
| `c2-8280.swaps.z` | Replay swaps | Exact match with the seeded constructor; offline proof command retained; resource and canonical hashes pinned |
| `c2-12420.swaps.z` | Replay swaps | Exact match with the seeded constructor; offline proof command retained; resource and canonical hashes pinned |
| `c2-16560.swaps.z` | Replay swaps | Exact match with the seeded constructor; offline proof command retained; resource and canonical hashes pinned |
| `c2-20700.swaps.z` | Replay swaps | Exact match with the seeded constructor; offline proof command retained; resource and canonical hashes pinned |
| `c2-4140.table.z` | Generated | Built by `build-native.sh` or the wheel build from the bundled constructor, never checked in; recipe identity and canonical hash validated on every load |
| `c2-8280.table.z` | Generated | Built by `build-native.sh` or the wheel build from the bundled constructor, never checked in; recipe identity and canonical hash validated on every load |
| `c2-12420.table.z` | Generated | Built by `build-native.sh` or the wheel build from the bundled constructor, never checked in; recipe identity and canonical hash validated on every load |
| `c2-16560.table.z` | Generated | Built by `build-native.sh` or the wheel build from the bundled constructor, never checked in; recipe identity and canonical hash validated on every load |
| `c2-20700.table.z` | Generated | Built by `build-native.sh` or the wheel build from the bundled constructor, never checked in; recipe identity and canonical hash validated on every load |
| `beetles.flac` | Measured | FreeDV recording used to derive the text channel’s parity checks |
| `cactus.flac` | Measured | FreeDV recording used to derive the text channel’s parity checks |
| `gerald.flac` | Measured | FreeDV recording used to derive the text channel’s parity checks |
| `marmots.flac` | Measured | FreeDV recording used to derive the text channel’s parity checks |
| `pelican.flac` | Measured | FreeDV recording used to derive the text channel’s parity checks |
| `walking.flac` | Measured | FreeDV recording used to derive the text channel’s parity checks |
| `pilot-1200.flac` | Measured | Data2G transmitter recording from which the build measures 1200 Hz pilots |
| `set-a.flac` | Measured | Data2G transmitter recording from which the build measures 2400 Hz pilots and a point set |
| `set-b.flac` | Measured | Data2G transmitter recording from which the build measures 2400 Hz pilots and a point set |
| `set-c.flac` | Measured | Data2G transmitter recording from which the build measures 2400 Hz pilots and a point set |
| `set-d.flac` | Measured | Data2G transmitter recording from which the build measures 2400 Hz pilots and a point set |
| `set-e.flac` | Measured | Data2G transmitter recording from which the build measures 2400 Hz pilots and a point set |
| `set-d-500.flac` | Measured | Data2G transmitter recording from which the build measures 500 Hz pilots |
| `set-e-500.flac` | Measured | Data2G transmitter recording from which the build measures 500 Hz pilots |
| `frame-01.flac` | Measured | Mercury MFSK transmitter recording of one complete frame at 4 kHz, used to build `osprey/T1.json` |
| `frame-02.flac` | Measured | Mercury MFSK transmitter recording of one complete frame at 4 kHz, used to build `osprey/T1.json` |
| `frame-03.flac` | Measured | Mercury MFSK transmitter recording of one complete frame at 4 kHz, used to build `osprey/T1.json` |
| `frame-04.flac` | Measured | Mercury MFSK transmitter recording of one complete frame at 4 kHz, used to build `osprey/T1.json` |
| `frame-05.flac` | Measured | Mercury MFSK transmitter recording of one complete frame at 4 kHz, used to build `osprey/T1.json` |
| `frame-06.flac` | Measured | Mercury MFSK transmitter recording of one complete frame at 4 kHz, used to build `osprey/T1.json` |
| `frame-07.flac` | Measured | Mercury MFSK transmitter recording of one complete frame at 4 kHz, used to build `osprey/T1.json` |
| `frame-08.flac` | Measured | Mercury MFSK transmitter recording of one complete frame at 4 kHz, used to build `osprey/T1.json` |
| `frame-09.flac` | Measured | Mercury MFSK transmitter recording of one complete frame at 4 kHz, used to build `osprey/T1.json` |
| `frame-10.flac` | Measured | Mercury MFSK transmitter recording of one complete frame at 4 kHz, used to build `osprey/T1.json` |
| `frame-11.flac` | Measured | Mercury MFSK transmitter recording of one complete frame at 4 kHz, used to build `osprey/T1.json` |
| `frame-12.flac` | Measured | Mercury MFSK transmitter recording of one complete frame at 4 kHz, used to build `osprey/T1.json` |
| `frame-13.flac` | Measured | Mercury MFSK transmitter recording of one complete frame at 4 kHz, used to build `osprey/T1.json` |
| `frame-14.flac` | Measured | Mercury MFSK transmitter recording of one complete frame at 4 kHz, used to build `osprey/T1.json` |
| `frame-15.flac` | Measured | Mercury MFSK transmitter recording of one complete frame at 4 kHz, used to build `osprey/T1.json` |
| `frame-16.flac` | Measured | Mercury MFSK transmitter recording of one complete frame at 4 kHz, used to build `osprey/T1.json` |
| `frame-17.flac` | Measured | Mercury MFSK transmitter recording of one complete frame at 4 kHz, used to build `osprey/T1.json` |
| `frame-18.flac` | Measured | Mercury MFSK transmitter recording of one complete frame at 4 kHz, used to build `osprey/T1.json` |
| `tables.json` | Generated | The Ion HF tables, written by `native/c2_tables.py --ion` when the package is built |
