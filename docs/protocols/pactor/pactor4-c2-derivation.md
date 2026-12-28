<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# PACTOR-4 C2 permutations: runtime representation and offline derivation

The runtime needs **13** distinct C2 permutation sizes:
280, 348, 352, 704, 1056, 1160, 1408, 1656, 4140, 8280, 12420, 16560, 20700.
Twelve come from a seeded recipe. **1160 is the column walk with
[two position cycles](#the-1160-entry-table).** The 2484 table comes from
the same session as 1656. It serves the isolated, unpublished
308-input codec (`p4half`), never the speed ladder or live receiver.

The permutation is a **direct gather order**:
`component2_input[j] = systematic[permutation[j]]`. Inverting the permutation
changes the coding operation. Canonical hashes encode every entry as unsigned
16-bit little-endian, in that direct order, with no header.

## Fast runtime representation

Released wheels carry the SL6–10 permutations as
`shrike/assets/c2-<size>.table.z`: the wheel build runs the bundled constructor
and fails if a table is missing or does not validate. An installed wheel needs
no compiler, generation or cache.

`hfmodem.shrike.p4c2.permutation(size)` reads the packaged table first, then a
cache under `~/.cache/hfmodem/c2` (override: `HFMODEM_C2_CACHE`); it never
constructs during a link. Each table records the constructor source digest and
ordered recipe. Validation checks exact proposal counts, length, bijection and
the canonical digest. A packaged table that is missing or damaged is reported by
`python -m hfmodem.core.native_capabilities`, and the cache is used instead.

In a source checkout, `packages/hfmodem/build-native.sh` generates the packaged
tables. They are ignored by Git. An install from the source distribution
generates them too; without a C compiler it still installs, limited to SL5.
There, or in a checkout without the native build, the console builds any missing
table before it takes the rig or starts the station service. To fill the cache
offline:

```sh
python -m hfmodem.shrike.p4c2generated
python -m hfmodem.shrike.p4c2generated --check
```

Both commands default to SL6–10 sizes 4140, 8280, 12420, 16560 and 20700.
`--check` prints, per size, whether a table is available, never constructs, and exits nonzero
if any is missing or invalid. Cold generation requires `cc` (or `CC`).
Existing cache entries are reused;
`--overwrite` is required to regenerate them. A corrupt entry fails closed.
No generated permutation is checked in; `--package DIR` writes the wheel's five. `p4half` uses the same mechanism for
2484, with both seed-99 calls, and is deliberately unreachable by negotiation.
Its billions of proposals run only when 2484 is named explicitly.

For focused regeneration tests, first set `HFMODEM_C2_CACHE` to a fresh
non-repository directory and run `python -m hfmodem.shrike.p4c2generated`
(name 2484 explicitly as well for all six codecs). Use that same environment for
`test_p4_higher_profiles_1215.py`. Pytest's hermetic guard intentionally refuses
compiler/native subprocesses; it checks the completed cache's constructor
identity, stage counts, digests and bijections instead. Generation itself runs
as the separate offline command above. Never commit that cache.

Lower sizes still build a deterministic column walk and apply position swaps,
or for 1160 its two cycles.
The thirteen **legacy** correction lists remain available as references,
packed, compressed and hash-pinned resources. Those for 1160 and SL6–10 are in the
repository and source distribution, not in wheels. Some large permutations need
nearly N swaps, so “compact” refers to the representation, not a claim that
every permutation differs at only a few positions. For `w = isqrt(N)`, the walk
is the concatenation of `range(r,N,w)` for `r=0,…,w−1`. Thus each value 0…N−1
appears exactly once. A correction swap exchanges two positions, preserving
bijection. The complete canonical digest is checked against `TABLE_SHA256`.

A permutation relative to the walk can be decomposed into cycles; each cycle of
length k needs k−1 transpositions. These compact correction swaps describe the
final permutation. **They are not the constructor's accepted swaps.** Packaged or cached higher profiles need no
compiler; lower profiles retain their compiler-free reconstruction.

## The 1160-entry table

Write 0…1159 in rows of 34 and read the columns top to bottom: the first four
columns hold 35 entries, the others 34. Then move the entries at 24 positions
in two cycles. The entry at each listed position goes to the next one listed,
and the last goes to the first.

```text
0 1126 1058 1093 1123 1059 1089 1125 1158 1124 1 2
1054 1127 1057 1122 1055 1092 1156 1088 1159 1090 1091 1056
```

| Check | Value |
|---|---|
| Entries 0–7 | 68, 1120, 34, 102, 136, 170, 204, 238 |
| Entries 1152–1159 | 917, 951, 985, 1019, 32, 1087, 1154, 1051 |
| SHA-256, unsigned 16-bit little-endian | `ab46bf3a863a8831fa5ad56ab8d57ea3b415af38139e8b3dccd1cb2355a8e621` |
| SHA-256, unsigned 16-bit big-endian | `ef70548501a6bdb6adaeaa7886c72dc13872f4e91886d61000b2ec12b1fb639b` |

## Public runtime inputs

[The runtime constructor](../../../packages/hfmodem/hfmodem/shrike/p4c2.py)
contains both the compressed-resource hashes and canonical permutation hashes.
The legacy resources below can reproduce the same permutations independently.
The runtime does not read those for 1160 and the higher profiles. Inflate with zlib; read each
4-byte record as two
unsigned little-endian 16-bit **position indices**; apply records in order to
the base walk. Check indices, record count, bijection and canonical digest.
The input bits are then gathered directly, never through the inverse table.

| N | Correction swaps | Resource | Canonical u16-LE SHA-256 |
|---|---|---|---|
| 280 | 6 | [c2-280.swaps.z](../../../packages/hfmodem/hfmodem/shrike/assets/c2-280.swaps.z) | `8b24b531066d9e020b423c3a05b22304bce162470d40dd4b5600480232a53e3a` |
| 348 | 12 | [c2-348.swaps.z](../../../packages/hfmodem/hfmodem/shrike/assets/c2-348.swaps.z) | `c5e38726a9247ae94b619c0c64762d706e62314f8ff9582aa9440e8a915c8b0c` |
| 352 | 4 | [c2-352.swaps.z](../../../packages/hfmodem/hfmodem/shrike/assets/c2-352.swaps.z) | `a96675e46a0e83610c759bf188b1a1829f5ad1bea64c58b79eb7e599624ed0cb` |
| 704 | 14 | [c2-704.swaps.z](../../../packages/hfmodem/hfmodem/shrike/assets/c2-704.swaps.z) | `70aa4076ce903714266abf094d987226d5ffe8496eb22d467e04c567081cf323` |
| 1056 | 86 | [c2-1056.swaps.z](../../../packages/hfmodem/hfmodem/shrike/assets/c2-1056.swaps.z) | `17c2726165e352e9e7e9547d99ce85a05520dd9e8805b61482883c3857eba1b3` |
| 1160 | 22 | [c2-1160.swaps.z](../../../packages/hfmodem/hfmodem/shrike/assets/c2-1160.swaps.z) | `ab46bf3a863a8831fa5ad56ab8d57ea3b415af38139e8b3dccd1cb2355a8e621` |
| 1408 | 62 | [c2-1408.swaps.z](../../../packages/hfmodem/hfmodem/shrike/assets/c2-1408.swaps.z) | `ae62d0c442d7a252418c4a27f1d2c72c4db5901f80e03859155c76b25c078481` |
| 1656 | 158 | [c2-1656.swaps.z](../../../packages/hfmodem/hfmodem/shrike/assets/c2-1656.swaps.z) | `8b6afde2f0b64cef83d314b44a927f4b7a1592237d25c3fb96af6c038585f132` |
| 4140 | 4130 | [c2-4140.swaps.z](../../../packages/hfmodem/hfmodem/shrike/assets/c2-4140.swaps.z) | `c07e40058cc80445f12749c119e2e09fc6a69099a0ed9cda0e4f9d61ee85d504` |
| 8280 | 8270 | [c2-8280.swaps.z](../../../packages/hfmodem/hfmodem/shrike/assets/c2-8280.swaps.z) | `5ce426b7fcb363ee9fda0e560a7c4b3c8ae958d79374222e7d52d603a7007c91` |
| 12420 | 12412 | [c2-12420.swaps.z](../../../packages/hfmodem/hfmodem/shrike/assets/c2-12420.swaps.z) | `4c4b450028c6ac66b87647702dfeeafa04f0621583f60fc3161a1ecc31036a17` |
| 16560 | 16548 | [c2-16560.swaps.z](../../../packages/hfmodem/hfmodem/shrike/assets/c2-16560.swaps.z) | `c2fadc1e3764cc08f66e0286751eb201012277aed8424dedd3a77e620a55cfff` |
| 20700 | 20688 | [c2-20700.swaps.z](../../../packages/hfmodem/hfmodem/shrike/assets/c2-20700.swaps.z) | `2a3bd42d9d423fc7ad84df654c4e80f9e801dc842d2c57364cf4965b35c4565b` |

For the exact PRNG recurrence, initialization and draw order, see
[C2 generator and PRNG](pactor4-prng.md).

## Constructor

The offline package is
[`hfmodem.shrike.c2proof`](../../../packages/hfmodem/hfmodem/shrike/c2proof/__main__.py),
and its generator is
[`s_random.c`](../../../packages/hfmodem/hfmodem/shrike/c2proof/s_random.c).

Each table is an S-random interleaver: the column walk, stirred by exchanging
pairs of positions drawn from L'Ecuyer's combined generator with a Bays–Durham
shuffle ([C2 generator and PRNG](pactor4-prng.md)). An exchange is accepted only
when both incoming values pass the **old** array's neighborhood tests. At
position p the scanned window is `[max(0,p−S), min(N,p+S))`; a value v is
rejected if any window entry a has `abs(v−a) < S`. The upper endpoint is
excluded and the lower included. Tests include the old entries at the proposed
positions; neither is removed before checking. Replacing this with a symmetric
window or a general “S-random” test can change the table.

The generator is initialized once per session, and the first value it returns is
discarded. Every proposal then consumes two further values, including rejections
and equal indices. A position is
`floor(N * min((1.0/2147483563)*previous, 1−1.2e−7))` in double precision; do not
compile with `-ffast-math`. Each subsequent constructor call resets the walk,
**not the RNG**. Each table stops after 20N accepted swaps.

## Recipes

Each entry `(N,S,B)` is one complete call with B accepted swaps. Calls in a row
share a seed and continuous RNG state.

| Runtime size | Seed | Ordered calls through the kept output |
|---:|---:|---|
|280|5|(280,15,5600)|
|348|68|(348,16,6960)|
|352|81|(352,17,7040)|
|704|30|(704,24,14080)|
|1056|82|(1056,28,21120)|
|1160|—|[Column walk and two position cycles](#the-1160-entry-table)|
|1408|79|(1408,33,28160)|
|1656|99|(2484,38,49680) → (2484,40,49680) → (1656,32,33120)|
|4140|88|(4140,40,82800)|
|8280|51|(8280,55,165600)|
|12420|51|(8280,55,165600) → (12420,65,248400)|
|16560|91|(16560,70,331200)|
|20700|51|(8280,55,165600) → (12420,65,248400) → (20700,85,414000)|

280 also has matching seed 17 and 60 alternatives; the tool selects 5. The first
seed 99 / 2484 / S38 trial is unkept but consumes RNG and cannot be omitted. The
isolated 2484 codec uses the second output of that session. The published
speed-level runtime has no 2484 selector.

## Reproduce a proof

With hfmodem and a C compiler installed:

```sh
python -m hfmodem.shrike.c2proof list
python -m hfmodem.shrike.c2proof self-test
python -m hfmodem.shrike.c2proof verify 280
python -m hfmodem.shrike.c2proof verify 348
```

`list` does not compile or regenerate anything. `verify` compiles the bundled C
source in a temporary directory, executes the complete selected recipe, checks
length/range/bijection, compares **every entry and every canonical byte** with
`p4c2.permutation(size)`, and compares generated/reference/runtime-declared
SHA-256 values. Its JSON record includes all stage proposal/accepted counts,
the source hash and full recipe. A stored expected digest alone never sets
`proved: true`.

`verify 1160` reports `no_recipe` with `proved: false` and exits 3:
that table needs no constructor call.
`verify --all-solved` requests all twelve sizes with a recipe. Separate selectors with shared session prefixes
currently recompute those prefixes. Do not confuse the tiny self-test with
having rerun every recipe.

An optional per-stage proposal cap is available:

```sh
python -m hfmodem.shrike.c2proof verify 280 --max-proposals 100000000
```

Default 0 means no cap. A cap exits 3, emits no final table, and reports
`incomplete_cap`, never a mismatch or negative proof. Arbitrary histories may
be unable to reach their requested accepted-swap budget, so callers should
choose a cap for exploratory recipes. An operating-system interruption likewise
cannot produce a successful proof record.

`generate` runs any explicit seed and session:

```sh
python -m hfmodem.shrike.c2proof generate --seed 99 \
  --call 2484,38,49680 --call 2484,40,49680 --call 1656,32,33120 \
  --output generated.u16le
```

Output must be a new file. `generate` reports `generated_not_compared`; producing
a permutation is not proof that it matches a runtime table. Research-only 2484
can be compared against an explicitly supplied canonical reference with
`verify 2484 --reference reference.u16le`; no research table is embedded here.

## Small controls

`self-test` compares small cases with pinned digests: a lower-boundary case,
ordinary accepted and rejected proposals, a continuous two-call session,
zero-budget initialization, and incomplete-cap behavior. It does not replace a
full comparison of the runtime tables.
