<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# PACTOR-4 C2 generator and PRNG

Coded Modulation Library (CML) recipes construct the second turbo component's
input permutations for twelve of the thirteen runtime sizes. The
1160-entry permutation is available exactly, but its original seed and call
history remain unresolved.

This PRNG constructs fixed permutations; no seed is negotiated per packet.
Wheel builds run the bundled constructor for SL6–10 and package the result, so
an installed wheel needs neither a compiler nor a cache. A source checkout runs
it from `build-native.sh`, or offline into a cache with
`python -m hfmodem.shrike.p4c2generated`; both need a C compiler. Nothing is
constructed during a link: without the tables, the link is capped at SL5.
The packet whitener is a separate Galois register, described in
[packet framing](pactor4-framing.md).

## Generator state and recurrence

The constructor draws from L'Ecuyer's combined generator (1988): two
multiplicative congruential streams, the second subtracted from a Bays–Durham
shuffle of the first. Its state is the two stream values, a 32-entry shuffle
array and the previous combined output. All indices below are zero-based.

| Parameter | First stream | Second stream |
|---|---:|---:|
| Modulus | 2147483563 | 2147483399 |
| Multiplier | 40014 | 40692 |

One draw advances both streams:

```text
x = 40014 * x mod 2147483563
y = 40692 * y mod 2147483399

j = previous // 67108862
previous = shuffle[j] - y
shuffle[j] = x
if previous < 1: previous += 2147483562

u = min((1.0 / 2147483563) * previous, 1.0 - 1.2e-7)
```

The products fit in 64-bit integers. The divisor 67108862 is
`1 + 2147483562 // 32`, which spreads the previous output over the 32 slots.
The multiplication and clamp use double precision. A proposed position is
`floor(N * u)`. Replacing this with integer modulo, a different floating-point
rounding rule or another generator changes the proposal stream. The bundled
constructor must not be compiled with `-ffast-math`.

## Initialization and call history

For an explicit nonnegative seed, initialize `x = y = max(seed, 1)`.
Advance the first recurrence 40 times, with loop index 39 down to 0; store
its last 32 outputs at `shuffle[31]` through `shuffle[0]`. Set
`previous = shuffle[0]`, then execute and discard one complete draw.
The constructor seeds are listed in the [recipe table](pactor4-c2-derivation.md#recovered-recipes).

CML's time seed is the sum of zero-based month, day of month, hour, minute
and second. This sum does not specify a unique timestamp.
The offline tool supplies that sum directly.

Initialize once per session. Each constructor call resets its permutation
array, but retains both recurrence states, the shuffle array and `previous`.
An earlier discarded table therefore changes every later table in the session.

## Permutation construction

Start with a column walk. For `w = floor(sqrt(N))`, concatenate
`range(r, N, w)` for `r = 0 … w−1`.

For each proposal:

1. Draw `i = floor(N * u)`, then `j = floor(N * u)` from the next two draws.
2. Reject equal positions. Both draws have already been consumed.
3. Test the old value at j against i's neighborhood, and the old value at i
   against j's neighborhood. Both tests read the unchanged array.
4. Exchange the values only if both tests pass. Count one accepted swap.

At destination p, the neighborhood is the half-open interval
`[max(0, p−S), min(N, p+S))`. An incoming value v fails if any old entry a
in that interval has `abs(v−a) < S`. The old entries at the proposed positions
are included. A symmetric endpoint convention or testing an already-swapped
array produces a different constructor.

Rejected proposals still consume two draws. The listed recipes stop after
20N **accepted swaps**, while upstream CML defaults to 10N. A proposal-count
limit is an execution limit, not an alternative recipe.

## Sessions that must stay intact

| Kept output | Seed | Calls in order: (N, S, accepted swaps) |
|---|---:|---|
| 352 | 81 | (352, 17, 7040) |
| 1656 | 99 | (2484, 38, 49680) → (2484, 40, 49680) → (1656, 32, 33120) |
| 20700 | 51 | (8280, 55, 165600) → (12420, 65, 248400) → (20700, 85, 414000) |
| 1160 | Unresolved | No original-generator recipe claimed |

The first seed-99 output is discarded, but the call consumes random state. The second yields
the 2484-entry permutation for the deliberately isolated `p4half` codec;
2484 remains outside the speed-level and live-receiver selectors. Seed 51 is
shared by the 8280, 12420 and 20700 outputs, taken at successive call boundaries.
See the [complete recipes and hashes](pactor4-c2-derivation.md).

## Runtime tables and evidence

Lower-profile runtime permutations start from the column walk and apply stored
position swaps. Those swaps encode the final permutation, not accepted CML
proposals. For SL6–10 the constructor executes the seeded recipes above, for the wheel
build or an offline cache; all thirteen published runtime sizes retain canonical
hashes. The offline 2484 codec uses its two-call seed-99 recipe. Neither change
resolves 1160's original history.

The convention is direct gather:
`component2_input[j] = systematic[permutation[j]]`.
Canonical bytes are unsigned 16-bit little-endian entries in that order.
Using the inverse permutation changes the turbo code.

[Reproduction commands](pactor4-c2-derivation.md#reproduce-a-proof) distinguish
complete entry-by-entry comparison, unresolved recipes and interrupted runs.
The small self-test checks algorithm agreement; it does not rerun all twelve
listed recipes or demonstrate radio interoperability.

## Small reproducibility control

Seed 1 with one call `(N=9, S=2, accepted swaps=4)` completes after 127
proposals and 254 draws, excluding the discarded initialization draw.
Its canonical u16-LE SHA-256 is
`bbc4cf10386548b3c02ff9f38423310212ab41310d82a1b94bc514b887ed4db3`.
This is an algorithm control, not a PACTOR-4 packet size. The bundled
`python -m hfmodem.shrike.c2proof self-test` compares this and other small
cases across the scalar, cached and audit modes, and against a fetched copy of
the upstream implementation when given one.

## Source definitions

- [Standalone constructor](../../../packages/hfmodem/hfmodem/shrike/c2proof/cml/cml_generate.c)
- [Recipe verification](../../../packages/hfmodem/hfmodem/shrike/c2proof/__main__.py)
- [Runtime reconstruction](../../../packages/hfmodem/hfmodem/shrike/p4c2.py)
- [CML attribution and license](../../../packages/hfmodem/hfmodem/shrike/c2proof/NOTICE.md)
