<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# Receive-only SafecomLink RUP beacons

The SafecomLink console view and the existing `--unproto` / `--unproto-only`
monitor subscriptions include Robust Unproto receptions.
Use `hfmodem console safecomlink monitor` on the current dial, or append
`--wav capture.wav` for a recording. See the [unproto operator guide](pactor-unproto.md)
for runner flags, message continuity and verification labels. The integrated
monitor path is **not yet flown** as of December 5, 2026. Recordings and
software tests support reception; a CRC does not prove advertised reachability. A station retains
its latest P1 and RUP beacons together. RUP records show the raw 12 bytes, raw
tag, rank digit, services, locator and uninterpreted three-bit X. P1 retains
its raw metadata and unverified application check while also displaying its
advertised services. SafecomLink's service mask starts at A; the existing
service helper starts at @, so the adapter explicitly translates that
origin and reuses the service names.

`hfmodem.shrike.rup` accepts mono 12000 or 48000 Hz USB audio without devices or
contact state. Immutable observations contain raw bytes, decoded fields,
absolute sample span, source, epoch, carrier-offset estimate and SNR estimate.
Only CRC-valid frames leave acquisition. An unfamiliar byte 9, reserved rank,
call overflow or out-of-range locator remains raw;
no alternative layout, SSID or meaning of X is inferred. LOC = 20250000 decodes
as an absent locator while retaining call, tag and X. Reserved 25th locator
subsquare values are not displayed as Maidenhead subsquares.

Acquisition searches the 64 differential prefix bits at arbitrary sample
positions. Adjacent-chirp correlation is carrier independent; seven shaped
chirp filters at coarse carrier spacings provide processing gain for weaker
prefixes. A coherent prefix fit searches timing, fractional sample phase and
carrier ambiguity over approximately ±1000 Hz. It uses the repository's P4
quasi-RRC taps. Differential soft decisions are deinterleaved by
`reshape(16, 12).T.ravel()`. Four cycles through the existing K9 Viterbi decoder
provide interior tail-biting cycles; the two interior cycles must agree.
CRC-16/CCITT-FALSE over the first ten bytes gates the recovered 12-byte frame.
The K9 code and CRC implementation are shared with existing receivers.

The frequency estimate is relative to 1500 Hz in the supplied audio. Channel
translation is applied to the monitor detection's offset. The chirp's timing
and frequency are coupled: channel coloration can select an adjacent 18.75 Hz
ambiguity, so this is a coarse tuning estimate, not a frequency calibration.
The SNR estimate uses prefix adjacent-chirp coherence in the admitted audio
band, without a 2500 Hz bandwidth conversion. Receiver filtering, fading and
multipath affect both estimates. Tests cover ±1000 Hz offsets, fractional
sampling, arbitrary streaming positions, noise, fading and a short echo;
they do not establish a general HF-channel sensitivity specification.

Each collector retains at most 16 seconds, advances by two seconds and makes
at most eight candidate fits per scan. It consumes exactly the same owned
chunks as the P1 collector, after P1 has processed each chunk. Transport loss,
range discontinuity, overlap, source restart and epoch changes retire RUP
continuity; a partial packet cannot bridge them. EOF flushes complete frames
and drops incomplete ones. Overlap deduplication retains repeated receptions
at different times. No encoder is exposed by production code, host commands
or the console. The pure encoder lives in test support only.

The five provenance-checked fixtures are documented in
`packages/hfmodem/hfmodem/tests/shrike/fixtures/rup-1203/README.md`.
Focused tests include exact recovered bytes and fields, malformed/reserved
layouts, CRC failure, noise, P1 and P4 SF16 negatives, window and ownership
boundaries, station merging and guarded zero-TX runner delivery.

The reproducible file-only benchmark is `perf/rup_rx.py`, with results in
`evidence/rup-rx-1204.json`. From the repository root, with the development
environment activated, run:

```sh
env PYTHONPATH=packages/hfmodem \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  nice -n 19 python3 perf/rup_rx.py > /tmp/rup-rx-benchmark.json
```

The workload is 276 seconds at 48000 Hz, delivered in 100 ms chunks: all five
RUP fixtures and a P1 beacon fixture, repeated three times. It checks equal RUP
output with and without P1 and equal P1 output with and without RUP. Performance
results are measurements, not timing gates intended for a busy operator's machine.
Scans run synchronously, so throughput measurements do not establish a
worst-case latency guarantee. Scheduling delays can affect individual pushes.
