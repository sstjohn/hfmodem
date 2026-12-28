<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Lanner: RTTY, SITOR and NAVTEX

Lanner implements the ITA2 alphabet and character framing, CCIR 476 seven-unit
codewords, SITOR-A two-way ARQ, collective SITOR-B time-diversity FEC, and NAVTEX bulletin parsing.
The [code tables and primary sources](../../protocols/sitor/code-tables.md) describe the wire codes.

## Operator entry points

Use the console for passive reception:

```sh
tools/console rtty monitor
tools/console sitor-b monitor
tools/console navtex monitor
```

These commands use the current dial and preserve the radio's sideband/filter.
An optional `--freq KHZ` tunes once; subsequent manual radio retuning is allowed.
Tone pairs can be acquired across receive audio up to 4 kHz. See the
[monitor guide](../../console-monitor.md) for source selection and recording.

RTTY defaults to 45.45 Bd, 170 Hz shift and US-TTY figures, with unshift on
space. `--no-rtty-usos` preserves figures across spaces. SITOR-B uses 100 Bd
and 170 Hz shift. NAVTEX uses that receive path and extracts completed bulletins;
no bulletin output can mean that reception has not reached a complete header
and end marker. Broadcast assigned frequencies and USB dial frequencies differ:
the SITOR default audio centre is 1700 Hz, so a 518 kHz assigned frequency
corresponds to a 516.3 kHz USB dial.

## Combining the two copies

When the two SITOR-B copies of a character are not the same valid word, the receiver adds their soft
decisions, weighting each copy by how clean it is, and prints the best-matching word if it leads by a
margin and `_` otherwise. M.625 §4.3 instead takes the valid copy, and counts two different valid
copies as mutilated.

## Scope and evidence

The library includes waveform generation for RTTY and SITOR.
The monitors only receive; `console rtty qso` is the two-way RTTY
terminal and `console sitor-a station` the two-way [SITOR-A](../../protocols/sitor/SITOR-A.md)
station. Selective Mode-B addressing is not provided. NAVTEX parsing does not certify a bulletin's operational accuracy.

`tests/lanner/` covers the character tables, modulation/demodulation, stream
boundaries, tone/sample offsets, noise, time diversity and bulletin assembly.
See [implementation evidence](../../STATUS.md#lanner-rtty-sitor-and-navtex).

SITOR-A ARQ and selective Mode-B addressing are outside this package. Do not use
decoded NAVTEX for navigation: parsing does not certify a bulletin's accuracy.
