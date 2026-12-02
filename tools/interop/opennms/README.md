<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# Offline Kestrel/opennmsmodem validation

This source validation kit connects the real Kestrel host/runtime and an unchanged
opennmsmodem station through generated PCM. It checks exact payloads in both
directions, orderly disconnect and what both VARA host interfaces report, without a
radio, sound device, CAT, socket server or VM. opennmsmodem is an independent peer;
these checks do not establish VARA conformance.

The kit is included in the complete source release. It also runs from a Git
checkout. A wheel-only installation does not contain this source tool. Nothing
fetches opennmsmodem, builds the adapter or runs these checks during normal package
installation, builds, pytest or release qualification. All commands below are
explicit requests.

## Start in a clean environment

Extract the complete source release and change to its top-level directory, the
one containing `packages/` and `tools/`. Install Python 3.13 or later, Git, CMake
3.13 or later, zlib development files and a C11 compiler: Xcode Command Line Tools
on macOS, or build-essential and zlib1g-dev on Debian/Ubuntu. First setup needs
network access to GitLab. No station configuration or hardware access is needed.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir ./packages/hfhost ./packages/creance ./packages/hfmodem
bash tools/interop/opennms/check.sh setup
bash tools/interop/opennms/check.sh session --bw 500 --caller kestrel \
  --out /tmp/hfmodem-opennms-first
```

The shell entry uses `HFMODEM_INTEROP_PYTHON` when set, then this source tree's
`.venv`, then `python3`. A real Git worktree may also reuse its shared repository's
`.venv`; an extracted archive never borrows an enclosing checkout's environment.
Setup itself uses only the Python standard library. Sessions use the installed
runtime dependencies, including NumPy and SciPy.

Pytest is needed only for the explicit harness selftests. Those named `peer_free`
need no setup; the rest need it:

```sh
bash tools/interop/opennms/check.sh selftest -q
bash tools/interop/opennms/check.sh selftest -q -k peer_free
```

## Select the peer explicitly

Default setup fetches opennmsmodem commit
`adeb0243d5459d22137795856cc5e57c40d18fd0` from
<https://gitlab.com/nmsgroup/opennmsmodem>. Another ref is a request:

```sh
bash tools/interop/opennms/check.sh setup --opennms-ref main
bash tools/interop/opennms/check.sh setup --opennms-url /path/to/a/local/mirror
```

Setup resolves the request to an immutable commit, creates a separate detached
checkout and builds the adapter, recording the requested ref, resolved commit and
source URL in its receipt. Ordinary runs never fetch. Existing checkouts must be
clean and match the resolved commit; dirty or different ones are refused, never
reset. A failed build preserves the previous receipt and adapter. opennmsmodem
keeps its upstream MIT license in the fetched checkout. The harness is
AGPL-3.0-only. Neither upstream source nor a prebuilt adapter is bundled with this
kit.

## The adapter

`CMakeLists.txt` embeds the fetched tree through its documented library build
(`add_subdirectory`, program off) and links `src/main.c`, a small line-and-PCM
adapter. It drives upstream's own station and TNC: commands, status lines and data
cross their VARA host server, carried on upstream's in-memory example network
port, so every host check goes through the same parser a host application meets.
Two local ports complete the build: an audio port with no drivers, since the
adapter moves samples itself, and upstream's example system port with its
monotonic clock replaced by the sample clock, so log limiting follows simulated
time. On macOS, which lacks POSIX barriers, `port/barrier.h` supplies them. Each
case keeps upstream's console log, engine traces included, as `peer-a.log` and
`peer-b.log`.

## Checks and evidence

Use a fresh `--out` directory on every run. The process exits nonzero on failure;
`--keep-going` records every case while preserving failure status. Commands
request nice 19 and set the six numerical thread caps to 1.

```sh
# All three HF bandwidths, both callers, 256 bytes each way.
bash tools/interop/opennms/check.sh session --keep-going --record-audio \
  --out /tmp/hfmodem-opennms-limited

# High speed capable, 4096 bytes each way, TEXT compression.
bash tools/interop/opennms/check.sh session --registered --bytes 4096 \
  --compression TEXT --keep-going --out /tmp/hfmodem-opennms-hs

# The same cases between two opennmsmodem stations, for comparison.
bash tools/interop/opennms/check.sh control --registered --bytes 4096 \
  --keep-going --out /tmp/hfmodem-opennms-control

# Two minutes of idle link before the payloads, other callsigns, BW500 and BW2750.
bash tools/interop/opennms/check.sh session --bw 500 --bw 2750 --idle 120 \
  --call-a KD9ABC --call-b N1XYZ --keep-going --out /tmp/hfmodem-opennms-idle

# A dialled spelling that differs from the answerer's MYCALL.
bash tools/interop/opennms/check.sh session --bw 2300 --caller kestrel \
  --call-b N1XYZ-01 --dial N1XYZ-1 --out /tmp/hfmodem-opennms-ssid

# The same host commands sent to both host servers, replies compared.
bash tools/interop/opennms/check.sh host --bw 500 --bw 2300 --bw 2750 \
  --out /tmp/hfmodem-opennms-host
```

A is Kestrel in sessions and opennmsmodem in controls; B is always opennmsmodem.
`--call-a` and `--call-b` set their callsigns (default N0CALL and N1CALL), and
`--dial` the spelling the caller dials. Each case configures both hosts with
`VERSION`, `MYCALL`, `BWnnn`, `COMPRESSION` and `LISTEN ON`, connects, idles for
`--idle` seconds, sends A→B, waits `--application-gap` seconds, sends B→A, waits
five seconds and disconnects from A.

A session passes only on exact payload bytes both ways, no duplicate bytes after
close, and host checks on both sides: one `CONNECTED caller target bw` line naming
the caller's MYCALL and the dialled target, `PENDING` before it at the answerer,
`BUFFER 0` after a send, exactly one `DISCONNECTED`, and no `WRONG`. A case whose
peer keys its idle poll twice without reading an answer between them, a link that
holds only by retrying, is `idle-unanswered`. `host` sends each command in
`HOST_COMMANDS` to both servers and records whether their replies match line for
line; differences are reported, not judged.

Stations, cases and checks live in `tools/interop/interop_sessions.py`, shared with
the [SPEEDBIRD kit](../speedbird/README.md), which can also put opennmsmodem on
the air with SPEEDBIRD and compare all three host servers.

Results are JSON with per-case traces. `summary.txt` lists outcome, connect and
transfer times and the levels each receiver reported in `BITRATE` lines.
`--record-audio` adds directional PCM16 WAV recordings at each sender. Provenance
records the requested and resolved peer, adapter and harness hashes, interpreter,
platform, process nice value and thread caps. A Kestrel Git checkout reports its
commit and working status; an archive reports `kestrel_source_kind = "archive"`
and a content identity of its runtime packages instead.

## Cache and source paths

Downloaded sources, CMake builds, adapter binaries and the receipt go under
`${XDG_CACHE_HOME:-$HOME/.cache}/hfmodem/opennms-interop/<source-id>`, namespaced
by the resolved Kestrel source path. Every run validates the clean peer commit
and the receipt against the current adapter sources and binary digest. Moving
the kit or changing adapter sources requires setup again.

| Variable | Purpose |
| --- | --- |
| `HFMODEM_INTEROP_ROOT` | Select another complete Kestrel source tree |
| `HFMODEM_INTEROP_CACHE` | Move the generated-product cache to `<path>/opennms` |
| `HFMODEM_INTEROP_OPENNMS` | Use a clean checkout matching the resolved peer commit |
| `HFMODEM_INTEROP_PYTHON` | Select the interpreter for check.sh |

## Scope

The channel is clean: 48 kHz in 480-sample blocks with 50 ms delay each way.
Kestrel's synchronous TX occupies its sample interval and blocks its own receive
cadence; its output is normalized to 0.12 RMS, and opennmsmodem keeps its default
-5 dB drive. The peer station runs with a fixed seed, so a case is repeatable.
The kit does not exercise impaired channels, FM, KISS, encryption, real-time CPU
deadlines, audio devices or RF. Running it does not qualify a release, operate a
station or publish anything.
