<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# Offline Kestrel/SPEEDBIRD validation

This source validation kit connects the real Kestrel host/runtime and the unchanged
VARA HF modem of SPEEDBIRD (<https://speedbird.io/>) through generated PCM. It
checks exact payloads in both directions, orderly disconnect and what both VARA
host interfaces report, without a radio, sound device, CAT or VM. It also puts
SPEEDBIRD on the air with the opennmsmodem and Xara kits' stations, so a result
shows whether the peers agree with each other as well as with Kestrel. SPEEDBIRD
is an independent peer; these checks do not establish VARA conformance.

The kit is included in the complete source release. It also runs from a Git
checkout. A wheel-only installation does not contain this source tool. Nothing
downloads SPEEDBIRD, creates its environment or runs these checks during normal
package installation, builds, pytest or release qualification. All commands below
are explicit requests.

## Start in a clean environment

Extract the complete source release and change to its top-level directory, the
one containing `packages/` and `tools/`. Install Python 3.13 or later. First setup
needs network access to speedbird.io and the Python Package Index. No station
configuration or hardware access is needed.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir ./packages/hfhost ./packages/creance ./packages/hfmodem
bash tools/interop/speedbird/check.sh setup
bash tools/interop/speedbird/check.sh session --bw 500 --caller kestrel \
  --out /tmp/hfmodem-speedbird-first
```

The shell entry chooses its interpreter as the opennmsmodem kit's does:
`HFMODEM_INTEROP_PYTHON`, this tree's `.venv`, then `python3`. Setup itself uses
only the Python standard library. Pytest is needed only for the explicit harness
selftests; those named `peer_free` need no setup:

```sh
bash tools/interop/speedbird/check.sh selftest -q
bash tools/interop/speedbird/check.sh selftest -q -k peer_free
```

## Select the peer explicitly

SPEEDBIRD publishes source archives rather than a public repository, so setup pins
one archive by URL and SHA-256:

```
https://speedbird.io/downloads/files/SPEEDBIRD-EXP-src-0.1.18+20261129.150400.zip
sha256 9c0a86f1405c5af2bb0ff1e6d8cf192dbf43eb93f9a066cb383a05b59d39a979
```

Another archive, downloaded or local, is a request and names its own digest:

```sh
bash tools/interop/speedbird/check.sh setup \
  --speedbird-url /path/to/SPEEDBIRD-EXP-src-VERSION.zip --speedbird-sha256 HEX
```

A download whose digest differs is discarded. The archive is unpacked once into a
directory named by its digest; every run checks that tree file for file against
the archive and refuses one that differs, never resetting it. The modem runs from
the archive's `code/libs/speedbird-python/src`, the way its own README runs it.

SPEEDBIRD's numerical stack goes into a virtual environment of the kit's own, never
into Kestrel's. The archive names its dependencies without versions; setup installs
the tested ones, `numpy==2.5.2`, `scipy==1.18.1`, `numba==0.68.1` and
`llvmlite==0.50.0`, and records the environment's full package list in its
receipt. SPEEDBIRD keeps its upstream MIT license in the unpacked archive. The
harness is AGPL-3.0-only. Neither the archive nor the environment is bundled with
this kit.

## The adapter

`adapter.py` runs in that environment with `python -I -B`, so neither Kestrel's
environment variables nor bytecode writes reach the peer's tree, and numba's
compilation cache goes to the kit cache. It builds SPEEDBIRD's own `Station` and
`Tnc` with its default -5 dB drive and a fixed seed, binds SPEEDBIRD's host server
on two loopback ports of the system's choosing and becomes their only client.
Every command, status line and payload byte crosses SPEEDBIRD's host server and
parser. Its audio is clocked only by the harness's `STEP` requests, 480 samples at
a time, the same line-and-PCM protocol as the opennmsmodem adapter. Each case keeps
SPEEDBIRD's own log, engine traces included, as `peer-a.log` and `peer-b.log`. On
macOS that log opens with SPEEDBIRD noting that it cannot refuse a second host
client; the adapter is the only one.

## Checks and evidence

Use a fresh `--out` directory on every run. The process exits nonzero on failure;
`--keep-going` records every case while preserving failure status. Commands
request nice 19 and set the six numerical thread caps to 1, in the peer's
environment too.

```sh
# All three HF bandwidths, both callers, 256 bytes each way.
bash tools/interop/speedbird/check.sh session --keep-going --out /tmp/sb-limited

# A minute of idle link after CONNECTED and three seconds before B answers.
bash tools/interop/speedbird/check.sh session --idle 60 --application-gap 3 \
  --keep-going --out /tmp/sb-idle

# High speed capable, 4096 bytes each way, TEXT compression.
bash tools/interop/speedbird/check.sh session --registered --bytes 4096 \
  --compression TEXT --keep-going --out /tmp/sb-hs

# Callsigns whose CRC high byte is 0x14 and 0x00, and letter SSIDs.
bash tools/interop/speedbird/check.sh session --call-a K0ABS --call-b K0AOD \
  --keep-going --out /tmp/sb-calls
bash tools/interop/speedbird/check.sh session --call-a KD9ABC-R --call-b N1XYZ-T \
  --keep-going --out /tmp/sb-ssid

# The same host commands sent to Kestrel, SPEEDBIRD and opennmsmodem.
bash tools/interop/speedbird/check.sh host --bw 500 --bw 2300 --bw 2750 \
  --with opennms --out /tmp/sb-host

# Two SPEEDBIRD stations, then SPEEDBIRD with each other peer kit.
bash tools/interop/speedbird/check.sh control --keep-going --out /tmp/sb-control
bash tools/interop/speedbird/check.sh pair --with opennms --keep-going --out /tmp/sb-opennms
bash tools/interop/speedbird/check.sh pair --with xara --keep-going --out /tmp/sb-xara
```

A is Kestrel in sessions and SPEEDBIRD in controls and pairs; B is SPEEDBIRD, or
the other peer in a pair. Callers are `kestrel` or `speedbird` in sessions, `a` or
`b` in controls, and `speedbird` or the other peer in pairs. `pair` and
`host --with opennms` need that kit's own setup first
([opennmsmodem](../opennms/README.md), [Xara](../xara/README.md)); a run validates
every kit it uses. The Xara kit's adapter drives Xara's station without a host
server, so a pair with Xara checks payloads and link state but no host lines on
the Xara side.

Cases, checks, classification and summaries are the opennmsmodem kit's, from the
shared `tools/interop/interop_sessions.py`: each case configures both hosts,
connects, optionally idles, sends A→B, optionally waits, sends B→A, waits five
seconds and disconnects from A. A session passes only on exact payload bytes both
ways, no duplicate bytes after close and the host checks described in the
[opennmsmodem kit](../opennms/README.md#checks-and-evidence). A case whose peer
keys its idle poll twice without reading an answer between them is
`idle-unanswered`. Provenance records the archive URL, digest, version, unpacked
tree digest, the environment's interpreter and packages, adapter and harness
hashes, and Kestrel's source identity.

## Cache and source paths

Downloads, the unpacked archive, the environment, numba's cache and the receipt go
under `${XDG_CACHE_HOME:-$HOME/.cache}/hfmodem/speedbird-interop/<source-id>`,
namespaced by the resolved Kestrel source path. `HFMODEM_INTEROP_CACHE` moves every
kit's cache under one directory, each in a subdirectory of its own name.
`HFMODEM_INTEROP_ROOT` selects another complete Kestrel source tree. Moving the kit
or changing the adapter requires setup again.

## Scope

The channel is clean: 48 kHz in 480-sample blocks with 50 ms delay each way, as in
the opennmsmodem kit. The kit does not exercise impaired channels, FM, KISS,
SPEEDBIRD's own protocol, real-time CPU deadlines, audio devices or RF. Running it
does not qualify a release, operate a station or publish anything.
