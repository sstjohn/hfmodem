<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# Offline xara-streisand pairs

This kit supports ongoing compatibility testing of xara-streisand with other
open implementations of the VARA protocol. It drives the station API with
generated 48 kHz PCM. It supports HF BW500, BW2300 and BW2750, registration and
OFF/TEXT/FILES compression. It pairs with Kestrel, Xara, opennmsmodem and SPEEDBIRD through the
[shared runner](../README.md), with either station calling. Pass requires exact
payloads both ways and orderly disconnect. A pass shows agreement for the
tested versions and cases. There is no host-server check for
this station adapter. FM, SAT and native device operation are outside this kit.

Install Python 3.13+, Git, curl and a native compiler/linker (Xcode Command Line
Tools on macOS). First setup needs network access to GitHub, Rust and Cargo.
From the complete source tree:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir ./packages/hfhost ./packages/creance ./packages/hfmodem
bash tools/interop/xara-streisand/check.sh setup
bash tools/interop/check.sh pair --a xara-streisand --b kestrel --bw 500 \
  --keep-going --out /tmp/xara-streisand-kestrel
# Equivalent per-kit entry; omit --bw to exercise all three HF bandwidths.
bash tools/interop/xara-streisand/check.sh pair --with xara --bw 2300 \
  --keep-going --out /tmp/xara-streisand-xara
```

Set up other peers with their own documented `check.sh setup` first. Pairing
never fetches or builds. Every `--out` must be fresh; results include traces,
pin/build provenance and exact delivery/close verdicts. Commands run at nice 19
with six numerical thread caps of 1 and one Cargo build job.

The default source is [Tom-Neverwinter/xara-streisand](https://github.com/Tom-Neverwinter/xara-streisand)
at full Git commit `b0b8a65e8528226b647735f3b453c16ce17c2c17`, verified after
fetch and before receipt activation. Rust is pinned to 1.90.0; Cargo uses the
shipped lockfile and `--locked`. The profile is explicitly `legacy-hf`, with
the station's native -5 dB drive and zero device latency; alternate tables are
never loaded. The profile is recorded in each receipt and result. Xara's
existing v0.1.3 kit remains a separate peer.

Explicit `setup --xara-ref HEAD` (or a tag/full SHA) selects another version;
`--xara-url /absolute/path/to/mirror` selects a mirror. Setup without overrides
restores the default pin. A failed build preserves the active receipt. Existing
checkouts must be clean and match the selected commit; setup never resets them.
Runs verify source identity, build-input hashes and binary digest.

Downloads, toolchain and build products live outside the source tree under
`${XDG_CACHE_HOME:-$HOME/.cache}/hfmodem/xara-streisand-interop/<source-id>`.
`HFMODEM_INTEROP_CACHE` instead selects a parent cache (this kit adds its own
subdirectory). Absolute `HFMODEM_INTEROP_XARA_STREISAND` selects a clean matching
checkout; `HFMODEM_INTEROP_TOOLCHAIN` reuses a directory containing `cargo/` and
`rustup/`. Shell interpreter selection follows the shared entry; override with
`HFMODEM_INTEROP_PYTHON=/absolute/path/to/venv/bin/python`.
No peer source or binaries are bundled, and no normal install, build, pytest or
release qualification invokes setup or pairs.

Peer-free adapter/setup checks need pytest but neither downloads nor Rust:

```sh
.venv/bin/python -m pip install --no-cache-dir pytest
bash tools/interop/xara-streisand/check.sh selftest -q -k peer_free
```
