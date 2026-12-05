<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# Offline compatibility testing

This suite supports ongoing compatibility testing between open implementations
of the VARA protocol: Kestrel, opennmsmodem, Xara, xara-streisand, SPEEDBIRD and
future peers. The kits exchange generated PCM without radio hardware. A pass
shows that the tested implementations agree for the tested cases.

Peers are prepared separately. Setup needs network access. Pair runs use local
prepared peers and never fetch or build them. Kestrel comes from the selected
Python environment or an explicit checkout. Default external pins are:

- [opennmsmodem](opennms/README.md): `adeb0243d5459d22137795856cc5e57c40d18fd0`.
- [Xara](xara/README.md): v0.1.3, `09a9201381b00499ada9d9c816bd05bb8f175705`.
- [xara-streisand](xara-streisand/README.md): `b0b8a65e8528226b647735f3b453c16ce17c2c17`.
- [SPEEDBIRD](speedbird/README.md): `0.1.18+20261129.150400`, archive SHA-256 `9c0a86f1405c5af2bb0ff1e6d8cf192dbf43eb93f9a066cb383a05b59d39a979`.

## First pair

For source use, run commands from the hfinterop root or `tools/interop` in
hfmodem (available through the 0.7 series). Use Python 3.13 or later:

```sh
python3.13 -m venv /tmp/hfinterop-venv
export HFMODEM_INTEROP_PYTHON=/tmp/hfinterop-venv/bin/python
"$HFMODEM_INTEROP_PYTHON" -m pip install hfmodem==0.7.1 hfhost==0.7.1 creance==0.7.1 pytest
```

The three runtime packages supply NumPy, SciPy and other dependencies. Pytest is
only for selftests. Editable installs also work:

```sh
"$HFMODEM_INTEROP_PYTHON" -m pip install -e /path/to/hfmodem/packages/hfhost \
  -e /path/to/hfmodem/packages/creance -e /path/to/hfmodem/packages/hfmodem
```

The kits use `HFMODEM_INTEROP_PYTHON`, otherwise `python3` on PATH. In hfmodem,
they first use the checkout's `.venv/bin/python` or its shared worktree venv.
Standalone kits use PATH or the explicit override.

Set `HFMODEM_TREE=/absolute/path/to/hfmodem` to select that checkout's three
`packages/` trees. Dependencies must still be installed. A missing or incomplete
tree fails. Unset it to use installed packages. Checkout location alone does not
select Kestrel. Results record runtime versions, hashes and source identity.

Follow the [opennmsmodem prerequisites](opennms/README.md#start-in-a-clean-environment),
then prepare and run a pair:

```sh
bash opennms/check.sh setup
nice -n 19 bash check.sh pair --a kestrel --b opennms \
  --bw 500 --caller kestrel --out /tmp/hfmodem-first-pair
```

Kestrel calls at BW500. Each station sends 256 bytes, then the link closes. Use a
fresh output path. Add `--help` to inspect options without starting peers.
Commands request nice 19 and set all six numerical thread caps to 1.

Check the harness without fetching peers:

```sh
nice -n 19 bash check.sh selftest -q -k peer_free
for kit in opennms xara xara-streisand speedbird openslot; do
  nice -n 19 bash "$kit/check.sh" selftest -q -k peer_free || break
done
```

OpenSlot is available only in the development source tree.

## Pair matrix

`check.sh pair --a X --b Y` accepts all ten distinct pairs among `kestrel`,
`opennms`, `xara`, `xara-streisand` and `speedbird`. A and B can be in either order.
Each pair defaults to BW500, BW2300 and BW2750 with both stations calling: six
cases. A and B stay fixed when the caller changes. Repeat `--bw` to select
bandwidths. `--caller` selects either station. Prepare each external peer with
its own kit's setup. Same-modem controls use the individual kits' commands.

The [OpenSlot kit](openslot/README.md) tests a separate chat-client matrix.
Its setup does not prepare modem-pair peers.

## Passes and results

A shared pair case passes with connection, exact payloads both ways, orderly
disconnect at both endpoints and no late or duplicate delivery. Host checks cover
CONNECTED identity/bandwidth, answerer PENDING, drained buffers, one DISCONNECTED
and no WRONG. Xara and xara-streisand station adapters have no host server, so
those endpoints have no host checks. Repeated unanswered idle polls fail.
See [session checks](interop_sessions.py) and [peer-free checks](interop_checks.py).

The fresh `--out` directory holds `result.json`, `summary.txt`, per-case JSON,
traces and peer logs. `--record-audio` adds directional PCM16 WAVs. Provenance
identifies peers, adapters, harness, Kestrel source and runtime settings. Failure
returns nonzero. `--keep-going` completes remaining cases and retains failure
status. Preserve the whole result directory when reporting a failure.

Repeat cases after implementation changes to track compatibility. Agreement is
limited to the versions, settings and cases recorded in each result. The shared
channel is clean 48 kHz PCM with 50 ms delay each way. It does not cover RF,
audio devices, CAT, real-time CPU deadlines, FM, KISS or encryption. See the
[Xara kit](xara/README.md) for impaired channels and PHY checks, and the
[OpenSlot kit](openslot/README.md#reading-a-cell) for chat verdicts.
