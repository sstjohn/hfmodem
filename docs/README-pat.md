<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Pat mail

```
hfmodem pat <pactor|vara|ardop|mercury|data2g|aether|ion|ohf2800|modem73> GATEWAY --mbox DIR [--station FILE] [--pat-bin PATH]
```

`hfmodem console mercury peers`, `data2g peers`, `aether peers` and `ion peers` list the gateways of
those four. Winlink itself lists them under VARA and ARDOP. Set the dial before you start.
`hfmodem console mercury fly`, `data2g fly`, `aether fly`, `ion fly`, `ohf2800 fly`, `modem73 fly` and `sabir fly` carry mail with the built-in client.
Use `hfmodem console sabir peers` to list Sabir stations.

The station file defaults to `HFMODEM_STATION`, then `station.toml`. Enable the
selected protocol with its native `ptc`, `vara`, `ardop` or `mercury` host beforehand;
`vara` also serves Data2G, Aether HF, Ion HF, OHF 2800 and MODEM73. VARA, ARDOP, Mercury, Data2G, Aether HF, Ion HF, OHF 2800 and MODEM73 need explicit adjacent command/data ports; ARDOP's command port
must not end in 9. Pat owns login and the persistent mailbox at `--mbox`.

Set `WINLINK_PASSWORD_FILE` to a UTF-8 file containing one password line.
The password goes into a temporary private Pat config, removed on exit.
The command never reads or modifies personal Pat config, rewrites the station
file, or attaches to or stops an existing station. It starts its own station,
using the configured rig, audio, transmit policy and identification settings.
INT, TERM and HUP stop Pat first, then the owned station; failed cleanup fails the command.
Cleanup signals both owned process groups, reaps their direct children and proves
both groups empty; a process that escapes with `setsid()` is outside that proof.
Output uses bounded nonblocking buffers; a stalled reader causes dropped bytes,
counted per stream and reported on stderr when writable, while shutdown proceeds.

## PACTOR

Use Pat v1.1.0 or v1.0.0 with the bundled ptc-go patches. From the repository
root, build the client with Go, Git and network access. Substitute `v1.0.0`
to use that release.

```sh
sh contrib/pat/build-pat.sh v1.1.0 ./pat-ptc
```

Select `--pat-bin ./pat-ptc` on the `hfmodem pat pactor` command. The station
must provide a `ptc` port. Both releases use the same command. Pat v1.0.0
passes `pactor` to the driver and v1.1.0 selects `pactor+serial` by default.

The build accepts both names, splits CRC frames, drains received data at
disconnect and opens macOS pseudo-terminals in raw mode. It keeps each
release's dependency versions and the normal settings for physical ports.
The **patched** status identifies a ptc-go replacement built with the
`hfmodem_pat_patched` tag. Rebuild for v1.1.0 to include serial dialing.

## Stock PACTOR limits

Stock v1.0.0 can dial on Linux, but may lose data when frames arrive together
or the connection closes. Stock v1.1.0 cannot dial the serial PACTOR port
because ptc-go v2.2.4 rejects `pactor+serial`. On macOS neither stock release
can open the station's pseudo-terminal. The command warns and continues.
It reports **known affected** for stock ptc-go v2.2.4 and **unverified** for
missing or unrecognized build metadata.
