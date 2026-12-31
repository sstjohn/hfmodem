<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# hfmodem

[![Release workflow status](https://img.shields.io/github/actions/workflow/status/sstjohn/hfmodem/release.yml?event=push&style=flat&label=release)](https://github.com/sstjohn/hfmodem/actions/workflows/release.yml?query=event%3Apush)
[![hfmodem version on PyPI](https://img.shields.io/pypi/v/hfmodem?style=flat&label=hfmodem)](https://pypi.org/project/hfmodem/)
[![hfhost version on PyPI](https://img.shields.io/pypi/v/hfhost?style=flat&label=hfhost)](https://pypi.org/project/hfhost/)
[![creance version on PyPI](https://img.shields.io/pypi/v/creance?style=flat&label=creance)](https://pypi.org/project/creance/)

**[Website, protocol guides and recorded examples → hfmodem.ssj.lol](https://hfmodem.ssj.lol/)**

Project contact: [hfmodem@ssj.lol](mailto:hfmodem@ssj.lol).

HF software modems for amateur radio.

**Experimental prerelease for developers only.**

Mail and chat:

- **shrike**: PACTOR-1/2/3/4
- **kestrel**: VARA
- **besra**: ARDOP
- **goshawk**: Data2G
- **osprey**: Mercury
- **kite**: Aether HF
- **kahu**: Ion HF
- **brubru**: Robust Packet and HF packet
- **sabir**: a clean-sheet protocol

Other digital modes, voice and CW:

- **modem73**: MODEM73 HF packets and AX.25 contacts
- **harrier**: FT8, WSPR, OHFD and JS8
- **lanner**: RTTY, SITOR and NAVTEX
- **bateleur**: MIL-STD-188-110, STANAG waveforms, 2G ALE, HF selcall and maritime DSC
- **peregrine**: HFDL and aviation SELCAL
- **melierax**: WWV and WWVH time signals, and the NCDXF beacons
- **macagua**: voice
- **caracara**: [FreeDV's RADE V2, NORA V2 and PACE V1](docs/CONSOLE.md#digital-voice)
- **merlin**: CW

The [documentation index](docs/README.md) has a guide and the status of each mode.
Check [which modems hfmodem works with on the air](docs/COMPATIBILITY.md) by mode and version.

## Get on the air

hfmodem runs on macOS, Linux and Windows (experimental) with Python 3.13, and with any
radio that Hamlib controls. [Use your own radio](docs/YOUR-RADIO.md) covers cables, menus and keying.

```sh
python3.13 -m venv ~/hfmodem-env
. ~/hfmodem-env/bin/activate
python3 -m pip install hfmodem
hfmodem console setup
```

Setup asks for your radio, sound card, callsign and licence, and saves them. It doesn't
transmit. On Windows, create the environment with `py -3.13 -m venv` and activate it with
`Scripts\activate`.

`hfmodem console computer` says which modes your computer is probably fast enough for.

Then:

| To | Run |
|---|---|
| Decode every mode on the dial | `hfmodem console monitor` |
| Find a station and talk with it | `hfmodem console talk` |
| Chat in every mode at once | `hfmodem console chat --band 40` |
| Call a bulletin board | `hfmodem console bbs` |
| [Read and send mail](docs/MAIL.md) | `hfmodem mail` |
| Make FT8 contacts | `hfmodem console ft8 qso --band 40` |

Use `hfmodem mail plan` to check routes without calling. For other
commands, see the [operator guide](docs/CONSOLE.md).

## Without a radio

Any recording can stand in for the receiver:

```sh
hfmodem console monitor --wav recording.wav
hfmodem console vara monitor --wav recording.wav
```

The first looks for every mode, the second for one. From a checkout,
`hfmodem station examples/replay.toml` runs the whole station on a recording, with the
transmitter disabled.

## Test modems against each other

[hfinterop](https://github.com/sstjohn/hfinterop) runs contacts between hfmodem and other
modems over a simulated HF channel, without a radio. Use it for conformance and
performance tests.

## Developer setup

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e packages/hfhost -e "packages/hfmodem[dev,radio,operator]" -e packages/creance
```

The heaviest decoders have Rust kernels, which released wheels carry for macOS on Apple
Silicon, Windows on x86-64, and Linux on x86-64 and arm64. A checkout builds them with
Rust installed and `HFMODEM_NATIVE=1` set; live operation needs them.

    packages/hfmodem     modems, the shared core, and the station
    packages/hfhost      host-protocol clients, standard library only
    packages/creance     receive-only monitors and the creance monitor command
    packages/hfcaracara  the trained nets of RADE V2, NORA V2 and PACE V1
    docs/                operator guides, protocols and implementation notes
    examples/            station files for a radio and for a recording

[ARCHITECTURE.md](ARCHITECTURE.md) describes how they fit together.

## Licensing

The code and its documentation are AGPL-3.0-only; see `LICENSE`. The protocol
descriptions and the site are CC BY 4.0; see `LICENSE-CC-BY-4.0`, and
`docs/protocols/LICENSE.md` for what that does and does not reach. The trained networks in
`packages/hfcaracara` are CC BY-SA 4.0.

[Related work](RELATED-WORK.md) credits the protocols' authors and the open projects,
standards and papers this work draws on.

All trademarks belong to their respective owners. Product and protocol names
are used nominatively, to identify what hfmodem interoperates with, and do not
imply endorsement or authorization.
