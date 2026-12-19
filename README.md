<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# hfmodem

[![Release workflow status](https://img.shields.io/github/actions/workflow/status/sstjohn/hfmodem/release.yml?event=push&style=flat&label=release)](https://github.com/sstjohn/hfmodem/actions/workflows/release.yml?query=event%3Apush)
[![hfmodem version on PyPI](https://img.shields.io/pypi/v/hfmodem?style=flat&label=hfmodem)](https://pypi.org/project/hfmodem/)
[![hfhost version on PyPI](https://img.shields.io/pypi/v/hfhost?style=flat&label=hfhost)](https://pypi.org/project/hfhost/)
[![creance version on PyPI](https://img.shields.io/pypi/v/creance?style=flat&label=creance)](https://pypi.org/project/creance/)

**[Website, protocol guides and recorded examples → hfmodem.ssj.lol](https://hfmodem.ssj.lol/)**

Project contact: [hfmodem@ssj.lol](mailto:hfmodem@ssj.lol).

HF modems and shared station tools. The operator controls the station.
PACTOR-1, PACTOR-3, PACTOR-4, VARA and ARDOP are beta; PACTOR-2 and all other modes are alpha or experimental.

**Experimental prerelease for developers only.** This keys a transmitter. Every interop claim below is bounded by
the dated bench and on-air observations, and most of them are narrower than
you would want — read them before pointing this at a gateway. Report anything
that keys unbidden or holds PTT the way `SECURITY.md` asks.

- **shrike** — PACTOR-1/2/3/4; PACTOR-3 is the waveform published as ITU-R M.1798
- **kestrel** — VARA
- **besra** — ARDOP
- **sabir** — a clean-sheet protocol
- **lanner** — RTTY, SITOR-B and NAVTEX
- **brubru** — [Robust Packet](docs/implementation/robust-packet/station.md)

with **hfhost** (host-protocol clients) and **creance** (the conformance bench).

**bateleur** provides MIL-STD-188-110 serial, 39-tone and
16-tone waveforms, STANAG 4285 and 4539, the STANAG 5066 link layer, HF
selcall and 2G ALE. The operator can enable ALE scanning to retune the rig
through a channel list. ALE directory lookup, DTM/DBM reception and linking
protection support monitoring as well as operation. These components have
station host ports; [their documentation](docs/implementation/bateleur/README.md)
records the tests and external recordings used. On-air operation is untested.

The original four — shrike, kestrel, besra and sabir — were developed in separate repositories. They are unified here because they
do the same thing — modulate a signal on the air through a PTT-driven transceiver and
a sound card — and had begun solving the same problems four different ways while
contending for one radio.

For a first PACTOR-3 or VARA Winlink call, follow the
[radio quickstart](#winlink-with-your-radio).

## Layout

    packages/hfmodem     modems, the shared core, and the station
    packages/hfhost      host-protocol clients — stdlib only, deliberately
    packages/creance     the conformance bench
    docs/                running a station, the station file, the on-air record
    docs/protocols/      normative descriptions of each protocol
    docs/implementation/ how the modems here implement them, and their limits
    docs/viz/            the four protocols compared, drawn from the tree
    examples/            two station files: one for a radio, one for a recording

`ARCHITECTURE.md` describes the package boundaries. `docs/STATION.md` explains
station operation and `docs/CONFIG.md` describes the station file.

Explore recorded Winlink mail transfers in the [curated logbook](https://hfmodem.ssj.lol/examples/logbook/):
[PACTOR-3 long-cycle mail](https://hfmodem.ssj.lol/examples/pactor3-long/),
[send](https://hfmodem.ssj.lol/examples/pactor3-send/) and
[receive](https://hfmodem.ssj.lol/examples/pactor3-receive/),
[VARA send](https://hfmodem.ssj.lol/examples/vara-send/) and
[receive](https://hfmodem.ssj.lol/examples/vara-receive/), plus
[ARDOP send](https://hfmodem.ssj.lol/examples/ardop-send/) and
[receive](https://hfmodem.ssj.lol/examples/ardop-receive/).
The retained examples show PACTOR-3 SL6 send/SL3 receive and VARA L9 send/L4 receive.

A single data-loss incident cost significant development work and logbook material,
including the high-speed VARA receive recording and these ARDOP sessions'
original rig receive recordings. The examples use surviving recordings and
session records.

The ARDOP examples use remote witness recordings: one message delivered through
WW2MI and three received through W6IDS. The WW2MI session's subsequent receive
failed, and END was not confirmed.

The station uses a Yaesu FTDX10. The FT-891 remains supported through rig
profiles, and so is the Xiegu X6100 over its one USB cable. The X6100 is
receive-only until its keying is qualified. G90 support is planned.

The on-air procedure this station flies — pre-flight, dry run, and a connect
attempt — is its own operating log and is not published.

`docs/viz/flock-compared.html` puts the four side by side — carrier geometry, symbol,
coding, ARQ timing, rate ladder — and opens in a browser with nothing installed. Its
figures are not drawings: `docs/viz/tools/build.py` regenerates each one from two of the off-air
recordings the distribution carries and from the constants the modems import, and
`--check` fails if the page has drifted from either.

## Winlink with your radio

Use Python 3.13 on macOS or Linux. Connect the FTDX10's USB CAT and
audio, or the FT-891's CAT connection and an external audio interface. Live
operation uses Hamlib and the `flac` and `nc` helpers; Linux also needs the
PortAudio system library. Setup checks the command-line tools and can offer to
install missing tools through Homebrew or apt with your consent.

Open Terminal and paste this block:

```sh
python3.13 -m venv ~/hfmodem-env
. ~/hfmodem-env/bin/activate
python3 -m pip install --pre hfmodem
hfmodem winlink
```

The first run guides you through the radio, callsign, regulatory profile,
licence class, CAT/PTT and audio settings. Grid is optional: press Enter to skip
it. Setup only saves configuration. Set the radio's CAT speed to 38400 baud.
Choose PACTOR-3 or VARA HF and the band your antenna is ready for. hfmodem
downloads the current public gateway list, filters it for your configured
licence and UTC operating hours, and ranks channels by distance when a grid
is provided. Choose a gateway, then receive mail or send a text message. Receiving is the default;
sending asks for a recipient, subject and message. Review the final **Start
this mail call?** prompt. Your Winlink password is entered at a hidden prompt
and held for this session only.

For a guided call, hfmodem sets and checks Yaesu DATA USB, the data audio route,
RTS PTT and your saved RF power target (initially 20 W). Read the startup
summary; these radio settings persist. Audio drive is provisional: watch ALC
and adjust the drive for your station.

In each new Terminal, activate the saved environment before running hfmodem:

```sh
. ~/hfmodem-env/bin/activate
hfmodem winlink
```

After setup, start directly with `hfmodem winlink pactor` or
`hfmodem winlink vara`. Add `--band 40` to select 40 m or `--refresh` to update the gateway list. A saved-setup preview such as
`hfmodem winlink vara --dry-run` opens no radio hardware. Ctrl-C stops the call;
read the transfer and teardown results. Use `hfmodem console setup --replace`
to change the saved station settings. Read received messages offline
with `hfmodem winlink --inbox`.

hfmodem is Python with Rust kernels: the PACTOR-1/PACTOR-3 receive front end,
the PACTOR-4 long-frame decoder and the VARA table fit. Released wheels carry
them for macOS on Apple Silicon and Windows x86-64; elsewhere pip installs the
pure Python wheel, whose Python fallbacks run replays and development, and the
station service refuses live operation without the kernels. With Rust installed,
`HFMODEM_NATIVE=1 python3 -m pip install --pre --no-binary hfmodem hfmodem`
builds the native kernels from source; cargo fetches the locked crates from crates.io.

The [operator guide](docs/CONSOLE.md) covers named gateways, sending mail,
monitoring and the logbook. Installation time depends on downloads and system
dependencies; making a contact also depends on the channel and propagation.

## Offline validation against other modems

The complete source release includes explicitly invoked validation kits for
[Xara](tools/interop/xara/README.md), [opennmsmodem](tools/interop/opennms/README.md)
and [SPEEDBIRD](tools/interop/speedbird/README.md). Each quickstart creates a clean
Python environment, fetches the tested peer version on request, and exchanges
exact payloads with Kestrel through generated PCM without hardware or station
setup. The kits also accept another explicit peer version, and the SPEEDBIRD kit
runs the peers against each other. They are source-release tools, not installed
wheel commands; normal installation, builds and tests fetch no peer, toolchain or
peer environment and run no interoperability checks.

## Developing from a checkout

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e packages/hfhost -e "packages/hfmodem[dev,radio,operator]" -e packages/creance
```

The `dev` extra supplies pytest and ruff for development; tests are not a
prerequisite for an operator's first call. Sound-card and serial access are
installed by default; `radio` remains a compatibility extra. `operator` adds
certificate signing for optional LoTW uploads. The installed
`hfmodem console` command is also available as `tools/console` in the checkout.
Recordings use lossless FLAC. Setup checks for the `flac` helper as part of
the operator dependency installation.

On Windows, create the environment with `py -3.13 -m venv .venv` and activate
it with `.venv\Scripts\activate`; the install line is the same. The modems,
`hfmodem config`, `hfmodem devices` and the replay station below run there.
Keying on Windows 10 and later is verified with the FT-891's CP2105: RTS PTT,
each release confirmed by reading the line back, and the line measured to drop
when the process dies. FTDI adapters are unmeasured. The operator console still
needs macOS or Linux.

## Without a radio

    ./.venv/bin/hfmodem station examples/replay.toml

A station that cannot transmit, running on a recording: `transmit = false` is a hard
interlock, so no CAT port is opened and no keying line is held, and the `[audio]`
input reads `replay:FILE`, so no sound card is touched either. It is the
configuration to develop against.

What it proves is that the station comes up — config, audio, lanes, host ports, in
that order — and then stops when the recording runs out. It does not decode anything:
the recording it points at is six seconds of an ARDOP gateway, and the lane the
example enables uses VARA. Point it at a recording of your own, at any sample rate,
and that changes.

## Where each modem stands

Reviewed **2026-10-10**. The table records dated sessions and operator receipt
confirmations, with their evidence limits:

| Modem | Date (2026) | Medium | Established milestone | Bound / still open |
|---|---|---|---|---|
| besra / ARDOP | Aug 19–26 | Live gateways | Mail received and sent in separate sessions; outbound message `2KX2HWM919HR` through WW2MI confirmed delivered | Reliable sessions across gateways |
| kestrel / VARA | Oct 2 review | Codec and ARQ implementation | High speed capable and speed limited links; transmit and receive ceilings span each bandwidth’s level table | Named RF sessions below establish transfers on their recorded paths |
| kestrel / VARA | Sep 9 | Live K0SI | All four offered messages pulled in one BW2300 session, clean close | Three full files and one partial; not repeated at another gateway |
| kestrel / VARA | Sep 17 | Live KB8AY | CMS accepted our secure login, took an outbound message, closed on `FQ` | Delivery into Winlink is not confirmable from this end |
| kestrel / VARA | Sep 18 | Live KB8AY | **Mail delivered.** Message `NL03TXWQ8SGL` crossed on an HF link and arrived at its internet address: `FS Y` accepted, 441 compressed bytes sent in two blocks, `FF` returned by the far end, and the operator has it in their inbox | One message, one gateway, one path; the CMS never confirmed receipt to us |
| kestrel / VARA | Reported Sep 20 | Operator confirmation | Several VARA test emails received in Gmail | Individual subjects, gateways and session dates not yet catalogued |
| shrike / PACTOR-1 | Sep 11 | Live KB5LZK | Four messages pulled in one exchange, over a link that never upgraded | One station, one evening |
| shrike / PACTOR-3 | Oct 2 | Live WS8EOC | Winlink mail sent and received over hfmodem’s PACTOR-3 | Mail transfer established; confirmed link shutdown remains separate |
| shrike / PACTOR-3 | Sep 20 | Live WS8EOC | **Mail delivered.** Message `9WQNVWBDLVOY` sent over PACTOR-3 through WS8EOC, with receipt confirmed by the operator | One named delivery; cross-gateway reliability remains open |
| shrike / PACTOR-4 | Dec 13–18 | Live SCS gateways | **Mail delivered and received.** Outbound messages reached their destinations through two gateways and four messages arrived through a third, with break-in, speed changes in both directions and long frames | Reliable sessions across gateways |
| brubru / Robust Packet | Sep 30 | Public recordings and generated audio | Four frames decoded from three stations; three regeneration comparisons; all length classes at both levels in loopback | Station and KISS attachment tested in software loopback; newer Tracker/AGWPE connected hosts have software coverage ([status](docs/STATUS.md#robust-packet-brubru)); independent station bench remains |
| sabir | Aug 29 | Two public RF receivers, our decoder | Presence beacon decoded | No exchange with a second transmitting station — a WebSDR cannot transmit (`docs/implementation/sabir/ONAIR.md`) |

In 0.9.1, PACTOR-3 answers a peer's changeover with CS5 (SL5) or CS4 (SL3) by its graded quality, keys its own changeover on the narrow stock pulse, acknowledges each packet in its own slot, and calls robust for P3 mail. See [P3 operation](docs/pactor3-operation.md).

[Development status](docs/STATUS.md) gives the dates, evidence and limits behind
these milestones. [The documentation index](docs/README.md) maps the guides,
protocol descriptions and historical notes. The project remains an experimental prerelease for developers only.

## Licensing

The code and its documentation are AGPL-3.0-only; see `LICENSE`. The protocol
descriptions and the site are CC BY 4.0; see `LICENSE-CC-BY-4.0`, and
`docs/protocols/LICENSE.md` for what that does and does not reach.

besra implements Rick Muething KN6KB's ARDOP protocol. [Related work](RELATED-WORK.md)
cites the open projects, standards and papers this work draws on.

All trademarks belong to their respective owners. Product and protocol names
are used nominatively, to identify what hfmodem interoperates with, and do not
imply endorsement or authorization.
