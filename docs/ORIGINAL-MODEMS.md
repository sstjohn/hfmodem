<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Use the original Mercury or Data2G

The station uses the built-in [Mercury](implementation/mercury/MODEM.md) and
[Data2G](implementation/data2g/MODEM.md) modems by default. Set `program` in the
station file to run the corresponding project's program instead.

```toml
[protocols.mercury]
program = "~/modems/mercury"

[protocols.data2g]
program = "~/modems/data2g-host"
```

Remove the line, or leave it empty, to go back to the built-in modem. Mail, chat, the
BBS and the VARA-style ports work the same way with either. The station says at the
start which one is running:

```
Mercury: the program ~/modems/mercury
Data2G: the built-in modem
```

To add options of your own, give a list: `program = ["~/modems/mercury", "-v"]`.

## Get the programs

hfmodem does not include them.

| Mode | Where | What to install | Written for |
|---|---|---|---|
| Mercury | [releases](https://github.com/Rhizomatica/mercury/releases) | `mercury`, the command-line program | 1.9.28 |
| Data2G | [releases](https://github.com/arodland/Data2G/releases/latest) | Data2G-Host, the program without a window | 1.0.0-beta4 |

hfmodem has been run with Mercury and with the Python version of Data2G-Host. The Data2G
release has the C++ version. A Data2G-Host built from source needs Qt 6, the Core part at least. This works on macOS and Linux; Windows has neither of the audio connections it uses.

## What the station keeps

The program has no sound card and no radio. The station gives it the received audio and
transmits what it sends back, so these stay as they are for every other mode: the key
line, `max_key_s`, the drive level, identification, and one contact at a time. An
over longer than `max_key_s` is cut off. Mercury's slowest transmission is 27 seconds,
so set `[rig] max_key_s = 35` for it.

A program that stops, hangs, or keeps transmitting loses the transmitter. The station ends
it, says so, and starts it again; after five failures in ten minutes it waits for
`/monitor mercury on` or `/monitor data2g on`. The other modes go on meanwhile, and they start
without a program that is missing.

When the other station disappears, Mercury goes on trying for five to seven minutes, and
no other mode can start a contact until it stops. `/bye` in the console ends it sooner.

Do not start the program yourself, and do not set up a radio in it. The station starts it,
gives it settings of its own, and stops it at the end.

Mercury's own signal at 2750 is 2,890 Hz wide, more than the 2,800 Hz of the `part97` profile, so with
that profile the station sends the program's 500 and 2300 Hz contacts only.
The built-in modem also calls at 2750 Hz and skips QAM64C2W under that profile.

## Mercury's open ports

Mercury accepts connections from any computer that can reach yours, and has no setting to
prevent it. Someone on your network could then use your station. The ports are always among 21500 to
21579. Block incoming connections for the program:

- macOS: System Settings, Network, Firewall, Options. Add the program and choose
  *Block incoming connections*.
- Linux: refuse incoming connections on those ports, for example with
  `sudo ufw deny proto tcp to any port 21500:21579`.

Data2G is told to accept connections from this computer only.

## Call a Winlink gateway

```
hfmodem console peers refresh
hfmodem console mercury peers --open-now
hfmodem console mercury fly CALL --sense --send outbox --execute
```

`data2g` takes the place of `mercury` for Data2G. `hfmodem pat mercury CALL --mbox ~/mail`
does the same through [Pat](README-pat.md). Winlink's own web page
lists these gateways under VARA, but a VARA modem cannot connect to them.

## Encryption

Mercury can encrypt a contact. The station starts it with encryption off, and an amateur
station must leave it off.
