<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Winlink Modem Host Interface

The Winlink Modem Host Interface (WMHI) is a proposed common interface between mail programs and
software modems. hfmodem offers WMHI 1.1 for VARA, ARDOP with Burst, PACTOR, Mercury, Data2G,
Aether HF, Ion HF, OHF 2800 and MODEM73. It is experimental: the interface is a draft, and hfmodem follows it as it changes.

## Turn it on

Give the mode a control port. Its data port is the next one.

```toml
[protocols.ardop]
enabled = true
host = "ardop"
cmd_port = 8515
data_port = 8516
wmhi_port = 8500
```

WMHI is off without `wmhi_port`. It listens on this computer only. Each mode needs two ports of its
own.

The mode's usual ports go on working. One program has the modem at a time: while a WMHI host is
attached, the usual ports close new connections at once, and a WMHI host is turned away while
a program is attached there or the station's chat has the modem. ARDOP's `VERSION` reply ends with
`WMHI=<port>` while WMHI is on.

PACTOR's usual interface is the PTC's serial name. The name is not there while a WMHI host is
attached, and comes back when it leaves.

## One port for every mode

A `[wmhi]` table puts several modes behind one pair of ports. The station then listens in all of them
on one frequency, and the host has the call whichever mode it comes in.

```toml
[wmhi]
port = 8490
```

| Key | Default | Meaning |
|---|---|---|
| `port` | 0, off | The control port. The data port is the next one. |
| `modes` | every enabled mode of the table below | Which modes answer there, as in `["vara", "ardop", "pactor"]`. |
| `calls_in` | the first of `modes`, or VARA | The mode the host's `CONNECT` uses until it names another. |

Each mode is set up under its own `[protocols]` table as usual, and its `wmhi_port` may be left out.
The modes are lent together: a host is turned away while a program has any of them, and no program
gets one while a host is attached here.

`BW<n>` holds each mode to its own widest up to n. A mode with nothing that narrow neither answers nor
calls: Ion HF is 2450 Hz wide and nothing else, so it needs `BW2450` or more. `BW2800` leaves every
mode at its widest. A narrower caller is answered at its own width.

`MYCALL` is for every mode. One that cannot use a call, or that has failed, is left out and the
station's log says so. The first mode to answer has the channel, and the others rest until that
contact is over.

Two words go beyond the draft, and `FEATURES` has `MODES` where they are understood. A host that
does not use them sees one ordinary modem.

| Host | Modem | |
|---|---|---|
| `MODES` | `MODES VARA ARDOP PACTOR` | The modes behind this port. From then on `MODE <name>` comes before each `PENDING` and `CONNECTED`. |
| `MODE ARDOP` | `OK` | `CONNECT` uses this mode from now on. It is `WRONG` during a call or a session. |

```text
> MODES
< MODES VARA ARDOP MERCURY DATA2G AETHER ION OHF2800 MODEM73 PACTOR
> LISTEN ON
< OK
< MODE ARDOP
< PENDING 20000
< MODE ARDOP
< CONNECTED K1ABC N0CALL 2000
```

## What each modem offers

| Mode | `NAME` | `BW` | `FEATURES` |
|---|---|---|---|
| VARA | `hfmodem-VARA` | 500, 2300, 2750 | `BUSY` |
| ARDOP | `hfmodem-ARDOP` | 200, 500, 1000, 2000, and 2400 with Burst | `CWID` |
| PACTOR | `hfmodem-PACTOR` | 500, and 2400 from level 3 | |
| Mercury | `hfmodem-Mercury` | 500, 2300, 2750 | |
| Data2G | `hfmodem-Data2G` | 500, 1200, 2300 | `BUSY` |
| Aether HF | `hfmodem-Aether` | 500, 2300 | |
| Ion HF | `hfmodem-Ion` | 2450 | |
| OHF 2800 | `hfmodem-OHF2800` | 500, 2800 | |
| MODEM73 | `hfmodem-MODEM73` | 2400 | |

`KEYING` is always `MODEM`: the station keys the radio.

## A session

A host connects to the control port, sends `CAPABILITIES` first, then `MYCALL` and `BW<n>`, and
connects to the data port. `DATAREADY` says that connection is taken. Then it calls, or sends
`LISTEN ON` and waits.

```text
> CAPABILITIES
< CAPABILITIES WMHI=1.1 PROFILE=HF NAME=hfmodem-Mercury VER=0.10.5 KEYING=MODEM BW=500,2300,2750
> MYCALL N0CALL
< OK
> BW2300
< OK
< DATAREADY
> CONNECT N0CALL W1AW
< OK
< CONNECTING 120000
< CONNECTED N0CALL W1AW 2300
< BUFFER 512
< BUFFER 0
> DISCONNECT
< OK
< BUFFER 0
< DISCONNECTED
```

The data connection has the session's bytes and nothing else. `BUFFER` counts the bytes the other
station has not acknowledged. To end a session, the host closes its side of the data connection and
sends `DISCONNECT`, in either order; the link closes when every byte is acknowledged. Each session
uses up its data connection, and the next needs a new one.

| Before `DISCONNECTED` | Meaning |
|---|---|
| nothing | Every byte was acknowledged |
| `SESSIONFAILED DATA_LOST` | The link was closed with bytes unacknowledged |
| `SESSIONFAILED DELIVERY_FAILED` | The link failed |
| `SESSIONFAILED DRAIN_TIMEOUT` | The link was not closed 58 seconds after the host asked |
| `SESSIONFAILED ABORTED` | The host sent `ABORT` |

A session ends with `DISCONNECTED` alone only when the other modem acknowledged everything.

A stopped call or session ends when the modem's last transmission does, so `DISCONNECTED` can take
some seconds. Until then `CONNECT` is answered `WRONG`, and `ABORT` ends a slow goodbye.

`MYCALL` takes one to five calls, and `CONNECT` may use any of them. What a WMHI host sets lasts
until it leaves. ARDOP and the PTC then have the settings their usual host gave them.

## From Python

`hfhost.wmhi` is a client for any modem with this interface.

```python
from hfhost.wmhi import WmhiClient

with WmhiClient(8500) as modem:
    modem.configure("N0CALL", width=2300)
    modem.connect("W1AW")
    modem.send(b"73\r")
    modem.finish()
```

`finish` raises `SessionFailed` unless the other modem acknowledged everything. On a port over several
modes, `modem.modes()` gives them, `modem.call_in('ARDOP')` picks the one `connect` uses, and
`modem.mode` is that of the latest contact.

## Choices where the draft may decide otherwise

- **Widths.** `BW` lists the widths each modem has, 2300 and 2750 among them.
- **PACTOR's levels.** 500 is PACTOR-1 and 2. 2400 goes up to the station's own highest
  level: PACTOR-3, or PACTOR-4 with `options.mylevel = 4` under `[protocols.pactor]`. That one
  setting decides, and a MYLevel a program sets on the PTC does not. A station set to level 1 or 2
  offers 500 alone. `CONNECTED` gives the width the host chose, since a PACTOR link
  begins at 500 and widens.
- **Choosing a modem.** Each mode has its own pair of ports, and `NAME` says which modem it is. The port
  for every mode has the `NAME` `hfmodem`, and `MODES` and `MODE` are not in the draft.
- **Encryption.** WMHI has no command for it. A link follows the station's `answer_cipher_modes`
  and the installed payload cipher.
- **Compression.** `COMPRESSION` is accepted and changes nothing. VARA and PACTOR compress text, Mercury,
  Data2G, Aether HF and OHF 2800 compress for themselves, and ARDOP, Ion HF and MODEM73 do not compress.
- **The time to connect.** `CONNECTING` is 120000 for every mode. A call still going two seconds
  before that is ended.

## Limits

`RETRIES`, `PTTREADY`, `CHAT ON` and `CONNECT` with `VIA` are answered `WRONG`. Mercury, Aether HF, Ion HF, OHF 2800, MODEM73,
PACTOR and ARDOP do not report a busy channel. Managed hosts do not offer WMHI, so PACTOR has it on
macOS and Linux. The Mercury and ARDOP sessions checked were over simulated audio, and the PACTOR
sessions over a simulated link. The port for every mode was checked over simulated audio alone, with a
caller in each mode.

HF packet and Robust Packet have no WMHI, so they are not behind this port. Programs reach them over
[KISS, AGWPE or the Tracker interface](HOST-COMPATIBILITY.md).
