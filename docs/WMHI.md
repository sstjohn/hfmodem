<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Winlink Modem Host Interface

The Winlink Modem Host Interface (WMHI) is a proposed common interface between mail programs and
software modems. hfmodem offers WMHI 1.1 for VARA, ARDOP with Burst, PACTOR, Mercury, Data2G,
Aether HF and Ion HF. It is experimental: the interface is a draft, and hfmodem follows it as it changes.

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

`KEYING` is always `MODEM`: the station keys the radio.

## A session

A host connects to the control port, sends `CAPABILITIES` first, then `MYCALL` and `BW<n>`, and
connects to the data port. `DATAREADY` says that connection is taken. Then it calls, or sends
`LISTEN ON` and waits.

```text
> CAPABILITIES
< CAPABILITIES WMHI=1.1 PROFILE=HF NAME=hfmodem-Mercury VER=0.10.2 KEYING=MODEM BW=500,2300,2750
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

`finish` raises `SessionFailed` unless the other modem acknowledged everything.

## Choices where the draft may decide otherwise

- **Widths.** `BW` lists the widths each modem has, 2300 and 2750 among them.
- **PACTOR's levels.** 500 is PACTOR-1 and 2. 2400 goes up to the station's own highest
  level: PACTOR-3, or PACTOR-4 with `options.mylevel = 4` under `[protocols.pactor]`. That one
  setting decides, and a MYLevel a program sets on the PTC does not. A station set to level 1 or 2
  offers 500 alone. `CONNECTED` gives the width the host chose, since a PACTOR link
  begins at 500 and widens.
- **Choosing a modem.** Each mode has its own pair of ports, and `NAME` says which modem it is.
- **Encryption.** WMHI has no command for it. A link follows the station's `answer_cipher_modes`
  and the installed payload cipher.
- **Compression.** `COMPRESSION` is accepted and changes nothing. VARA and PACTOR compress text, Mercury,
  Data2G and Aether HF compress for themselves, and ARDOP and Ion HF do not compress.
- **The time to connect.** `CONNECTING` is 120000 for every mode. A call still going two seconds
  before that is ended.

## Limits

`RETRIES`, `PTTREADY`, `CHAT ON` and `CONNECT` with `VIA` are answered `WRONG`. Mercury, Aether HF, Ion HF,
PACTOR and ARDOP do not report a busy channel. Managed hosts do not offer WMHI, so PACTOR has it on
macOS and Linux. The Mercury and ARDOP sessions checked were over simulated audio, and the PACTOR
sessions over a simulated link.
