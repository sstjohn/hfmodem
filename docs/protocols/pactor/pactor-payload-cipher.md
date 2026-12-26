<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# PACTOR payload cipher interface

A Python package can encrypt the data fields of PACTOR packets by registering one
provider under the entry-point group `hfmodem.pactor.cipher`. hfmodem includes
none. Both stations need the same method.

```toml
[project.entry-points."hfmodem.pactor.cipher"]
example = "examplecipher:provider"
```

`provider` is an object with the members below. The package need not import
hfmodem.

It is off until the station file sets
[`answer_cipher_modes`](../../CONFIG.md) to `"all"` under `[protocols.pactor]`.
With `"none"` the provider is asked only `required`. Without a provider, or with
`"none"` and one that does not require encryption, transmissions are the same bit
for bit. The provider is loaded when the station starts.

An installed provider that cannot be loaded, or whose settings cannot be read,
counts as one that requires encryption: calls are refused and answered links
ended, with the reason, and no text goes out in the clear.
[ARDOP](../ardop/22-BURST.md) follows the same rule. A VARA provider has no
`required`: VARA refuses to place a call if its provider cannot be loaded or does
not give a mode, and answers an unencrypted caller in the clear. If the provider
could not be loaded, a warning says so at the start and on each such link.

## What is encrypted

The provider gets each packet's counted data field: after escaping, text
compression and fill, before the status byte and the CRC. It returns as many
bytes. The same field in the same form must give the same bytes, so a repeated
packet is bit-identical and receivers can still combine its copies. A packet cut
again for another speed is a new field.

Connect frames, status bytes, CRCs, control signals, a PACTOR-1 QRT's link address
and the PACTOR-2 callsign packet of a robust call do not go through the provider.

## Provider

| Member | Meaning |
|---|---|
| `ceiling(link)` | The highest PACTOR level, 1 to 4, whose every packet form the provider can serve on this link |
| `required(link)` | Whether a link that would be in the clear is ended instead |
| `open(link)` | The link's cipher, or None for a link in the clear |

`link` has `calling`, `called`, `local_is_caller` and `monitoring`. An answering
station opens the link before it has read who is calling, so `calling` is empty
then; `required` is asked again with the callsign if the link turns out to be in
the clear.

The link's cipher has:

| Member | Meaning |
|---|---|
| `mode` | None while the stations have yet to agree, `""` in the clear, otherwise a word shown to the operator |
| `seal(field, form)` | The field to send |
| `open(field, form)` | The field received, or `b""` when it holds only fill. A packet for which it fails is not acknowledged |
| `request()` | Supervisor blocks that a caller sends between its level digit and its callsign |
| `record(code, params)` | Takes a supervisor block from the peer. Returns the blocks to answer with, and None or a function for slow work |
| `turned()` | The peer has taken the turn after this station's sending |
| `progress()` | The peer has sent text while `mode` was None |

`form` is a named tuple:

| Item | Meaning |
|---|---|
| `pactor` | 1 to 4 |
| `speed` | Speed level from 1. In PACTOR-1, 1 is 100 Bd and 2 is 200 Bd |
| `long` | A long packet |
| `turn` | A changeover packet |
| `status` | The status byte as sent |
| `empty` | Nothing but fill. Known only when sending |

`seal` and `open` run while a packet is due and must be quick. The provider's
`open(link)` and the function from `record` run on another thread, so no answer
waits for them. `ceiling` and `required` are called while a call is answered and must
be quick too. If the others take more than 15 seconds, or the link has not been opened
when its first packet is due, the link is ended.

A `ValueError` from any member carries a message for the operator; of any other
exception only the type is shown. Either ends the call or link. The last packet is still
repeated until it is acknowledged, then the station says goodbye.

## Links

- A line beginning `ENCRYPTION:` says whether the link is encrypted before any
  text is sent. If the provider's ceiling is below the station's, a second line
  names the level the link stays at.
- Text written before `mode` is known, or before the caller has named itself,
  waits. When the link ends first, its bytes are counted in the log as not sent.
- While `mode` is None and this station has the turn, it sends its blocks and then
  hands the turn over.
- The station that answers a setup repeats its blocks in the clear until it hears the
  peer take the turn, cut again if the speed changes. Bytes already read in the clear are
  recognised in such a packet, which is not given to `open`.
- `MODE` text compression works as on any other link.
- The burst lines of the console show the text of each packet as it was before `seal`
  and is after `open`, at every level. A packet that was encrypted on the air is
  marked `encrypted`, there and in `events.jsonl`.
- An answering station ends the link when the first packet it opens is not text:
  the caller has another key, or is in the clear.
- A data packet that has not been through `seal` is never sent on a link that is
  encrypted or has yet to agree. The link ends instead.
- Each station sends its callsign once in CW after the link ends, including
  a local stop, a lost link or a peer disconnect, whatever `CWID` says.
- An empty 3-byte field is sent with a coded data type, so that it can be told
  from text.

## Monitor

`python -m hfmodem.shrike.monitor` opens one cipher for a PACTOR-1 to PACTOR-3 link
it has heard from the connect on, with `monitoring` true, and calls only its
`open`. A link whose first packet names its caller in the clear is shown as
received. So is one that the key does not fit, with a line that says so.

## Limits

A calling station cannot see that the peer has another key; the text it receives
is then unreadable. Below PACTOR-4 a goodbye acknowledges the packet it answers, also
when that packet could not be opened.
