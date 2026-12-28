<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Monitor JSON

A single-mode monitor can write what it heard in a recording as JSON, for a program to
read. This page gives the command, then the lines it writes, then what each mode fills in.

## Command

```sh
hfmodem console ardop monitor --wav contact.wav --json heard.jsonl
```

`--json -` writes to standard output. The recording is a 48 kHz, 16-bit, mono WAV. No
station file, radio or capture folder is used, and the same file always gives the same lines.

The exit status is 0 when the whole file was read, 1 when it was not, and 2 when the
command was refused.

## Lines

Each line is one JSON object. `schema` is `hfmodem.monitor` and `version` is `1` in all of
them. A new field does not change the version; a changed or removed one does.

### Transmissions

There is a line with `record` set to `transmission` for each transmission heard, in order of
start. Repeats have their own lines. Every field is always present, and is null when the
monitor does not know it.

| Field | Meaning |
|---|---|
| `mode` | The monitor's mode |
| `start_sample` | Where it starts, at 48 kHz from the start of the file |
| `end_sample` | Where it ends, on the same scale; null if the file ends first |
| `start_is` | What `start_sample` marks: `leader`, the start of the leader or preamble; `first_symbol`, the first symbol after it; `slot`, the start of the time slot; `detected`, the place where the receiver found it |
| `kind` | The mode's own name for the transmission |
| `frame_type` | The mode's number for it |
| `check` | true if its checksum, error correction or majority vote passed, false if not, null if it has none or the monitor cannot tell |
| `payload_hex` | The user's bytes, after error correction and before decompression; only when `check` is true |
| `text` | Its text, in modes that send text |
| `caller`, `target` | The station that called and the one it called |
| `sender` | The station that sent this |
| `sender_from` | How the sender is known, below |
| `session` | The session number on the air |
| `offset_hz` | Tuning error |
| `snr_db` | Signal to noise, as the mode measures it |
| `quality` | The mode's own 0 to 100 score |
| `detail` | Facts of this mode only |

`sender_from` is one of:

- `callsign`: the transmission names its sender.
- `answer` or `frame type`: only the called station sends this.
- `session`: an offer whose session number belongs to a call heard before.
- `turn`: it followed the other station's transmission directly.
- `repeat`: it repeats a transmission whose sender is known.
- `frequency`: the two stations are tuned apart.
- `byte counts`: its stream positions fit one station only.

### Last line

The last line has `record` set to `end`.

| Field | Meaning |
|---|---|
| `samples` | Samples read |
| `completed`, `error` | Whether the whole file was read, and if not, why |
| `mode` | The monitor's mode |
| `hfmodem`, `commit`, `modified` | Version; in a source checkout also the commit, and whether files differ from it |
| `receivers` | The decoders that ran, with their options |

## Modes

### ARDOP

Kinds are the ARDOP frame names, such as `ConReq500M`, `4PSK.500.100.E` and `DATAACK`.

- `start_sample` is the first symbol of the frame type. The leader is before it, usually 240 ms.
- `end_sample` follows from the frame type. The trailer is not counted.
- `DATAACK`, `DATANAK`, `BREAK`, `IDLE`, `DISC`, `END` and the rejections carry no check.
- When `check` is false, only the frame's header was read. It may be noise.
- `session` is 255 in connect requests, pings and IDs, which belong to no session.
- The stations of a session are known once its connect request has been heard.
- `detail.combined` marks a frame read together with an earlier copy of it.
- Of two transmissions that overlap, at most one is read. Two less than 30 ms apart may be
  read as one.

### ARDOP Burst

Burst is part of the `ardop` monitor. One line is everything a station sent before it
stopped, even if it held several frames.

- Kinds are `burst-offer`, `burst-accept`, `burst-data`, `burst-ack`, `burst-poll`,
  `burst-closing`, `burst-closed`, `burst-abort`, and `burst-control` for a control frame
  that was not read.
- `start_sample` is the start of the preamble, and `frame_type` is the format number.
- `detail.blocks` holds each data block read and its position in the sender's stream.
  `detail.blocks_sent` counts all of them.
- On an encrypted link `payload_hex` is null, and the blocks hold the encrypted bytes.
- A link joined late has no callsigns unless the stations were named earlier in the file.

### Other modes

`end_sample`, `session`, `quality` and `frame_type` are null unless listed.

| Mode | What has a line | Also known |
|---|---|---|
| `pactor`, `pactor4` | Packets, control signals, PACTOR-1 connects | Packet payload and check; `detail` has protocol, level and status; the target of a connect. Two transmissions of one kind within 0.8 s, from different links, have one line |
| `vara` | Handshakes, control signals, overs | Check of decoded overs, never their payload; callsigns in handshakes, if on the saved gateway list |
| `packet`, `rpr` | AX.25 frames that pass their check | Sender, target, payload; whole frame in `detail.frame_hex` |
| `data2g` | CQs, IDs, connect requests and their answers | Caller, target, sender, S/N |
| `mercury` | CQs, connect requests, answers, disconnects | Caller, sender, end, S/N |
| `aether` | Every frame that passes its check | Payload, session, stations of a connect request, end, S/N |
| `ion` | Calls, answers, data, controls | Payload, stations of a call, end, S/N |
| `ft8`, `wspr` | Messages; the file must start with a slot | Text, sender, target, S/N; `detail.late_s` is the start against its usual time |
| `ohfd` | Messages; the kind is OHFD30, OHFD60 or OHFD120 | Text, sender, check, end, S/N |
| `ale` | Calls | Sender, target, text, end, S/N |
| `selcall`, `dsc` | Calls | Sender, target, end |
| `hfdl` | Bursts that pass their checks | Burst bytes, S/N |
| `selcal` | Codes | Text |

The remaining modes send continuous text or bits, or join several transmissions into one
message. They refuse `--json`.
