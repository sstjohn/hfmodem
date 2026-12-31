<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# SITOR mode A

SITOR-A is two-way radiotelex: maritime telex over radio, and AMTOR's ARQ mode on the amateur bands. One station sends
three characters, the other answers with one signal that asks for the next three or for the same three again, and so
on every 450 ms until the text is through. lanner is either station: it calls and answers, sends and receives.

100 baud, 170 Hz shift, centred on 1700 Hz audio, higher frequency for B. The dial, on upper sideband, is 1.7 kHz below
the assigned frequency.

SITOR-A in lanner is experimental; see [Tested](#tested) and [Limits](#limits).

## From the console

```sh
hfmodem console sitor-a station --address 32610 --answerback "32610 SHIP X" --freq 8375.3 --dry-run
hfmodem console sitor-a station --address 32610 --answerback "32610 SHIP X" --freq 8375.3 --execute
```

It answers calls to its numbers by itself, unless `--no-answer`. In a contact, a typed line is sent as text.

| Command | |
|---|---|
| `/call 3000` | Call a station |
| `/over` | Hand the traffic over once our text has gone. The other end sees `+?` |
| `/break` | Take the traffic |
| `/wru` | Ask for the other end's answerback |
| `/bye` | End the contact once our text has gone |
| `/abort` | Stop at once |

`DELIVERED` appears when the other station has confirmed everything sent so far.

The console prints the event log path. Logs and recordings go under `captures`
in the data directory unless you set `[audio] capture_dir`. Use `--log-dir PATH`
to put the log and plan in a new folder.

## Chat and the BBS

`console chat` answers SITOR-A beside its other modes and calls with it:

```text
/call N0CALL sitor
/call N0CALL sitor as NALL
/call N0CALL sitor as 32610
```

A station's four letters are the first of its callsign and the last three, so `N0CALL` answers to `NALL`; `as` calls
another set, or a number. Each end sends its callsign on connecting, every nine minutes and at the end. A caller who
doesn't is asked for it, up to three times, and then let go. Calls with a prefix or suffix, such as `VE3/W1AW` and
`W1AW/P`, are read whole.

Four letters don't say who sends them. When a contact breaks off and a station calls back, nothing meant for the lost
caller is sent until this one has given the same callsign. If it is somebody else, the old contact ends, the console
says how much was not sent, and a new contact begins.

The traffic changes hands by itself. Type a line and it goes once the other end has finished.

Any callers, with a telex machine or a program, can type `BBS`, read the board and play its games. Everything is in
capitals and the telex alphabet: letters with accents lose them, and brackets and quotation marks turn into the
nearest there is. Pages are at most 240 characters, about 40 seconds. The greeting says that the link is slow. There
is no Winlink mail over SITOR-A, and no CQ, beacon or broadcast.

## Station numbers

| Number | Whose | Call |
|---|---|---|
| 4 digits | a coast station | four signals |
| 5 digits | a ship | four signals |
| 9 digits | a maritime mobile service identity | seven signals; each end then learns and checks who the other is |
| 4 letters | an AMTOR station, commonly taken from the callsign | four signals |

A station may have several. Calling a nine-digit number needs one of your own, because the call sends it. A
four-signal call doesn't say who is calling, so ask with `/wru`.

## Timing

The caller sends for 210 ms, and the answer has to be back, read and acted on in the 240 ms before the next block. The
answer itself takes 70. That leaves 170 ms for four things: the called station's turn from receiving to sending, the
calling station's turn, and the trip each way.

The table below is for a 40 ms `settle_s`. lanner works out its own turn from the sound card and `[rig.ptt] settle_s`:

- calling: card loop + 13 ms
- answering: card loop + 25 ms, or half the card's own part + `settle_s` + 12 ms if that is longer

The card loop is the latency the station measures when it opens the card, plus `[audio] tx_latency_ms`. `STATUS` shows
both numbers for the station as it runs.

| Card loop at each end | Calling | Answering | Left for the path, one way |
|---|---|---|---|
| 30 ms (15 + 15) | 43 ms | 60 ms | 30 ms, 9,000 km |
| 44 ms (24 + 20) | 57 ms | 69 ms | 19 ms, 5,700 km |
| 55 ms (35 + 20) | 68 ms | 80 ms | 8 ms, 2,400 km |
| 65 ms or more | 78 ms | 90 ms | none |

A slow card can still work a quick station: what counts is the two ends together. If the other station answers too late
for this one, the call ends and says by how much.

PTT rises `settle_s` before the audio when there is time for it, and about 35 ms before at the longest distances. It
drops when the last of the audio has left the card. Key by a serial line: a CAT command takes too long.

`reply_ms` sets the answering turn by hand. More makes PTT earlier and the range shorter.

## On a station

```toml
[protocols.sitor]
enabled   = true
host      = "sitor"
port      = 8344
addresses = ["32610", "366000001"]

[protocols.sitor.options]
answerback = "32610 SHIP X"
```

| Option | Default | |
|---|---|---|
| `answerback` | none | Sent when the other end asks who we are |
| `answer` | `true` | Answer calls to our numbers |
| `rephase` | `true` | Restore a contact that breaks off |
| `quiet_s` | 300 | Close a contact after this long without text either way; 0 never does |
| `reply_ms` | worked out | The answering turn, 10 to 150 ms |

The port takes one application at a time and speaks ASCII lines. Commands are answered `OK ...` or `ERR reason`.

| Command | |
|---|---|
| `CALL number` | |
| `SEND text`, `LINE text` | Queue text; `LINE` adds a line end. `\r`, `\n`, `\a` and `\\` are escapes |
| `OVER`, `BREAK`, `WRU`, `BYE`, `ABORT` | As on the console |
| `STATUS`, `VERSION` | |

| Event | |
|---|---|
| `LINKED number` | A contact has begun; no number if the caller didn't give one |
| `RX text` | Received text, a line at a time |
| `SENDING`, `RECEIVING` | Who has the traffic now |
| `DELIVERED` | Our text is confirmed |
| `REPHASING`, `RESUMED text` | The contact broke off, and came back. After a four-signal call to us, `text` is what was left of ours: it is not sent, since another station may have called. Make sure who it is and send it again |
| `TX REFUSED reason` | The station didn't let a burst out; the contact goes on if it can |
| `ENDED reason` | |

When a CW callsign falls due during a contact, the station sends it and the contact picks up afterwards.

## With digital selective calling

A maritime DSC call can propose teletype ARQ on a working frequency. Once it is agreed, put the dial 1.7 kHz below that
frequency and call the station here by the nine-digit number from the DSC call. The two are separate modems:
neither starts the other, and which station makes the SITOR call is for the operators to agree.

## Tested

| Against | Result |
|---|---|
| hf 0.8, an independent AMTOR program | Whole contacts with either side calling, down to -5 dB and with up to 30 ms of path: text, turns and break-ins both ways, and the end. All text exact, also with the path cut for 4 s |
| Itself, in noise | 360 letters take 58 s on a clear channel and 76 s at -5 dB. At -7 dB the message doesn't get through in three minutes |
| Itself, in fading at 5 dB average | All text exact in good, moderate and poor channels |
| Itself, with words lost at random | All text exact, once each, with up to one word in ten lost |
| Itself, with the path cut for up to 20 s | Contacts resume with nothing lost |
| Two stations through the station's own card, arbiter and PTT code, with a pretend card and radio | Whole contacts with a 24 + 20 ms card and 0.3 to 20 ms of path, and with a 35 + 20 ms card nearby |

Signal to noise is in 3 kHz.

## Limits

- The tests above are over simulated audio.
- Shore stations send and listen on two frequencies. hfmodem uses one dial, so set split on the radio.
- hf calls with four signals, so seven-signal calls are tested between two copies of lanner.
- After a break of more than 14 s lanner restores a contact with lanner. hf starts afresh instead, and the three
  characters on their way at the time can be lost.
- The code can't catch every error: two wrong units in one letter can cancel. The runs above had about one wrong
  letter in 3,000 at -5 dB.
- If the other station falls silent, noise can very rarely pass for its answer, and three characters are lost.
- A station that calls again with four signals, just as we give up on it, can't be told from a new caller. The contact then
  starts afresh and can sit idle until `quiet_s`.
- Selective mode B, which sends one way to one station, isn't there. Collective mode B is, as
  [SITOR-B](README.md).
- There is no automatic traffic procedure: `GA+?`, `DIRTLX`, `KKKK` and the rest are for the operator or the application
  to type.
