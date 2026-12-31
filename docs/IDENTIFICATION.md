<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Station identification

From the first call offer through the end of the link, the station clock
and CHAT leave the channel to the contact. They never hold data,
take a turn or break in to identify. This includes BBS, mail and encrypted
links. At the keyboard, type your call when you want to identify.

Each station identifies once after the link, with the station that ended it
going first. The other station listens for up to eight seconds for the ID
to start, then lets it finish, up to one maximum key time from onset.
ARDOP and Burst use their own five-second delay after sending END.
After loss or no answer, leave room for retries before identifying if
anything went out unnamed. A new call can go ahead of a waiting ID. An
unanswered ARDOP call sends no ID: its connect request carries both
callsigns. A separate Morse callsign is still sent.

After `ID_INTERVAL_S` (540 seconds), unattended ARDOP and Burst send a
digital ID without Morse just before the station next sends data of its
own. Answers go out on time, even when a Burst acknowledgement carries
data too. No ID precedes an idle frame, poll or goodbye, or goes between
Burst offers. A station that only receives identifies once after the link
closes. Mail, an unattended BBS and a program on the ARDOP port use this
rule. An operator at the chat keyboard disables the interval ID.

Every MODEM73 AX.25 frame names its source. The station counts it for
identification when the base call matches the station ID. A separate ID
callsign still needs its own identification.

OHF 2800 names the station in its disconnect or in the identification
frame sent in reply. That covers the closing ID when the callsign matches
the station's ID. A separate ID callsign still needs its own identification.

Data2G sends its native callsign message at intervals and on close.
The listener marks an attended chat for the modem and clears that mark
on transfer to a BBS or mail. The current Data2G modem still sends the
interval message even in an attended chat.

Calls and answers, callsigns in protocol frames such as AX.25, chat openings,
operator sign-offs, Winlink login, beacons and CQs are unchanged. `SENDID`
works when idle. Sabir names the station in DISC or DISC_ACK and has no
separate closing ID. The unlinked RTTY answerer includes `DE CALL`
in an over it already has to send and never keys an over just to identify.

With `[station] id_reminder = true`, chat prompts once per interval and a
long VARA or PACTOR mail run reports once that identification follows at
link end, on screen only (default `false`).

With `[station] id_in_mail = true`, either end of a PACTOR or VARA mail link
sends `; TARGET DE CALL` with its next `FC` or `FF` once `id_interval_s` has
elapsed since link-up or confirmation of the previous line.

## Separate CW and digital callsigns

PACTOR, VARA, ARDOP and Robust Packet calling attempts can use a digital
tactical callsign while closing with a different station callsign.

```toml
[station]
mycall = "TACTIC"
idcall = "N0CALL"  # replace with your station callsign
```

`mycall` remains the digital caller, including link setup, Winlink login and
message identity. Protocol callsign format restrictions still apply. This
feature does not create a separate Winlink account identity.

The CW call resolves in this order: `--idcall CALL`, `IDCALL` environment,
`[station] idcall`, then the attempt's effective digital `mycall`. Omitting
`idcall` preserves the existing identity. An empty TOML `idcall` means omitted;
an explicitly empty CLI or environment value is an error. CW calls use ASCII
letters, digits and `/`, normalized to uppercase with outer whitespace removed.
Internal whitespace, Unicode and SSIDs such as `-1` are rejected; provide an
explicit CW callsign when the digital call contains an SSID. No suffix is
silently removed. A selected station file needed to resolve identity must load
successfully; an explicit CLI or environment CW override bypasses that lookup.

The console accepts the option for both flights and campaigns:

```sh
MYCALL=TACTIC hfmodem console pactor fly PEER --sense --dry-run --idcall N0CALL
MYCALL=TACTIC hfmodem console vara fly PEER --bw 2300 --direction rx --sense --dry-run --idcall N0CALL
MYCALL=TACTIC hfmodem console ardop fly PEER --sense --dry-run --idcall N0CALL
```

Replace the example calls and peer with your actual station and destination.
The same `--idcall` reaches `tools/onair.sh pactor`, `pactor-answer`, `vara`,
`vara-mail`, `ardop-mail`, `rpr-mail`, `mercury-mail`, `data2g-mail`, `aether-mail`, `ion-mail`, `ohf2800-mail`, `modem73-mail`, `sabir-mail`, the chat verbs, and their calling Python
entry points. Identity options must be spelled completely (`--mycall`,
`--idcall`); these entry points do not abbreviate options. Final passthrough
identity options take precedence over console-native values. Console plans
record both identities and the CW source, and freeze both `MYCALL` and `IDCALL`
in the child environment. Final passthrough identity options keep their
precedence and their position in argv. An absent conventional `station.toml`
remains absent; an explicitly selected missing configuration is an error.

When the calls match, `--cwid-optional` suppresses the closing ID on VARA
and ARDOP, and on PACTOR after an unencrypted link comes up. A distinct
station callsign overrides this option.
Startup output states both calls and explains this override.

Identity is validated before modem devices or arming. The scoped shell
launchers prevalidate before their CAT/audio setup and freeze the calls before
any channel wait. Closing IDs obey the transmitter's drive and key duration
limits and the PACTOR peer timing guards.
On refusal or shutdown unwinding, the manual-identification warning names the
CW call; unwinding never starts another transmission. A longer CW call can
still exceed the configured maximum key duration and require manual ID.

An older modem snapshot without separate-identity support is refused by the
shell before CAT/audio setup. A qualified console plan with distinct calls also
checks that its snapshot modem imports the identity module before claiming or
preparing the rig. VARA validation follows its script's existing choice of its
own package tree; PACTOR and ARDOP validation follows their child import path.

The station ID interlock also uses `station.idcall`,
falling back to `station.mycall`, with validation before audio/PTT startup.
That process uses its configuration only, without `IDCALL`/`MYCALL` overrides.
`id_mode = "none"` disables automatic identification. Explicit host requests
such as `SENDID` and `CWID 4 2` still work.

Bare `tools/onair.sh ardop` host sessions, generic host `MYCALL` commands,
Sabir/Bateleur beacons, and waveform preview tools keep their own
identity behavior and add no closing CW.

## Closing ID after PACTOR

PACTOR sends no automatic ID while linked. It never inserts text, a frame
or Morse, breaks in or takes a turn to identify.

After the contact or an unanswered call, `[station] id_mode = "mode"` (the
default) sends one 100 Bd unproto ID, `de CALL\r`, using `idcall` if set.
Both unproto and Morse respect the peer's answer slots and listen a full
cycle after loss or no answer. If unproto cannot key, Morse is the fallback.

`"cw"` selects Morse and `"none"` disables the ID, also after an encrypted
contact. Otherwise an encrypted contact closes with Morse, even on link loss
or a local stop. A host's `CWID 4 2` and `--id-only` ask for Morse and get it
whatever `id_mode` says. Calls without a station file use Morse.

## ARDOP and Burst

A complete modem ID frame naming this station settles both the chat and
station clocks. They allow up to 50 seconds after release for a pending
frame before falling back to Morse. If only the closing wait remains,
`ABORT` or host loss sends the pending frame immediately.

After an abort during the link, ARDOP sends the frame five seconds later
if anything went out since the last ID. Connect requests, Burst calls and
pings already carry the callsign.

A Burst peer is told of the abort first, and the ID then follows twelve seconds after the last time
it was told. The peer wait on a closing ID is bounded at 590 seconds
from the first unidentified transmission. A later contact's ID covers both
contacts. Retuning drops a pending ID for the old frequency.

## CHAT over VARA identification schedule

Outside a link, `[station] id_interval_s` runs from the first transmission
since identification. The default is 540 seconds and zero disables the timer.
When identification is enabled, `closing_cwid` applies in every profile.

Any transmission that carries the station's call decodably identifies it once
it completes: CQ frames (including the plain beacon), advanced beacon text,
`/all` frames by their AX.25 source address, and the setup frame of a link we
call. Chat text naming the call, such as our opening `de W9SSJ <R+06>`, restarts
the clock once the host has it: the modem delivers queued text in order or
the link fails, but BUFFER names no write, so no report can say when the text
left. Text never stands in for the closing ID; the QSO's transmissions still owe
it. Connect requests and responses carry only a hash of the call, and ARQ data,
ACK, keepalive and disconnect frames carry none, so they do not identify the
station. With a distinct CW call, only frames and text naming that call count.

Outside a link the ID is CW, at a quiet point on the frequency of the
latest transmission between CQ cycles. Retunes, band and slot changes, QSY, a
new CQ and the end of a beacon or CQ do not trigger an ID. Quit sends
any CW ID still owed when the host is open and the key reads
LOW. Otherwise, as on error unwinding, it reports the unidentified
transmissions for the operator to identify by hand.

`[station] closing_cwid = false` turns off the end-of-QSO CW ID when the
digital and CW calls match; a distinct CW call keeps it on. The QSO's
transmissions stay on the `id_interval_s` clock and the quit ID still applies.
