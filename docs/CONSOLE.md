<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Console and operator tools

The console provides per-mode monitoring, including receive-only CHAT over PACTOR
for P1 broadcasts and RUP beacons, Winlink and RadioPost
mail calls and campaigns, CHAT over VARA, supervised voice and CW,
ALE/HFLINK, HF selcall, and a logbook with audio replay. The project remains an experimental prerelease for developers only. Successful live-radio
mail exchanges are established; the [status guide](STATUS.md) describes each mode.

## Install and exchange mail

Use Python 3.13 on macOS or Linux; Windows support is experimental.
Connect the radio's CAT and audio: one USB cable on many radios, such as the FTDX10, or CAT and an
external audio interface, as for the FT-891, whose USB connection does not carry audio.

Open Terminal and paste this block:

```sh
python3.13 -m venv ~/hfmodem-env
. ~/hfmodem-env/bin/activate
python3 -m pip install hfmodem
hfmodem console setup
```

A virtual environment also works on Linux distributions that protect their system
Python from pip installs. Live operation uses Hamlib (`rigctl` and `rigctld`), `flac`
for recordings, and `nc` for launcher connections; Linux also needs the PortAudio
system library. Setup checks the command-line tools and can offer to install missing
tools through Homebrew or apt, with your consent. Homebrew supplies `hamlib` and
`flac`, plus `netcat` if `nc` is missing. The apt packages are `libhamlib-utils`,
`libportaudio2`, `flac` and `netcat-openbsd`. If Linux audio discovery reports missing
PortAudio, install `libportaudio2` and rerun.

Choose the
FTDX10, the FT-891 or another radio by its maker and model, enter
your callsign, select your regulatory profile and US licence class where applicable,
and check the CAT/PTT and audio devices. Grid is optional; press Enter to skip it. A
single detected USB audio card can be selected automatically; a laptop's built-in
microphone is never chosen for you. Confirm whether to enable later calls.

On Windows, setup checks the input and output together and saves the first
[WASAPI mode](CONFIG.md#windows-sound-modes) that opens.
If Windows later refuses the format, run `hfmodem console setup` to repeat
just the sound check. Close any program holding the sound card first. If
setup clears the old timing, run `hfmodem console rig bench` again on a dummy load.

Use the radio's Enhanced serial
interface for CAT and its separate Standard interface for RTS PTT. Set CAT speed to
38400 baud, which the current launcher expects. Set the rig's own PTT menu to match
`[rig.ptt] line = "rts"` (default) or `"dtr"`.

Run `hfmodem mail` to open the station inbox. Follow
[Read and send mail](MAIL.md) to write to a board, CHAT station,
e-mail address, RadioPost account or Winlink mailbox. Use
`hfmodem mail plan` to see the routes and `hfmodem mail call` to
review one exchange before it starts.

To collect mail from a gateway with nothing queued, follow the
[RadioPost](console-radiopost.md#call-a-station) or
[Winlink](console-mail.md#choose-a-gateway) guide.

After confirmation, a guided gateway call sets the frequency, the data
mode and the saved RF power, initially 20 W, and reads each back. On an FTDX10 or FT-891 it also
sets the data audio route. It names any setting that your radio does not take by CAT, for you to set
by hand, and goes on. It keys the radio as your station file says: by CAT, by an RTS or DTR line, or by
VOX, which is too slow for PACTOR. The startup summary shows what will be set.

A radio with no CAT control can make mail calls too. Choose **A radio with no CAT control** in setup,
or give `--no-cat`. Each call shows the frequency, mode and power, and waits until you have set them.
Chat and the other modes that change frequency need CAT.

The launcher holds the station lock during preparation and the call; the radio
settings persist afterward. Audio drive remains provisional: watch the radio's
ALC during transmission and adjust drive for your own audio chain. Guided
FT-891 calls do not start an auxiliary witness recording by default.

On ARDOP, the first message data can wait about 20 seconds after connecting while hfmodem
learns whether the gateway has [Burst](protocols/ardop/22-BURST.md), its faster mode. The
screen says when it is waiting. `hfmodem console ardop peers` shows the stations you have had a
Burst link with. Add `--try-burst-more` to `ardop fly CHANNEL` at 500 Hz or wider to offer Burst up to
five times on this call without adding the station to the list unless Burst connects.

Use `hfmodem console ardop fly CHANNEL --bw 2400` to offer 2400 Hz Burst on a
2000 Hz channel. The legacy call stays at 2000 Hz. Watch for `ARDOP Burst at 2400 Hz`
or `ARDOP Burst at 2000 Hz` to see what the two ends agreed. In an offline
`hfmodem mail rehearse` session for ARDOP, use `--bandwidth 2400`.
The rehearsal also accepts `--recognize --wide` and carries both flags
into the command it prints. Run `hfmodem mail rehearse --help` for
the gateway, mode and callsign arguments.

## Subsequent calls and previews

In each new Terminal, activate the environment saved during installation.
Check waiting copies with `hfmodem mail out`. Use
[the planner](MAIL.md#plan-one-call) to check the next call.

Press `Ctrl-G` to close a mail link cleanly. The station finishes the frame on the
air, sends the disconnect and identifies. If the call has no answer yet, it stops
calling. A message the gateway has not taken whole stays in the outbox.

The screen shows the time limit when the call starts and confirms your request.
Press `Ctrl-G` again to see the time left. Only `Ctrl-C` cuts the close short
and releases PTT at once. The launcher gives an unresponsive modem up to 8 seconds
to stop after that interrupt.

On ARDOP, VARA, Robust Packet, Mercury, Data2G, Aether HF, Ion HF, OHF 2800, MODEM73 and Sabir, the first
`Ctrl-C` also asks for a clean close. On PACTOR and in the other modes it releases
PTT at once. While a pounce waits for its channel, `Ctrl-G` or `Ctrl-C` ends the wait.

On Windows there is no `Ctrl-G`, and on ARDOP and VARA the first `Ctrl-C` releases PTT at
once.

Read the transfer and teardown results. Mail the gateway has accepted may still be on its way to
the recipient.

```sh
hfmodem console setup --replace
hfmodem console peers refresh
hfmodem console pactor peers
hfmodem console log
```

Setup finds a radio by its maker and model in Hamlib's list, reads the dial to find
the CAT speed, and asks what keys it. The same in one line:

```sh
hfmodem console setup --radio 'Icom IC-7300' --ptt cat
```

[Use your own radio](YOUR-RADIO.md) covers setup, timing on a dummy load and sharing a
profile.

Rerun setup to change the station. On Windows the station file and data folder
are `%LOCALAPPDATA%\hfmodem\config\station.toml` and `%LOCALAPPDATA%\hfmodem\data`.
On Linux and macOS they are `~/.config/hfmodem/station.toml` and
`~/.local/share/hfmodem`, respecting `XDG_CONFIG_HOME` and `XDG_DATA_HOME`.
`HFMODEM_STATION` and `HFMODEM_DATA_DIR` select explicit alternatives.
Recordings go in `captures` under the data folder unless you set `[audio] capture_dir`.
The station file is the authority
for identity, rig, audio and transmit permission; `transmit = false` disables
station transmission. Keep credentials and recordings out of public commits.
See the [station guide](STATION.md) and [configuration reference](CONFIG.md)
for manual settings and audio calibration.

## Send a message and read received mail

Open [station mail](MAIL.md) with `hfmodem mail`. Use the
[Mail page](README-station.md#mail-in-the-browser) for the same inbox,
outbox and held mail in the browser.

For the combined Winlink and RadioPost view, `hfmodem inbox` still
accepts an ID starting with `wl:` or `rp:` and a unique prefix.
Add `--save DIR` to save attachments. The [Winlink](console-mail.md)
and [RadioPost](console-radiopost.md) commands keep their own IDs.

### Which mail system a call uses

On PACTOR, VARA, ARDOP (classic or Burst), Robust Packet, Mercury, Data2G,
Aether HF, Ion HF, OHF 2800, MODEM73 and Sabir, use `--mail wl` for Winlink or `--mail rp` for RadioPost
with `fly` or `campaign`.
Without it, a station listed for one system is called with that one. For a station listed for
both, or one you listed yourself, put your choice under `[station]` in the station file:

```toml
mail_system = "rp"
```

Check the system and the reason in the plan before calling. The
[message options](#advanced-messages-witness-and-power-options) follow
that choice. For example, preview an 8 KiB noise test through a station
listed only for RadioPost with

```console
hfmodem console aether fly KG9NI-2 --band 20 --sense --send noise:8k --dry-run
```

The common composer uses the [address and e-mail route](MAIL.md#address-a-message).

### How long a mail call may take

A VARA, ARDOP, RPR, Mercury, Data2G, Aether HF, Ion HF, OHF 2800, MODEM73 or Sabir mail call goes on for as long as the other station answers, up to 60 minutes.
Every frame it sends counts, a request to repeat included, so a slow link has the time it needs.
A station that answers for 7 minutes while no byte moves either way and the exchange stays at one
stage has its call ended.
The modem ends a link whose other station is gone, and a call that hears nothing for 600 seconds
ends in any case. `--mail-timeout S` changes the 600 seconds. For ARDOP, RPR, Mercury, Data2G,
Aether HF, Ion HF, OHF 2800, MODEM73 and Sabir the same timeout applies while connecting and starts again when the link comes up.
VARA has its own connect timeout.

When the limit or the VARA link itself ends a call, the screen shows why, what was moving, how much was left, and which
messages stay in the outbox.

## Advanced setup and checkout tools

`hfmodem console --help` lists every console command by task, and
`hfmodem console COMMAND --help` its options. In a source checkout the same
command is `tools/console`. Development installation uses:

```sh
python3 -m pip install -e ./packages/hfhost -e './packages/hfmodem[dev,radio,operator]' -e ./packages/creance
```

`dev` provides development checks, and `operator` optional LoTW certificate
signing. Sound-card and serial access are installed by default; `radio` is
retained as a compatibility extra. Live launchers use Bash. Optional LoTW
signing uses a callsign certificate exported from TQSL:
`python tools/logbook_view/lotw.py --p12 CERT.p12`. Supply
`--locations locations.json`, keyed by station grid, with string fields `DXCC` and
matching `GRIDSQUARE`, plus applicable `CQZ`, `ITUZ` and `US_STATE`. No country or
zone is inferred. Upload requires `--upload` and its explicit confirmation.

For legacy FT-891 launchers, export `CAT_PORT` and `PTT_PORT` to the actual
serial devices. Set `HAMLIB_BIN` only if Hamlib is outside `PATH`. Operator data
holds per-mode rosters, arm records, leases, campaigns and derived evidence.
`hfmodem console data init` creates empty rosters and keeps existing ones.
It also fetches the JS8 word list at a fixed revision and checks its hash.
If the download fails, the command reports it and continues. Run it again to
get the list. Data2G compression works offline.

## Which modes your computer can run

```sh
hfmodem console computer
```

It needs no radio, sound card or station file, and sends nothing. In a minute or two
it encodes and decodes signals of its own in every mode, at each width, and compares the
time taken with the time that the mode has to answer in:

```text
VARA 500 Hz          maybe      0.9 to 1.2 times the speed it needs
VARA 2300 Hz         no         0.7 times the speed it needs
ARDOP 500 Hz         yes        3.2 to 3.4 times the speed it needs
ARDOP Burst 2000 Hz  probably   1.3 times the speed it needs
```

| Answer | Meaning |
|---|---|
| yes | every run had at least twice the speed needed |
| probably | every run was in time |
| maybe | some runs were in time, or the mode takes over half the memory |
| no | no run was in time |

The check leaves out the first exchange in each mode. The PACTOR checks assume
40 ms for the transmitter to settle and 32 ms of notice for the sound card.
PACTOR-3 reads a short packet at speed level 6 and a long one at level 4.
On long cycles the receiver tries levels up to 4 before answering.

The speed counts both the answers in a contact and the listening between them. The last
lines say whether the computer can listen in every mode at once, as chat does, and which
modes to leave out if not: [Multimode chat](#multimode-chat) shows how.

The answer is for the computer as it is now. Other programs slow it down, so close them
first, and run it on the power supply that you'll operate from. It changes no settings,
and every mode stays available whatever it says.

## Stations to call

```sh
hfmodem console peers refresh            # every mode
hfmodem console ardop peers --refresh    # one mode, then its list
hfmodem console peers                    # where each list is, its source and its age
```

Each channel shows Winlink, RadioPost or both. A refresh reads the
[RadioPost directory](https://radiopost.org/data/directory.json) and rmsradar.ku0hn.radio, which
carries the Winlink gateway status feed. `--winlink` also downloads the list that
winlink.org serves, and `--csv FILE` reads one saved from there instead. A channel
in either Winlink source is listed. Where they differ, winlink.org's mode, bandwidth,
hours and town stand. An active Winlink station reported in the
last 48 hours, and `peers` shows how long ago. Gateways for other modems, which
Winlink lists under other service codes, are left out.

If the RadioPost directory is unavailable, saved RadioPost listings stay.
`console bbs` and `console rp peers` show RadioPost gateways.

`offset_hz`, `last_result`, notes and any other field you add stay, and so do your
channel IDs and their order. A station that no source lists is kept as inactive:
`peers --all` shows it and campaigns pass it by. Nothing is marked when a source
does not answer, and a bad reply changes no file. Downloads are reused for ten
minutes.

The lists are files named `peers.json`, one for each mode, in the operator data folder:
`HFMODEM_DATA_DIR` if set, `operator-data` in a checkout, or `~/.local/share/hfmodem`
for an installed hfmodem. A checkout or git worktree with no list copies the one from
the main checkout or the installed folder.

## Talking to a station

```sh
hfmodem console talk                 # who is around, newest first
hfmodem console talk N0CALL          # call one and talk
hfmodem console talk N0CALL --mode ardop --khz 7101
```

`console talk CALL` says in one line how it will call and waits for Enter. The
mode, dial and bandwidth come from the last contact with that station, then from
what was heard, then from the station lists. For a station nobody knows it asks
once, `vara 7103.2` for example, and remembers the answer. `--now` skips Enter,
and `--dry-run` prints the plan.

Type a line and press Enter to send it. `/bye` says goodbye, ends the link,
identifies and leaves. If the call is not answered, Enter tries the next way to
reach the station, or the same one again. Nothing is called without Enter.
If a link drops, each line the modem had not delivered is named. Once you are
linked again, Enter sends those lines, except to a BBS, which could take them for
commands.

The other end can be any of these, in any mode `console chat` runs:

| The other end | What it is sent |
| --- | --- |
| Plain text, or unknown | Lines of 72 characters at most, respelled in ASCII where that loses no letter |
| A CHAT station | Its records and tags, once it has sent one |
| A BBS or node | Each line whole, in ASCII; Enter alone sends an empty line |

On a CHAT calling frequency a station is taken for a CHAT station until it types
plain text, since those programs expect it. `/as plain`, `/as chat` or `/as terminal` corrects
a wrong guess during a contact, and `--as` does so before one. What a station
turned out to be is kept for next time in `stations.json` in the operator's data
folder. A character the other end cannot show is respelled,
and one with no spelling is reported.

Type your callsign in the conversation to identify. The console never inserts
it into your text. For optional prompts and the closing ID, see
[Station identification](IDENTIFICATION.md).

When both stations run hfmodem, `console talk N0CALL --find` looks for the other
one first. It sends a 4.5-second probe on up to four frequencies where the station
is known, twice on each, passing over any that is in use. The answer says how well
each end hears the other, and the console picks the modem from that and calls:

```text
N0CALL hears you; ARDOP chosen: 6 dB, steady: shortest turns
```

The other station answers if it has `recognize` on, below. With auto-answer on, it answers
probes addressed to its callsign with any SSID, at most three a minute to one station, and
only on a clear frequency. That a station answered is remembered. Naming a frequency with
`--khz` looks there alone. If the link drops after a successful search, Enter calls
again without another search.

`/move ardop` or `/move vara 7103.2` during a contact ends the link and calls back
that way. With another hfmodem station `/move` alone probes and picks. Before a move
to another frequency in the same band, a probe asks a station that answers probes to
go there too. It goes only if it has `recognize` and `upgrade` on, its contact with you
has just ended, its operator is not typing and its own limits allow the frequency.
`/move` sends no farewell text. If the other station needs to tune by hand, agree on
the frequency before moving. If the new way fails, the console calls once more on
the way that worked. If the other station declines a change on the same frequency,
the console tells you and calls back at once in the original mode.

If the other station may have missed the disconnect, the console asks by a probe whether it
is free, and without an answer waits until it must have given up: 80 s after VARA, 120 s
after the others. `/stop` gives up the call. Lines the other station had not received go
out on the next link.

Two settings let hfmodem stations do this by themselves. Both are off until you turn them
on, with `recognize = true` and `upgrade = true` under `[station]` in station.toml, or for
one run with `--recognize` and `--upgrade` on `console chat`, `talk` or `bbs`. The flags win,
`--no-recognize` and `--no-upgrade` too. `/status` shows which are on.

**`--recognize`** puts a faint mark on connect bursts, looks for it in what others send,
and answers probes. The first `console talk`
to a station known only by its mark sends one probe, and calls as usual if no answer comes.
`hfmodem station` takes `--recognize` as well, and marks its connect bursts.

| Under `[station]` in station.toml | Built-in modems that send and look for the mark |
| --- | --- |
| `mark = ["ardop"]` (default) | ARDOP |
| `mark = ["ardop", "vara", "mercury", "data2g", "aether", "ion", "ohf2800", "modem73"]` | ARDOP, VARA, Mercury, Data2G, Aether HF, Ion HF, OHF 2800 and MODEM73 |
| `mark = []` | None |

Keep just the names you want. Both ends need the mode in their lists to recognize each other.

**`--wide`** with `--recognize` lets two hfmodem stations use wider ARDOP Burst data
when it saves time. Both ends must opt in. It works in 2000 and 2400 Hz sessions,
including mail. Use `--no-wide` to override the station file for one run.
[Wide data](protocols/ardop/22-BURST.md#wide-data) can occupy 2790 Hz.

**`--upgrade`** lets `console talk` pick the first modem by probing a station that answered
before. If it no longer answers, the console forgets the mark and the earlier answer,
then calls as usual. It leaves the modem alone for the rest of this talk.

With both settings on at both ends, the caller can also change modem during the
contact once that saves more time than the change takes, or when the modem in use no
longer reads. It says so first, waits for a pause that is yours, and goes back to the
modem that worked if the new one fails. If you enter a message long enough to be worth a
change, it changes first and then sends the message. `/move auto off` keeps the modem, and
`/move auto on` turns on `upgrade` for the session. Neither changes `recognize`.

## Calling a BBS

```sh
hfmodem console bbs                  # the BBSes most worth trying now
hfmodem console bbs K5DAT-1          # call one and use it from the terminal
hfmodem console bbs K5DAT-1 --band 80 --dry-run
```

The list puts the nearer stations first on the band that suits the distance and
the time of day, and shows each one's mode, bandwidth, USB dial, miles and last
report. `--band`, `--mode` and `--best N` narrow or lengthen it, and `--refresh`
brings the lists up to date first. A call goes the way of `console talk`: it
waits for Enter and places one call. Listed hours and licence segments are shown as warnings.

A packet BBS shares its modem port with a Winlink gateway. A refresh takes the
BBS callsigns from the hub profiles at tprfn.net, once a day at most, and adds
them to the VARA and ARDOP channels of the same station. The last report is the
gateway's. The link is a terminal: lines go as typed, Enter alone sends an
empty line, `/ex` ends a message, `B` signs off from most boards, and `/bye`
disconnects. In `console chat`, `/call CALL vara terminal` makes the same kind of
call on any dial.

A chat BBS is a chat station that has sent this station its file list. It is
called in CHAT over VARA or PACTOR on the band's calling frequency, and `/bbs list` asks for its
files. Stations your chat sessions heard in the last 48 hours are kept too;
`console bbs --chat` lists them. `console peers refresh --spots` adds the chat
stations PSKReporter heard in the last hour.

To mark a BBS yourself, add `"bbs": "CALL"` to its channel in the station list.

## Your own list and dry runs

A list is a JSON object with a `peers` list. Each peer needs a unique `id`,
`call`, `band_m`, `centre_hz` and `dial_hz`. Frequencies are integer Hz: the USB
dial is the listed RF centre minus 1500 Hz. VARA, ARDOP and RPR peers also require
`bw_hz` (advertised modem bandwidth). For the examples below, add `"bw_hz": 2300` to
the VARA roster and `"bw_hz": 500` to the ARDOP roster. Optional fields include
`grid`, `hours` (UTC, for example `00-23`) and mode-specific bandwidth information. A
minimal synthetic roster for trying the planning interface is:

```json
{
  "peers": [
    {
      "id": "N1TEST-40",
      "call": "N1TEST",
      "band_m": 40,
      "centre_hz": 7101500,
      "dial_hz": 7100000,
      "hours": "00-23"
    }
  ]
}
```

These are demonstration values for manual import.

```sh
hfmodem console data import-roster pactor peers.json
hfmodem console data import-roster vara vara-peers.json
hfmodem console data import-roster ardop ardop-peers.json
hfmodem console pactor peers
hfmodem console pactor fly N1TEST --band 40 --sense --no-witness --dry-run
hfmodem console vara fly N1TEST --band 40 --bw 2300 --direction rx --sense --no-witness --dry-run
hfmodem console ardop fly N1TEST --band 40 --bw 500 --sense --no-witness --dry-run
hfmodem console pactor campaign --band 40 --cycles 1 --pactor 3 --sense --no-witness --dry-run
hfmodem console log
```

A PACTOR call is PACTOR-3 mail with long cycles and a confirmed close; add
`--p4-mail` for PACTOR-4. See [Operating PACTOR-3](pactor3-operation.md).
Use `--replace` on `data import-roster` to replace a nonempty roster deliberately.
Empty peer listings and logbooks work; a flight without a matching peer refuses
before opening hardware. Run each command's `--help` for supported mode options.
`--sense` checks occupancy once. `--pounce SECONDS` waits for a clear channel.
`--force` calls without listening first. VARA still takes two seconds of the band to learn its noise level.

A flight or campaign requires exactly one of `--dry-run` or `--execute`. Review the
printed frequency, rig, drive, source identity and complete command before using
`--execute`. Named level presets describe launch parameters; verify actual RF output
and audio linearity on your own station.

### Plans

`console plan` decides who to call for a goal, and runs the result:

```sh
hfmodem console plan new --goal both --band 80 40 --minutes 60 --power 40
hfmodem console plan show FILE
hfmodem console plan run FILE
```

The goal is `send`, `receive`, `both`, `chat`, `sound`, or `reach`, which calls every
listed station until each has answered or used its `--tries`. Tries count every
call at a station, over all bands and modes. `plan new` ranks
the open channels from past calls and writes a JSON file of ordered steps, each
with its reason. It transmits nothing unless `--go` is given. Name the modes
with `--with MODE`, followed by any of that mode's campaign options; options
before the first `--with` go to every mode. For example, `--skip N0CALL --with
pactor --pactor 3 --with ardop`.

`plan run` makes each call as a campaign does and writes the result beside its
step. It starts nothing new once the goal is met, the minutes are used or no
step is left. After each result it may reorder the steps still waiting. It never
adds a station, band or mode, or raises the power. `--as-written` keeps the
file's order, and the file may be edited before or between runs. Interrupt a run
to stop it, at any moment: a call under way is taken off the air first, and no
other is made. Interrupting again does not cut that short. `plan run` on the same
file goes on from there.

Each result says whether the goal is met, partly met, stopped by the operator,
failed or unknown. Mail counts as received once a gateway has sent all it
offered and closed with nothing more.

Mail that may have arrived is offered again with the same message ID and the
same bytes, at most twice in one plan. After that the plan names it and leaves
it to you. `--reoffers 1` or `0` on `plan new` lowers that limit; 0 turns it off.
The recipient may get more than one copy. A gateway's answer that it already has
the message counts as delivered, and later plans leave that message out, though
it stays in the outbox. A message with no ID on record is not offered again.

`--sound wspr` or `--sound ft8` on `plan new` first tries each band in the plan
with a short signal, and lets the reports move the order of the calls. Try WSPR
first: it sends once on each band and listens, about five minutes, and expects no
reply. FT8 is quicker, about a minute and a half: it listens for one slot and then
calls CQ twice. Nobody who answers the CQ is worked; the result names them.

Use `--sound ohfd` for one 27.52-second OHFD30 beacon per band. It gives your
callsign, locator and power under the same limits as [OHFD](protocols/harrier/OHFD.md).
The plan checks PSKReporter and [ohfd.org](https://ohfd.org) for reports.

Use `--sound radev2` to test FreeDV's RADE V2 once per band.
It says your callsign phonetically, then “testing testing testing, QRT”. The
text channel carries your callsign throughout and repeats it after the speech.
A callsign of up to eight characters takes about 13 seconds in all. Each further
eight characters or part thereof adds 4.48 seconds. The plan reads PSKReporter
and [FreeDV Reporter](https://qso.freedv.org) and counts each receiver once.
The first run needs [speech synthesis](CONFIG.md#freedv-reporter).

`radev2` and `hear-radev2` pick the USB dial with the most RADE V2 stations
listening on each band. The preview reads FreeDV Reporter anonymously and
shows the dial and listener count. Before tuning each band, the plan checks
the list again and tells you if the dial changed. If the list is unavailable
or has no usable listeners, the plan tries 7178.5 kHz on 40 m and 14236 kHz
on 20 m. It skips other bands without a listed dial.

Use `--sound pacev1` for the same spoken test in PACE V1. It takes about
eight seconds, including your call sign and grid. The plan counts reports
from [HamDV](https://hamdv.rfcake.com) and PSKReporter. Both `pacev1` and
`hear-pacev1` pick the USB dial with the most PACE V1 listeners on HamDV
and skip bands with no usable listed listener.

OHFD, RADE V2 and PACE V1 listen first and leave a busy frequency to whoever is using it.
For transmission the whole signal must fit the station's
[emission limits](CONFIG.md#emission-limits). RADE V2 and PACE V1 use the phone segments
under `part97`. Listening alone needs no transmit privileges.

Each band is a step of its own: skip one before or while it is sounded and the others
go on, and a pause waits before the next. After the last, the station is given back,
and once receivers have had five minutes to send their reports, one question to
PSKReporter covers all the bands and signals. After WSPR,
WSPRnet is asked once too, and once more a minute later if it can't be reached.
Each question carries your callsign and nothing else about you. If a site doesn't
answer, the result says so and the plan goes on.

`--sound cw` and `--sound rtty` send `CQ CQ DE` and your callsign twice, in a clear part of the
passband, for the skimmers of the [Reverse Beacon Network](https://reversebeacon.net). Its spots
are read from a DX cluster node, from before the first call until 90 seconds after the last, logged in
with your callsign and `[rbn] suffix`. [`[rbn] node`](CONFIG.md#reverse-beacon-network) names the node. If it can't be
read, nothing is sent. A skimmer skips a station it has reported in the last ten
minutes, so leave that long before you sound the same band again. CW goes out on every
band from 160 to 10 m except 60, and RTTY on 80, 40, 30, 20, 15 and 10 m. These calls are for
reports, not contacts: answers to them are not decoded.

`--sound vara-chat`, `pactor-chat` and `ardop-chat` send one chat beacon on each band's calling
frequency and listen there for a minute. The beacon waits for a clear channel, and the band is left
if it has none in a minute. Auto-answer is off meanwhile. PSKReporter is asked who heard the VARA and
PACTOR beacons. An ARDOP beacon shows whom you hear on its frequency.

When a sounding ends, or is stopped, the dial, mode and power go back to what they were, unless the
plan goes on to a contact.

`plan new` prints what each sounding would send: the dial, the text, how often and how long, or
why it sends nothing on a band.

`--goal sound` sounds the bands and calls nobody. The `hear-` choices open only the
receiver. Use `--sound hear-ft8` or `hear-wspr` for FT8 or WSPR, `hear-ohfd` for
130 seconds per band at all three OHFD speeds, `hear-radev2` for a minute of RADE V2,
`hear-pacev1` for a minute of PACE V1 or `hear-beacons` for three minutes of [NCDXF beacons](beacons.md).

Plans made in the next three hours weigh what a sounding found. The weight of a
RADE V2 report depends on readability. A signal below −4 dB counts for 60% of a report,
from −4 to just below 0 dB for 80%, and at 0 dB or above for a full report.
A decode without an SNR counts in full. The map shows the original dB reading.

`--pskreporter` tells PSKReporter whom the
soundings hear, and `--no-pskreporter` does not; without either, the station file
decides. `--wsprnet` and `--no-wsprnet` do the same for [WSPRnet](CONFIG.md#wsprnet) when a
sounding hears WSPR.

One plan runs at a time. The station page's Sounding and Campaigns make and run the
same plans, kept in `plans` in the data folder, and show on a map who heard you, whom
you heard and which stations could be called. A run started there goes on when the
page is closed, until its goal, its minutes or Stop. Pause waits before the next step,
with the radio free; time spent paused does not count. A run also pauses by itself
when the computer has slept or its clock was moved by more than 5 seconds; nothing is
sent until you press Go on, and a band cut short is then sounded again. A run started in a terminal is
shown there too, and can be paused and stopped from it. A start sends what the page
shows at that moment: once a choice is changed, the button is off until the plan is
made again. The page's map is part of
hfmodem and is not fetched from anywhere.

An FT8 band where nobody heard you counts against its stations only if PSKReporter
had somebody listening there. The same goes for the VARA and PACTOR beacons, and for CW and
RTTY where a skimmer reported anybody in that mode on the band. WSPR silence never counts against a band, because
WSPRnet's page doesn't show who else was listening.
The plan's `--power` serves for every signal, and WSPR stays under
[its own limit](protocols/harrier/FT8-WSPR.md#power).

Calls logged by another copy of the console can count too:

```sh
hfmodem console data import-calls FOLDER
```

It reads the session logs under the folder you name and keeps each call's
station, mode, frequency, time, distance and result in `past-calls.json` in the
console's own data folder. The source is only read. Importing it again adds only
what is new. Chat contacts are left out.

The ranking is a station's answer rate at about this hour of the day, starting
from its calls in other modes and on other bands. `tools/plan_replay.py`
measures it against a station's own log. On the log it was developed with, 168
sessions of calls to Winlink gateways, this is how often each order put a
station that answered above one that did not:

| Order | Right |
|---|---|
| The planner | 77 % |
| Plain answer rate in this mode on this band | 72 % |
| The order of the station list | 58 % |
| Chance | 50 % |

So most of the gain is the plain answer rate. The rest adds about 5 points (1 to
9), and nothing among stations in one mode on one band. The figures cover stations
that were called, without soundings, and the model was chosen on this same log, so
expect a little less elsewhere. Reports from soundings also move the order.

`--power WATTS` sets the radio's RF power at the start of a flight in place of
the preset's, and every flight and chat session lowers a radio found above
`[rig] power_clamp_w` to it; see [the station file](CONFIG.md#transmit-power).

For PACTOR, use [P3 mail and campaign selection](pactor3-operation.md),
[robust connect](pactor-robust.md), [P4 mail](pactor4-mail-experiment.md)
and [P4 opening](pactor4-entry.md). The [traffic key](implementation/pactor/console-traffic.md)
explains prepared, cancelled and committed TX and unread receive loss.
For passive P1/RUP reception use [PACTOR CHAT monitoring](pactor-unproto.md).

## Robust Packet mail

RPR runs the selected mail client in the station process over brubru's connected
AX.25 link. Set `HFMODEM_STATION` to the station file. For Winlink, set
`WINLINK_PASSWORD` or `--mail-password-file PATH` to the Winlink credential.
The station file owns identity, rig, audio, licence, `transmit` and power limits.
The launcher enables only RPR with `host = "mail"` in its private station copy;
there is no RPR network endpoint. The original file is unchanged.

From this checkout, refresh and inspect the list:

```sh
tools/console rpr peers --refresh
```

RPR is a 500 Hz emission centred on 1500 Hz audio. Both the FT-891 and FTDX10
use PKTUSB: dial = listed centre − 1500 Hz, without another rig offset.
The roster keeps every listed channel and marks one whose centre ±255 Hz falls
outside your licence class's data segments; refresh, `rpr peers` and the dry run show
the warning. Do not use W9OTR's 28305.9 kHz listing.

Preview each arm, then execute the chosen one:

```sh
tools/console rpr fly W9OTR --band 80 --sense --dry-run
tools/console rpr fly W9OTR --band 80 --sense --execute
tools/console rpr fly KO0OOO --band 80 --sense --dry-run
tools/console rpr fly KO0OOO --band 80 --sense --execute
tools/console rpr fly KO0OOO --band 20 --sense --dry-run
tools/console rpr fly KO0OOO --band 20 --sense --execute
```

W9OTR 80 m is centre 3598.5 kHz, dial 3597.0 kHz, listed 00–23 UTC. KO0OOO's 80 m
channel is centre 3589.0 kHz, dial 3587.5 kHz, listed 02–13 UTC; its 20 m channel is
centre 14110.0 kHz, dial 14108.5 kHz, listed 14–01 UTC. Hours are as advertised.

RPR is slow: level 0 is 200 bit/s. `--mail-timeout` counts
[from the last frame heard](#how-long-a-mail-call-may-take). Winlink calls fetch by default.
`--send FILE` or `--send delivery` also offers a message. The launcher accepts the
same mail flags as ARDOP, including `--mail-radiopost`, repeatable `--mail-send FILE`, `--mail-fetch`,
`--mail-to`, `--mail-subject`, `--mail-sid`, `--mail-out` and `--mail-timeout`.
For example:

```sh
tools/onair.sh rpr-mail W9OTR 3598500 --mail-fetch
```

Watch for transmit events, a frame from the gateway, `CONNECTED GW` and
`mail: exchange complete`. Winlink also prints `mail: remote SID`. `mail: exchange failed`
indicates a failed exchange. Check ALC and reduce audio drive if the transmitter
is compressing. `--power W` inherits the station clamp.
The station sends its closing CW ID at 1500 Hz audio before releasing the radio,
including failed, timed-out and interrupted exchanges. A completed CW ID appears
as an `ident` transmit event and counts as keyed even if no RPR frame was sent.
`--cwid-optional` skips it only when the digital and CW callsigns match.
An unreadable rig model is a transcript warning; an emission the station's
regulatory profile refuses is not keyed, as on every other mode.

The console prints the arm directory, in the operator data directory's
`rpr/arms/` tree; it contains `arm.log`,
`provenance.json` (including the verdict) and `tap.wav`/`tap.log` when a tap is configured.
The launcher prints its session directory under
`$HFMODEM_DATA_DIR/captures/onair-MMDD-HHMM/rpr-XXXXXX/`: `station.toml` is the private
station configuration, `capture-*/recording.json` indexes the station capture, whose
`receive-*.flac` segments sit in directories beside it, and `tx_events.jsonl` is the
transmit journal. Station mail goes to the [mailroom](MAIL.md).
For file output the launcher accepts `--mail-out DIR`. The launcher transcript lands in
the operator data directory as `onair-MMDD-HHMM/NAME.log`, beside the other
launchers' transcripts. Witness recordings use the same session directory. The
Winlink password reaches the station through `WINLINK_PASSWORD` and is never written
to the session files or passed in the client's argv.

## Station ownership

```sh
hfmodem console attach station.toml
hfmodem console own station.toml --receive
hfmodem console release station.toml
```

Attach leaves hardware unopened. With `own`, the station service starts rigctld
if needed and stops its copy when it releases the radio. Omit `--receive` to
request transmit ownership, including its brief keying proof. Other console
commands run beside the station service and borrow the radio from it when it
has it. See
[station service](README-station.md#other-sessions-beside-the-console).

## Receive width

Use `--rx-width follow` on `wl mail`, `fly`, `chat` or `station` for one session.
Use `--rx-width fixed` to override `[rig] rx_width = "follow"`. Fixed is the default.

Follow selects the narrowest nominal DATA filter covering the call, its signal
skirts, the mode's tuning tolerance and 50 Hz of margin per side. It reserves
another 50 Hz inside each filter edge. The FTDX10 and FT-891 tables are
estimates. Other radios report this once and keep their settings.

Multimode listening stays wide until connection. A different accepted width
can change the filter once in a clear receive gap. PACTOR sets it before the
call only. The standalone ARDOP launcher also has no in-contact gap.
On exit the station restores the listening filter, including the
FTDX10's 4000 Hz width, 12 kHz roofing and +500 Hz shift. A keyed radio or
too little time skips the change. Readback verifies the controls only.

To check the passband, record at least two seconds of plain band noise with
no carriers. Run `hfmodem rig --wav noise.wav` offline for the first channel's
estimated −3 and −6 dB edges, width and centre.

## Receiver gain

Use `--rf-gain` on `fly`, `campaign`, `plan new`, `plan run`, `chat`, `station` or
a local `monitor`. Use `--no-rf-gain` to override `[rig] auto_rf_gain = true`.
The default is off.

On an empty channel, aim for at least −34.9 dBFS in band and peaks at or
below −12 dBFS. Two seconds suffice to confirm a good level before a call
or to guide a monitor's first step on a band. If a change is needed before
a call, allow up to seven more seconds for up to four steps of 10% of the
range, with a fresh reading before each step. A forced call does this too. A
pounce takes one step at a time while it waits for a gap, and calls as soon as
the gap comes. The gain is held if two steps in a row change nothing.

Chat and station can accept a good level after two seconds. A step needs
three clear seconds, even when the noise is very faint. If a steady carrier
clips the input for three seconds, gain can come down while the carrier
is still there. In either case every modem must be idle. Reception continues
during the check. The first signs of a call take priority between commands.
Further steps need 30 seconds out of range and at least three minutes since
the last check.

If the input stays at one value or a very low level fails to rise after a
step, check that the receiver is feeding the selected sound card. Chat and
station give this reminder once.

Gain stays fixed throughout a contact. Chat and station use live receive
audio. Flights use the contact recording. The reply sets the next target on
that band. It takes priority over the empty channel unless the input clips
or peaks above −3 dBFS. After one reversal the gain stays put until a contact
or band change.

The original setting returns on exit or at the next start after an interruption.
Turn the knob to take over. On a rig that rounds its reading, move more than
one count to distinguish the change from rounding.

## Receive-only operation

```sh
hfmodem console pactor monitor
hfmodem console rtty monitor --freq 14080
hfmodem console rsid monitor
hfmodem console dsc monitor --freq 8412.8
hfmodem console wwv monitor --freq 9998.5 --hear
hfmodem console vara monitor N1TEST --band 40
hfmodem console stanag4285 monitor --mode 1200L
hfmodem console pactor monitor --wav recording.wav --no-record
hfmodem console monitor --list-modes
```

Without a frequency or peer, the monitor uses the current rig dial. A supplied
frequency is in kHz and tunes once at startup. You can retune on the radio while
listening; the monitor keeps running. The configured audio passband should
match the receiver, including a 4 kHz voice filter if selected. New events avoid
reusing a stale CAT frequency after manual retuning. See the
[monitor guide](console-monitor.md) for waveform parameters and recordings.

For WWV or WWVH, tune USB 1.5 kHz below the carrier. Use `--hear` for the
computer's default output, `--hear NAME` for another output, or **Listen** on the
station page. See [A clock in the console](clock.md#a-clock-in-the-console).

`console ardop monitor` and `console monitor` follow ARDOP Burst links of 500 to 2400 Hz from the
call on: who calls whom, the text and mail lines with their sender, waveform, signal-to-noise ratio
and speed, and the close. A slot watch in `console chat` reads those of 500 Hz. Compressed mail is
listed by its title and size, and encrypted bytes by their number. A link that is already under way
when you start listening is read from its next control word on. Only the call and its answer lead to
the names of the stations, so without them the two are `station A` and `station B`; if the answer
was heard and both stations are on your list of Burst stations or were heard earlier, the link has
its names.

`rsid` names the mode that a signal [announces](rsid.md), and `rtty qso --rsid`
announces your CQs. `dsc` reads [maritime selective calls](protocols/bateleur/DSC.md).
`wwv` prints the date and time from [WWV or WWVH](clock.md); `hfmodem clock` can set
the computer's clock from it.

The `ale station`, `hflink station`, `selcall station` and `sitor-a station`
commands start rigctld when the radio needs it. For ALE scanning, sounding,
manual calls and native text, follow the [HFLINK guide](console-hflink.md).
The console reports the different encoding, length and acknowledgement rules
for ALE AMD text, DTM/DBM data and numeric selcall pages. The passive
`ale monitor` and `selcall monitor` commands never transmit.
Add [`--ale`](ale-mail.md) to `console chat` or `rp gateway run` for scheduled
mail calls. Use `console ale gateway` for a dedicated scanner.

For two-way SITOR-A radiotelex, use `console sitor-a station`, or `/call CALL sitor` in `console chat`; see [SITOR mode A](protocols/sitor/SITOR-A.md).

## Kestrel chat

Chat senses the terminal by default: with `hfmodem[tui]` installed, a
TTY on stdin, an available `/dev/tty`, a nonempty TERM other than dumb/unknown,
no INSIDE_EMACS, and at least 80×24 select Textual. Other terminals use the
permanent line console. Select it with `vara chat --ui line`, or force Textual
on `/dev/tty` independently of stdin with `--ui textual`; if the extra or
controlling terminal is unavailable, chat explains why and selects line mode.
The line console retains its existing `/dev/tty` input and screen and stdout
evidence pipe; redirected stdin is not a chat command transport. In real
Textual sessions Ctrl-C immediately invokes the launcher's emergency panic/unkey
handler; Ctrl-Q waits for ordered teardown.
After a hard exit (second panic or deadman), the terminal may need `reset`.

<a id="mercury-data2g-aether-hf-and-ion-hf-mail"></a>

## Mercury, Data2G, Aether HF, Ion HF and Sabir mail

Refresh the station lists before your first call.

```sh
hfmodem console peers refresh     # the gateways
```

[Data2G](implementation/data2g/MODEM.md) reads and sends compressed mail at
all 53 speeds. [Mercury](implementation/mercury/MODEM.md)
includes all waveforms at 500, 2300 and 2750 Hz. If the 27-second MFSK500 waveform
exceeds the rig’s keying limit, the console reports the required `max_key_s` setting.
[Aether HF](console-radiopost.md#aether-hf) calls at 500 or 2300 Hz.
[Ion HF](#ion-hf) always calls at 2450 Hz. Sabir calls at 500, 1500 or 2750 Hz.

Choose a listed gateway for the mail system you want to use.

```sh
hfmodem console mercury fly GATEWAY --band 80 --sense --mail wl --send outbox --execute
hfmodem console data2g fly GATEWAY --band 40 --sense --mail rp --execute
hfmodem console aether fly GATEWAY --band 40 --sense --mail rp --execute
hfmodem console ion fly GATEWAY --band 40 --sense --mail wl --send outbox --execute
hfmodem console sabir fly GATEWAY --band 40 --sense --mail rp --dry-run
```

`--dry-run` in place of `--execute` shows the call without making it. The call goes
out at the width in the station's entry, and `--bw` names another. A Mercury or Data2G
link then uses the narrower of the two ends' widths; an Aether HF link is as wide as the
call, and a station that answers only 500 Hz has to be called at 500. `--force` calls at once, without listening first.
`--mail-timeout S` sets how long to wait without hearing the other station (default 600 seconds).
The count starts again when the link comes up and on each reply, including acknowledgements
and idle bursts. The [mail call limits](#how-long-a-mail-call-may-take) also allow up to
7 minutes of replies without mail progress and 60 minutes in all.

Press `Ctrl-G` or `Ctrl-C` once to close the link and send the closing identification.
Press `Ctrl-G` again for the time left or `Ctrl-C` to stop at once. With `--choose`, use `Ctrl-C` so the terminal
can read your selection. The records are kept under the operator data
directory's `mercury/arms/`, `data2g/arms/`, `aether/arms/`, `ion/arms/` and `sabir/arms/`.

### Ion HF

kahu, the Ion HF modem, talks with the Ion HF program. It is experimental and has not yet been
used on the air. Every link is 2450 Hz wide, and follows the signal through 17 speeds, from
slow tones to 64-point OFDM.

```sh
hfmodem wl mail ion                   # choose a gateway and exchange mail
hfmodem console ion chat --band 40    # call and answer Ion HF stations
hfmodem console ion monitor           # listen; add --wav FILE for a recording
```

`hfmodem console chat` answers Ion HF callers beside the other modes, for chat, mail and the
BBS, and `/call CALL ion` calls one.
For other programs, enable `[protocols.ion]` in the station file, which takes VARA's host
commands with a width of 2450.

## MODEM73

Call an AX.25 station on HF with MODEM73. Agree on a USB dial in Hz.
Use a callsign of up to six letters or digits, with an optional SSID
from 0 to 15. For mail, check the plan first.

```sh
hfmodem console modem73 fly N0CALL --dial 7101500 --mail wl --sense --dry-run
hfmodem console modem73 chat --band 40 --dial 7101500
hfmodem console modem73 monitor --wav contact.wav --json heard.jsonl
```

Use `--mail rp` for RadioPost. Replace `--dry-run` with `--execute` to call.
For a listed MODEM73 gateway, omit `--dial`. The nominal width is 2400 Hz
and the centre is 1500 Hz above the dial. Allow a 3 kHz channel.

The [listener](CHAT-CHANNELS.md#modem73) answers for chat, mail and
the [BBS](BBS.md). For a host program, enable
`[protocols.modem73]` in the [station file](CONFIG.md).

For [Reticulum mail](MAIL.md#reticulum-mail), use `hfmodem console modem73 lx`
to listen or `hfmodem console modem73 kiss` for a local KISS client.
The KISS client can also send raw AX.25 frames and handle the connection
itself. The port accepts plain KISS, SMACK and FlexNet and returns plain KISS.
`hfmodem console modem73 monitor` shows the text of
[open contacts](MAIL.md#private-open-and-plain-contacts) it hears.

In AX.25 contacts, each packet carries one AX.25 frame without the FCS. A transmission can
carry four frames of 256 information bytes each, with one cumulative
acknowledgement. VOX sends one frame at a time. The link starts in
ROBUST, moves up to OFDM on a strong path and drops back on loss.
The other station can stay on one format. Use connected AX.25 at
both ends. MODEM73 removes matching SMACK and FlexNet checksums until
it hears a plain frame from that callsign and SSID. V73 sessions,
digipeater paths and FM are unsupported.

## OHF 2800

Give the station's call and USB dial in Hz. There is no public gateway list.
Mail calls default to 2800 Hz. Use `--bw 500` to call narrow. Either station
can limit a link to 500 Hz.

```sh
hfmodem console ohf2800 fly N0CALL --dial 7101500 --mail wl --sense --dry-run
hfmodem console ohf2800 chat --band 40 --dial 7101500 --bw 2800
```

Use `--mail rp` for RadioPost. To make the mail call, replace `--dry-run`
with `--execute`. To skip the channel check, replace `--sense` with `--force`.
See [mail](console-mail.md) for the shorter commands.

In multimode chat, use `/call CALL ohf2800`. The listener also answers
OHF 2800 callers for chat, mail and the BBS. See [CHAT channels](CHAT-CHANNELS.md#ohf-2800)
for widths and public messages.

## Multimode chat

`hfmodem console chat` runs VARA, PACTOR, ARDOP, Mercury, Data2G, Aether HF, Ion HF, OHF 2800, MODEM73, JS8, Robust
Packet, HF packet, SITOR-A and Sabir chat in one session, on one channel at a time, in the line console. `/channel ID` and `/band N [vara|pactor|js8]`
move; `vchat20`, `pchat20` and `js820` name the built-in calling channels. `/js8` sends
JS8 lines and holds its settings: see [JS8](protocols/harrier/JS8.md#on-the-air). `/cq` and
`/call CALL` take a mode name. `/beacon` takes any running mode that fits
the [channel](CHAT-CHANNELS.md#beacons). `--mail` also answers P2P Winlink mail.
`hfmodem console pactor chat` runs CHAT over PACTOR alone.

`--modes vara,ardop` listens and answers in those modes alone; `[listener] modes` in the
station file sets your usual ones. `/mode` changes them while it runs, and `/monitor` shows them:

```text
/mode vara,ardop only
Listening and answering in vara, ardop; off: pactor, mercury, data2g, aether, ion, ohf2800, modem73, js8, rpr, packet, sitor, sabir
/mode pactor on
```

A mode that is off is not heard, answered or beaconed. You can still name it
as a carrier for a [mail announcement](mailgate.md).
A mode in a contact turns off when the contact ends. Turn some off when the console says
that the computer can't keep up. [`hfmodem console computer`](#which-modes-your-computer-can-run)
names the ones to choose.

Use `--answer-bw 500` to answer at most 500 Hz in every mode, even after a
link upgrades. PACTOR can reach PACTOR-2. Ion HF needs 2450 Hz and stays
off. Narrower channel, modem and band limits still apply. Set the usual
limit in [station.toml](CONFIG.md) with `[listener] answer_bw`.

On a channel with room for it, `hfmodem console chat --bw 2400` lets ARDOP call
and answer at up to 2400 Hz. `--bw 2000` restores the usual ceiling. Both leave
VARA alone. For one call, use `/call N0CALL ardop 2400` or
`hfmodem console talk N0CALL --mode ardop --khz 7101 --bw 2400`.

When the listener answers mail on VARA, ARDOP, PACTOR, Mercury, Data2G,
Aether HF, Ion HF, OHF 2800, MODEM73 or Sabir, chat names the caller
and shows when they accept and confirm each message. Progress appears at each
new step, after another quarter of a message or after a minute of progress.
At the end you see the byte totals, what went, what came, what stayed in the
outbox and how the call ended. Unfinished mail comes with a command to try again.

A PACTOR call defaults to PACTOR-3. `/call CALL pactor p4` asks for PACTOR-4, and
settles on PACTOR-3 with a station that has no PACTOR-4. Some stations never take up
that request: call them again without `p4`. `robust` calls with the robust opening.

`--longpath` calls a distant station in PACTOR-1 to PACTOR-4 on 1.4 s and 4.2 s
cycles. It makes an ordinary call and cannot be combined with `--robust`.
Use it beyond about 2,300 miles and up to about 13,000 miles. For PACTOR-4, use
`/call CALL pactor p4 longpath` in chat or
`hfmodem console pactor fly CALL --longpath --p4-mail` for mail.

A call goes out at the channel's width, 500 Hz on the chat channels. A VARA, Mercury,
Data2G, Aether HF or OHF 2800 call takes a width of its own at the end: `/call CALL mercury 2300`.
Some wide stations answer only wide calls.

### Robust Packet chat and BBS

Robust Packet in `console chat` is experimental. It carries plain text lines, as
any packet terminal does.

```text
/call N0CALL-1 rpr
/call N0CALL-1 rpr via N0DIG,N1DIG-2
```

The first calls a station or its BBS by SSID; the second goes through digipeaters,
in the order named. The call repeats until it is answered or the time runs out:
90 seconds, and as much again for each digipeater.
Type lines once connected; `/bye` ends the contact.

A packet station that calls reads one line of greeting. `BBS` opens the board,
and `B` or `BYE` leaves it and ends the contact. With `--bbs-answer`, or on an SSID
given to the BBS, any line opens the board. Menus and pages are short, because the
modem carries 200 or 600 bit/s.

Beacons and other unconnected frames appear in `/heard` with their text and the
digipeaters they came through; copies of one beacon within a minute are listed once.
Use `/beacon now rpr` to send a CHAT beacon to ALL.

### HF packet

`/call N0CALL-1 packet` calls at 300 baud. `console packet position`, `status`, `message` and
`beacon` send APRS reports. See [HF packet](hf-packet.md).

### SITOR-A chat and BBS

SITOR-A in `console chat` is experimental.

```text
/call N0CALL sitor
```

calls the station by the first letter and the last three of its callsign. It carries plain capitals at about six
characters a second, takes turns by itself, and reaches the BBS and its games. See
[SITOR mode A](protocols/sitor/SITOR-A.md#chat-and-the-bbs).

### CHAT quickstart over VARA

Contact CHAT stations using hfmodem's Kestrel modem. Use Python 3.13 on macOS or
Linux (Windows is experimental) and an FTDX10 with USB audio, or an FT-891 with an
external audio interface.

From the checkout root, install and configure the station:

```sh
python3.13 -m venv ~/hfmodem-env
. ~/hfmodem-env/bin/activate
python3 -m pip install -e packages/hfhost -e packages/creance -e packages/hfmodem
hfmodem console setup --transmit
```

Setup asks for your radio, callsign, licence, CAT/PTT ports and audio devices.
Enter your grid for beacons. It saves configuration without transmitting and
checks the required system tools. Reuse a saved station file and
add `--replace` only to change it. A saved receive-only station needs setup
with `--replace --transmit` before chat can transmit.

Choose a band your licence and antenna support. Preview the 20 m plan, then
start the session:

```sh
hfmodem console vara chat --band 20 --bw 500 --dry-run
hfmodem console vara chat --band 20 --bw 500
```

The second command opens the radio and answers incoming calls. Add `--no-answer`
to start with auto-answer off; `/auto on` turns it on.
Check the displayed calling frequency and watch ALC during transmission.

1. Type `/heard` to list heard stations and CQs.
2. Answer a listed CQ with `/answer N`, using its displayed number. To call
   CQ yourself, type `/cq`; hfmodem checks a slot and waits there for an answer.
3. Once connected, type text and press Enter to send it.
4. Type `/bye` to end the contact and return to monitoring, or `/quit` to exit.
   `/stop` cancels an operation or aborts a link, discarding unconfirmed text.

Use `/status` for progress and `/help` for commands. `/beacon` enables repeating
beacons; `/beacon off` stops them. For passive listening only,
use `hfmodem console vara monitor`.

In a new Terminal, run `. ~/hfmodem-env/bin/activate` again before starting
chat. Change `--band 20` to your chosen band; 500 Hz is the default chat bandwidth.

### Chat commands

The session monitors the calling frequency, makes or answers contacts, and
returns to monitoring when a contact ends. Bandwidths are 500, 2300 and 2750 Hz.
`--bw` sets the width for calls and CQ. The station answers all three
widths on one dial, each at the caller's width. It checks the band rules after
every tune. Where only 500 Hz answers are allowed, it reports wider callers
and keeps your call setting. `/answer N` uses the width advertised in the CQ.

| Command | Action |
|---|---|
| `/gateways` | List [heard mail stations](mailgate.md) and commands to preview a call |
| `/heard`, `/slots` | Show heard stations, and what each watched slot carries and in which mode |
| `/answer N` | Answer a heard CQ. On PACTOR, `p1` to `p4` after it caps the level, and `normal`, `robust` or `longpath` names the kind of call |
| `/cq [SLOT] [repeat]` | Call CQ on a free slot, optionally repeating; in `console chat` a mode name may end the line |
| `/call CALL [SLOT]`, `/call CALL cf` | Call a station on a slot or the calling frequency; takes the same PACTOR words as `/answer`. In `console chat`, `/call CALL MODE` names the mode, `/call CALL MODE 2300` its width in Hz too, and `/call CALL CHANNEL` moves there first |
| `/channel ID` | In `console chat`, move to a channel, such as `vchat20` or `pchat40` |
| `/mode MODES on\|off\|only` | In `console chat`, choose the modes that listen and answer, as in `/mode vara off` or `/mode vara,ardop only` |
| `/mode [MODE]` | Show or set the mode that `/cq`, `/beacon` and `/call` use when none is named. It holds until you change it or name a channel; `/status` shows it. A mode named on one line, as in `/beacon now ardop`, is for that line only |
| `/qsy SLOT` | Move this link to another slot |
| `/band N [vara\|pactor\|js8]` | Move to a band's calling frequency; the mode name is for `console chat` |
| `/follow TARGET` | Follow `all`, `cf`, a slot or dial kHz; `off` hides transcripts |
| `/beacon [MINUTES]` | Set cadence; `now`, `force` and `off` control one-shot or repeating beacons |
| `/beacon hop BANDS [every MINUTES]` | Rotate through a list of bands' calling frequencies, beaconing on arrival |
| `/beacon hop auto [BANDS] [every MINUTES]` | Choose bands using local heard activity and periodic exploration |
| `/beacon hop status` | Inspect hopping |
| `/beacon min MINUTES` | Set the least time between automatic beacons on a band, 5 at the lowest |
| `/away [MESSAGE]`, `/back` | Set or clear the away reply; `/away` also turns auto-answer on |
| `/vmail [N]`, `/vmail send SUBJECT` | Read or send VMail |
| `/vmail pending`, `/vmail collect [CALL]`, `/vmail dismiss CALL` | List parked-mail notices, collect mail (default: the linked station, else the latest notice), or dismiss a notice |
| `/vmail park CALL SUBJECT`, `/vmail parked [N]`, `/vmail cancel N` | Hold mail here for a station, list it or cancel it |
| `/vmail parking on\|off`, `/vmail relay on\|off`, `/vmail notify CALL` | Accept others' mail to hold, send notices of held mail, or announce it to one station |
| `/tag TAG [value]`, `/clear` | Send a raw tag, or empty the transmit buffer |
| `/exact TEXT` | Send TEXT as it is, with no line end |
| `/as plain`, `/as terminal`, `/as chat` | Say what the linked station runs, when the program took it for something else |
| `/js8 CALL TEXT` | In `console chat`, send one line in JS8; `auto`, `heartbeat`, `speed`, `info`, `status` and `inbox` set up and show the JS8 station |
| `/game`, `/game invite GAME [NUMBER]`, `/game accept [GAME]`, `/game decline`, `/game end` | Games with the connected station; see [Chess](CHAT-CHESS.md) and [Battleship](CHAT-BATTLESHIP.md) |
| `/battleship`, `/battleship SQUARE` | Show a [Battleship](CHAT-BATTLESHIP.md) game, or shoot |
| `/chess move MOVE` and other `/chess` commands | Play [chess](CHAT-CHESS.md) with the connected station, or on this one |
| `/bbs list`, `/bbs get N` | List files and download a selected file with checksum and format validation |
| `/bbs request N`, `/bbs capture` | Ask for a file offer without accepting it, or record the raw transfer |
| `/bbs enter`, `/bbs term plain`, `/bbs term ansi16 80 24` | Open the linked station's board, and choose how it is shown |
| `/bbs reload` | Read this station's board settings again |
| `/bbs answer on`, `/bbs answer off` | Off a calling frequency, give the BBS to callers who type rather than run a chat or mail program; `--bbs-answer` sets it at launch |
| `/home [HZ]` | Show or set the home dial, off the calling frequencies; `--dial` sets it at launch |
| `/advertise mail on\|off`, `/advertise names on\|off` | Announce mail services and optionally waiting calls on trips. Both start off |
| `/advertise BANDS [MODES] [every MINUTES] [dwell SECONDS]` | Advertising trips from home; `text TEXT`, `text default`, `status` and `off`; `--advertise` and `--advertise-text` at launch |
| `/all cf`, `/all slot N`, then `/all [MODE] TEXT` | Choose the place, then broadcast to every station listening; `force` sends now, `status` shows it and `off` stops |
| `/email send TO_EMAIL REPLY_EMAIL SUBJECT`, `/email status` | Send email through the linked station, or show how it is going |
| `/inquire heard` | Request the connected peer’s last-heard list |
| `/auto`, `/auto on`, `/auto off` | Say whether calls are answered, or answer them or none, in every mode. With it off, a contact already up goes on and answers to your own CQ are still taken; with `--mail`, calls to the mail callsign are still answered |
| `/report` | Pack a contact that went wrong into a [report](REPORT.md) for the developers |
| `/verbose on`, `/verbose off` | Show or hide a line for every burst sent and heard |
| `/power [WATTS]` | Show or set RF power, held to the station clamp; set after the key drops if transmitting |
| `/services [LETTERS]` | Show or set the services offered in every protocol's beacon letter and `<S:...>` opening, such as `/services V E B`; `--services VEB` sets them at launch |
| `/monitor [MODES on\|off\|only]` | In `console chat`, show or choose the modes that listen and answer; `/monitor all` turns them all on. In CHAT over PACTOR too, `p1`, `p2`, `p3`, `p4` and `robust` choose the calling-dial monitor's decoders |
| `/pskreporter [status\|off]` | Show PSKReporter reporting, or stop it |
| `/status` | Show the current operation |
| `/help [COMMAND]` | List the commands, or explain one, as in `/help beacon` |
| `/bye [text]`, `/quit` | Close the contact or leave the session. In CHAT over VARA, a second `/bye` drops the link immediately |
| `/stop` | Cancel the current operation; abort a connected link and discard unconfirmed text |

In multimode `console chat`, `/all` takes the mode first, or last after a
keyword as `/beacon now pactor` does: `/all pactor cf`, `/all cf pactor`,
`/all ardop QRV 40 m`, or `/all vara` alone.
The mode named holds for every later `/all` line, so its session keeps the hold,
waits for the clear channel, and answers `force`, `status`, `off` and `/stop`.
With one protocol running, `/all` uses it; with several and none named, `/all`
sends nothing and says how to name one. VARA sends a KISS UI frame. PACTOR sends
the robust lead and its P1 copy, or the P1 envelope twice when it is too long for
a lead. ARDOP sends one FEC frame, as its beacon does, which holds about 36 bytes
of text (33 from a six-character call).

Plain text goes to the connected peer. After a slot invitation is delivered,
the inviter moves, sends `<TL>` there and waits for the partner's `<QSYR>`: 35 seconds
from the move and from each time it hears the partner there, 90 seconds in all.
Without it, the inviter returns to the calling frequency and keeps the link.

Once the invitation is out, the partner moves on its own clock, so the QSY runs to
its end. A command that starts something else, such as `/bbs list` or
`/vmail collect`, waits and runs after it. Text you type goes to the partner as
usual, or in its turn when lines before it are still waiting. `/stop` and `/bye`
end the link, and name any line that had not gone out.

The slot monitor reads every slot that fits the receiver's passband, all at once.
On a 500 Hz channel plan that is usually three or four slots, each read for VARA
and ARDOP: beacons, CQs, IDs, connect requests, and the text of 500 Hz contacts.
Its lines, `/slots` and `/heard` name the mode, as in `[slot 1 7104.250 kHz ARDOP]`.
Slots 2 kHz and wider fit one at a time, so `/follow all` there follows the slot
the radio is tuned to and says that only it fits. The receiver's filter decides, not
the mode. `/follow cf` returns to the calling frequency.

`/heard` also lists stations on your own channel in modes you aren't running.
`/answer N` goes to where the station listens, wherever the radio is tuned: the
frequency it was heard on, or the slot its CQ names. A CQ that names a slot your
channel plan lacks is listed as `not in this plan`.

The slot monitor rests during a contact in any mode and goes on after it. It reads
the tuned slot first and takes the others as the computer has room. `/status` says
which slots it is reading and which are waiting.

One line, the bottom row of the terminal and shown the same way in the full-screen
chat and the browser, says how the contact stands:

    N1TEST on 7104.250 | our turn | sending 28 bytes, try 3 | quiet | last heard 4 s ago +24 dB

It gives the station and dial, whose turn it is, what is under way, whether this
station is transmitting, receiving or quiet, and when the other was last heard.
`giving up in 15 s` counts down an unanswered call, or data a silent VARA station
has not acknowledged, and `7 s behind` means the computer is reading audio that old.

With `/verbose on` every burst on the air has a line, timed in UTC when it began:

    10:02:31 > slot 1  data 28 bytes, try 2, 4.2 s
    10:02:37 < slot 1  N1TEST: acknowledged, 0.6 s, +24 dB
    10:02:44 < slot 1  heard, 1.9 s, +22 dB, not read
    10:02:51 < slot 1  N1TEST: idle, 1.3 s, +24 dB; read 1.2 s late, not answered

`>` is this station and `<` the channel. The level is over the noise between 1250
and 1750 Hz. Idle traffic, acknowledgements and handed-over turns show once and
are then counted. A packet that was encrypted on the air is marked `encrypted` and shown
with its text. Three unread bursts in a row during a contact are reported
with `/verbose` off as well. A `burst` record in `events.jsonl` holds each one.

Each chat session keeps its records in its own directory,
named for its UTC start, in `vara-chat/sessions` inside the data directory's
`working` folder (`HFMODEM_DATA_DIR`); the console names it when it starts.
`console.log` holds every status, heard, burst and slot line,
UTC-stamped, with `/verbose` on or off; `events.jsonl` holds heard, slot, burst,
passband and link records, with the channel and available CQ frame behind each
heard entry; `host.jsonl` holds the modem host's lines. A CQ marked `keyed on
slot N, advertising slot M` was heard on slot N but advertises slot M, where
`/answer` goes for that entry.

See [BBS files](VCHAT-BBS.md) for download limits, directory hosting and the
distinction between validated downloads and raw research capture.

Receive retry requests, successful retry reception, held outgoing bytes and local stall
closure are shown even with `/verbose off`. The closing notice reports elapsed time
without protocol progress, recovery requests sent and unacknowledged outgoing bytes.

In a BW500 chat initiated here, a pending receive retry can solicit up to two
additional NAKs after at least 12 seconds since the previous request and sufficient
fresh receive audio. Recovery waits for a clear channel and completed receive
candidates. Complete CRC-clean replies at an earlier requested base rate remain
acceptable if the peer missed a later request. Recovery consumes the existing
stall budget; it does not acknowledge unread data or keep a broken link alive
indefinitely.

### Beacon band hopping

Hopping is optional and starts only when requested. It transmits on every band you
name, or on every supported band for `auto` without a list. Nothing checks the
antenna match: visit each band first with `/band N` and verify it (use the rig's
TUNE control if needed), then name only bands that are ready.

```
/beacon hop 80 40 20 every 15
/beacon hop auto 80 40 20 every 20
/beacon hop status
/beacon off
```

The first form cycles through the listed calling channels in order. The second
chooses automatically within the list; `/beacon hop auto` considers all supported
bands. Lists use band numbers, not arbitrary dial frequencies or QSO slots.
In multimode `console chat`, `/beacon hop BANDS [MODE] [every MINUTES]`
visits narrow and wide CHAT calling channels. Choose a mode to send in
that mode alone. Omit it to use each running mode that fits, in turn.
Hop dwell defaults to 15 minutes and can be as short as 5 minutes, for example
`/beacon hop 80 40 20 every 5`. A last number
of 15 or less is minutes too, so `/beacon hop 80 40 15` beacons on 80 and 40 m
every 15 minutes; write `15m` for the band. Use `every MINUTES` for 20 or 30.

Each move requests the selected beacons on arrival, after five seconds of clear channel.
A manual `/band N` also requests an arrival beacon while hopping is enabled.
Each band has a minimum time since its last confirmed beacon, including manual
beacons: 15 minutes, or what `/beacon min MINUTES` or `[beacon] min_interval_min`
sets, 5 at the lowest. Naming a shorter interval lowers it too. Turning hopping off
and on does not erase that history. A busy arrival waits until clear or misses that
opportunity. Missed opportunities never produce catch-up bursts. Contacts, calling,
close exchanges, keying and off-channel following suspend hopping. Failed band
transitions pause it until an operator retries `/band N` and re-enables hopping. Both
forms skip a band still inside its minimum time and report why.

### Advertising trips

With `--advertise-mail`, each carrier sends one report of
[where to call for mail](mailgate.md) in place of the beacon and
broadcast below. Add `--advertise-names` to include calls with waiting
mail. Try `/advertise mail on` and `/advertise 20 sabir,vara every 30`
for both calling frequencies or `/advertise pchat20 sabir,vara` for just
one. Naming a carrier here leaves the running chat modes unchanged.

Multimode `console chat` can live on a home dial, normally the BBS dial off the
calling frequencies, and travel out now and then to say where it is:

```sh
hfmodem console chat --band 20 --dial 14112000 --bbs-answer --advertise "40 20 every 30"
```

```
/home 14112000
/advertise 40 20 vara pactor ardop every 30 dwell 120
/advertise text W9SSJ BBS on 14112.0 USB · Zork
/advertise status
/advertise off
```

Every `every` minutes (default 30) a trip leaves home once nothing is linked,
calling, pending, keyed or broadcasting, no command or restart waits, and no line
is half typed at the console; until then it waits and says why once. A trip
visits the calling channels of the bands named: narrow and wide,
or only those of the mode named, with ARDOP and Sabir each visiting both. Modes default to
every protocol running. At each stop, after a readback-confirmed move:

1. Each mode beacons in turn, the stop's own mode first, each after the usual
   clear spell and through the same admission as any automatic beacon. A stop
   still busy after 60 s for a beacon is skipped.
2. Each mode that sent a beacon and supports `/all` broadcasts the home dial. The default text is built from the call, the board's title and games,
   the home dial and the modes, for example `W9SSJ BBS on 14112.0 USB · Zork ·
   VARA PACTOR ARDOP`; ARDOP sends the longest form its frame carries, down to
   `BBS 14112.0 USB`. `/advertise text` sets your own.
3. The station listens for the dwell, by default 120 s, the time a CQ waits for
   an answer, then moves on.

After the last stop it returns home. The next trip is due `every` minutes after
the last one left, and never straight after it returns. A caller during a trip is
answered where it called. Once its link has sat settled on the calling dial for
20 s, so the caller's own QSY goes first, it is invited home with the
mode's own invitation (`<QSYF>` on VARA, `<Q:...>` on PACTOR and ARDOP, plain
words to a terminal), into the board when BBS answer is on. Where home is on
another band it is invited to a free slot off the calling frequency instead. The
trip ends with that contact and the station goes home. Games and the board never
run on a calling frequency.

Your own commands come first: `/cq`, `/call` or `/answer` during a trip holds it,
and once that contact is over the trip moves to its next stop. `/channel` or
`/band` ends it where you moved. Identification follows the usual rules: beacons
and broadcasts carry the call, so a move between stops keys no ID, and an ID still
owed goes out on the frequency it was earned on before the station leaves.
`/advertise status` and `/status` show the home dial, the next trip and the last
trip's account. `/advertise off` ends advertising and brings a trip under way
home; `/beacon hop` replaces it with plain hopping.

Automatic choices use unique stations heard in this session near the current UTC
hour (including adjacent hours), normalized by listening time. Evidence is bounded
to seven days and is separate from slot occupancy. Every third choice, or every
choice without activity evidence, explores the least recently monitored eligible
band. The reason is printed before each move. This is a local activity heuristic;
it uses no propagation forecast, and evidence is not saved across restarts. Only
multimode `console chat`, when it reports to PSKReporter, also asks it who hears us.

`/beacon MINUTES` returns to single-band beaconing. `/beacon off` and `/quit` cancel
hopping; repeating beacons also expire after 24 hours.

An addressed `<SMP>` broadcast means the sender has parked VMail for you.
`/vmail pending` lists notices saved in your mailbox across restarts.
For example, `/vmail collect N0BBS` calls that station on its saved notice
channel and uses the normal QSY exchange. If the notice is on another band,
use `/band N` first. Without a saved notice, collection calls on the current
band's calling frequency. Reception of a notice never starts a call by itself.
On a linked station, `/vmail collect` uses that link, and says so if mail has already
come on it or if none comes within 90 seconds. PACTOR collection proposes
`<QSYD>`, waits for `<QSYR>` (or ten silent seconds from an automatic peer), and
moves down 2500 Hz before waiting for mail.
Peer-initiated delivery after a PACTOR QSY also reaches the inbox. PACTOR VMail
uses the compatible text envelope parser and is experimental.

The relay forwards its mail after connection and QSY; there is no separate
download request. Each complete VMail is saved before `<SMR>` acknowledges it.
Forwarded mail retains its original sender and compose time separately from
the connected relay. `/vmail` lists saved mail, `/vmail N` reads it, and
`/bye` ends the contact. `/stop` uses the normal call/QSY cancellation behavior.
Failed calls and interrupted messages leave the notice available for retry.
A message repeated by the same relay with the same author, recipient, subject,
body and compose time (when it has one) is acknowledged without adding another
inbox entry.

Notices remain until `/vmail dismiss CALL`, because the relay may have more mail.
Dismissing a notice keeps downloaded VMails. To hold VMail for other callsigns,
list them in [`[held_mail]`](CONFIG.md#hold-mail-for-collection) and turn on
`/vmail parking`. Carrying mail to a different network requires `[mail.carry]`.
Unsupported extensions, including urgent and attachment envelopes, remain in
the session log without a success acknowledgement.

`/bbs list` requests a peer's directory. `/bbs offer N` selects an offer;
`/bbs capture` explicitly records opaque transfer bytes. It does not produce a
validated download. `/help bbs` lists every form.

`/email send TO_EMAIL REPLY_EMAIL SUBJECT` starts an outbound email-gateway submission.
Use `/email status` for its result and `/help email` for the workflow. Replies go to
the external reply address.

With [`[pskreporter] report = true`](CONFIG.md#pskreporter) in the station file, a chat
publishes the CQs and beacons it hears, and the JS8 stations, on PSKReporter. It says so when
it begins. `--no-pskreporter` turns that off for one launch, and `--pskreporter` turns it on
without the setting. `/pskreporter status` shows its state; `/pskreporter off` stops it.

## Keyboard CW and RTTY

Preview a CW contact on 7055 kHz, then open the terminal. For RTTY, give
the dial frequency in kHz instead. Omit `--freq` to leave the dial where it is.

```sh
hfmodem console cw qso --freq 7055 --dry-run
hfmodem console cw qso --freq 7055
hfmodem console rtty qso --freq 14080
```

For CW the signal is the USB dial plus the audio tone. At the default
700 Hz, the dial reads 7054.300 kHz for a signal on 7055.000 kHz.
The screen follows the dial. The log uses the signal frequency for CW
and the mark frequency for RTTY.

1. Listen and type a reply. The bottom line holds waiting text.
   Backspace removes the last character still in the queue.
2. Press **Tab** to open an over. The terminal sends the waiting text first,
   then sends as you type. Sent text appears with the received text.
3. Press **Esc** or **Tab** to finish the queue and turn over. In receive,
   **Esc** sends the waiting text as one over. **Ctrl-C** or **Ctrl-Q**
   stops transmission immediately and quits.
4. Press **Ctrl-K** to take the last call heard. Press **Ctrl-E** to
   log the contact in ADIF. Use `--log FILE` to choose the log and
   `--contest ID` to keep serials for a contest.

**F1** keys and calls CQ. **F2** through **F7** insert an answer,
exchange, contest report, 73, identification and QRZ, in that order.
In CW, `(`, `!`, `*` and `=` send KN, AR, SK and BT as joined prosigns.
Include your call in the exchange. The terminal adds no closing ID.

### Listening between words

Pause while typing CW to hear and read the other station. After eight
dits of silence the status changes from **SENDING** to **LISTENING (open)**.
The next character keys the radio again, even if the other station is
sending. The same over stays open until you turn over or leave the queue
empty for 60 seconds. Set `--hang SECONDS` to change the pause or
`--hang off` to stay keyed.

Set `--wpm` from 10 to 40 (default 20). Use `[` and `]` to change speed
by one WPM. The reader follows the other station's speed independently.
Set `--tone HZ` at startup or use `{` and `}` between overs to move the
tone by 10 Hz. The latter moves the signal too, keeping the dial fixed.
Use `--station FILE` to select a station, `--power W` for transmit power
and `--recording off|contacts|everything` for session audio.

### Tuning and levels

Press **Ctrl-F** to find a nearby signal or use **Left** and **Right**
to move reception 10 Hz. The spectrum shows R for CW reception and t
for a separate transmit tone. RTTY uses M and S for receive mark and
space, m and s for transmit. **Ctrl-N** cycles through automatic,
follow receive and fixed transmit. Automatic follows receive unless
you have called CQ. **Up** and **Down** change squelch. **+** and **-**
change drive by 1 dB. In RTTY, **Ctrl-R** changes polarity and **Ctrl-U**
toggles unshift on space.

For either mode use `--kiwi [HOST]` for a witness receiver or `--page`
to work from [Live text](README-station.md#live-text) on the station page.

## Voice and CW

Macagua provides speech recognition and synthesized voice; merlin encodes and
decodes CW. The contact terminal prepares reply drafts for operator review.
Both modes are alpha. Preview a contact without opening the radio:

```sh
hfmodem console voice fly --dial 14.285 --cq --dry-run
hfmodem console voice fly --waveform cw --dial 14.050 --cq --dry-run
```

Dial frequencies here are MHz. Replace `--dry-run` with `--execute` for a
supervised contact, on the radio's own frequency when `--dial` is omitted.
Press Enter to send a draft. The audio peak follows the station's
transmit drive unless `--drive` or `[voice] drive` names one. Voice requires local
speech models and a speech runtime. `hfmodem console voice test` uses the
computer's microphone and speakers without the radio.

In `voice fly`, listen first. On SSB, RADE V2, NORA V2 and PACE V1 you can also
talk through a microphone or type as you go. Both wait for the other station
to finish. The screen warns you ten seconds before the key limit.

**Receive filter.** On the FTDX10 and FT-891, press `u` to close the filter
around the signal you hear or the last one you heard on this frequency.
On SSB, `u` selects the next narrower filter and keeps the low edge.
Press `u` again or quit to restore the previous filter. During an over the
change waits until you finish. The width appears beside the dial.

**AGC.** Digital voice is received with AGC off and SSB with AGC on. If you
change AGC on the radio, you can still transmit.

**Microphone.** Add `--mic` for the default input or `--mic "NAME"` for a
headset. To save that choice, set `mic = ""` or `mic = "NAME"` under `[voice]`.
`--mic list`, or Space when you haven't chosen one, lists the inputs. The radio's sound
card is refused. Press Space, wait for **talk now**, then speak and give
your call. Press Space again to finish or Esc to stop immediately. The
microphone closes between overs. Without a recognition model the session
still logs the over and follows your recording setting.

**Keyboard.** Press `k`, type ahead if you like, then press Tab to transmit.
Punctuation, Enter or a short pause starts a phrase. Backspace edits waiting
text. Pasted text goes into the line as if you had typed it. Sent text turns cyan. Tab or Esc finishes the over and adds your call
if needed. Eight seconds of silence also ends it. Ctrl-C or Ctrl-Q stops
and quits. F1 sends CQ. F2 through F7 insert an answer, exchange, contest
report, 73, ID or QRZ. Before Tab, Ctrl-K takes the last heard call and
Ctrl-E logs the contact.

On SSB and digital voice, words appear as you listen and only the final
transcript goes into the log or a reply. Use Up and Down or Page Up and
Page Down to read earlier overs, and End to follow the conversation again.

To hear SSB on the station page, press **Listen** and choose **Clean voice**.
For local playback, add `--hear` to `hfmodem console voice monitor` or
`hfmodem console voice fly`. Use `--hear "NAME"` to choose another output.
The console refuses the radio's sound card and retries if the output disappears.

Clean voice limits the audio to the speech band, steadies the volume through
fades and reduces steady whistles and background noise. It mutes while you
transmit. The recognizer and recordings keep their usual audio.

Both modes use the same `[voice]` language settings. By default,
`language_backend = "local"` starts llama.cpp with `language_model` pointing to
a local GGUF file. To use OpenAI API credits, add these settings to your station
TOML (merge them into an existing `[voice]` section):

```toml
[voice]
language_backend = "openai"
language_base_url = "https://api.openai.com/v1"
language_model = "gpt-4.1-mini"
language_api_key_env = "OPENAI_API_KEY"
```

Set `OPENAI_API_KEY` in the environment of the process launching hfmodem. The
configuration stores only the environment variable's name; the key is not
written to session provenance. Use a model available to your API project that
supports Chat Completions and JSON mode. The client follows the
[OpenAI Chat Completions API](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).

For another OpenAI-compatible service, set `language_base_url` to its API base
(including `/v1` when required, without `/chat/completions`) and
`language_model` to its model ID. Set `language_api_key_env` to that service's
key variable, or `""` for an unauthenticated server. The service must support
JSON mode. A service that also accepts `json_schema` gives fewer rejected drafts,
and hfmodem tries that first. For older endpoints that only
accept `max_tokens`, set `language_token_parameter = "max_tokens"`; the default
is `"max_completion_tokens"`. `language_max_tokens` defaults to 2048 and
`language_timeout_s` to 30. Increase the token limit if a reasoning model
exhausts it before producing its reply. A failed request is not repeated, except
once in JSON mode when the service refuses `json_schema`.

Endpoint mode sends QSO text, station facts and recent dialogue to the selected
service for extraction and reply drafting. It requires no local GGUF or
llama.cpp process. Macagua still uses local speech recognition and synthesis;
`--models` can supply those speech paths without replacing the endpoint model
ID. Merlin (`--waveform cw`) needs no speech-model manifest. Operator approval
and station-fact checks still apply. Experimental transmission marks,
watermarks and the `channel` experiment require the local backend.

<a id="voice-over-freedv"></a>

### Digital voice

Listen for FreeDV's RADE V2, NORA V2 and PACE V1 together on USB on every band.
RADE V2 and NORA V2 cannot hear their V1 counterparts.
Use `--waveform radev2`, `--waveform norav2` or `--waveform pacev1` to call CQ or call
a station you haven't heard. Replies use the mode you heard. The draft shows
which mode will go out. Press `x` on a ready draft to change it, then review
the new draft before pressing Enter. With no draft, `x` chooses the mode for
your next CQ and for stations you haven't heard.

Press `g`, type a dial in MHz or kHz and press Enter to change frequency. It works
in the middle of someone else's over and in SSB and CW sessions too.

Older commands still work. `freedv` means `radev2`, and `nora` means `norav2`.
[Soundings](#plans) also accept `hear-freedv` for `hear-radev2` in commands and saved plans.

1. Set up speech and language as above. Install the trained nets with
   `python3 -m pip install 'hfmodem[caracara]'`. In a source checkout use
   `python3 -m pip install -e packages/hfcaracara`. The setting `[voice] freedv_nets`
   overrides the RADE V2 file alone. If PACE V1 is missing, run
   `python3 -m pip install --upgrade hfcaracara`. The other modes still work.
2. Check the plan with `hfmodem console voice fly --waveform norav2 --dial 14.236 --dry-run`.
3. Listen with `hfmodem console voice monitor --waveform norav2 --dial 14.236`.
4. Use `--execute` in place of `--dry-run` to call or answer. Approve each over.

Give `monitor` a recording with `--wav FILE` to read it without a radio.
Use `voice test --waveform norav2` to practice through the computer.

NORA V2 occupies about 800 Hz, from 1100 to 1900 Hz above the dial.
It sends your call sign and the first four characters of your grid in pauses
and at the end. Use a call sign with one or two prefix characters, a digit
and up to three suffix letters.

PACE V1 uses 600 Hz, from 1200 to 1800 Hz above the dial. It sends your
call sign (up to eight characters) at the start and end, and the first four
characters of your grid before the closing call sign.

To work between WAV files, run

```sh
python -m hfmodem.caracara tx speech.wav signal.wav --waveform pacev1 --callsign W9SSJ --grid EN63
python -m hfmodem.caracara rx signal.wav heard.wav --waveform pacev1 --events heard.json
```

Both commands also take `--waveform norav2` or `--waveform radev2` (the default)
and `--weights FILE.npz` for a different set of nets. Omit `--grid` for RADE V2.
The optional events file gives sync times, callsigns and any grids read.

In live `fly` or `monitor`, press `h` to turn decoded speech on or off. It starts off.
While it is on, you also hear the computer's own voice as it is sent, from a draft or the
typing line. Microphone overs stay silent there.
Use `--hear` to start with the computer's default speakers on, or `--hear "NAME"` to
choose another output. The console refuses the radio's sound card. Speech follows
about a second and a half behind and stops when you transmit. Press `p` to replay
the last received over.

```text
RADEV2 | RADIO | K5TMH | LISTEN | Hear on
RECEIVING | SNR +13 dB | text: W9SSJ | RADE V2
19:42:15Z  RX  W9SSJ  RADE V2: SNR +13.0 dB
CQ CQ CQ. This is Whiskey 9 Sierra Sierra Juliet.
```

1. **Answer.** Press `v` to confirm the call sign, then Enter to accept the signal report, which
   is filled in from the SNR.
2. **Send.** Press `a` to preview the draft or Enter to send it. If the other station is still sending, the over
   waits for it to finish, and one second more. After 10 seconds of waiting it needs Enter again.
3. **Ask for a repeat.** Press `f` to ask for what is missing. When the other station asks,
   your last over is drafted again.
4. **Close.** Press `b` to say 73. The session saves digital contacts in `contacts.jsonl`
   and live contacts in `contacts.adi` as `DIGITALVOICE`. RADE V2 uses the
   `FREEDV` submode. NORA V2 and PACE V1 put their names in the comment. The session's
   `transcript.txt` names the mode of each over.

An over whose end is lost in a fade is read about two to four seconds after its signal goes.

#### Find a station

`hfmodem console voice peers --waveform radev2` lists RADE V2 stations on
[FreeDV Reporter](https://qso.freedv.org), busiest dials first and the latest to transmit at the top. Use
`hfmodem console voice peers --waveform norav2` or `hfmodem console voice peers --waveform pacev1`
for stations on [HamDV](https://hamdv.rfcake.com). The lists are anonymous.
`--band 20` limits the list to 20 metres, `--all` includes other and unknown modes,
and `--json` gives the list as JSON. Distance and bearing use the grid in the station
file (`--station FILE`).

In a live digital voice `fly` or `monitor`, press `l` for the list that matches
`--waveform`. Press `x` to switch maps. Use Left and Right to change pages. Press a number from 1 to 9, then Enter to tune between overs.
Press `h` to turn decoded speech on or off with the list open. Tuning clears the
old contact, draft and queued speech. Press `l` again to go back without tuning.
The screen shows who is transmitting on your dial and who heard you in the last
15 minutes, with SNR. A QSY request only displays a notice.

Reporting is off by default. The maps are public and show your call sign,
grid, dial and what you hear. Choose each separately for the session.

- Use `--freedv-reporter` or `--no-freedv-reporter` for RADE V2
  ([station setting](CONFIG.md#freedv-reporter)).
- Use `--hamdv` or `--no-hamdv` for NORA V2 and PACE V1
  ([station setting](CONFIG.md#hamdv)).
- Use `--pskreporter` or `--no-pskreporter` for every digital voice station whose call sign is read
  from its signal ([station setting](CONFIG.md#pskreporter)). RADE V2 is reported as `FREEDV`,
  NORA V2 as `NORAV2` and PACE V1 as `PACEV1`.

## VARA transmit calibration

`hfmodem console vara txcal --band 40 --execute` transmits stepped audio drives
at the current dial and reports RF power and ALC. `--band` checks the band; it
does not retune. Use the recommendation for the current radio and audio chain;
`--set` records the recommended drive and codec volume. Transmit-level monitoring warns
when the codec volume changes.

## Advanced messages, witness and power options

Winlink credentials come from `--mail-password-file PATH`, `WINLINK_PASSWORD`,
`WINLINK_PASSWORD_FILE`, the file `~/.winlink-pw`, or an interactive hidden prompt,
in that order and in every mode; the call prints which one it used. Unattended execution
without a credential refuses before the radio opens. The password is kept out
of command-line values and saved transcripts. Never commit credential files.

On either mail system, `--send delivery` sends a test to `delivery_to` in
`operator.toml` under the selected data directory. Set `HFMODEM_DELIVERY_TO`
to override it. A Winlink VARA TX flight sends this test by default.
A RadioPost call normally exchanges queued mail. With VARA, `--direction rx`
offers nothing.
`--send long` sends a long delivery test: the same header and site link around
about 11.6 KB of lorem text (4.1 KB compressed), so the link can step up.
`--send noise:16k` sends the delivery test with an attached file of random
bytes that B2F cannot compress; the body names the file, its size and its
SHA-256. The size is bytes or KiB with a `k` suffix, 4k by default and at most
64k.

`--send FILE` reads a B2F file. RadioPost carries its subject, text,
attachments and To and Cc addresses. Use an e-mail address or
`rp:OFFICE/NAME`. A bare callsign or `wl:CALL` names a Winlink mailbox and
stops the call. RadioPost takes up to 1 MiB on the link, including attachments.

`--send outbox` offers the mail eligible at that station. `--send again`
offers the unfinished messages from the last call on that system that has
any, with their original IDs and bytes. Use `--dry-run` to see which
messages will go. A RadioPost test or named file goes only on that call
and on retries. See [planning one call](MAIL.md#plan-one-call).

The arm freezes sender, recipient, MID and message hash so later configuration
changes cannot alter the recorded message. Missing delivery configuration
refuses during planning.

An optional `operator.toml` example is:

```toml
delivery_to = "your-address@example.net"
witness_candidates = "/absolute/path/to/kiwi-candidates.csv"

# Enable this only after measuring your own smartplug/radio combination.
# [power]
# mac = "00:11:22:33:44:55"
# alias = "my-radio"
# zero_w = 0.5
# idle_w = 21.0
# carrier_w = 40.0
```

The witness inventory is CSV with `hostname`, `port`, `name_location`,
`lat_lon` (latitude,longitude) and `free_channels` fields; `tools/kiwi_witness.py --help` shows selection options.
`console data refresh kiwi` rewrites it from the public KiwiSDR directory.
`HFMODEM_WITNESS_CANDIDATES` overrides the inventory path. Witness geography
comes from your station grid; an explicit `--grid` can select another location.
An absent inventory reports no witness and a regular flight may continue.
The Sabir one-way proof command requires a placed witness and refuses without
one. The shipped Kiwi client requests uncompressed USB audio with fixed gain.

Power control is optional and disabled until an explicit smartplug MAC and measured
limits are configured. It supports the legacy TP-Link local protocol on port 9999.
Every cached address is checked against the device MAC and, if configured, its alias. A
carrier above the measured threshold refuses a power cycle. Stop the transmitter before
using a relay, whatever the meter reads, and measure the limits for your own hardware.

## Following a call

During a call the terminal has one line for each transmission (`→`) and each reception
(`←`), and a last line with the state of the work:

```text
19:54:39 → over #2 data 89 bytes "Net report" to 162 of 332
19:54:40 ← asks for a repeat
19:54:44 → over #2 data 89 bytes, try 2
19:54:49 ← acknowledged
19:54:50 → gives the turn
         == they send
Sending 1 of 2 "Net report": 162/332 bytes confirmed, 48%, 420 B/min, 24 s left
```

PACTOR shows the signal name and its meaning, as in `CS4 asks for faster` or
`Z27 asks for a repeat in another form` in PACTOR-4. For ARDOP, ARDOP Burst and
VARA the screen says what a signal does, such as `asks for a repeat`, and gives
the form of each data transmission:

- ARDOP: modulation, symbol rate and width, as in
  `data 4PSK 100 baud, 500 Hz, 114 bytes`.
- Burst: parts, modulation, code rate and width, as in
  `data, 12 parts, 16QAM 0.40, 500 Hz, 114 bytes`.
- VARA: the record number, unless it is the one the link starts with, as in
  `over #7 record 5 data 173 bytes`.

In Burst, `← 11 of 12 received` means the other station has 11 parts of our last
transmission. `11 of 12 parts read` at the end of a data line means we read 11
parts of theirs.
`1 part again, 21 new` means one part was lost in our last transmission and goes
again with 21 more. `10 fill a gap` counts parts with bytes lost before that, which
the last transmission did not repeat. `try 2` means the same parts go again. The
count after the subject includes parts the other station already has and the bytes in
this transmission. The progress line reads `28385/42131 bytes confirmed in order,
1052 arrived after a gap` while an earlier part is still missing.

The screen quotes short text, gives a longer one such as a gateway's greeting whole on
lines of its own, and identifies parts of a compressed message by its name.
`heard something, not read` means the modem could not decode a signal. `==` marks
a change of the link, `!!` a problem, and `×25` a signal that has come 25 times.

The last line counts the bytes the other station has confirmed. A message it has accepted
reads `Waiting to send ... none keyed yet` until its first byte goes out. After cleanup and any
listening tail, the console shows the results together. If mail is unfinished,
the last line gives the [retry command](console-mail.md#sending-unfinished-mail-again).
Queued mail stays in the outbox. For a test message or a file outside the queue,
the result says `not delivered`. Use `--send again` to offer the same message with
the same ID.

```text
  result: sent "Net report" (TEST00000001), 332 bytes
  result: stays in the outbox "Weather" (TEST00000002): accepted, and none of its 262 bytes were keyed
  send again: tools/console vara fly K1ABC --band 40 --mail wl --send again --execute
```

In a file or a pipe the state is a line of its own, written as the work moves on. The arm
record keeps the complete log, and `ONAIR_VIEW=full` puts all of it on the terminal.

## Stop, records and replay

`Ctrl-C` stops a flight and lets its launcher release PTT and finish recording. A mail
call closes its link first where the mode does that; see `Ctrl-G` above.
A foreground HFLINK station also accepts `quit`. Read the teardown result:
it reports whether cleanup succeeded. `hfmodem down` (`tools/onair.sh down` in a
checkout) is the emergency cleanup command and remains usable without station
identity settings. `CLEANUP COMPLETE` requires a PTT line read low or a CAT PTT
readback of unkeyed. With neither reading, including bench and no-rig runs, cleanup
reports `NOT CONFIRMED`, exits nonzero, and the console records incomplete cleanup.
Complete diagnostic transcripts stay in arm records. `hfmodem console MODE status` and `hfmodem console log`
read saved evidence without touching the radio.

The station service mounts the watch-only logbook and replay face at
`http://127.0.0.1:8737/` (or the station's configured port). It uses the loaded
station identity, including empty defaults. Audio access is restricted to the
selected evidence trees. Expand a QSO and select **Inspect rehear** to decode
saved audio; playback and decode events share the recording clock.

Choose **Globe** to see [stations heard and contacts logged](../tools/logbook_view/README.md#station-globe).
The station page and its ADIF export include the station's own log,
`qso-log.adi`, when present.

To include additional contacts in the live logbook and `/api/log.adi`, set an
optional directory in the station file. Relative paths resolve beside that file:

```toml
[desk]
adif_dir = "imported-logs"
```

The face reads that directory's `.adi` files on each log request. `/api/log.adi`
is the LoTW ADIF export. Inbox confirmations are refreshed only on explicit request:

```sh
hfmodem console logbook --imap ACCOUNT
hfmodem console logbook --root PATH --adif FILE --export DIR
```

`--imap` performs one refresh using the app password in `~/.imap_password`;
the service never polls the inbox. `--adif FILE` imports contacts into an offline
snapshot and is repeatable. Static export accepts optional `--audio-base URL`
and `--hostname HOST`; it excludes transcripts and requires recordings to be
uploaded separately. With no action, `console logbook` prints usage.
See the [replay guide](../tools/logbook_view/README.md) for packet, byte and timing
limits. The [site examples](https://hfmodem.ssj.lol/examples/) show successful
PACTOR-3, VARA and ARDOP mail transfers, with the recorded outcomes and limits
stated for each exchange.

For migration from a prior private checkout, import each explicitly selected
roster with `console data import-roster MODE PATH`. Keep historical recordings
and arms in their original tree and use the logbook's explicit `--root` option.
A source baseline comparison is optional through `HFMODEM_SOURCE_BASELINE`; snapshot
qualification through `--qualify` remains a separate execution check.
