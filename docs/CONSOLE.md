<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Console and operator tools

The console provides per-mode monitoring, including receive-only PACTOR chat
for P1 broadcasts and RUP beacons, bounded PACTOR/VARA/ARDOP/RPR Winlink
attempts and campaigns, Kestrel chat with VARA chat peers, supervised voice and CW,
ALE/HFLINK, HF selcall, and a logbook with audio replay. The project remains an experimental prerelease for developers only. Successful live-radio
mail exchanges are established; the [status guide](STATUS.md) describes each mode.

## Install and receive Winlink mail

Use Python 3.13 on macOS or Linux; Windows support is experimental.
Plug in the FTDX10's USB CAT and audio connection, or the FT-891's CAT connection and
external audio interface. The FT-891's USB CAT connection alone does not carry audio.

Open Terminal and paste this block:

```sh
python3.13 -m venv ~/hfmodem-env
. ~/hfmodem-env/bin/activate
python3 -m pip install --pre hfmodem
hfmodem winlink
```

A virtual environment also works on Linux distributions that protect their
system Python from pip installs. Live operation uses Hamlib (`rigctl` and
`rigctld`), `flac` for recordings, and `nc` for launcher connections; Linux
also needs the PortAudio system library. Setup checks the command-line tools and
can offer to install missing tools through Homebrew or apt, with your consent.
Homebrew supplies `hamlib` and `flac`, plus `netcat` if `nc` is missing. The apt
packages are `libhamlib-utils`, `libportaudio2`, `flac` and `netcat-openbsd`.
If Linux audio discovery reports missing PortAudio, install `libportaudio2` and rerun.
Downloads and system dependencies determine installation time; a live exchange depends on the
channel, gateway and propagation.

When no station is saved, `hfmodem winlink` starts guided setup. Choose the
FTDX10, the FT-891 or another radio by its Hamlib model number (unverified), enter
your callsign, select your regulatory profile and US licence class where applicable,
and check the CAT/PTT and audio devices. Grid is optional; press Enter to skip it. A
single detected USB audio card can be selected automatically; a laptop's built-in
microphone is never chosen for you. Confirm whether to enable later calls. Setup only
writes configuration and does not access the radio. Use the radio's Enhanced serial
interface for CAT and its separate Standard interface for RTS PTT. Set CAT speed to
38400 baud, which the current launcher expects. Set the rig's own PTT menu to match
`[rig.ptt] line = "rts"` (default) or `"dtr"` (PACTOR-only).

Next choose the mail modem:

- **PACTOR-3** (the default) has the most gateways and is steady when signals are weak or fading.
- **VARA HF** is fast when signals are good, with fewer gateways.
- **ARDOP** has many gateways. It is usually slower and suits short messages.

Then choose the band your antenna is ready for; the
band menu uses your configured profile. The console fetches the current public
gateway CSV, filters channels by the configured licence and UTC hours, and
ranks them by distance when you provide a grid. Choose a gateway and channel,
then a mail task: **Receive mail** (the default) or
**Send a text message and receive mail**. Sending asks for **To** (a callsign or email address), **Subject** and
**Message text**. Review the final **Start this mail call?** prompt. The Winlink
password prompt is hidden; the password is held for this session only, not
saved in the station file.

After confirmation and the password prompt, the guided call prepares and
verifies the known Yaesu DATA USB mode, data audio route, RTS PTT and saved RF
power target, initially 20 W. The startup summary shows what will be set.
The launcher holds the station lock during preparation and the call; the radio
settings persist afterward. Audio drive remains provisional: watch the radio's
ALC during transmission and adjust drive for your own audio chain. Guided
FT-891 calls do not start an auxiliary witness recording by default.

On ARDOP, the first message data can wait about 20 seconds after connecting while hfmodem
learns whether the gateway has [Burst](protocols/ardop/22-BURST.md), its faster mode. The
screen says when it is waiting.

## Subsequent calls and previews

In each new Terminal, activate the environment saved during installation.
Then choose a call or preview:

```sh
. ~/hfmodem-env/bin/activate
hfmodem winlink pactor
hfmodem winlink vara
hfmodem winlink ardop
hfmodem winlink vara NS0A --band 40
hfmodem winlink pactor --refresh
hfmodem winlink vara --dry-run
```

The example selects 40 m. Choose the band and profile limits for your station;
the operator remains responsible. A callsign narrows the gateway choices,
`--band` narrows the band, and `--refresh` first brings the station list up to date. With saved setup, `--dry-run`
previews without opening radio hardware or requiring Hamlib. Normal calls
retain the final start prompt.

`Ctrl-C` stops a call and lets the launcher release PTT and finish recording.
Read the transfer and teardown results: connecting to a gateway, transferring
mail and confirmed destination delivery are different outcomes.

```sh
hfmodem console setup --replace
hfmodem console peers refresh
hfmodem console pactor peers
hfmodem console log
```

Rerun setup to change the station. The saved defaults are
`~/.config/hfmodem/station.toml` and `~/.local/share/hfmodem`, respecting
`XDG_CONFIG_HOME` and `XDG_DATA_HOME`. `HFMODEM_STATION` and
`HFMODEM_DATA_DIR` select explicit alternatives. The station file is the authority
for identity, rig, audio and transmit permission; `transmit = false` disables
station transmission. Keep credentials and recordings out of public commits.
See the [station guide](STATION.md) and [configuration reference](CONFIG.md)
for manual settings and audio calibration.

## Send a message and read received mail

The guided mail task menu can send ordinary text; no B2F file is needed.
You can also supply the message directly:

```sh
hfmodem winlink vara --to CALL --subject 'Hello' --body 'Message'
hfmodem winlink --inbox
```

Replace `CALL` with the recipient's callsign or email address. The send command
still offers gateway selection and the final start confirmation, and receives
mail in the same call. If the gateway does not confirm your message, the screen shows the command
that resends the same message, so it can't arrive twice.
`--inbox` reads saved received messages entirely offline.
VARA chat VMail is a separate mail system; read it with `/vmail` in the chat console.

`hfmodem console wl mail new` writes a message in your editor and queues it. `wl mail
list` shows the queue; `inbox`, `read`, `reply` and `forward` handle received mail;
`listen` answers P2P mail beside chat. A flight sends the queue with `--send outbox`.
`--check` lists waiting mail, `--fetch MID` takes only the named messages and
`--choose` asks at each batch.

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

## Stations to call

```sh
hfmodem console peers refresh            # every mode
hfmodem console ardop peers --refresh    # one mode, then its list
hfmodem console peers                    # where each list is, its source and its age
```

A refresh reads the stations on the air now from rmsradar.ku0hn.radio, which
carries the Winlink gateway status feed. `--winlink` also downloads the list that
winlink.org serves, and `--csv FILE` reads one saved from there instead. A channel
in either source is listed; where they differ, winlink.org's mode, bandwidth,
hours and town stand. Active means that the station reported to Winlink in the
last 48 hours, and `peers` shows how long ago. Gateways for other modems, which
Winlink lists under other service codes, are left out.

`offset_hz`, `last_result`, notes and any other field you add stay, and so do your
channel IDs and their order. A station that no source lists is kept as inactive:
`peers --all` shows it and campaigns pass it by. Nothing is marked when a source
does not answer, and a bad reply changes no file. Downloads are reused for ten
minutes.

The lists are files named `peers.json`, one for each mode, in the operator data folder:
`HFMODEM_DATA_DIR` if set, `operator-data` in a checkout, or `~/.local/share/hfmodem`
for an installed hfmodem. A checkout or git worktree with no list copies the one from
the main checkout or the installed folder.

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

Use `--replace` on `data import-roster` to replace a nonempty roster deliberately.
Empty peer listings and logbooks work; a flight without a matching peer refuses
before opening hardware. Run each command's `--help` for supported mode options.
`--sense` checks occupancy once. `--pounce SECONDS` waits for a clear channel.
`--force` bypasses the occupancy decision and leaves the other checks in place.

A flight or campaign requires exactly one of `--dry-run` or `--execute`.
Review the printed frequency, rig, drive, source identity and complete command
before using `--execute`. Named level presets describe launch parameters;
verify actual RF output and audio linearity on your own station. An accepted
command or a local decode does not establish delivery to the far end.

`--power WATTS` sets the radio's RF power at the start of a flight in place of
the preset's, and every flight and chat session lowers a radio found above
`[rig] power_clamp_w` to it; see [the station file](CONFIG.md#transmit-power).

For PACTOR, use [P3 mail and campaign selection](pactor3-operation.md),
[robust connect](pactor-robust.md), [P4 mail](pactor4-mail-experiment.md)
and [P4 opening](pactor4-entry.md). The [traffic key](implementation/pactor/console-traffic.md)
explains prepared, cancelled and committed TX and unread receive loss.
For passive P1/RUP reception use [PACTOR chat monitoring](pactor-unproto.md).

## Robust Packet Winlink

RPR runs our Winlink client in the station process over brubru's connected
AX.25 link. Set `HFMODEM_STATION` to the operator's station file and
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
`peers` prints a warning at a channel whose centre ±255 Hz does not fit the
data segments of the station's licence class. Do not use W9OTR's 28305.9 kHz listing.

Preview each arm, then execute the chosen one:

```sh
tools/console rpr fly W9OTR --band 80 --sense --dry-run
tools/console rpr fly W9OTR --band 80 --sense --execute
tools/console rpr fly KO0OOO --band 80 --sense --dry-run
tools/console rpr fly KO0OOO --band 80 --sense --execute
tools/console rpr fly KO0OOO --band 20 --sense --dry-run
tools/console rpr fly KO0OOO --band 20 --sense --execute
```

W9OTR 80 m is centre 3598.5 kHz, dial 3597.0 kHz, listed 00–23 UTC.
KO0OOO's 80 m channel is centre
3589.0 kHz, dial 3587.5 kHz, listed 02–13 UTC; its 20 m channel is centre
14110.0 kHz, dial 14108.5 kHz, listed 14–01 UTC. Hours are advertised
availability, not proof that the gateway is listening now.

RPR is slow: level 0 is 200 bit/s. The exchange timeout defaults to
1200 seconds; use `--mail-timeout S` to change it. Console arms fetch by default;
`--send FILE` or `--send delivery` also offers a message. The launcher accepts the
same mail flags as ARDOP: repeatable `--mail-send FILE`, `--mail-fetch`,
`--mail-to`, `--mail-subject`, `--mail-sid`, `--mail-out` and `--mail-timeout`.
For example:

```sh
tools/onair.sh rpr-mail W9OTR 3598500 --mail-fetch --mail-timeout 1200
```

Watch for transmit events, a frame from the gateway, `CONNECTED GW`,
`mail: remote SID` and `mail: exchange complete`. `mail: exchange failed`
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
transmit journal. Received messages are written to `mail/` as `.b2f` files by
default; `--mail-out DIR` selects another directory. The launcher transcript lands in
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

Attach leaves hardware unopened. Omit `--receive` to request transmit ownership,
including its brief keying proof. See [station service](README-station.md).

## Receive-only operation

```sh
hfmodem console pactor monitor
hfmodem console rtty monitor --freq 14080
hfmodem console rsid monitor
hfmodem console dsc monitor --freq 8412.8
hfmodem console wwv monitor --freq 9998.5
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

`rsid` names the mode that a signal [announces](rsid.md), and `rtty qso --rsid`
announces your CQs. `dsc` reads [maritime selective calls](protocols/bateleur/DSC.md).
`wwv` prints the date and time from [WWV or WWVH](clock.md); `hfmodem clock` can set
the computer's clock from it.

For ALE scanning, sounding, manual calls and native text, follow the
[HFLINK guide](console-hflink.md). ALE AMD text, DTM/DBM data and numeric selcall
pages have different encoding, length and acknowledgement rules; the console
reports them explicitly. The passive `ale monitor`
and `selcall monitor` commands never transmit.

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

`hfmodem console chat` runs VARA, PACTOR and ARDOP chat in one session, on one
channel at a time, in the line console. `/channel ID` and `/band N [vara|pactor]`
move; `vchat20` and `pchat20` name the built-in calling channels. `/cq`, `/beacon`
and `/call CALL` take a mode name to send in; `/stop MODE` and `/restart MODE` stop
or start one protocol. `--mail` also answers P2P Winlink mail.
`hfmodem console pactor chat` runs PACTOR chat alone.

### VARA chat quickstart

Chat with VARA chat peers using hfmodem's Kestrel modem. Use Python 3.13 on macOS or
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
checks the required system tools. If Winlink setup is already saved, reuse it;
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
`/answer N` uses the bandwidth advertised by the heard CQ.

| Command | Action |
|---|---|
| `/heard`, `/slots` | Show heard stations and channel activity |
| `/answer N` | Answer a heard CQ. On PACTOR, `p1` to `p4` after it caps the level, and `normal`, `robust` or `longpath` names the kind of call |
| `/cq [SLOT] [repeat]` | Call CQ on a free slot, optionally repeating; in `console chat` a mode name may end the line |
| `/call CALL [SLOT]`, `/call CALL cf` | Call a station on a slot or the calling frequency; takes the same PACTOR words as `/answer`. In `console chat`, `/call CALL MODE` names the mode and `/call CALL CHANNEL` moves there first |
| `/channel ID` | In `console chat`, move to a channel, such as `vchat20` or `pchat40` |
| `/mode [vara\|pactor\|ardop]` | Show or set the mode that `/cq`, `/beacon` and `/call` use when none is named. It holds until you change it or name a channel; `/status` shows it. A mode named on one line, as in `/beacon now ardop`, is for that line only |
| `/qsy SLOT` | Move this link to another slot |
| `/band N [vara\|pactor]` | Move to a band's calling frequency; the mode name is for `console chat` |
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
| `/chess new WHITE BLACK` and other `/chess` commands | Keep a correspondence chess game |
| `/bbs list`, `/bbs get N` | List files and download a selected file with checksum and format validation |
| `/bbs request N`, `/bbs capture` | Ask for a file offer without accepting it, or record the raw transfer |
| `/bbs enter`, `/bbs term plain`, `/bbs term ansi16 80 24` | Open the linked station's board, and choose how it is shown |
| `/bbs reload` | Read this station's board settings again |
| `/bbs answer on`, `/bbs answer off` | Answer every caller into this station's BBS off a calling frequency; `--bbs-answer` sets it at launch |
| `/home [HZ]` | Show or set the home dial, off the calling frequencies; `--dial` sets it at launch |
| `/advertise BANDS [MODES] [every MINUTES] [dwell SECONDS]` | Advertising trips from home; `text TEXT`, `text default`, `status` and `off`; `--advertise` and `--advertise-text` at launch |
| `/all cf`, `/all slot N`, then `/all [MODE] TEXT` | Choose the place, then broadcast to every station listening; `force` sends now, `status` shows it and `off` stops |
| `/email send TO_EMAIL REPLY_EMAIL SUBJECT`, `/email status` | Send email through the linked station, or show how it is going |
| `/inquire heard` | Request the connected peer’s last-heard list |
| `/auto`, `/auto on`, `/auto off` | Say whether calls are answered, or answer them or none, in every mode. With it off, a contact already up goes on and answers to your own CQ are still taken; with `--mail`, calls to the mail callsign are still answered |
| `/verbose on`, `/verbose off` | Show or hide transmit and receive diagnostics |
| `/power [WATTS]` | Show or set RF power, held to the station clamp; set after the key drops if transmitting |
| `/services [LETTERS]` | Show or set the services offered in every protocol's beacon letter and `<S:...>` opening, such as `/services V E B`; `--services VEB` sets them at launch |
| `/monitor [MODE on\|off\|only]` | On a PACTOR channel, switch the calling-dial monitor's `p1`, `p2`, `p3`, `p4` or `robust` decoder; `/monitor all` restores them |
| `/pskreporter [status\|off]` | Show PSKReporter reporting, or stop it |
| `/status` | Show the current operation |
| `/help [COMMAND]` | List the commands, or explain one, as in `/help beacon` |
| `/bye [text]`, `/quit` | Close the contact or leave the session |
| `/stop` | Cancel the current operation; abort a connected link and discard unconfirmed text |
| `/stop MODE`, `/restart MODE` | In `console chat`, stop one mode, or start one that has stopped |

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
the inviter moves, sends `<TL>` there and waits 35 seconds for the partner's
`<QSYR>`; without it, the inviter returns to the calling frequency and keeps
the link. Passive following covers the current
receive passband; activity outside it is missed. `/follow cf` returns to the
calling frequency. Each chat session keeps its records in its own directory,
named for its UTC start, in `vara-chat/sessions` inside the data directory's
`working` folder (`HFMODEM_DATA_DIR`); the console names it when it starts.
`console.log` holds every status, heard and slot line the console shows,
UTC-stamped; `events.jsonl` holds heard, slot,
passband and link records, with the channel and available CQ frame behind each
heard entry; `host.jsonl` holds the modem host's lines. A CQ marked `keyed on
slot N, advertising slot M` was heard on slot N but advertises slot M, where
`/answer` goes for that entry.

See [BBS files](VCHAT-BBS.md) for download limits, directory hosting and the
distinction between validated downloads and raw research capture.

Receive retry requests, successful retry reception, held outgoing bytes and local
stall closure are shown even with `/verbose off`. The closing notice reports
elapsed time without protocol progress, recovery requests sent and unacknowledged
outgoing bytes. A transmitted request does not prove the peer received it;
undecoded activity does not prove that a retry arrived.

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
In multimode `console chat`, `/beacon hop BANDS [vara|pactor|ardop] [every MINUTES]`
visits VARA and PACTOR calling channels and adds an ARDOP FEC beacon on each where
placement permits it. `ardop` selects ARDOP beacons alone on both sets of channels;
`vara` or `pactor` selects that protocol's channels and beacons alone. ARDOP must
be running; otherwise the console says so once and continues with the other modes.
Hop dwell defaults to 15 minutes and can be as short as 5 minutes, for example
`/beacon hop 80 40 20 every 5`. A last number
of 15 or less is minutes too, so `/beacon hop 80 40 15` beacons on 80 and 40 m
every 15 minutes; write `15m` for the band. Use `every MINUTES` for 20 or 30.

Each move requests one beacon on arrival, after five seconds of clear channel.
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
visits the calling channels of the bands named: VARA chat's and PACTOR chat's,
or only those of the mode named, with ARDOP alone visiting both. Modes default to
every protocol running. At each stop, after a readback-confirmed move:

1. Each mode beacons in turn, the stop's own mode first, each after the usual
   clear spell and through the same admission as any automatic beacon. A stop
   still busy after 60 s for a beacon is skipped.
2. Each mode whose beacon went out broadcasts the home dial with `/all`'s route:
   the VARA broadcast, PACTOR's robust lead and P1 copy, and ARDOP's single FEC
   frame. The default text is built from the call, the board's title and games,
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
multimode `console chat --pskreporter` also asks PSKReporter who hears us.

`/beacon MINUTES` returns to single-band beaconing. `/beacon off` and `/quit` cancel
hopping; repeating beacons also expire after 24 hours.

An addressed `<SMP>` broadcast means the sender has parked VMail for you.
`/vmail pending` lists notices saved in your mailbox across restarts.
For example, `/vmail collect N0BBS` calls that station on its saved notice
channel and uses the normal QSY exchange. If the notice is on another band,
use `/band N` first. Without a saved notice, collection calls on the current
band's calling frequency. Reception of a notice never starts a call by itself.
On a linked station, `/vmail collect` uses that link. PACTOR collection proposes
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

Notices remain until `/vmail dismiss CALL`: receiving one message does not
prove that the relay has no more mail. Dismissing a notice keeps downloaded
VMails. Only complete supported text envelopes addressed to your station (or
with the compact envelope's omitted destination) are accepted. Unsupported
extensions, including urgent/attachment envelopes, remain in the session log
without a success acknowledgement.

`/bbs list` requests a peer's directory. `/bbs offer N` selects an offer;
`/bbs capture` explicitly records opaque transfer bytes. It does not produce a
validated download. `/help bbs` lists every form.

`/email send TO_EMAIL REPLY_EMAIL SUBJECT` starts an outbound email-gateway
submission. Use `/email status` for its result and `/help email` for the workflow.
Replies go to the external reply address; submission does not confirm delivery.

Add `--pskreporter --loc GRID` at launch to publish validated CQ and beacon
reception reports. Reporting is off by default. `/pskreporter status` shows its
state; `/pskreporter off` stops it.

## Voice and CW

Macagua provides speech recognition and synthesized voice; merlin encodes and
decodes CW. The contact terminal prepares reply drafts for operator review.
Both modes are experimental. Preview a contact without opening the radio:

```sh
hfmodem console voice fly --dial 14.285 --cq --dry-run
hfmodem console voice fly --waveform cw --dial 14.050 --cq --dry-run
```

Dial frequencies here are MHz. Replace `--dry-run` with `--execute` for a
supervised contact; Enter approves each transmitted over. Voice requires local
speech models and a speech runtime. `hfmodem console voice test` uses the
computer's microphone and speakers without the radio.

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
`response_format = {"type": "json_object"}`. For older endpoints that only
accept `max_tokens`, set `language_token_parameter = "max_tokens"`; the default
is `"max_completion_tokens"`. `language_max_tokens` defaults to 2048 and
`language_timeout_s` to 30. Increase the token limit if a reasoning model
exhausts it before producing its reply. Requests are not automatically retried.

Endpoint mode sends QSO text, station facts and recent dialogue to the selected
service for extraction and reply drafting. It requires no local GGUF or
llama.cpp process. Macagua still uses local speech recognition and synthesis;
`--models` can supply those speech paths without replacing the endpoint model
ID. Merlin (`--waveform cw`) needs no speech-model manifest. Operator approval
and station-fact checks still apply. Experimental transmission marks,
watermarks and the `channel` experiment require the local backend.

## VARA transmit calibration

`hfmodem console vara txcal --band 40 --execute` transmits stepped audio drives
at the current dial and reports RF power and ALC. `--band` checks the band; it
does not retune. Use the recommendation for the current radio and audio chain;
`--set` records the recommended drive and codec volume. Transmit-level monitoring warns
when the codec volume changes.

## Advanced messages, witness and power options

Winlink credentials come from `--mail-password-file PATH`, `WINLINK_PASSWORD`,
`WINLINK_PASSWORD_FILE`, or an interactive hidden prompt. Unattended execution
without a credential refuses before the radio opens. The password is kept out
of command-line values and saved transcripts. Never commit credential files.

For a delivery test or an existing B2F file, use the advanced console flight
options. A VARA TX flight defaults to a delivery-test message. Set its recipient in
`operator.toml` under the selected data directory, or export
`HFMODEM_DELIVERY_TO`. `--send delivery` selects the same feature for other
mail-capable flight paths; `--send FILE` sends an explicitly supplied B2F file.
`--send long` sends a long delivery test: the same header and site link around
about 11.6 KB of lorem text (4.1 KB compressed), so the link can step up.
`--send noise:16k` sends the delivery test with an attached file of random
bytes that B2F cannot compress; the body names the file, its size and its
SHA-256. The size is bytes or KiB with a `k` suffix, 4k by default and at most
64k.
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

Power control is optional and disabled until an explicit smartplug MAC and
measured limits are configured. It supports the legacy TP-Link local protocol
on port 9999. Every cached address is checked against the device MAC and,
if configured, its alias. A carrier above the measured threshold refuses a
power cycle; a quiet meter cannot prove PTT is released. Stop the transmitter
before using a relay. These sample limits do not qualify your hardware.

## Stop, records and replay

`Ctrl-C` stops a flight and lets its launcher release PTT and finish recording.
A foreground HFLINK station also accepts `quit`. Read the teardown result:
it reports whether cleanup succeeded. `hfmodem down` (`tools/onair.sh down` in a
checkout) is the emergency cleanup command and remains usable without station
identity settings. `CLEANUP COMPLETE` requires a PTT line read low or a CAT PTT
readback of unkeyed. With neither reading, including bench and no-rig runs, cleanup
reports `NOT CONFIRMED`, exits nonzero, and the console records incomplete cleanup.
Complete diagnostic transcripts stay in arm records; the terminal normally
shows milestones and refusals. `hfmodem console MODE status` and `hfmodem console log`
read saved evidence without touching the radio.

The station service mounts the watch-only logbook and replay face at
`http://127.0.0.1:8737/` (or the station's configured port). It uses the loaded
station identity, including empty defaults. Audio access is restricted to the
selected evidence trees. Expand a QSO and select **Inspect rehear** to decode
saved audio; playback and decode events share the recording clock.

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
