<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Station service and ownership

The operator chooses when the station takes the radio and when to hand it
back. Attaching to the service does not take hardware. Ownership takes the
shared rig claim before opening devices; another holder must release it first.
For radio setup and the keying-line measurement, see [STATION.md](STATION.md).

## Start or attach

```sh
hfmodem station station.toml --detach
```

This serves in `observing` mode on `127.0.0.1`, using `[station] port`
(default 8737). Run by hand, `--detach` stays in the foreground; `attach`,
below, is what starts it in a separate session, with output in `station/`
under `HFMODEM_DATA_DIR` (default `operator-data`). A relative data directory
resolves against the directory `attach` is called from.

The service also serves the desk's logbook face on the same port.

Without `--detach`, a live station with enabled protocols immediately takes
ownership: transmit ownership if `[station] transmit = true`, receive-only
otherwise. With no protocols enabled it stays observing. Transmit ownership
briefly keys the radio for its proof and preflight measurements.
`hfmodem station station.toml --preflight` owns, measures, releases and exits;
it cannot be combined with `--detach`. Measurement needs `transmit = true` on a
live radio. With `transmit = false`, or with replay audio, it takes receive
ownership, measures nothing and exits 0.

The console provides ownership commands:

```sh
hfmodem console attach station.toml
hfmodem console own station.toml --receive
hfmodem console release station.toml
```

Omit `--receive` to request transmit ownership. The Python client provides
the same operations:


```python
from hfmodem.station.client import attach

station = attach("station.toml")
print(station.state())
```

`attach` connects to the service for that canonical station filename, or
launches `hfmodem station <file> --detach` from `PATH` if the connection is
refused. It waits up to 20 seconds by default. A different station file or
foreign service on the port is a conflict. Attaching to a `failed` station
still succeeds so you can inspect its diagnostics; it does not restore it.

The client returns an object on success; failures raise `ClientError`
subclasses with an `exit_code`. These are the client's codes, which
`hfmodem station stop` also returns:

| Code | Meaning |
|---|---|
| 0 | Attached; no hardware was taken by attaching. |
| 1 | Other client or command failure; read the diagnostic. |
| 3 | Server startup found the same station already running. `attach` connects to that server and reports success instead. |
| 4 | Port held by a foreign service or a different station, or its holder could not be validated. |
| 5 | An ownership command was refused because another holder has the rig claim. |
| 6 | Client launch failed or timed out; the diagnostic names the launch log. |

The server process (`hfmodem station FILE`) exits 0 on a requested shutdown,
1 when the radio or audio device is not usable or teardown could not finish,
2 for a configuration error or a replay with no protocols enabled, 3 or 4 when
the port is already taken as above, 6 for any other startup error (a foreground
start refused by another holder of the rig claim exits 6), and 128 plus the
signal number after SIGINT or SIGTERM.

## Take and release the radio

Use the attached client for these operations:

```python
station.own(receive=True)
print(station.state())
station.release()
```

Receive ownership takes the claim, opens capture audio and configured CAT
readback, and never opens the keying line or audio output. To take transmit
ownership, first release receive ownership, then explicitly call:

```python
station.own()
```

This briefly keys for the proof and preflight when `transmit = true`.
With `transmit = false`, even `own()` takes receive-only ownership. Changing
ownership mode requires a release first. A competing transition is refused
with `transitioning`; inspect the state and retry after it finishes.

| `service.state` | What it means |
|---|---|
| `starting` | The listener is up; startup has not finished. |
| `observing` | The service is available and owns no hardware. |
| `owning` | Transmit ownership is established. Check `service.ready` before using the enabled hosts. |
| `owning-receive` | Receive-only ownership is established. |
| `releasing` | Devices, lanes and hosts are being shut down. |
| `failed` | A failure needs attention; inspect `service.reason`, `service.failed` and `rig.retired`. Do not treat this as a handoff. |

A keying line that cannot be confirmed low at release leaves the service
`failed` and running, with the claim retained. If a host, lane or device does
not stop, the service unkeys and exits instead.

`service.ready` is true only when all requested lanes and hosts are ready.
Station lanes cover PACTOR, VARA, ARDOP, Mercury, Data2G, Aether HF, Ion HF, OHF 2800, MODEM73, bateleur, ALE, selcall, maritime DSC,
3G ALE fast link setup, HFDL, aviation SELCAL, SITOR-A, Robust Packet, HF packet and Sabir.
Failed lanes or hosts appear in `service.failed` and leave readiness false. Host
choices and limits are in the [compatibility guide](HOST-COMPATIBILITY.md).

`release()` stops activity, checks host and lane termination, closes the
radio and audio, and releases the claim last. A held keying line must be
read low before the service returns to `observing`. The listener stays available
through a successful release, so another tool can then take the radio.

## Other sessions beside the console

Chat, mail and the other console commands run while the service is up. An
observing service holds no device and no claim, so they start as if it were not
there, whichever station file it serves and whether or not it answers in time.

When the service has the radio, a console command asks it for the radio first.
The service lets go, reports `service.lent`, and takes the radio back within a
few seconds of that command's process ending, in the ownership it had before
and without keying to measure again. `hfmodem console release`, STOP and a
new `own()` end that arrangement. If the service has a session of its own, the
command asks before ending it and changes nothing without a yes. `hfmodem pat`
does not ask: it stops with an error. The launchers under `tools/onair.*`
borrow the radio the same way, and ask only at a terminal. `onair down` is a
release for good.

`radio` in the state names the process that has the radio, or is null. The
logbook page shows it, and loads the log again when a session ends.

## Chat in the browser

**Chat** on the logbook page is the chat that `hfmodem console chat` runs, with
the same commands, conversations and records. Start it at a terminal or with
**Start chat** on the page; one started from the page has no terminal, runs on
if the page or the service closes, and ends with **End chat** or `/quit`.

A line goes only to the contact it was written in. The chat checks that when it
takes the line, and one that no longer fits comes back to the message box with
the reason. A later contact with the same station is a different contact. Each
browser tab keeps its own text until the chat takes it, so a reload or a lost
connection neither loses nor repeats it. A command is never repeated: if the
connection is lost first, the page says so and drops it. **Stop** goes ahead of
every line still waiting, and those come back unsent, as does any line written
before the Stop that arrives after it. *Delivered* means the
other station's modem acknowledged everything sent so far. *Not confirmed* means
the link ended first.

The chat keeps its own process and never waits for a browser. The service
follows it over loopback and answers every page itself; a reader that falls
behind is dropped and catches up from the service.

Any user account or program on the station computer can open the page, read the
conversations and send commands, transmitting ones included. The address is
closed to other computers and other sites' pages, but there is no password on
this one. Do not run the service on a computer shared with people who may not
operate the station.

The page works only on the station computer unless the station file names that
computer's address on the home network:

```toml
[desk]
lan_address = "192.168.1.20"
```

Every request to that address then needs the console's key. The Chat page on
the station computer shows a link that carries it, for a phone to open once.
Anyone with the key can operate the station, and plain HTTP on the network can
be overheard, so use it only on a network you trust. Delete `web.key` in the
state directory and restart the service to change the key.

## Mail in the browser

Open **Mail** for the same inbox, outbox and held mail as
`hfmodem mail`. Follow [Read and send mail](MAIL.md) to choose
a network, reply, save files and check a recipient's attempts.
With an account set up, choose [Internet mail](MAIL.md#internet-mail)
to check the logins or exchange mail without a radio call.

If two pages edit the same draft, choose which text to keep. A new
draft needs fresh copies of any files left with the saved version.

Choose **Plan a call** to review waiting mail. To collect mail or pick
a gateway yourself, choose **Call a gateway**.

Choose the system, modem and band. The page lists
gateways that fit your licence and the hour, the likeliest to answer first.
A RadioPost gateway call sends the whole RadioPost queue and receives mail.
On VARA you can also choose **Receive only**. Winlink can receive only,
send one waiting message or send its whole queue while receiving.

For RadioPost on a running modem, choose **Call on the current frequency**,
enter the callsign and choose **Show the plan**. **Personal and office mail**
lets a gateway take the whole queue. Choose **Signed direct answer only**
to send only mail addressed to the account that signs the answer.

Review the plan, press **Call** and confirm the exchange. If a chat or another program
has the radio, the page names it and the call waits until you try again.
A call continues if you close the page or restart the service.

If the station has no Winlink password (`WINLINK_PASSWORD`, `WINLINK_PASSWORD_FILE`
or `~/.winlink-pw`), the page asks for it, gives it to that one call and
does not keep it.

`links` in the state lists each contact: `peer`, `mode`, `service` and
`dial_hz`.

### Live text

**Live text**, beside the linked chat, shows everything heard on one frequency
as it arrives. Choose CW or RTTY. Enter the CW signal frequency or the RTTY
dial frequency in kHz, or leave the field blank to keep the current dial.
The page uses the same log, recordings and contest serials as the
[keyboard terminal](CONSOLE.md#keyboard-cw-and-rtty). In CW, pause to
listen between words. Typing again keys the radio. *Sent* means transmitted.
The other station's answer tells you that it was received.

Opening it listens. Text can be typed at any time and stays in the box
until **Start sending**; Enter types a new line and never transmits. During an
over, what is typed goes out as the transmitter reaches it, and can be changed
until then: letters already taken are past editing. **End over** finishes what was typed. **Stop** turns the
transmitter off at once and returns what was not sent. An over belongs to the
page that started it; any page can stop it. If that page closes, reloads,
sleeps or cannot reach the station, the over stops 5 seconds after the station
last heard from it. After 60 seconds with nothing left to send, the over ends
without adding your call sign. The page counts down the last 15 seconds and
shows how long ago you last sent your call sign.

Click a signal in the waterfall to receive it, or a call sign in the text to
take it as the other station. The page says whether the next over follows the
receive tones. The exchange buttons fill in the box and send nothing; edits to
them are kept on the station. **Log contact** writes to the log that the
terminal uses.

## Listen and waterfall

**Listen** and **Waterfall** at the top of the page play and show what the
receiver hears, from whichever program has the radio. If none has, the page
offers to start the monitor. Listen needs a press after each reload, because
browsers play no sound without one.

The two together take about 0.7 MB a minute for each page, and nothing while both
are off. Sound is about a third of a second behind the receiver, plus the
network. Four pages can listen at once. One that falls behind misses some sound;
the modems never wait for it.

The scale is in kHz where the dial is known. The bar on it is where signals of
the mode in use are, and dotted lines are the channel's slots. Rows from while the
station transmitted are grey, and the sound is muted then unless the receiver
carries the station's own signal.

The rules above for who may open the page hold for the sound too. It goes one
way: the page has no microphone.

## Control and records

Observers can read state and events without taking control. A client may request
an exclusive control session with `station.command("control", wait=True)`.
Subsequent commands carry its `control_id` and `generation`; heartbeats renew
its 30-second lease. STOP and shutdown remain available to other clients.
With no active control session, ordinary ownership commands remain available.

The service retains session state and records under the operator data directory.
The logbook shares the station's HTTP port. See the
[console guide](CONSOLE.md#stop-records-and-replay) for replay and static export.

## STOP and shutdown

```python
station.command("stop", wait=True)
```

STOP bypasses the ordinary command queue and requests that transmission stop.
During acquisition it cancels ownership. Its acknowledgement means the stop
was requested, not that the line has already been confirmed low. STOP does
not release normal ownership or exit the service; use `release()` for a
checked handoff.

STOP also cancels any handover of the radio in progress, and the service then
stays off the radio until told to own it. What else it does depends on who has
the radio:

| Who has the radio | What STOP does |
| --- | --- |
| This service | Ends the transmission; the service keeps the radio |
| The chat | Passed to it; done once the chat has taken it. It finishes the frame it is sending |
| The chat, not answering for 2 s | Ends it, then unkeys and reads the transmitter back. The console it ran under cleans up after that. If that console keeps the radio, the answer names its pid and the command that ends it. Fails with `stop-unconfirmed` and the command to run if nothing proved the transmitter off |
| A chat that has crashed | Unkeys and reads back. The session it ran in is given 12 s to let go of the radio, and is not ended |
| A chat the page is starting | Turned away when it claims the radio; once it has claimed, ended |
| A call or other command the page started | Interrupted at once, as by Ctrl-C, so that it unkeys, proves the line low and saves what it did. One that has not proved it in 12 s, or is stopped a second time, is ended with everything under it, and the transmitter is then read back |
| A session the radio was just lent to | Turned away when it claims the radio; that attempt ends with an error |
| Any other session | Fails and names the session, which must be stopped where it runs |
| It cannot be told | Fails with `radio-unknown` |
| Nobody | Done |

A program that does not use hfmodem's rig claim cannot be seen or stopped from
here. **Stop** on the chat page does all of this, says so while it works, and is
there whether or not the page knows of a chat. A process is ended only while its
pid and start time, and the claim that holds the radio, are the chat's own. The command is acknowledged at
once; its result can take up to 90 s when a chat has to be ended.

With `cat = "x6100_pc"` the radio's helper unkeys when the chat ends, but nothing here
can read it back, so ending a chat answers `stop-unconfirmed` there.

`hfmodem down --prove-only` is the last step by itself: it stops no process,
takes the free rig claim, unkeys and reads the transmitter back.

To release and end the service:

```sh
hfmodem station stop station.toml
```

`station.command("shutdown", wait=True, timeout=45)` requests the same
shutdown through the client. Keep the station filename explicit when more
than one configuration is in use.

## Legacy shell cleanup

From the checkout, with the same station file selected:

```sh
HFMODEM_STATION=station.toml tools/onair.sh down
```

An installed copy runs the same cleanup with `hfmodem down station.toml`.

`down` asks a responding station to release and leaves its listener running.
It never signals the station, and a station that holds neither a device nor the
claim does not concern it. An unresponsive station that does, an unidentified device
holder or incomplete process information blocks cleanup and is reported.
A live cooperating claim holder is left alone: interrupt that holder, then
run `down` again. Legacy launchers also run cleanup under their inherited
claim when they finish.

| Exit | Meaning and next step |
|---|---|
| 0 | Require `CLEANUP COMPLETE` as well before treating cleanup as complete. |
| 2 | Cleanup mutex could not be acquired. Read the diagnostic identifying cleanup or admission still in progress; resolve that holder before retrying. |
| 7 | A live cooperating holder owns the claim. Interrupt the named holder and retry. |
| Other nonzero | Cleanup failed or was interrupted; retain the diagnostics. |

`PTT LINE low` is the line readback, not a cleanup verdict. `high`, or
`held` when another process has the PTT port open, blocks completion; `none`
means no PTT endpoint is configured. `unreadable` names its cause, and then,
as with `none`, only a CAT readback of the radio unkeyed completes cleanup.
`CAT ok`, `CAT failed` or `CAT none` reports the CAT check, with `none` when
CAT is disabled. After a low line a CAT failure is printed as `CAT note` and does
not stop cleanup. `CLEANUP COMPLETE` appears once the line or CAT has proved the
radio unkeyed and the evidence is written. A marker followed by a nonzero exit is
not completed cleanup.
