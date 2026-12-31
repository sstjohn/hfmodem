<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# The station file

Use the [operator quickstart](CONSOLE.md#install-and-exchange-mail) to
set up a radio. This page describes the settings in the station file.
Run `hfmodem mail` to open [station mail](MAIL.md) offline.

Select the radio with `HFMODEM_RIG=ftdx10` or `--rig ftdx10` where offered;
use `ft891` for the FT-891. `HFMODEM_STATION` selects the station TOML.

No rig profile carries a serial port; name your own. The CAT port is an
explicit option, then `CAT_PORT`, then `[rig.profiles.<rig>] cat_port`. The PTT
port is an explicit option, then `PTT_PORT`, then `[rig.profiles.<rig>]
ptt_port`, then `[rig.ptt] port`. `[rig.ptt] port` keys only the rig that
`[rig] model` names (the FT-891 when unset), so selecting another rig with
`--rig` or `HFMODEM_RIG` never keys the first rig's line. On Windows these are
COM names:

    [rig]
    model = "ft891"
    [rig.ptt]
    port = "COM9"
    [rig.profiles.ft891]
    cat_port = "COM8"

Set the rig's own PTT menu to match `[rig.ptt] line`: `"rts"` (default) or `"dtr"`.

[Any other radio Hamlib knows](YOUR-RADIO.md) runs every mode as `[rig] model = "generic"`, and
`[rig.ptt]` says what keys it:

| Keying | Settings |
|---|---|
| CAT command | `backend = "cat"` (default) |
| RTS or DTR on its own port | `line = "rts"` or `"dtr"`, `port = ` that port |
| RTS or DTR on the CAT port | the same, with `port` equal to `cat_port` |
| The radio's VOX, for the slower modes and not PACTOR | `backend = "vox"` |

    [rig]
    model = "generic"
    identity = "IC-7300"   # the name Hamlib gives the radio
    mode = "PKTUSB"        # its data mode, or "USB" where it has none
    [rig.ptt]
    backend = "cat"
    settle_s = 0.035       # key-down to audio
    [rig.profiles.generic]
    model = 3073           # Hamlib's model number: rigctl -l
    baud = 19200
    cat_port = "/dev/ttyUSB0"

hfmodem starts rigctld on `cat_port`, or uses one that already answers at `[rig]
host` and `port`. Where VOX or an RTS or DTR line keys the radio, hfmodem runs a rigctld of its own
that controls the radio through yours and never keys it. It asks for the radio's data input where Hamlib has one. When
hfmodem or its CAT helper stops, the other sends the unkey, and with the daemon gone
too it opens the port once more to send it.

With VOX the radio transmits while it hears audio, so silence is the only unkey and
the radio's VOX delay follows it. Use a sound card that carries no other sound.
`settle_s` is filled with a tone, so the radio has switched before the first symbol.

The FTDX10 profile uses Hamlib model 1042 at 38400 baud and its built-in USB
audio codec. The FT-891 profile uses model 1036 with an external audio interface.
Configure your own serial endpoints rather than copying another station's
adapter IDs. Put FTDX10 endpoints and timing in `[rig.profiles.ftdx10]`, and
input/output devices, drive and measurements in `[audio.chains.ftdx10_usb]`.
The flat `[audio]` remains the FT-891 chain. The X6100 profile uses Hamlib
model 3087 at 19200 baud, with CAT, CAT keying and the radio's USB audio codec on
one cable. Put its CAT port in `[rig.profiles.x6100]` and the codec's device names
in `[audio.chains.x6100_usb]`, and leave out `[rig] cat` and `[rig.ptt] backend`,
which the profile sets. Use it for receive: set
`[station] transmit = false`. Its provisional 0.145 s
PTT settle is longer than PACTOR's answer turnaround allows.

On Windows, run `hfmodem console setup` to recheck the saved sound devices.
Flights keep the saved mode. If setup changes it or changes conversion, run
`hfmodem console rig bench` again for the new timing.

Measure drive, gain and timing at each installation. Missing
calibration can use provisional settings and warns accordingly.
Transmit authorization, identity, occupancy, clipping and unkey checks apply.
Help and console dry runs resolve configuration without opening devices.

For console installation, data directories and launch examples, see the
[operator guide](CONSOLE.md).

One file, the whole station. Unknown keys are an error at load: a typo'd key is a
setting that silently did not apply, and on a transmitter that is the difference
between a hot input and a working one.

Everything is validated eagerly. Validating on first use means a station comes up,
listens for an hour, answers a call, and only then discovers it cannot key.

See `examples/station.toml` for a station template requiring your PTT
configuration and `examples/replay.toml` for one that cannot transmit.

Every caller can use the station's plain call. The station listens for a moment
and connects them to what their first bytes ask for: a CHAT station to chat, a
Winlink program to mail, a RadioPost program to its own mail, and a typed line to the BBS, which takes it as its first
command. Where the BBS is not answering, typed lines go to chat. A caller who
stays silent is greeted for all of these at once, and their reply decides. Until
a mail exchange begins a caller can still change: a mail program's opening
lines open mail from the BBS or chat, and typing `BBS` or `CHAT` moves between
those two. On a CHAT calling frequency the chat tag goes first instead.

`[listener.services]` gives an SSID to one service, which then answers at once:

```toml
[listener.services]
10 = "mail"      # these two are the default when the table is absent
5  = "radiopost"
1  = "bbs"       # also "chat", and "sense" to work it out as the plain call does
```

A [RadioPost gateway](radiopost-gateway.md) serves the office and its
operator on the registered call, normally the plain call. Add `--radiopost`
to the gateway listener to answer personal mail on the other call too.

Set `transmit = true` for [mail announcements](mailgate.md#announce-a-station)
under any control setting. In `partners.toml` beside `radiopost/gateway.db`,
`carry` accepts other stations' mail and `use_carriers` offers your
office's mail to [carriers](radiopost-forwarding.md#carry-mail-without-a-partner-list).
Either enables announcements. `automatic` lets the gateway start calls.
All three default to false. Put these settings before the first table.
A partner's own `carry` list still names specific offices.

By default the gateway chooses [carrier beacon dials](mailgate.md#carrier-beacons)
by band and checks each signal against the station profile. To replace
the entire plan for sending and listening, list 1 to 32 distinct USB dials
in Hz before the first table, for example `beacon_dials = [7101000, 14105000]`.
With a list, `--advertise` can still select modes and timing. `gateway status`
shows the list or `auto` for the default plan.

An SSID that is not listed is not answered. VARA and Robust Packet listen for five calls, the
plain one and the first four listed; PACTOR calls hold eight characters and Sabir calls hold twelve. The
station warns about a call it cannot listen for, and those callers use the plain one.

`[listener] answer_wait_s` sets how long a silent caller has before the greeting.
Unset, it is 4 seconds on PACTOR, Robust Packet and HF packet, 8 on Mercury, 10 on SITOR-A, 60 on JS8 and 6 on
the others, and less when the modem reads that the caller holds the turn with nothing
to send. JS8 and SITOR-A carry typed characters only and no SSID, so their callers get chat and the BBS and no mail.

`[listener] idle_s` ends a link that has carried nothing either way for that long,
whatever its service. It is 900 seconds, and four times as long on JS8, where an
answer takes minutes; `0` leaves a quiet link up.

`[listener] modes = ["vara", "ardop", "pactor"]` lists the modes `console chat` listens and
answers in when `--modes` names none. Without it they are all on.

`[listener] answer_bw` sets the widest nominal answer in Hz, including link
upgrades. Choose 500, 1200, 1500, 2000, 2300, 2400, 2450, 2750 or 2800. Leave it out to
keep each mode's usual behavior. `--answer-bw` overrides it for one run.

`[listener] answer_before_id` settles the order when a call arrives after a
contact ends and before its closing CW ID is sent. `false`, the default, sends
the ID first and answers the caller's next repeat. `true` answers at once: the
ID follows the new contact.

`[station] id_reminder` is a boolean, off by default. Set it to `true` for a
chat prompt once per `id_interval_s` (default 540 seconds) and a single notice
in a long VARA or PACTOR mail run that the ID follows at link end. It sends
nothing. See [Station identification](IDENTIFICATION.md).

While one mode is in contact the station's other receivers rest. All but
PACTOR keep their last three seconds of audio and read it as the contact ends, so a
call that began before the end is answered; PACTOR answers the caller's next
repeat.

## Route e-mail

Set `email_via` under `[mail]` to an ordered list of services.
A reply to an e-mail goes back through the service that brought it.
Choose from `internet`, `rp`, `wl` and `chat`. The mail plan uses the first
service with the required account or station callsign. Include `internet`
only with an [Internet account](#internet-account). An empty or
missing list refuses outgoing e-mail. Every `name@domain` uses this
setting, including addresses at a RadioPost office or winlink.org.
See [mailbox forms](MAIL.md#address-a-message).

```toml
[mail]
email_via = ["rp", "wl"]
```

## Internet account

Use one account for SMTP submission and the IMAP inbox. Get the two
server names from the provider. If the provider offers app passwords,
create one for this station and put it alone on the first line of a
private file. Leave the password out of the station file.

```toml
[mail]
email_via = ["internet"]

[mail.internet]
address = "ana@example.net"
smtp_host = "smtp.example.net"
imap_host = "imap.example.net"
password_file = "mail-password"
display_name = "Ana"
```

| Setting | Initial value | Meaning |
|---|---|---|
| `address` | Required | Sending address and usual login |
| `smtp_host` | Required | Submission server name |
| `smtp_port` | 465 | TLS on connection. Use 587 for required STARTTLS. |
| `imap_host` | Required | Inbox server name |
| `imap_port` | 993 | TLS on connection |
| `username` | `address` | Login for both servers if different |
| `password_file` | Unset | Private file, relative to the station file or an absolute path |
| `password_env` | Unset | Name of an environment variable available to the terminal or station service |
| `display_name` | Unset | Name beside the sending address |
| `authserv_id` | Unset | Trusted receiving server ID in `Authentication-Results` |

Set `authserv_id` only if that server removes incoming results bearing
its ID and writes its own. For radio forwarding, the station requires
one result from that server with `dmarc=pass` and `header.from` equal to
the sender's domain. Without it, Internet replies stay in the inbox.

Set exactly one of `password_file` and `password_env`. Both servers must
accept a password over verified TLS. Accounts that require OAuth alone
cannot sign in here.

Run `hfmodem mail internet --check` to test both logins. See
[Internet mail](MAIL.md#internet-mail) for the first collection,
offline delivery and older mail.

## Reticulum mail

Add `[mail.lx]` to enable Reticulum. Choose a name for announces.
Set the USB dial before making a contact. See [Reticulum mail](MAIL.md#reticulum-mail)
for identity backup, the address book and calls.

```toml
[mail.lx]
name = "Camp"
dial_hz = 7101500
hfmodem = ["lx:0123456789abcdef0123456789abcdef"]
open = ["lx:89abcdef0123456789abcdef01234567"]
```

| Setting | Initial value | Meaning |
|---|---|---|
| `name` | Required | Announce name, up to 96 UTF-8 bytes |
| `dial_hz` | 0 | MODEM73 USB dial in Hz. Zero leaves calls off. |
| `mode` | `"auto"` | `"private"`, `"open"` or `"plain"` for every contact, calls and answers. See [what each one means](MAIL.md#private-open-and-plain-contacts). In auto mode, answers are private or plain, as the caller chooses. |
| `hfmodem` | `[]` | In auto mode, use plain delivery for direct calls to these exact Reticulum mailboxes. Calls to a mailbox on neither list are private. |
| `open` | `[]` | In auto mode, make calls to these exact Reticulum mailboxes open. An address goes here or under `hfmodem`, not both. |
| `via` | Unset | Reticulum node address for private or open delivery and for collection |
| `node` | `false` | Hold sealed copies for Reticulum addresses in `[held_mail] mailboxes` |

A node keeps at most 900 copies for up to 30 days. Lower values of
`max_messages` and `keep_days` apply. The node also observes `space_mb`
and `max_message_kb`. A callsign entry never selects a Reticulum mailbox.

## Hold mail for collection

`[held_mail]` lets Winlink, CHAT and Reticulum hold messages for other stations
until they call. In CHAT, also turn on parking. The RadioPost limit
applies to direct calls to your account even with an empty callsign list.

| Setting | Initial value | Meaning |
|---|---|---|
| `calls` | `[]` | Winlink and CHAT callsigns to serve. Include `"anyone"` to accept for all calls. |
| `mailboxes` | `[]` | Exact mailboxes to serve, such as `["wl:K1ABC", "chat:K2ABC"]` |
| `max_message_kb` | 120 | Maximum compressed Winlink message or CHAT VMail envelope |
| `rp_max_message_kb` | 64 | Largest RadioPost air form accepted on a direct call, in KiB (64–1024). Larger offers are declined before upload. |
| `max_age_days` | 60 | Maximum age when offered, from the message date |
| `keep_days` | 30 | Time to wait for collection |
| `space_mb` | 20 | Total space for held mail |
| `max_messages` | 200 | Maximum waiting messages |
| `any_ssid` | `true` | A caller with an SSID can also collect for the plain call |

## Carry mail between networks

To let other people send through your station, list their mailboxes in
`from` and the destination networks in `to`. Without both lists, nothing
crosses. Each sender may use every network listed.

```toml
[mail]
country = "US"
email_via = ["rp", "wl"]

[mail.carry]
from = ["rp:club.example/K1ABC", "wl:W2XYZ", "board"]
to = ["wl", "chat", "email"]
```

In `from`, list [exact mailboxes](MAIL.md#address-a-message).
The special entry `board` allows every board caller. Anyone claiming
a Winlink, CHAT or board callsign can use its permission.
In `to`, list any of `wl`, `rp`, `chat`, `bbs`, `email` and `lx`. For
`email`, also set [email_via](#route-e-mail) in the same `[mail]` table.

Set `country` to the station's country. The room checks the receiving
station's operating call on callsign-based radio handovers. It has tables for `US`
and `GB`. A missing table or a failed check holds the copy for another
route. These settings start no calls.

See [how the station carries copies and matches replies](MAIL.md#carry-mail-between-networks).

## Rig and audio selection

The Yaesu FTDX10 and FT-891 are supported through rig profiles, and the X6100 for
receive.

The shared tool resolver uses an explicit `--rig` selection, then `HFMODEM_RIG`,
then a legacy model selection, with `ft891` as its fallback. Select `ftdx10`
explicitly for an FTDX10. Profile defaults and station-file overlays
resolve CAT/PTT endpoints, audio devices and timing; explicit tool options take
precedence. Inspect resolved settings rather than copying another rig’s gains
or timing values to a different audio chain.

## The CAT port's RTS and DTR

A line that `[rig.ptt]` keys on the CAT port itself is held low without being asked. A quiet
session (`console chat --quiet`) holds both low. It does not run on a station
whose CAT port also keys the radio by RTS or DTR.

With their menu item CAT RTS on, its factory setting on the FT-891 (05-08), Yaesu radios watch
RTS for the computer. If CAT is silent, set `cat_rts = "high"`; for quiet sessions, turn CAT RTS
off at the radio. The G90 and X6100 use neither line.

Opening the CAT port, which rigctld does again after a command fails, can raise RTS or DTR
briefly: have the radio key from neither line, or set `[rig] cat = "none"`, to avoid it.

With `cat = "none"` a generic radio keyed by a line or by VOX can make mail calls: the console
asks you to set the dial for each one.

## Transmit power

`[rig] power_w` is the power the guided preparation and voice sessions set and the
emission checks declare. `[rig] power_clamp_w` is a ceiling on every power this
station sets: `--power`, chat `/power`, PACTOR phase presets, `power_w` itself.
A request above it sets the clamp and prints a warning naming both figures; a rig
found above it when an arm or session starts is lowered to it. Without the key
nothing is clamped. A clamp below the rig's minimum (5 W on the FT-891 and FTDX10)
is held at that minimum, with a warning.

`[rig] beacon_clamp_w` (default 5) is the ceiling for WSPR and OHFD, under
`power_clamp_w`. See [their power](protocols/harrier/FT8-WSPR.md#power).

`[rig] tune_power_w` (default 10) is the power of a `--tune` carrier, also held to
the clamp. Whether a tune carrier is sent at all is the rig profile's
`tune_carrier`: on for the FT-891, whose tuner searches on one, and off for the
FTDX10, whose tuner does not search on a carrier and needs a tuning cycle started
at the rig. `[rig.profiles.<rig>] tune_carrier` overrides it.

```toml
[rig]
power_clamp_w = 25
```

## Keys that are refused, and why

**`dial_hz`** is rejected by name. A gateway list publishes the channel *centre*;
the dial is derived as centre − 1500 Hz. A wrong dial is silent: the radio keys, the
waveform is correct, and nothing is heard in either direction.

**`input_gain`** outside 0.005–0.10 is refused in the FT-891's `[audio]` (without
its own `gain_range`); a chain in `[audio.chains.*]` is held only to 0–1. The
measured working point for one FT-891 chain is 0.040. A hot input looks like
a working radio that decodes nothing. The bound is coarse; use the preflight
measurement to set the value for your own chain.

**A port used by two protocols** is refused. Kestrel and bateleur use separate
command and data ports (bateleur with `host = "s5066"` uses one `port`);
Sabir uses one native host-interface port. Assign distinct listening ports
to every enabled protocol.

**Host ports.** Listeners bind to loopback by default and accept each
protocol's normal opening directly. An HTTP request line closes the
connection before its body can reach the modem. See
[host connections](implementation/bateleur/HOST-API.md#host-connections).
`tx_drive` must be between zero and one, inclusive; in `[audio.chains.*]` a
value outside that range is ignored with a warning. With no fixed drive, the FTDX10
starts at a provisional −49 dBFS at 40 W. [Measure your own level](YOUR-RADIO.md#set-the-transmit-drive)
on macOS or Linux. On Windows, set a fixed `tx_drive`.
Automatic drive uses the selected output's dB reading on macOS
or the ALSA PCM control on Linux. An unreadable volume leaves the drive unchanged.

The station's VARA and ARDOP hosts use their real modem owners and the same
receive stream and transmit arbiter as the other enabled protocols. A
receive-only station refuses their transmission requests. Their standalone
host-server defaults still provide loopback for protocol development.

PACTOR with `host = "ptc"` mounts the native session driver on a POSIX PTY.
`pty` optionally names an exclusively created symlink; an existing path is
preserved and startup fails. Each sequential attachment gets a fresh PTY under
that name. Without `pty`, the endpoint is reported under a private temporary
directory. This initial station profile requires the transmit arbiter, CW
identification and, on a line-keyed rig, PTT settle plus 10 ms
fitting the native 90 ms call-answer turnaround; longer TXDelay is refused.
Outgoing calls may be Normal, Robust (`C %CALL`, needs PACTOR-2) or longpath
(`C !CALL`). MODE defaults to 2 and MAXError to 70, from the SCS
manual.
`options.mylevel` is the highest PACTOR level, 1 to 4 (default 3). The PTC starts with it as
MYLevel, which a program may change, and a [WMHI](WMHI.md) host goes no higher.
`options.drive_reference_mv` optionally sets the positive calibration reference
(default 3000 mVpp). Unconfirmed wire bytes and exact original host bytes are
retained separately under the reported runtime recovery root; sixteen retained
contact directories stop further calls rather than discard recovery evidence.
PTC CW identification, scanner holds, terminal controls and delivery recovery
are implemented. Run it attended.
See [host compatibility](HOST-COMPATIBILITY.md) for client checks and limits.

ARDOP offers and answers [Burst](protocols/ardop/22-BURST.md) unless
`options.burst = false`. In `[protocols.ardop]`, `bandwidth = 2400` allows a
2400 Hz Burst stream on a 2000 Hz legacy call. Both ends settle on 2000 Hz
if either end stops there. The usual ceiling is 2000 Hz and a narrower
channel still sets its own limit.

`wide = true` in the same table allows 115-carrier data at 2000 or 2400 Hz.
It defaults to false. Both stations need `[station] recognize = true`, ARDOP in
`mark` (the default), and `wide = true`. The settings are independent of `upgrade`.

If the rig has a known transmit passband, set e.g. `tx_passband_hz = [100, 2900]`
under `[rig.profiles.NAME]` for that rig. Both audio edges of each Burst
transmission must fit, even with `regulatory = "unregulated"`. The receive
filter setting does not set these limits.

Robust Packet and [HF packet](hf-packet.md) also accept `host = "mail"`, hfmodem's own mail client with no
endpoint, `host = "tracker"` on a POSIX PTY and `host = "agwpe"` on a TCP `port`.
These hosts provide connected AX.25 sessions. The KISS host leaves link control to
its client.

Managed hosts are `vara-managed`, `ardop-managed`, `ptc-managed` and
`tracker-managed`. Each uses a `port` and an `auth_token_file` containing a
32-byte hex secret. Supervised Windows adapters attach to these hosts.
Legacy command/data pairs require an exclusively supervised endpoint; shared
localhost ports cannot identify racing applications.

In `[protocols.modem73]`, set `enabled = true`, `host = "vara"` and
`bandwidth = "2400"`. Give `cmd_port` and `data_port` separate ports
such as 8340 and 8341. The host uses VARA commands. The radio carries
[AX.25 over MODEM73](CONSOLE.md#modem73).

In `[protocols.ohf2800]`, set `enabled = true` and `host = "vara"` for
OHF 2800. Give `cmd_port` and `data_port` separate ports. Use `BW500` or
`BW2800` on the command port. Set `bandwidth = "500"` or `"2800"` for
the listener's answer ceiling.

The optional VARA `kiss_port` enables its KISS beacon and UI broadcast interface.
`wmhi_port` opens the [Winlink Modem Host Interface](WMHI.md) for VARA, ARDOP, PACTOR,
Mercury, Data2G, Aether HF, Ion HF, OHF 2800 or MODEM73 on that port and the next. It is off by default. A `[wmhi]` table with
`port`, and optionally `modes` and `calls_in`, opens
[one such port for every mode](WMHI.md#one-port-for-every-mode).
`high_speed` (default `true`) marks the link-setup high speed capable, so the
link may climb the bandwidth's full speed ladder; `false` keys the speed limited
link-setup and holds levels 1 to 4. The `--low-speed-only` option of the VARA
console and launchers makes the same choice for one run.
`answer_cipher_modes` (default `"none"`) says which encrypted link requests the
station answers: `"obfuscated"` answers mode 1 only, `"all"` modes 1 and 2.
Answering also needs an installed payload cipher; every other encrypted request
is declined with a warning.
For ARDOP, `answer_cipher_modes` is `"none"` (default) or `"all"`, and applies to
[Burst](protocols/ardop/22-BURST.md) links. With `"none"`, or without an installed payload
cipher, a request for encryption is answered in the clear and the station says so.
For PACTOR, `[protocols.pactor] answer_cipher_modes = "all"` turns on an installed
[payload cipher](protocols/pactor/pactor-payload-cipher.md) for calls made and
answered; with `"none"` (default) every PACTOR link is in the clear.
An installed payload cipher whose settings cannot be read refuses the call or ends the link,
with the reason, and no text goes out in the clear; so does one that requires encryption
where `"none"` rules it out. VARA still answers an unencrypted caller in the clear, and warns
if its cipher could not be loaded.
The VARA host defaults to TEXT compression; legacy `COMPRESSION ON`
selects TEXT. OFF and FILES remain available.

**`[protocols.selcall]`** takes one four-digit address and/or one six-digit
address, with `dots_s` between 0.2 and 20 seconds. `acknowledge` and
`emergency` default to false; `EMERGENCY` requires the latter to be enabled.

**`[protocols.dsc]`** takes your nine-digit MMSI first in `addresses`, then any
group identities. `acknowledge` answers test calls only. `emergency` permits
distress alerts and urgency calls. Both default to false. `part97` refuses the
marine channels. See [DSC](protocols/bateleur/DSC.md).

**`[protocols.flsu]`** takes your own 3G ALE number, 0 to 1023, first in `addresses`, then
any others you answer to. `lead_in` in `[protocols.flsu.options]` is `"each"` or
`"once"`. See [FLSU](protocols/bateleur/FLSU.md).

**`[protocols.hfdl]`** takes its settings from `[protocols.hfdl.options]`: a `role`
of `"aircraft"`, with `icao` and `registration`, or `"ground"`, with `gs`. An
aircraft may also have `channels` to search. [HFDL.md](protocols/hfdl/HFDL.md#on-a-station)
lists the rest.

**`[protocols.air-selcal]`** is aviation SELCAL. `addresses` are codes such as
`"AB-CD"` to report as the station's own, and may be empty.

**`[protocols.sitor]`** takes one or more station numbers in `addresses`, and its settings
from `[protocols.sitor.options]`. [SITOR-A.md](protocols/sitor/SITOR-A.md#on-a-station) lists them.

**`[protocols.ale]`** is refused without `addresses` (1 to 15 of A-Z and 0-9 each,
MIL-STD-188-141B A.5.2.4.4) or without `channels` (dial frequencies in Hz, 1.5 to 30 MHz), or
with a `scan_rate` outside 0.5 to 10 channels a second. Each of `nets` is `{address, member,
slot}`: the net's address, the one of `addresses` this station answers it with, and its response
slot, 1 to 32. `lp_level` 1 or 2 turns on linking protection (AL-1 or AL-2), which encrypts ALE
words using `lp_key`, 14 hex digits. It is off by default. Protected reception uses the
configured key and clock (to the minute for AL-1, a second or so for AL-2). A clear individual
call is then reported but not answered. Choosing `regulatory = "part97"` excludes linking
protection: enabled ALE lanes with `lp_level` set are refused at configuration load and lane
creation, and the choice is checked again before transmission. With `unregulated`, a protected
lane warns at startup for configured amateur band-plan frequencies and at each transmit attempt
on one of those frequencies. Directory lookup, DTM/DBM reception and protected reception support
monitoring as well as operation; see [ALE.md](implementation/bateleur/ALE.md). `sound_invites`
(true by default) ends sounds TIS and waits for a call; false ends them TWAS and scans on.
`sound_s` must be zero or at least 60 seconds; `activity_s` must be finite and nonnegative. The
`hflink` preset supplies those intervals and rejects explicit `sound_s` or `activity_s` entries,
including entries equal to defaults. `base` and `pilot_channels` require `hflink`. The channels
are dial frequencies because ALE channel lists publish them that way; the lane converts to the
centre that `[rig] centre_hz` is written in.

**`[protocols.ale.options]`** configures [the mail gateway](ale-mail.md).
Use `--ale` on the multimode listener or `console ale gateway` for a
dedicated scanner. Keep the ordinary ALE lane disabled. Both use clear HFLINK, `[station] mycall` as its
only address (one to nine uppercase letters or digits), `channels`,
`scan_rate`, `base`, `pilot_channels` and `sound_invites`.

| Setting | Values |
| --- | --- |
| `working` | Required ordered list of distinct USB dials in whole Hz, 1500000 to 30000000. |
| `scan_minutes` | Required list of distinct UTC minutes 0 to 59 each hour. Empty disables scanning on the shared listener. |
| `mail` | `"WL"` for Winlink peer mail, `"RP"` for RadioPost or a list such as `["WL", "RP"]`. If omitted, requires `[station] mail_system`. |
| `peers` | Plain calls to reach for queued mail. Empty by default. |
| `gateways` | Registered RadioPost office calls to dial, including any SSID. One per plain call. Empty by default. |

Enable at least one [connected mail mode](ale-mail.md#exchange-order-wire-text).
The station checks the measured emission of each width under automatic control.

**`bandwidth` in `[protocols.bateleur]`** other than `"3000"` or `"3200"` is
refused. It is the highest audio frequency the rig transmits: `"3000"`, the
default, trims the signal's top edge to fit under it; `"3200"` sends the
untrimmed pulse. The station uses the selected bandwidth's declared audio
span for its emission check; measured spans are in `core/occupied.py`.

**`rig.ptt.backend`** is `"rts"` on the FT-891 and FTDX10, `"cat"` on the X6100,
`"i2c"` on `x6100_onboard`, and `"cat"`, `"rts"` or `"vox"` on `generic`; a mismatch with `[rig] cat` is
refused. `"rigctld"` is refused by name because it is the plausible wrong answer: it
is not implemented, and this station would key RTS anyway — a transmitter keyed by a
route other than the configured one.

### Emission limits

Set both `control` and `regulatory`. Neither has a default.
`regulatory = "part97"` applies a 2.8 kHz bandwidth ceiling and the segments
and power ceilings selected by `licence`.
Without `licence` the station warns and applies no emission limits.
`regulatory = "unregulated"` applies no emission limits and requires a stated
`because` reason. Responsibility for the station is stated in the README.

`part97` checks SSB voice, RADE V2, NORA V2 and PACE V1 against the phone segments. It selects
phone when the third symbol of the emission class is E. Other emissions use
the data segments, with additional placement and response-width checks for
automatic control.

| Phone band | General (MHz) | Advanced (MHz) | Extra (MHz) |
|---|---|---|---|
| 160 m | 1.800–2.000 | 1.800–2.000 | 1.800–2.000 |
| 75 m | 3.800–4.000 | 3.700–4.000 | 3.600–4.000 |
| 40 m | 7.175–7.300 | 7.125–7.300 | 7.125–7.300 |
| 20 m | 14.225–14.350 | 14.175–14.350 | 14.150–14.350 |
| 17 m | 18.110–18.168 | 18.110–18.168 | 18.110–18.168 |
| 15 m | 21.275–21.450 | 21.225–21.450 | 21.200–21.450 |
| 12 m | 24.930–24.990 | 24.930–24.990 | 24.930–24.990 |
| 10 m | 28.300–29.700 | 28.300–29.700 | 28.300–29.700 |

Technician HF phone covers 28.300–28.500 MHz for SSB (J3E or R3E) only,
up to 200 W PEP. The profile has no phone segment on 30 m. On 60 m,
General and higher use 5.3515–5.3665 MHz under local control only.
All four licence classes include 50.1–54 MHz for local and automatic control.

The bandwidth check uses the supplied passband width. The whole signal must
fit in one segment. Placement adds the drift
allowance on both edges. `core.occupied` supplies outward-rounded -26 dB edges,
which include modulation skirts that carrier span or 99-percent power bandwidth
can omit. The 60 m power comparison assumes a 0 dBd dipole; the software does not
measure antenna gain.

## Other tables

| Key | Default | What it sets |
|---|---|---|
| `[station] recognize` | false | Know other hfmodem stations: mark connect bursts, look for the mark, send and answer channel probes (docs/protocols/sabir/UPGRADE.md); `--recognize` and `--no-recognize` win |
| `[station] upgrade` | false | Change to a better modem with a station known to run hfmodem, by itself or when that station asks; `--upgrade` and `--no-upgrade` win |
| `[station] mark` | `["ardop"]` | With `recognize` on, the built-in modems that send and look for the mark on connect bursts. Choose from `"ardop"`, `"vara"`, `"mercury"`, `"data2g"`, `"aether"`, `"ion"`, `"ohf2800"` and `"modem73"`. An empty list marks none. |
| `[station] mail_dir` | `~/radio/outbox` | Directory for Winlink outbox files, relative to the station file. The [mailroom](MAIL.md#bring-existing-mail-across) also keeps queued copies. |
| `[station] mail_system` | none | `"wl"` or `"rp"`: the mail system `fly` and `campaign` use for a station listed for both Winlink and RadioPost, or for neither. `--mail` wins. |
| `[station] id_in_mail` | false | Send `; TARGET DE CALL` with the next PACTOR or VARA mail offer after `id_interval_s` |
| `[station] name`, `qth` | empty | CHAT profile |
| `[rig] cat` | the rig profile's | `yaesu`, `civ`, `rigctld`, `none`, `x6100_pc` or `x6100_base` |
| `[rig] cat_rts`, `cat_dtr` | low on serial CAT, as the port opens on rigctld | `high` or `low` holds that line of the CAT port there, on serial CAT and on the rigctld the console starts |
| `[rig] rx_width` | `"fixed"` | Keep the listening filter. Set `"follow"` to [match the receive filter to the contact](CONSOLE.md#receive-width) on an FTDX10 or FT-891. |
| `[rig] auto_rf_gain` | `false` | Adjust RF gain before calls and while listening. [Receiver gain](CONSOLE.md#receiver-gain) covers levels and manual control. |
| `[rig] max_watts` | the rig profile's, or Hamlib's figure | Watts at full RF power |
| `[rig] max_key_s`, `voice_max_key_s`, `tune_max_key_s` | 30, 180, 20 | Longest key-down. WSPR and OHFD are held to their own length instead |
| `[rig.profiles.<rig>] settle`, `tr_switch_s`, `tx_latency_ms` | the rig profile's | Timing; ignored on the X6100 profiles |
| `[audio.chains.<chain>] tx_drive` | automatic when calibrated, otherwise 0.6 | Fixed peak, 0 to 1. The FT-891 uses `[audio]` for these transmit settings |
| `tx_level_dbfs`, `tx_level_power_w` | rig profile | Last peak below ALC and RF power in watts |
| `tx_level_band_m`, `tx_level_volume_db`, `tx_level_date` | from `rig drive` | Band, computer output volume and measurement date |
| `low_power` | from `rig drive --low-power` | For each band and output, how the audio level sets power below the radio's lowest setting |
| `[audio.chains.<chain>] p3_drive`, `p4_drive` | `tx_drive` | Drive in PACTOR-3, PACTOR-4 |
| `[audio.chains.<chain>] p1_drive` | 0.6 | PACTOR-1 drive as a share of the drive above |
| `[audio] blocksize` | 128 | Frames the sound card hands over at a time. Above 512 the PTT lead in PACTOR can be shorter than `settle_s`, and SITOR-A can take two to three times as long |
| `[audio] wasapi_mode`, `wasapi_auto_convert` | `"exclusive"`, `false` | [Windows setup](#windows-sound-modes) saves `"exclusive"` or `"shared"` for both directions. Only shared mode allows conversion. A chain can override both settings. |
| `[audio] capture_dir` | `captures` in the data directory | Folder for recordings and session logs. A setting in the selected audio chain takes precedence. |
| `[recording] policy` | `everything` | `off`, `contacts` or `everything` |
| `[beacon] min_interval_min` | 15 | Least minutes between automatic beacons on a band |
| `[freedv_reporter] report` | false | [Publish your RADE V2 station and whom you hear](#freedv-reporter) |
| `[freedv_reporter] message` | empty | One line shown publicly beside your station |
| `[hamdv] report` | false | [Publish your NORA V2 or PACE V1 station and whom you hear](#hamdv) |
| `[hamdv] message` | empty | One public line of up to 100 characters |
| `[pskreporter] report` | false | [Publish who is heard](#pskreporter) |
| `[pskreporter] antenna` | empty | Your antenna in a few words, shown publicly |
| `[pskreporter] software` | `hfmodem` and its version | The program name in the reports, shown publicly |
| `[wsprnet] report` | false | [Publish the WSPR stations heard](#wsprnet) |
| `[ohfd_org] report` | false | [Join the directory of OHFD listeners](#ohfdorg) |
| `[ohfd_org] url` | none | A page the directory links to |
| `[rbn] node` | `dxc.nc7j.com:7373` | [Where skimmer spots are read](#reverse-beacon-network) |
| `[protocols.vara] table_bank` | built in | Table bank directory; `[protocols.vara.table_banks]` sets one per peer |

ARDOP Burst can send [tone formats](protocols/ardop/22-BURST.md#tone-formats) 33 to 36
with the default `max_key_s = 30`. At 2000 and 2400 Hz, set `max_key_s = 42` or more to
allow the 29-second format 42 with an answer in front.

`[protocols.packet.options]` sets `form` (`ax25`, `fx25` or `il2p`), `txdelay` in milliseconds from
the key to the frame (300), and `persistence` and `slot_ms` for sharing the channel.

### FreeDV Reporter

RADE V2 soundings need the nets from `hfmodem[caracara]` or
`[voice] freedv_nets`. For the first transmission, set `[voice] synthesis_model`
and, if needed, `worker_python` as for [voice](CONSOLE.md#find-a-station).
Before opening the radio, the plan makes the speech and keeps it under
`soundings` in the data folder, once per callsign. The words must fit in
seven seconds. Adjust `[voice] speed` if they take longer. Later runs use the
saved speech. Listening needs only the nets.

With `[freedv_reporter] report = true`, a live [digital voice session](CONSOLE.md#find-a-station)
or a `radev2` or `hear-radev2` sounding publishes
your call sign, grid, USB dial, mode, transmit or listen status, message, hfmodem
version and operating system. Each over with a call sign decoded from RADE V2 text
reports that station and its SNR. Reporting needs a call sign, grid and dial.
[Sounding previews](CONSOLE.md#plans) read the station list anonymously.
With reporting off, the sounding itself also reads the list without appearing
on it. Voice practice, voice dry runs and recordings stay offline.

### HamDV

Use `[hamdv] report = true` to publish NORA V2 and PACE V1 activity on the
[public map](https://hamdv.rfcake.com). It shows your call sign, grid, USB dial,
transmit status, message and what you hear. The sign-on includes the program
version and operating system. While a signal is locked, the map receives its
SNR and, once decoded, its call sign.

Each map has its own switch. HamDV gets NORA V2 and PACE V1. FreeDV Reporter
gets RADE V2 only. Both switches apply to live digital voice sessions in any
starting mode. The HamDV switch also covers `pacev1` and `hear-pacev1`
[soundings](CONSOLE.md#plans). Practice, dry runs and recordings stay offline.

### PSKReporter

```toml
[pskreporter]
report = true
antenna = "EFHW at 8 m"
software = "hfmodem, portable"
```

[PSKReporter](https://pskreporter.info) is a public map of who hears whom. With `report = true`,
these tell it which stations they hear on your radio:

- `console chat`, `console vara chat` and `console pactor chat`;
- `hfmodem station`, when VARA or PACTOR is enabled in it;
- `console ft8 monitor`, `console wspr monitor`, `console ohfd monitor`, `console ohf2800 monitor`
  and `console pchat monitor`;
- `console voice fly` and `console voice monitor` with `--waveform radev2`, `norav2` or `pacev1`;
- `console ft8`, `console wspr` and `console ohfd` when they send, and `console ft8 qso`;
- `console plan`, while it sends or listens for FT8, WSPR, OHFD, RADE V2 or PACE V1, during chat beacons
  and in the chat it opens.

The reports carry `[station] mycall` and
`grid`; without both, the program says which is missing and carries on without reporting.

`antenna` and `software` are optional, are sent as written in up to 254 bytes, and are shown publicly
beside your callsign. An antenna is reported only when `antenna` is
set. `software` stands in place of hfmodem and its version.

A report gives the other station's callsign, frequency, mode and time. FT8, WSPR, OHFD, RADE V2, NORA V2, PACE V1, OHF 2800 and
JS8 reports include the signal-to-noise ratio and the locator when known. Reports cover CHAT CQs and
beacons over VARA and PACTOR, FT8, WSPR, OHFD and JS8 messages, callsigns decoded from
digital voice signals and checked OHF 2800 bursts received
on your own radio. The same station in the same mode on the same band is
reported at most every five minutes.

`hfmodem station` reads the dial soon after it hears a chat station, at most every 10 seconds and
only while it is idle, and reports the station on that dial. If you turn the knob between the signal
and the reading, the report carries the new dial. A transmission never waits for the reading. A radio
keyed through CAT is read about every 10 seconds while idle instead. What finds no dial within 15
minutes is dropped. With `[rig] cat = "none"` the reports carry the dial that
`centre_hz` sets, so keep the radio there.

Each of these takes `--no-pskreporter` to turn reporting off for one run and `--pskreporter` to turn
it on without the setting. `console plan new` keeps the choice in the plan. In a chat,
`/pskreporter off` stops it.

### WSPRnet

```toml
[wsprnet]
report = true
```

[WSPRnet](https://www.wsprnet.org) is where most WSPR stations report whom they hear. With
`report = true`, these send it the WSPR stations heard on your radio:

- `console wspr monitor`;
- `console wspr send`, in the slots it listens;
- `console plan`, while it sounds with WSPR or listens for it.

The reports carry `[station] mycall` and `grid`, and both are needed. A report gives the other
station's callsign, locator and power as its message states them, the frequency, the
signal-to-noise ratio, how late the signal began, its drift and the start of its two-minute slot.

Each slot goes in one upload. If the site doesn't take it, the reports are kept and tried again after
5 minutes, then at longer waits up to an hour, for as long as the program runs. A report a day old
is dropped.

The computer's clock is checked with a time server before the first upload. Nothing is sent while it
is more than 2 seconds off.

`--wsprnet` and `--no-wsprnet` choose for one run, and `console plan new` keeps the choice in the
plan. This setting and `[pskreporter] report` don't affect each other.

### ohfd.org

```toml
[ohfd_org]
report = true
url = "https://example.org/my-station"
```

[ohfd.org](https://ohfd.org) is a public directory of the stations that listen for
[OHFD](protocols/harrier/OHFD.md) and of the messages they hear. With `report = true`,
`console ohfd monitor`, `console ohfd send` and the `ohfd` and `hear-ohfd` soundings in
`console plan` publish the following while listening on your radio.

- `[station] mycall` and `grid`, the grid in up to six characters;
- the band and the dial, on a usual OHFD frequency;
- hfmodem and its version, or `[pskreporter] software` if you set it;
- `[rig] model` and `[pskreporter] antenna`, if you set them;
- a link to `url`, if you set it;
- each OHFD message heard, with its frequency, time and signal-to-noise ratio. This includes
  page destinations, check-ins and emergency reports.

PSKReporter and ohfd.org can each be on without the other. For one run of
`console ohfd`, use `--no-ohfd-org` to turn it off or `--ohfd-org` to turn it on.
Soundings follow the station file.

### APRS

```toml
[aprs]
comment = "hfmodem"
symbol = "/-"
path = ["GATE", "WIDE1-1"]
band = 30
every_min = 30
acknowledge = false
```

What [`console packet`](hf-packet.md#send-aprs-reports) puts in the reports it sends, shown with the
defaults. None of these turns sending on. `symbol` is the APRS table and code: `/-` is a house.
`path` names the digipeaters asked to repeat a report. `every_min` is at least 10. The command
line overrides these. `acknowledge = true` answers APRS messages sent to your callsign while
`console packet` runs.

The position is the middle of `[station] grid`, sent no finer than the square. `latitude` and
`longitude` under `[station]`, in degrees with north and east positive, replace it with an exact
one, which the packet monitor also measures distances from.

### Reverse Beacon Network

```toml
[rbn]
node = "dxc.nc7j.com:7373"
suffix = 9
```

Sounding in CW and RTTY reads the [Reverse Beacon Network](https://reversebeacon.net)'s spots from this
DX cluster node, given as host and port. It must run [AR-Cluster](https://arcluster.org) 6 and carry
skimmer spots; the [node directory](https://www.dxcluster.info/telnet/index.php) lists both.

The login is your callsign with this suffix, such as `W1ABC-9`, one connection at a time and at least a
minute apart. The node keeps settings for each suffix separately, so those of a logging program that logs
in to it under your callsign, or another suffix, stay as they are. If one of your programs already uses
`-9` there, set another number from 1 to 99.

Identification keys are in [identification](IDENTIFICATION.md), `[voice]` and
`[desk]` in the [operator guide](CONSOLE.md), `[bbs] config` in [BBS](BBS.md)
(including [shared boards and SSH](BBS.md#two-radios-one-station)), and
`conventions` and `directory` for ALE in [ALE.md](implementation/bateleur/ALE.md).

## What the loader cannot check

Use separate CAT and PTT endpoints. `hfmodem rig station.toml --arm` checks the selected keying
line; this briefly transmits. A rigctld backend must leave PTT disabled.

## A station on a recording

**`[audio] input = "replay:PATH"`** is not a device name. The station reads PATH and
opens no card. With `transmit = false` beside it — as in `examples/replay.toml` —
that is the whole station on a machine with no sound card, no CAT port and no keying
line: every enabled lane decodes and every host port accepts, and nothing that could
key a radio is opened at all.

PATH is relative to the directory the station is started from, so an absolute path is
the safe form for anything started from elsewhere. `~` expands. A bare
`input = "replay"` is refused when the station starts: it says to replay without
saying what, and the error says what to write instead.

Any WAV does. The file is read at whatever rate it was written, first channel, and
resampled to the card rate on the way in, so a 12 kHz capture and a 48 kHz one reach
the lanes as the same thing a card would have delivered. `input_gain` is a property of the
codec chain and is not applied to a recording — a capture's level is the level it was
recorded at, and dividing that out is how a corpus stops being gradable.

A station reads the recording at its original speed once all lanes are ready.
It keeps the bursts it would have sent in memory and never opens **`output`**.
The run ends with the recording, so include a few seconds of quiet after the
last transmission.

## What this station calls itself to Winlink

**`[station] client_sid`** is the name and version this station announces in its
B2F SID — `HFM-0.2` by default, on the air as `[HFM-0.2-B2FHM$]`. `--mail-sid`
overrides it for one run on every mail-capable tool, and `hfmodem config` prints
the whole SID as it will be sent.

It is here because Winlink's production servers refuse a client type they do not
recognise. They answer *Unknown client types are not allowed on
production servers*, ahead of the `;PQ:` challenge and ahead of any mail. What a
station announces is a claim its operator makes about their own station, so the
value is the operator's; hfmodem ships its own name and no one else's.

The refusal's suggestion to use `cms-z.winlink.org` refers to Winlink's
development CMS, which skips the client-type allowlist. ARSFI's reference
client selects `cms-z.winlink.org` in debug builds and `cms.winlink.org` in
release builds, only on its telnet path. The relay path carries no CMS hostname:
an RMS gateway chooses which CMS it relays to, and an over-air client cannot
select one in the B2F exchange.

The Winlink Development Team's client-onboarding instructions require a
temporary RMS with its callsign whitelisted to test against `cms-z` over RF,
because existing RMS gateways do not usually have access to the development
CMS. Transmitting to a production gateway does not change its CMS destination.
Production acceptance of hfmodem's own SID requires client registration. The
operator controls the announced identity; inspect it in `hfmodem config` and
the session report.

The capability letters — the `B2FHM$` — are **not** settable. Each is a promise
the code keeps (B2 forwarding, F compression, H hierarchical addresses, M message
IDs), so they are derived from `winlink/session.py` and change when it does. A
declared capability the code does not have breaks a session further in and far
more obscurely than being refused at the greeting does. The loader refuses a
`client_sid` containing brackets, `$`, or anything outside printable ASCII: a CR
in that field would not be a malformed SID, it would be a second protocol line
injected into the handshake.

## The two facts with one home

`core/band.py` holds the dial offset. `core/levels.py` holds the codec working
point. Both are ratcheted by `tests/gates/test_singleton_facts.py`, keyed on the
setting's *name* rather than its value — 0.04 is also the FT-891's PTT settle and a
filter constant, and 1500 is also five modulators' audio passband centre. Different
facts that share a number, and a gate that conflates them is a gate people switch
off.

## Windows sound modes

Setup opens the two endpoints together without starting playback. It saves
the first mode that accepts the station format, in this order.

1. WASAPI exclusive at 48 kHz.
2. Shared at 48 kHz without conversion.
3. Shared at 48 kHz with Windows rate or channel conversion.

If an endpoint is busy, close the program using it and try again. Setup leaves
the file alone. A flight uses only the saved mode. If Windows refuses that
format, run `hfmodem console setup`. PortAudio can report “Invalid sample rate”
for a refusal of any part of the format.

A change of mode or conversion clears the old bench timing. Run
`hfmodem console rig bench` again on a dummy load. Measure any separate
`tx_latency_ms` correction again for the new mode.

The defaults are exclusive access and no conversion. For shared access
without conversion, use these settings in `[audio]` or `[audio.chains.NAME]`.

```toml
wasapi_mode = "shared"          # default: "exclusive"
wasapi_auto_convert = false    # true requires shared mode
blocksize = 128                 # also 256, 512, or 0 for host-selected buffers
latency = "low"                # or "high"
```

A chain inherits the common settings unless it supplies its own. Set
`wasapi_auto_convert = true` only in shared mode. The station always
requests 48000 Hz.
