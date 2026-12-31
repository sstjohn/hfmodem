<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# Winlink mail

Use [`hfmodem mail`](MAIL.md) to read and write Winlink messages.
Use this guide to choose a gateway, answer calls, hold mail and
control a Winlink transfer.

## Choose a gateway

1. Run `hfmodem wl mail`. Choose PACTOR, VARA HF, ARDOP, Robust
   Packet, Data2G, Mercury, Aether HF, Ion HF, OHF 2800, MODEM73 or Sabir.
2. Choose a band and gateway. The list takes account of licence,
   opening hours and distance when the station has a grid.
3. Choose **Receive mail** or **Send a text message and receive mail**.
   For a text message, enter the recipient, subject and body.
4. At **Start this mail call?**, type `n` to cancel. Enter accepts
   the call. If asked, enter your Winlink password. The prompt hides
   it and the station keeps it for this session.

For [MODEM73](CONSOLE.md#modem73) use a listed station or give the USB
dial in Hz. The width is fixed at 2400 Hz.

```sh
hfmodem wl mail modem73 N0CALL --dial 7101500 --bw 2400 --dry-run
hfmodem console mail call N0CALL --mode modem73 --dial 7101500 --mail rp --dry-run
```

For OHF 2800 give the station's call and USB dial in Hz. The default width
is 2800 Hz. These examples preview a narrow Winlink call and a wide RadioPost call.

```sh
hfmodem wl mail ohf2800 N0CALL --dial 7101500 --bw 500 --dry-run
hfmodem console mail call N0CALL --mode ohf2800 --dial 7101500 --mail rp --dry-run
```

For `console mail call`, choose `--mail wl` or `--mail rp`. Omit `--dry-run`
to review and make the call. Use `--yes` to skip the prompt or `--force`
to skip the channel check.

To narrow the list, give the modem, gateway callsign or `--band` in
metres. Use `--refresh` to update the list first. With saved setup,
`--dry-run` previews the call offline. Use `hfmodem wl mail --inbox`
to read the saved Winlink inbox.

See [heard mail stations](mailgate.md) and [scheduled ALE calls](ale-mail.md)
for other ways to find a station.

## Answer peer calls

`hfmodem wl mail listen --band 40` answers Winlink calls alongside CHAT.
The listener answers immediately on the station call with SSID `-10`,
or the SSID in [listener.services](CONFIG.md). It also recognises
a mail exchange on the plain call. The station announces its configured
`client_sid`. Channel hopping waits until the link closes.

The listener offers queued copies addressed to the caller in To or Cc.
The mailroom keeps incoming messages and partial transfers across
sessions and radios.

## Mail held for other stations

Set [held_mail](CONFIG.md#hold-mail-for-collection) to accept messages
for other stations. Use `hfmodem mail held` to see who can collect here.

**Leaving mail.** Pat offers a message whose only addressee is a call the station
lists, so name the calls: `"anyone"` alone takes what a caller offers, but gives Pat
nothing to match. Each named call lengthens the greeting. Winlink Express sends
peer-to-peer mail only to the station it called, so it can collect here but cannot
leave mail for others.

**What is taken.** A message is on disk, with its addressees, before the caller
hears that it arrived. An offer does not say whom a message is for, so the station
reads the addressees after the transfer. If it will not hold the message it says
why and closes the call; the sender keeps it, and it is deferred without another
transfer until the rules change. An oversized message is deferred before it is
sent. A message is refused whole if any addressee is not served. One that names
this station goes to its own inbox, and its other addressees' copies stay with the
sender. A message whose ID is not letters and digits is
never asked for, and one with control characters in its headers is refused. While
the store has no room for a message of the largest size, or holds `max_messages`,
the station lists only its own calls.

**Collecting.** The caller's callsign is the only check on who is collecting.
A message counts as delivered when the caller's next turn shows it has the whole
of it; if the link drops before that, the message is offered again on the next
call, and a client that has it already declines the second copy. A message that did not
get through goes behind the others next time. A message for
`K1ABC-7` waits for `K1ABC-7`. It goes out as it came in: same ID, sender,
addressees, date and text.

**Managing it.**

```sh
hfmodem wl mail held status
hfmodem wl mail held list --all
hfmodem wl mail held headers MID
hfmodem wl mail held pause MID        # keep it, offer it to nobody
hfmodem wl mail held release MID      # offer a paused, expired or declined one
hfmodem wl mail held delete MID       # and take it from nobody again
hfmodem wl mail held refused          # left with the sender, and why
```

`--to CALL` limits pause, release and delete to one addressee's copy. The commands
work while the station is running. The chat session says when a message is taken,
refused, delivered or expired. An expired message stays for 60 days, room
permitting, so it can be released. Setting `calls` to an empty list stops taking
mail; what is already held is still handed over.

## Winlink outbox files

`hfmodem wl mail new` keeps a B2F file in the configured
[mail_dir](CONFIG.md) and prints its message ID (MID), size and
`--send FILE` argument. The sender comes from `MYCALL` or the station
callsign. The station can also prepare a file from a mailroom copy.

`hfmodem wl mail list` lists queued files oldest first and gives the
last call result. An unknown result can mean an interrupted call.
Check [each recipient](MAIL.md#check-each-copy) before sending again.
To cancel a waiting copy, find its number with `hfmodem mail out`
and run `hfmodem mail withdraw N`. Deleting the queued file withdraws
all its waiting copies. Before sending, you can edit the text in the
file and keep its MID. To change recipients, withdraw the copies and
write a new message. If the folder is unavailable or a file of the
same name is in `sent/`, the station keeps a missing copy waiting.
Check the sent file before restoring or withdrawing the copy.

Use `hfmodem wl mail drafts` for older Winlink drafts. The
`--draft ID` option on `wl mail new` opens one with its attachments.

Use `--send FILE` on a mail flight for one file, or `--send outbox`
for the queue. The client works through batches of up to five
messages. Use `--mail wl` to select Winlink and `--dry-run` to check
the flight before adding `--execute`. An empty queue stops an outbox
flight before the station reserves the radio.

After a call, the console moves each queued file the gateway took to
`<outbox>/sent/`. This includes files selected individually. The
[station outbox](MAIL.md#check-each-copy) keeps the state of each copy.
A message counts as taken when the gateway accepted it, received it and went on with
the exchange without reporting an error, even if the link was lost later in the call.
When the gateway closes with a bare `FQ`, the link must also have confirmed every byte
of the message.
Refused, deferred and unfinished messages remain queued. Changed files and existing
sent copies are preserved, with an error recorded instead of overwriting them. The terminal
follows each message [as it goes](CONSOLE.md#following-a-call).

## Sending unfinished mail again

Read the result for each message at the end of the call. If any
are unfinished, the last line gives a command to try them again.
Replace `--execute` with `--dry-run` to check the subject, message
ID, size and last call first.

`--send again` finds the newest call with unfinished mail.
It offers just the unfinished messages from that call, oldest first.
A call that never linked or was stopped still counts. A dry run or a call
still in progress does not. You can use a different gateway or mode, or use
`--send again` in a campaign, a plan or `hfmodem wl mail`.

The message ID and bytes stay the same so the gateway can resume a partial
transfer or decline a copy it already has. Once any gateway takes the message
and starts its next turn, says it already has the message or refuses it, the
console leaves it out of retries. Losing the link during close does not undo
that answer.

For a delivery, long or noise test, the call record can rebuild a missing or
changed file. For a named file or queued message, keep the original file in
place. The console refuses a missing or changed file before it claims the radio.
New calls record the SHA-256 hash of a named message. Older calls that saved
only its path can detect a change only if the file is newer than the call record.

For peer-to-peer mail the listener records each caller separately. Use the
printed command to call that station back on the same channel. A retry to
another station is refused. Mail for several recipients stays in the queue
until each has taken it.

## Winlink message IDs

`hfmodem wl mail inbox` lists messages by MID. A unique prefix works
with `wl mail read`, `reply` and `forward`. Case does not matter.
The Winlink forward command quotes the attachment list. Use
[mail forward](MAIL.md#write-reply-or-forward) to include the files.

## Pull all, check, or choose

A plain mail flight with no `--send` downloads **all waiting messages**, including
multiple proposal batches, then closes the B2F session and link normally.
`--send outbox` adds queued outgoing messages to that same exchange.

Press `Ctrl-G` to close the link cleanly. The screen confirms the request and shows
the time limit. Press `Ctrl-G` again for the time left or `Ctrl-C` to stop at once.
On Mercury, Data2G, Aether HF, Ion HF, OHF 2800, MODEM73, Sabir and Robust Packet, the first `Ctrl-C` also
requests a clean close. Use it with `--choose` or on Windows.
See [stopping a call](CONSOLE.md#subsequent-calls-and-previews) for the other modes.

Use `--mail wl` and `--dry-run` to preview a gateway call.
Choose one of the following transfer options.

`--check` logs in, records the CMS `;PM:` inventory, and answers proposals with B2F
`=` (defer/hold), never reject. `inbox --pending` shows the last check's time,
gateway, completion status and inventory. Missing `;PM:` metadata falls back to the
proposed MID and size, with unknown sender/subject. A failed check is labeled
incomplete.

`--fetch MID [MID …]` accepts the named messages and defers the rest. Prefixes
resolve against the last completed check when available, then the current CMS
inventory/proposal batch. An ambiguous selection defers that batch and reports
the ambiguity. Full MIDs avoid uncertainty when a gateway omits its inventory.

`--choose` prints each proposal batch (up to five messages) before answering FS.
Type numbers such as `1,3`, `all`, or `none`. Timeout or no operator terminal
means defer all in that batch. Selected messages get `Y`; all others get `=`.
The console passes its terminal device through detached launcher sessions.
That terminal is polled without blocking the transport or inventing
on-air keepalives, including when stdin carries launcher stop commands.
The default and maximum wait is 60 seconds: half the existing 120-second
application-progress bound. Smaller local progress/session budgets shorten it
further. B2F negotiates no CMS inactivity limit; normal link/session deadlines
still apply. The three selection options are mutually exclusive. Existing mode
limits, including VARA's `--low-speed-only` setting, still apply.

## Finding and repeating a gateway

Use the [station lists](CONSOLE.md#stations-to-call) for gateway
channels and the last call in each mode.

`--level` matches advertised PACTOR generations or the listed bandwidth
of the other modes in Hz. Distances are miles from the station grid. Unknown distances
are shown as `?` and excluded by `--near`; unreadable hours retain the roster's
existing treated-as-open rule. `--auto-ok` uses each mode's existing occupied
emission bounds plus the standard drift allowance and requires the entire span
to fit a single configured Part 97.221 automatic segment. An advertised PACTOR
level alone does not narrow our possible emission.

Peers show channel ID, band, dial, levels/bandwidth, hours, miles, the station's last
report to Winlink, and our latest result/date. Ranking uses the same local arm history reader as `status`: channels
with mail-transfer evidence first, then connected channels, attempted channels,
and never-called channels, with distance breaking ties. Transfer evidence means
gateway acceptance or received mail, not final delivery to an internet mailbox.
`--best` defaults to five results. `fly last` resolves the most recent channel
for that mode against the current roster and refuses a missing/ambiguous match.
VARA can inherit that channel's bandwidth; no mail logic is specific to a mode.
