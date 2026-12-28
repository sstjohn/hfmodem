<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# Winlink mail

`console wl mail listen --band 40` starts chat and answering P2P mail on one
multimode listener. `console chat --mail` does the same. Mail answers at once on the
station base call plus `-10`, or the SSID that `[listener.services]` gives it, and
on the plain call for a caller whose program opens a mail exchange. The configured `[station] client_sid`
is announced unchanged. Received messages, and what an interrupted transfer left
to resume, go in the chat's `mail` folder under `HFMODEM_DATA_DIR`, shared by every session
and visible to `console wl mail inbox`; queued messages addressed to the calling peer (To
or Cc) are offered from the same outbox used below. A message moves to
`sent/` once the peer has received it. Channel hopping waits
while mail is linked.

Before updating to 0.10.0, finish any message that is partly sent, or send it again as a
new message afterwards. A gateway cannot join a first half from an older version to a
second half from the new one.

## Mail held for other stations

The answering station can take a message for a third station and hand it over
when that station calls, in any mode but JS8, which carries no mail. It is off until the station file names the
callsigns to hold for:

```toml
[held_mail]
calls = ["K1ABC", "N2XYZ"]   # "anyone" alone or in the list holds for every call
max_message_kb = 120         # compressed, as sent; applies to every message offered
max_age_days = 60            # by the message's own date, when it is offered
keep_days = 30               # how long it waits to be collected
space_mb = 20                # for all of it
max_messages = 200           # waiting at once
any_ssid = true              # mail for K1ABC goes to K1ABC-7 too
```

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
tools/console wl mail held status
tools/console wl mail held list --all
tools/console wl mail held headers MID
tools/console wl mail held pause MID        # keep it, offer it to nobody
tools/console wl mail held release MID      # offer a paused, expired or declined one
tools/console wl mail held delete MID       # and take it from nobody again
tools/console wl mail held refused          # left with the sender, and why
```

`--to CALL` limits pause, release and delete to one addressee's copy. The commands
work while the station is running. The chat session says when a message is taken,
refused, delivered or expired. An expired message stays for 60 days, room
permitting, so it can be released. Setting `calls` to an empty list stops taking
mail; what is already held is still handed over.

## Writing and sending

`console wl mail new` opens a plain To/Cc/Subject/body template in `$EDITOR`, then
`$VISUAL` if EDITOR is unset, otherwise nano or vi (on Windows nano, edit or Notepad). Editor commands may include
arguments, for example `EDITOR='code --wait'`. These commands work offline:

```sh
tools/console wl mail new --to N0CALL friend@example.net --cc N1CALL --subject 'Checking in'
tools/console wl mail new
tools/console wl mail list
```

Separate recipients with commas in the editor. Leave one blank line between
the headers and body. Body whitespace is retained; `compose` performs the
Winlink encoding and CRLF conversion. An unchanged template or an empty To
cancels without queuing anything. Editor errors and malformed headers keep the
draft at the printed temporary path.

The sender and Mbo use delivery's callsign lookup: `MYCALL`, then `mycall` in the
station file selected by `HFMODEM_STATION` (otherwise the repository's
`station.toml`). No delivery-test recipient setting is required. The queue is
`[station] mail_dir`, or `~/radio/outbox` when omitted or empty. Relative mail
directories are relative to the station file:

```toml
[station]
mycall = "N0CALL"
mail_dir = "~/radio/outbox"
```

Each saved message is `<outbox>/<MID>.b2f`. The console prints the MID,
recipients, subject, byte size and an exact, shell-quoted `--send FILE` value.
`wl mail list` shows only queued `.b2f` files, oldest first, with age measured from
the file's modification time, and how the last call that offered each one went:
`unconfirmed` means it was sent and the gateway did not confirm it, `unknown` that the
call is running or was ended by force and may have sent it, `held` that the
gateway already had it, `refused` that the gateway did not take it.

Drafts saved on the [station page](README-station.md#mail-in-the-browser) are listed by
`wl mail drafts`. `wl mail new --draft ID` opens one in the editor and queues it with its
attachments.

Use the printed `--send FILE` value on a mail flight, or `--send outbox` to
offer the whole queue, oldest first. The client already supports multiple
messages, including queues larger than one five-message B2F proposal batch.
For example, preview a PACTOR mail flight against a saved gateway:

```sh
tools/console pactor fly GATEWAY --band 40 --sense --send outbox --dry-run
```

The normal `--execute` flight option starts transmission. `wl mail new` and
`wl mail list` never reserve or operate hardware. An empty queue refuses an
outbox flight before hardware is claimed.

After a call, the console moves each queued message the gateway took to
`<outbox>/sent/`. This also applies when a queued file was selected individually.
A message counts as taken when the gateway accepted it, received it and went on with
the exchange without reporting an error, even if the link was lost later in the call.
When the gateway closes with a bare `FQ`, the link must also have confirmed every byte
of the message.
Refused, deferred and unfinished messages remain queued. Changed files and existing
sent copies are preserved, with an error recorded instead of overwriting them. The terminal
follows each message [as it goes](CONSOLE.md#following-a-call).

## Sending unfinished mail again

After cleanup and any listening tail, the console shows what happened to each
message. If any mail is unfinished, the last line gives the command to retry
it on the same channel with the same options.

```text
  result: sent "Net report" (TEST00000001), 332 bytes
  result: stays in the outbox "Weather" (TEST00000002): accepted, and none of its 262 bytes were keyed
  send again: tools/console vara fly K1ABC --band 40 --mail wl --send again --execute
```

Copy the command starting at `tools/console`. To check the subject, message ID,
size and last call first, replace `--execute` with `--dry-run`.

`again` finds the newest call with unfinished mail across PACTOR, VARA, ARDOP
and RPR. It offers just the unfinished messages from that call, oldest first.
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

## Inbox and editor

The console uses hfmodem's own Winlink client for PACTOR, VARA, ARDOP, RPR, Mercury, Data2G,
Aether HF and Ion HF.

```sh
tools/console wl mail inbox
tools/console wl mail read 69NWV
tools/console wl mail read 69NWV --save ~/Downloads/winlink
tools/console wl mail reply 69NWV
tools/console wl mail forward 69NWV --to friend@example.test
```

The inbox combines received `.b2f` files in flight/capture and per-mode `mail/`
directories under `HFMODEM_DATA_DIR`, plus the older `logs/mail` destination.
Messages are deduplicated by MID. It shows MID, sender, subject, message date,
rendered byte size and read/unread state. Read timestamps live in the small
`<data-root>/winlink/read.json` file; the received files stay in place.
A unique, case-insensitive MID prefix is sufficient; ambiguous prefixes are refused.

Reading uses `$PAGER`, then `less`, then plain output. Redirected output without
a configured pager is plain text. Attachments are listed by filename and byte
size and are written only with `--save DIR`; existing files are never replaced.
Reply sets To to the original sender and adds `Re:` to the subject; forward uses
`Fwd:` and the optional `--to` recipients. Both quote the original with `> `,
open `$EDITOR`, and queue the saved message exactly like `new`. Attachments are
listed in the quote, not attached to the new message. An unchanged template
still cancels.

## Pull all, check, or choose

A plain mail flight with no `--send` downloads **all waiting messages**, including
multiple proposal batches, then closes the B2F session and link normally.
`--send outbox` adds queued outgoing messages to that same exchange.

On Mercury, Data2G, Aether HF and Ion HF, press `Ctrl-G` or `Ctrl-C` once to close the link.
Press either key again to stop at once. With `--choose` or on Windows, use `Ctrl-C`.

Preview first; the existing `--execute` option authorizes the live flight:

```sh
tools/console pactor fly GATEWAY --sense --check --dry-run
tools/console wl mail inbox --pending
tools/console ardop fly GATEWAY --sense --fetch 69NWV ANOTHERMID --dry-run
tools/console rpr fly GATEWAY --sense --choose --choose-timeout 30 --dry-run
tools/console vara fly GATEWAY --bw 500 --low-speed-only --sense --check --dry-run
tools/console mercury fly GATEWAY --sense --check --dry-run
tools/console data2g fly GATEWAY --sense --send outbox --dry-run
tools/console aether fly GATEWAY --sense --send outbox --dry-run
```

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

`tools/console peers refresh` brings in the stations on the air now; see
[Stations to call](CONSOLE.md#stations-to-call).

```sh
tools/console pactor peers --band 40 --level p4 --open-now --near 500 --auto-ok --best
tools/console vara peers --level 500 --best 3
tools/console ardop peers --level 500 --open-now
tools/console rpr peers --near 500 --best
tools/console mercury peers --open-now
tools/console data2g peers --open-now
tools/console aether peers --open-now
tools/console pactor fly last --sense --send outbox --dry-run
```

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
