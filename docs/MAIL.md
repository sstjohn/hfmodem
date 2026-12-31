<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Read and send mail

Run `hfmodem mail` to read station mail. You can read, write and check
delivery offline, then choose when to call. The [station console](README-station.md#mail-in-the-browser)
opens the same mail in a browser.

## Read the inbox

1. Run `hfmodem mail`. Find the sender and subject, newest first.
2. Use the ID at the left of the row. For ID 1, run `hfmodem mail read 1`.
   Reading marks that copy **Read**. New copies start **Unread**.
3. To keep the attached files, run `hfmodem mail save 1 files`. Choose a
   directory with no files of the same names. The station refuses to
   overwrite them.

In the browser, open **Mail**, then **Inbox**. Search by network, name or
subject. Use the arrow keys to move between rows, Enter to open one and
Escape to return. Choose **Save** beside a file to download it.

Anyone can claim a callsign. Check the sender before acting on a message.
A RadioPost account check identifies the account on the call. A
[personal signature](console-radiopost.md#personal-signatures) checks the
message against a key you know.

## Address a message

Choose the network first. In the browser, choose **Write** and fill in
the fields for that network. At the terminal, use a complete mailbox in
each To and Cc field. A callsign alone leaves the network undecided.

| Network | Mailbox | How it travels |
|---|---|---|
| [BBS](BBS.md#board-mail) | `bbs:K1ABC` | Waits on this board for the caller. |
| [CHAT](CONSOLE.md#chat-commands) | `chat:K1ABC` | Travels as VMail on a link that carries it. |
| E-mail | `ana@example.net` | Uses the first available service in [email_via](CONFIG.md#route-e-mail). |
| [RadioPost](console-radiopost.md) | `rp:club.example/ana` | Goes to an account at that office, directly or through a gateway. |
| [Reticulum](#reticulum-mail) | `lx:0123456789abcdef0123456789abcdef` | Goes directly to a Reticulum mailbox or through a post office. |
| [Winlink](console-mail.md) | `wl:K1ABC` | Goes to a Winlink mailbox through a gateway or a direct call. |

`name@domain` always means e-mail, even at winlink.org or a RadioPost
office. A RadioPost mailbox needs both the office and the name. The
browser offers known offices. At a terminal, omitting the office after
`rp:` prompts for one. In a script, give the office in full.

Use `hfmodem mail book` to see remembered mailboxes and where they came
from. To group two under a name, run
`hfmodem mail book card Ana chat:K1ABC rp:club.example/ana`. A card is a
label. Address each message to the mailbox you want.

## Write, reply or forward

1. Run `hfmodem mail new wl:K1ABC` with your recipient's mailbox. To
   answer inbox message 1, use `hfmodem mail reply 1`. A reply goes to
   the original mailbox on the same network. To choose another mailbox, use
   `hfmodem mail forward 1 chat:K1ABC`.
2. Edit To, Cc and Subject. Separate mailboxes with commas. Leave a blank
   line before the body. The station opens `EDITOR`, then `VISUAL` if
   unset, then a system editor.
3. Save and close the editor to queue the message. Leave the template
   unchanged or clear To to cancel. If an edit fails, look for the draft
   path in the terminal.

In the browser, use **Add To** or **Add Cc** for another mailbox.
**Drafts** keeps your text and files on the station as you type. Wait
for **Saved on the station** before closing the page. Choose **Put it in
the outbox** or **Queue and show the plan**.

Forwarding includes files in Internet, RadioPost and Winlink copies. CHAT,
Reticulum and board copies name the files left out. A file held at a post office stays
there. Winlink text must fit Latin-1.

## Internet mail

1. Set up the [Internet account](CONFIG.md#internet-account). Run
   `hfmodem mail internet --dry-run` to see the account, servers and
   ports without reading the password or connecting.
2. Run `hfmodem mail internet --check` to check both logins and open
   the server inbox read-only. The first time you open the mailroom
   with this account sets the start time for new mail.
3. Run `hfmodem mail internet` to send waiting Internet copies and
   collect new mail. Repeat when you reconnect. Add `--older` to include
   earlier mail. Each exchange checks up to 100 messages. Repeat the
   same command if more remain.
4. Run `hfmodem mail` to read the new arrivals. Replies use the sender's
   address and the same service. The station keeps replies in the same
   thread when the message references are present. Open **In this thread**
   in the browser or look for related inbox IDs and outbox copy numbers
   in `hfmodem mail read`.

In the browser, choose **Internet mail**, then **Check logins** or
**Send and collect**. You can also choose **Send and collect including
older mail**. Reading and saving files leave mail and flags on the
server alone.

Internet mail takes up to 10 MiB per message including headers and
encoding. The station reports oversized or unreadable messages left on
the server. It prefers plain text, converts HTML to text and keeps
attachments for [saving](#read-the-inbox).

### Check the sending address

Check **Sent as** for each copy in **Outbox** or `hfmodem mail out`.
The station prepares each e-mail envelope when planning delivery. Until
the first attempt, changing `email_via` can change the sending address.
Replies go to that address. The station leaves Reply-To unset.
**Delivery** distinguishes server or gateway acceptance from confirmation
by a mailbox or a signed office receipt.

When an office delivers the same message by RadioPost and IMAP, the
inbox keeps the first arrival. Both the office Message-ID and the two
mailbox addresses must match.

### When the connection fails

With `email_via = ["internet"]`, mail waits for the next exchange.
With `["internet", "wl"]`, a failed connection before submission can
move a single-recipient text message up to 8 KiB to the Winlink queue.
The exchange reports the change. Check `hfmodem mail out` and plan a
call as usual. Once moved, the copy stays with that service.

Replies, messages with files and larger messages wait for Internet.
A login or certificate failure also leaves mail waiting. If the final
SMTP reply is lost, **May have been sent** stops further attempts on
every service. Check with the recipient before writing again.

## Reticulum mail

1. Set the [announce name and channel](CONFIG.md#reticulum-mail).
   Run `hfmodem mail lx` to create and show the station address.
   Run `hfmodem mail lx backup FILE` with a new file name. Keep the
   backup private. It contains the station identity and its LXMF store.
   Losing the identity costs you the mailbox.
2. Run `hfmodem mail lx announce` to send the address and name.
   Run `hfmodem console modem73 lx` or `hfmodem mail lx listen` to
   receive announces and mail, answer callers and serve a post office.
   Press Ctrl-C to stop. The first announce can take time to prepare.
3. Run `hfmodem mail lx heard`. Save a heard mailbox with
   `hfmodem mail lx add lx:0123456789abcdef0123456789abcdef --name Camp`.
   Omit `--name` to use the name you heard. Check the address with the
   sender before relying on a name.
4. Run `hfmodem mail new lx:Camp`. Check `hfmodem mail plan`, then run
   `hfmodem mail call 1` with the copy number. The plan says whether the
   contact is private, open or plain. A signed receipt confirms the
   recipient answered. **Resource received** confirms the data transfer.
   After a delivery the call listens a few seconds more, so a reply that
   is already waiting comes back on the same contact.
5. To use a post office, set `via` to its node address. Hear the
   recipient's announce before sending through the node. Gateway
   acceptance means the node took the copy. Run `hfmodem mail lx collect`
   to collect yours. To run a post office, set `node = true` and list
   the exact mailboxes to serve. Sealed copies appear as counts in
   `hfmodem mail held`. They cannot cross networks.

A listening station serves one caller at a time. A transfer finishes
before the next caller is answered. Stations that send their packets
inside AX.25 need no setting. Your station answers in the form it hears
and remembers it for each address.

### Private, open and plain contacts

| Contact | Who can read it | Other station |
|---|---|---|
| **Private** | Only the recipient | Any Reticulum station |
| **Open** | Anyone listening, both sides | Any Reticulum station |
| **Plain** | Anyone listening. Messages are signed. | hfmodem |

Set the contact with `mode`, `open` and `hfmodem` under
[[mail.lx]](CONFIG.md#reticulum-mail). `hfmodem mail`, `hfmodem mail out`,
`hfmodem mail read` and the browser show the word beside each Reticulum
message, before it is sent and afterwards.

In an open contact, your station transmits the key that deciphers the
link. The other operator's messages become readable too, so your station
tells them first. Its announce name ends with this text, and the first
message they receive says the same:

```text
Open link. Anyone listening can read both sides.
```

If they call you, they get that message after their first one, and the key
follows it. Mail you receive in a contact that the other station opened is
also marked **Open**. To read other stations' open contacts, run
`hfmodem console modem73 monitor`.

Mail at a post office stays private when you collect it, because its
writers have not been told. Mail your post office holds for others stays
sealed. Mail you carry from another network is open only on a direct call
to its recipient. The [open contact format](protocols/reticulum/OPEN.md)
describes the key packet.

### Browser, other programs and other networks

Add `--dry-run` to preview a contact or `--yes` to skip confirmation.
In the browser, open **Mail** and choose **Reticulum** for the address,
backup, heard stations and contacts. **Back up identity** saves a new
private file on the station. In **Write**, choose **Reticulum** and
select a saved mailbox or enter the 32 digits.

To use MODEM73 from another Reticulum program, run
`hfmodem console modem73 kiss --port 8001`. Connect one local TCP KISS
client to 127.0.0.1 on that port. The port defaults to 8001. Use KISS
port zero and one packet per frame, raw or in AX.25. Both ends use MODEM73 O17.
The client controls transmission until it disconnects.

To carry signed Reticulum mail to another network, allow the sender
and destination in [mail.carry](CONFIG.md#carry-mail-between-networks).
Start the body with `To: wl:K1ABC` or another complete mailbox on a
line of its own. A message without a verified sender stays in the inbox.

## Plan one call

1. Run `hfmodem mail out`. Each recipient has a copy number. Use this
   number for calls and changes, even if the inbox ID was different.
2. Run `hfmodem mail plan` for all waiting mail or `hfmodem mail plan 2`
   for copy 2. Check the station, service and channel. A hold waits for
   collection. An unavailable route gives the reason.
3. Run `hfmodem mail call 2`. Check **Next call**. Answer yes to exchange
   waiting mail on that service. The copy selects the route. Other
   waiting messages can travel on the same call. Press Enter to cancel.
4. Run `hfmodem mail out` again to check the result for each recipient.

Without a number, `hfmodem mail call` offers the first ready call. A
station name restricts the choice to that station. Use a copy number
when the station offers several services. The `--yes` option skips the
question. The caller rechecks the route before starting.

In the browser, choose **Plan a call**, or open an **Outbox** copy and
choose **Show the plan**. Review the route, choose **Call** and confirm
the exchange. For a pickup without outgoing mail, choose **Call a gateway**.

To try a listed gateway without queuing a message, run
`hfmodem mail call KG9NI-2 --send noise:8k --dry-run`. Check the system,
recipient, subject and size. Omit `--dry-run` to review and confirm the call.
For RadioPost, `hfmodem rp call KG9NI-2 --mode aether --send noise:8k`
also previews the call. Add `--execute` to make it. Set up a missing
account with `hfmodem rp apply`.

Use [the same message options](CONSOLE.md#advanced-messages-witness-and-power-options)
for a file, a delivery test, the outbox or a retry. If a RadioPost test
gets no answer, use `--send again`. Ordinary calls leave the test alone.
An unconfirmed message may have arrived.

In the browser, choose **Call a gateway** and **RadioPost**. Select a test,
retry unfinished mail or send a copy of a waiting B2F message. A copy
leaves the original in the Winlink outbox. Check the addresses before
calling.

On RadioPost, `--check` lists waiting mail. Use `--fetch ID` with one or
more full RadioPost IDs on the next call. Interactive `--choose` works on
Winlink. These options select incoming mail. Outgoing mail still travels.

## Check each copy

The terminal shows the last attempt. Open a copy in the browser for the
full history. A copy stays **Sent** if the destination's receipt never
reaches this station. A RadioPost office receipt confirms acceptance
at the destination office. Only a board read records a read here.

| State | Meaning |
|---|---|
| Waiting | The copy is here for a call or collection. A failed link can leave it waiting. |
| Paused | The station keeps the copy until released. |
| Sending | A session has the copy. The other station has yet to confirm it. |
| May have arrived | Confirmation was lost. Leave the copy queued to offer the same message again. |
| Queued at a station | A RadioPost gateway holds the copy. Later calls offer it again, except to gateways that were offline on the last call. After 30 days every gateway gets the offer. |
| Sent | The other station took the message or reported it already had it. A gateway may still have to deliver it. |
| Delivered | The destination confirmed the copy. Check the account, signed office receipt or board read in the last attempt. |
| Collected | The caller picked up the copy. |
| Refused | The other station declined the copy. Check the reason before retrying. |
| Expired | The time allowed for delivery ran out. |
| Withdrawn | This station has stopped offering the copy. |

Use **Retry** or `hfmodem mail retry 3` for a refused or expired copy
whose text is still here. Use **Withdraw** or `hfmodem mail withdraw 2`
to stop further offers. Withdrawal cannot recall mail already received
or queued at a gateway.

Withdrawing one RadioPost recipient queues a new message for the
others still waiting. Check the new copy numbers in **Outbox**.
Anyone whose copy said **May have arrived** could receive it twice.

## Hold mail for collection

Open **Held** or run `hfmodem mail held` to see what is waiting for
callers. The browser shows the headers and attempts for mail held on
someone else's behalf. The station can also plan to hold for a Winlink
recipient who has collected here before.

To take mail from other stations for pickup, set the
[holding limits and callsigns](CONFIG.md#hold-mail-for-collection).
For CHAT also enable parking in the [CHAT console](CONSOLE.md#chat-commands).
Winlink has separate [collection and release controls](console-mail.md#mail-held-for-other-stations).

## Carry mail between networks

To carry other people's mail, choose the [permitted senders and destinations](CONFIG.md#carry-mail-between-networks).
The station checks permission again at handover. It keeps the original
and makes a copy for each destination. The text names the original
mailbox, what the station verified and what the copy leaves out.
A personal signature stays with the original.

Reply from the mailbox that received the copy. Keep its reference in
the subject or the first six lines of text. An Internet or RadioPost
reply can also identify the original by message ID. The station checks
the mailbox and permission before returning the reply. Automatic
notices and mail already carried stop here.

To let callers send through your Internet account, allow their mailboxes
in `[mail.carry]`, include `email` in `to` and choose `internet` first
in `email_via`. The account sends the message. The text names the
caller. The station marks forwarded SMTP mail with `Auto-Submitted`.
Radio forwarding requires the [receiving server's verdict](CONFIG.md#internet-account).
Internet replies with files or over 8 KiB stay in the station
inbox for manual forwarding.

## Use the board

Open [MAIL at the board menu](BBS.md#board-mail) to read, send and
check private mail. Public posts keep their board numbers. Mail for
the operator reaches the station inbox.

To issue a sign-in code, run `hfmodem mail box add bbs:K1ABC` or
`hfmodem mail box add rp:club.example/K1ABC` for a local RadioPost
mailbox. Give the caller the secret privately. It appears once.
Use `hfmodem mail box list` to check the mailboxes and
`hfmodem mail box remove bbs:K1ABC` to revoke a code. Removal keeps
the mail. See [who can collect without signing in](BBS.md#sign-in).

## Bring existing mail across

Close older clients before opening the mailroom for the first time.
The station copies existing stores into `mailroom/room.db` under the
[operator data directory](CONSOLE.md#subsequent-calls-and-previews).
Check the import counts and any paths it could not read. Fix those
paths and open the mailroom again. Keep the originals until you have
checked the copies. New Winlink files in the configured outbox are
picked up on later visits. Other old stores are migration sources.
