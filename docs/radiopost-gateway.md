<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# Run a RadioPost gateway

Use your plain station call for your own mail and one
[post office](radiopost-post-office.md). A caller can exchange mail with
you and the office in one contact. The same call also serves forwarding
partners, account applicants, Winlink peers, chat and the BBS. Mail on
the air is public.

## Register the station

1. Install `hfmodem[operator]` and run [`hfmodem console setup`](CONSOLE.md).
   Check the callsign, licence, control, transmit and identification settings
   in [station.toml](CONFIG.md). Choose the control setting for how you will
   operate. Keep the station attended for the test.
2. Use the office's exact HTTPS address. Apply for an account if you do
   not have one on this station. Substitute your own details.

   ```sh
   hfmodem rp apply w2xyz@club.example --office https://po.club.example/rp/v1 --name 'Alex Smith' --contact alex@example.net --execute
   ```

   After approval, run `hfmodem rp apply` to collect the credential.
3. Register the gateway. First setup uses the plain call on your account.
   To choose a call explicitly on first setup, put it after `setup`,
   for example `setup W2XYZ` or `setup W2XYZ-5`. Later runs keep that call.
   For an SSID, list it as `radiopost` in `[listener.services]`.

   ```sh
   hfmodem rp gateway setup --office https://po.club.example/rp/v1 --country US
   ```

Use the country of the transmitting station. The US and GB tables check
third-party mail against the receiving station's operating call. An unknown
or omitted country holds all third-party mail back. A caller sees the count
held back. For US third-party traffic abroad, include both calls in the
closing identification.

Add `--resolver https://resolver.example/dns-query` for a DNS resolver
that returns JSON TXT answers. The office's DNS URL must match. Without a
resolver the gateway trusts the key that signed its credential at the HTTPS
address you supplied. It checks signed office information and revocations
at least every six hours while connected. Use DNS to follow key changes.

Setup registers a separate key, replaces the office's record for that call
and offers seven days of copies for up to 50 accounts. It publishes the
channels when you start answering. Add `--no-status` to setup to withdraw
and withhold live status. The channel listing remains public.

## Answer calls

Choose a clear USB dial appropriate for your station. Replace the example
frequency. Check the plan, then start the listener.

```sh
hfmodem rp gateway run --band 40 --dial 7101000 --modes ardop,rpr --dry-run
hfmodem rp gateway run --band 40 --dial 7101000 --modes ardop,rpr
```

Omit `--modes` to use the listener's selection. RadioPost uses connected
byte streams on VARA HF, PACTOR, ARDOP, Mercury, Data2G, Aether HF,
Ion HF, OHF 2800, MODEM73, Sabir, Robust Packet and HF packet. JS8 and SITOR-A carry typed text.
Check the startup lines for active modes and calls the modems could arm.

By default the gateway starts no call or beacon. It uses the shared listener's busy,
transmit and identification checks. The opening bytes identify RadioPost
on the plain call. Add `--mail` for Winlink peer mail and `--bbs-answer`
for the BBS. `hfmodem console chat --rp-gateway` opens the same listener.
Add `--radiopost` only if you also want to answer personal calls directly
on another configured call.

Keep the account you registered on this station. The gateway renews
your account credential during its last 30 days even when nobody calls.
The console reports a failed renewal and the gateway retries.

When a caller proves their address, the gateway submits your queued
mail for that address through your account. The office gives it a
mailbox number and lists it with the caller's other mail. Mail the
caller addresses to you in To or Cc goes straight to your inbox with
the caller's proof. The gateway still reports the upload and pickup
to the office. A second copy with the same message ID leaves one
inbox entry.

During an outage the gateway can hand your mail to a caller if
the office placed a copy for that account in the last 30 days. It
lists that mail by ID with serial zero. Other mail waits for the office.
A local receipt clears just that recipient from your queue. Office
acceptance clears the message for all recipients.

To [announce the office on chat channels](mailgate.md#announce-a-station),
add `--advertise "20 vara every 30" --advertise-mail`. The office SSID
comes from its registration.

To take scheduled ALE calls, [set the channels and times](ale-mail.md)
with `RP` in `mail`. Add `--ale` to the same run command. The listener
can then sound and call as configured. Between scans it answers ordinary
calls on the original dial. An ALE handoff to the registered call uses
the same office credential, spool and forwarding service.

On the calling station put the plain call in `peers` or after `--reach`.
The registered plain call accepts both `RP` and `RP/0`. List the
registered call in `gateways` to start a visit for any queued mail.

Watch the terminal for the caller, message IDs, transfers and queue counts.
If an office update fails, the gateway reports which one and continues
the others. It reports invalid and unknown items it skips in the copy
list. If it cannot store a copy or handle a forwarding item, it leaves
the page unacknowledged and checks later pages.

Use `/quit` to stop. The gateway reports when it is listening, carrying a
session or stopped. It uses the operator account for channel changes and
renews its own credential in its last month.

## Make a test call

Use a second station with a different account at this office. Tune its
running ARDOP host to the same dial and match the bandwidth. Send a short
message to that second account for a round trip through the office.

```sh
hfmodem rp mail new --to k1abc@club.example --subject 'Gateway check'
hfmodem rp mail W2XYZ --mode ardop --host 127.0.0.1 --execute
hfmodem rp mail W2XYZ --mode ardop --host 127.0.0.1 --execute
hfmodem rp mail inbox
```

The first call should confirm submission. The second should collect one
copy. Call again to check that the message has left the waiting list.
Use `--auto 0` to list only and `--want ID` to collect a particular message.
A broken transfer resumes on the next call. Forms travel with their field
values. Clients that support radio applications and held file requests can
apply through this gateway and request attachments for a later call.

## Check the queue

Run `hfmodem rp gateway status` for expiry, pending reports, refusals,
copies and partial uploads. A refusal gives exit status 1. The gateway
keeps refused and unreported records for 30 days from the call.

The gateway keeps its registration in `radiopost/gateway.db`. Copies,
pending reports and forwarding receipts live in `mailroom/room.db`.
A [board sharing the mailbox](radiopost-post-office.md#share-a-mailbox)
can offer a stored body until the copy expires or the office withdraws it.
Without the body, the gateway can only list the message offline.
A board read at a remote gateway cannot sign a pickup for the home office.

Check with the office operator before removing or replacing a registration.
Stop the listener and other mail clients and back up the station data
directory privately. Include the office directory if you run the office here.

For offline pickup, set this call in the account's `usual_gateways` at the
office before mail arrives. If the office is busy or goes offline, even
during a call, the gateway uses its stored copies and the last verified
keys and revocations. A new revocation may be unknown until the
next update. Only unexpired copies can be collected. Callers keep queued
outgoing mail until an online gateway confirms it. Reports and pickups
go to the office when the connection returns.

Allow 64 KiB per message on the air and 256 KiB expanded. Each account
can have up to 512 copies. The upload queue allows 256 pending records
and 4 MiB per account. Empty and refused records use none of that space.
The gateway keeps partial uploads for a week.

Each call allows up to 2 MiB of downloads. After an hour the gateway
finishes the frame in progress and disconnects. Call again to resume.

[Forward RadioPost mail by radio](radiopost-forwarding.md) explains
how to agree on partners, check receipts and manage both queues.
