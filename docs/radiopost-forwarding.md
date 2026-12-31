<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# Forward RadioPost mail by radio

A [gateway](radiopost-gateway.md) can pass mail to stations it hears,
call a listed partner or link two [post offices](radiopost-post-office.md).
**A carrier can read, delay or drop mail.** The sender signs the message
ID. The destination office signs for the addresses it accepts or refuses.

## Carry mail without a partner list

1. Register your gateway with its own office. Choose a home USB dial
   and at least one modem to answer there. Set `transmit = true` in
   `[station]`. Keep your own control and regulatory settings.
2. Edit `partners.toml` beside `radiopost/gateway.db`. Put the switches
   before any tables. Set `carry = true` to take mail for other offices
   or `use_carriers = true` to send your office's waiting mail through
   stations you hear. You can do both. Each defaults to false.
3. Set `automatic = true` to let the gateway start calls. Leave it false
   to announce and answer only.
4. Run `hfmodem rp gateway run --band 40 --dial 7101000 --modes aether --dry-run`
   with your band, dial and modes. Check the [carrier beacon dials](mailgate.md#carrier-beacons)
   in the preview. The gateway listens on all of them and announces
   on the CHAT calling frequency where the signal fits.
5. Remove `--dry-run` to start. Restart after changing the file.

### How mail moves

The gateway offers mail it took while cut off from its office. When
connected, it also fetches mail still waiting at the office after 15
minutes. The gateway that took the original submission handles it.
Listed partners keep their windows and take precedence when due.

The gateway tries a destination gateway first, then an Internet carrier,
then a carrier nearer the office. It uses reports heard in the last
45 minutes, during the other station's home minutes. It waits 10 to 120
seconds after a report and checks for a clear channel. A call lasts at
most 20 minutes. Interrupted uploads can resume. A full station, one
already holding the message or one no nearer can decline before upload.

Run `hfmodem rp gateway status` to see your gateway's local scores.
A new carrier starts at 50%. Its general score sets how many copies it
can hold, from one to eight. It starts with four. Higher scores for an
office favour a call. Routes last up to 48 hours. Below 40% for an
office, your gateway stops using and repeating that carrier's route.

A signed receipt credits the carrier on its path. A missing receipt
counts against a carrier only when the message expires after seven days.
Each week halves the weight of earlier results in `weighted_copies`.

The origin keeps the message and sends at most two copies at once,
one for messages over 16 KiB. A copy counts for 24 hours. After six
hours with nobody nearer, the origin can try one carrier even if its
route is missing or its score is low. Each destination gets at most
four handouts in seven days. A carrier passes its copy on once, along
a path of at most five carriers. It can still deliver directly. Unlisted
senders share 4 MiB of storage, with a 64 KiB limit per message.

### How delivery is confirmed

Each carrier checks the content ID, the sender's statement and the
path. It checks the sender's credential when it knows the issuing
office's key. Set up verified office keys for offline use. A gateway
with a resolver can look up keys online. At the destination, enable
`discover = true` with a resolver or configure the issuer's key or
fingerprint. Mail awaiting a key stays out of the mailbox. Keys sent
by strangers confer no trust. A carrier needs no registration at
either end to pass mail by radio. Internet submission uses the office's
usual gateway login.

The destination files each address and ID once, even after pickup.
It returns a signed receipt on a duplicate. Each holder passes receipts
to the previous and next stations on other contacts. A repeat offer
can get a receipt without another upload. Receipts never start a call.
A holder without the destination key passes the receipt along and
keeps the message until it can verify the receipt or the message expires.
It keeps one unverified receipt per station, up to four per message
and destination office. A verified receipt replaces them. Each station
sends up to 8 KiB of office receipts per call.

A verified receipt ends the hold for every address it covers, whichever
path it took. Other addresses stay queued. An unknown address gets a
failure notice. After seven days without confirmation the sender gets
a notice listing the stations that reported taking copies directly
from the office and the UTC times. The message may still arrive.

### Fields on an unlisted call

The caller uses RP-3 role 1. HELLO key 65 (`destinations`) gives one
office domain per offer, in order. HELLO key 66 and WELCOME key 64
(`routes`) carry arrays of `[tag, hops, age class]` using the
[announcement values](mailgate.md#wire-format). Offered distances
come first. The remaining space carries routes learned elsewhere.
RECEIPT key 64 carries signed office receipts. When both stations
set capability 64 to true, each receipt can be a byte string with the
four-byte key ID, the 64-byte signature and the original payload.
The receiver restores the EdDSA header and checks the original signed
text. Other stations get the full text. Key 66 continues a route table
that did not fit in HELLO or WELCOME.

The gateway asks for `carriers=send` or `carriers=receive` on the copies
poll. Both return `offices` and `receipts`. Sending also requests
`claims=1` and gets `outbound` and `active`. A delivery to the office
uses `relayed` with `carried` and `unlisted` true. The gateway reports
`handouts` (domain, ID, peer and time) and the `receipt` for each result
to `copies/relayed`.

## Link two offices

Keep a local connection from each gateway to its own office.
Start with the two stations answering their own users. Check the clocks.
Agree on the exact calls, including SSIDs, the office domains, a USB dial,
a modem, a width and times in UTC. Use separate windows for the two
directions so the gateways don't call at once. Check the public keys
or fingerprints with the other operator over an independent channel.
Never exchange account files, private keys or login credentials.

Suppose W2XYZ at club.example calls K3ABC at hill.example. Register
both gateways. At each office run `hfmodem rp office status DIR` and give
the other operator the listed fingerprints. In the club office's
`network.toml`, add the hill office's actual fingerprint and the time
K3ABC listens. Replace all example frequencies, calls and names.

```toml
[peers."hill.example"]
fingerprints = ["0123456789abcdef"]

[[links]]
domain = "hill.example"
gateway = "W2XYZ"
partner = "K3ABC"
dial_hz = 7101000
every_s = 3600
at_s = 900
length_s = 600
```

At Hill, reverse the calls and domains, use Club's fingerprint and put in
W2XYZ's listening time. Restart both offices. Each passes the link to
its gateway. A new office key has to match a fingerprint or a key the
office already knows. Check both status displays after a key change.

Beside `radiopost/gateway.db` at Club, create `partners.toml`.

```toml
automatic = false

[partners.K3ABC]
domain = "hill.example"

[partners.K3ABC.window]
dials = [7101000]
mode = "aether"
width = 500
every_s = 3600
at_s = 900
length_s = 600

[[listen]]
dials = [7101000]
mode = "aether"
width = 500
every_s = 3600
at_s = 2700
length_s = 600
```

At Hill, list W2XYZ and club.example. Swap the two `at_s` values. Omit a
partner's `window` to answer only. Times are seconds from each multiple
of `every_s` since the Unix epoch. Here Club calls at 15 through 24 minutes
past each hour and listens at 45 through 54. Each `[[listen]]` publishes
a window when the gateway advertises the matching dial, modem and width.
Keep the listener there during those minutes. Publication does not tune it.

For scheduled operation set `control = "automatic"` and `transmit = true`
in the station file's `[station]`. Check the declared profile, licence,
power clamp, ID, country and enabled modes. With automatic control and
`part97`, the whole signal must fit the automatic segments. An explicit
gateway country must agree with that profile. With `unregulated`, the
forwarding table places no country restriction on the gateway.
Start with the plan. Check each station's local rules before transmitting.

```sh
hfmodem rp gateway status
hfmodem rp gateway run --band 40 --dial 7101000 --modes aether --dry-run
```

Restart the gateway after editing the file. Set `automatic = true` only
when ready to originate calls. Run the same command without `--dry-run`
to answer. Check the active modes and the office's listing. For the
first attended test, leave one end answering only. Use a short radio
message to one account at the far office. Keep each local office reachable
and leave the Internet route down. Allow 15 minutes for placement and
wait for the next window. Check the ID at both ends and one delivery in
the far mailbox. Bring the Internet route back and check again.

An office link carries RadioPost mail with a sender's proof.
[E-mail recipients](radiopost-post-office.md#connect-a-mail-server)
wait for SMTP. The dial and time must agree with the office link. Each contact
can pass mail in both directions. Both gateways tell their offices what
the partner took. The office tries its configured Internet routes as
well. With hfmodem at both ends it reserves each recipient for one
transfer at a time. A disconnect releases unconfirmed transfers. A crash
or a lost office connection can leave a reservation for up to an hour.
A message can arrive again after a lost receipt. The content ID keeps
the second copy out of the mailbox.

## Help a gateway cut off from its office

List each other as partners and set `forward = true` in each partner
table. This lets a partner take responsibility for reports, including
pickups, and pass them on. Use this only between trusted operators.
For an office other than the local one, add its public keys. Run
`hfmodem rp office dns DIR` there and copy each current key's `p=` value
without the prefix. The gateway that can reach the office also needs
its API address.

```toml
[offices."club.example"]
public = ["REPLACE_WITH_VERIFIED_PUBLIC_KEY"]
api = "https://po.club.example/rp/v1"
```

Without `api`, the gateway trusts the pinned keys and receives no
revocation updates from that office. To stop contacts with a partner,
remove its entry from `partners.toml` and restart the gateway.

Have the office trust the partner's issuing office. For return mail,
set the users' usual gateway and a [route](radiopost-post-office.md#work-with-other-offices)
from it through the partner. When the usual gateway stops polling, the
office places copies at the partner for collection. The collecting
gateway checks the office signature, address, content ID, destination
call and expiry. A cut-off gateway can also hand mail to its own usual
users and expand cached local lists. It reports the pickups later.

A gateway that last heard a partner was offline tries to save outward
mail for an online partner due within an hour. It still calls to collect
mail. A station can pass a record on only along a path with no repeated
call and at most eight gateways. Keep the evidence for 30 days.

## Use a carrier between offices

RP-7 office links go one hop. Longer routes use an hfmodem extension
at every hop. Keep the two end offices linked to each other. Give the
middle station its own gateway registration. It needs no account at
either end office. For example, to carry Club mail through N4XYZ to Hill,
add this at Club, with a window agreed with N4XYZ.

```toml
[partners.N4XYZ]
domain = "valley.example"
carry = ["hill.example"]
```

At Valley list both W2XYZ and K3ABC, each with its own domain and
`carry = ["hill.example"]`. Give K3ABC a calling window at Valley.
At Hill list N4XYZ with the same `carry` destination. Pin the other
two offices' public keys at each gateway with `[offices."DOMAIN"]`
as above. Leave out `api` for a key alone. Set up the reverse direction
separately if needed. Leave `forward` off for an untrusted carrier.

The original signed offer covers the message ID.
Changing the message breaks that check. A carrier that still holds the
message declines a second upload. The origin keeps it queued. When the
previous station offers the ID again, the carrier can return the
destination office's signed receipt. After 15 minutes without that
receipt the gateway prefers another listed route. With no alternative
it tries the same station again.

The receipt names the addresses the office accepted and any it found
unknown. Acceptance does not show whether anyone read the message.
The sender gets a delivery failure notice for each unknown address.
Addresses missing from the receipt stay queued. A carrier's word alone
cannot end delivery. Ordinary RP-7 handoffs rely on the partner's
receipt. Two hfmodem gateways also pass signed refusals on a direct link.

## Choose a channel and manage the queues

Fixed calls need no ALE. List up to 32 dials in a partner window. For
[ALE](ale-mail.md), set `ale = true` in that partner's table and run
with `--ale`. Enable RP, include the working dial and mode, and overlap
the scan minutes with the partner's window. ALE reports help choose
among listed carriers. They cannot add a partner, a mode or a channel.
Keep fixed windows outside scan minutes. A caller or active contact
takes precedence. A busy channel costs a try. The gateway tries at most
three times a window, at least a minute apart, then waits longer after
successive failed rounds.

```sh
hfmodem rp gateway status
hfmodem rp gateway hold ID
hfmodem rp gateway retry ID
hfmodem rp gateway drop ID
hfmodem rp office status DIR
hfmodem rp office hold DIR ID
hfmodem rp office retry DIR ID
hfmodem rp office drop DIR ID
```

Gateway status shows office reachability, the last call result, the
next try, link windows,
queued paths, overdue receipts and recent handoffs. With either switch
on it also shows neighbours, routes, who took copies, their age and
receipts waiting for a contact. Times are Unix
seconds. Use the full record ID for a session report and the message ID
for a transfer. Office status shows each outgoing recipient, its network and its path.
The gateway saves the transfer and its place in the office queue together.
A repeated page reuses the stored message and preserves a hold or receipt.
After a temporary refusal the gateway waits 15 minutes to offer that
record again. Other records can go ahead. An office action applies to
all waiting recipients of that message.
Hold pauses work. Retry makes it eligible again. Drop discards the
local queued work. None recalls a copy already on its way. To stop
an office placement, act at the office as well.

The gateway stages up to 4 MiB or 512 transfers per destination from its
office. The rest wait at the office for space. Each transfer counts at full
size even when several share a body. Each partner has a separate
allowance of 4 MiB or 512 transfers for mail it asks the gateway to carry,
and 4 MiB or 256 reports. Allow up to an hour per listed call. Carried mail and
office deliveries expire after seven days. Offline reports and hop
evidence last 30 days. A station offline may still use old revocation
information. Revoke a compromised credential at its issuing office.
