<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# Run a RadioPost post office

Give a club its own RadioPost addresses. [Gateways](radiopost-gateway.md)
exchange mail with the office over HTTPS. To carry mail between networks,
configure the [station mailroom](CONFIG.md#carry-mail-between-networks).

## Set up the office

1. Install `hfmodem[operator]`. Choose a domain, a public HTTPS URL and the
   licensee who will operate the office. Use a new directory on private storage.
   Choose the station data directory before setup. The office remembers the
   location of `mailroom/room.db` there. Use one office per station directory.
2. Replace the example domain and callsign and run

   ```sh
   hfmodem rp office setup ~/club club.example W2XYZ --api https://po.club.example/rp/v1
   ```

3. Publish the two TXT records it prints at your DNS provider. Without
   `--api` the public URL is `https://club.example/rp/v1`. Keep that URL
   exact. Clients sign it.
4. Stop the office, gateway, board and other mail clients. Back up the office
   and station data directories together. Keep the office directory at mode
   700 and the databases and signing keys at 600. Restore both directories
   together at their original paths.

## Share a mailbox

The office keeps accounts, credentials, revocations and forwarding agreements
in `office.sqlite`. The station mailroom holds the messages and pickup records.
After an interruption the office applies outstanding mailbox numbers and
accept-list changes when it next opens a transaction.

A gateway and board on the same station use that mailroom. To give an account
holder board access, run `hfmodem mail box add rp:club.example/K1ABC` and
give the holder the setup secret privately. A completed board read counts as
pickup for that mailbox. An interrupted read leaves the message waiting.

## Run it

Run `hfmodem rp office run ~/club` behind an HTTPS reverse proxy. Pass
`/rp/v1/` and the Authorization header through to `127.0.0.1:8787`.
Disable request logging of credentials and application IDs. Allow a copy
poll to wait 60 seconds. For direct HTTPS add
`--bind 0.0.0.0 --port 8443 --cert chain.pem --key server.key`.
Plain HTTP is confined to loopback.

### Limit traffic at the proxy

Use a dedicated Apache 2.4 instance with the worker MPM and the proxy,
proxy_http, rewrite, headers and reqtimeout modules. In the main configuration
limit active connections to 32 and turn off keep-alive.

```apache
ThreadsPerChild 16
MaxRequestWorkers 32
KeepAlive Off
```

Save this Python 3 rate limiter as `/etc/apache2/rp-rate`. Make it executable by
Apache and writable only by the administrator. It allows 20 requests per
second across the office, with a burst of 40.

```python
#!/usr/bin/env python3
import sys
import time

credit = 40
last = time.monotonic()
for line in sys.stdin:
    now = time.monotonic()
    credit = min(40, credit + (now - last) * 20)
    last = now
    allowed = credit >= 1
    if allowed:
        credit -= 1
    print("ok" if allowed else "busy", flush=True)
```

Put this inside the HTTPS virtual host. It limits uploads to 20 MiB and
allows 75 seconds for the office to answer. Check the configuration with
`apachectl -t` before reloading Apache.

```apache
ProxyRequests Off
RequestReadTimeout header=10-20,MinRate=500 body=10-30,MinRate=1024
RewriteEngine On
RewriteMap rp_rate "prg:/etc/apache2/rp-rate"
RewriteCond ${rp_rate:office|busy} =busy
RewriteRule ^/rp/v1/ - [R=429,L]
Header always set Retry-After "60" "expr=%{REQUEST_STATUS} in {'413', '429'}"
<Location "/rp/v1/">
    LimitRequestBody 20971520
</Location>
ProxyPass "/rp/v1/" "http://127.0.0.1:8787/rp/v1/" timeout=75
```

## Give out accounts

Ask each licensee to [apply](console-radiopost.md) with `--office` set to
your public URL. Check the person's right to use the callsign before
approving. A signature proves possession of a device key only.

```sh
hfmodem rp office applications ~/club
hfmodem rp office approve ~/club APPLICATION_ID
hfmodem rp office accounts ~/club
hfmodem rp office status ~/club
```

Use `decline ~/club APPLICATION_ID "reason"` to refuse, or `postcard ~/club APPLICATION_ID`
to issue a 30-day code to send by post. Use
`code ~/club k1abc@club.example K1ABC --name "Alex"` for a seven-day code. Give it
privately to the licensee. An operator's own call requires `--operates`.
Every client credential with that call can administer the office.
Use `revoke ~/club SERIAL` with a serial from `accounts` to revoke all credentials
on that device.

Create mailing lists through a client that uses the RadioPost API.
There is no list command yet.

A gateway normally uses its operator's base callsign. The office operator
can register a different call. A call listed by another approved office
is reserved even for the office operator.

## Rotate the signing key

Run `rotate ~/club` more than six hours before the two-year signing key
expires. Publish the records it prints at once. The old key signs the
announcement and stays in use until the UTC time shown. The six hours
give online gateways and offices one refresh interval (RP-1 §§7.3 and 7.5).
Keep the old key in DNS until all credentials it signed expire.

For a compromised key, use `rotate ~/club --revoke KID`. The switch is
immediate. Update DNS promptly. Use `dns ~/club` to show the records again.

## Connect a mail server

Add `--smtp 2525` to `run` to send through a trusted SMTP relay on
`127.0.0.1:2525` and accept local LMTP on two private sockets in the office
directory. Use `lmtp.sock` for incoming mail and `submit.sock` only for
signed-in submissions. Use your relay's port. Configure MX, reverse DNS, SPF, DKIM
signing and DMARC on that server. Keep its ordinary mailboxes and aliases
in step with the accounts and lists you create in RadioPost.

In `hfmodem mail new`, use `rp:club.example/K1ABC` for RadioPost and
`k1abc@club.example` for e-mail. With `rp` selected in `[mail] email_via`,
hfmodem marks the e-mail recipients in the message before signing. An
hfmodem office sends those copies by SMTP without the RadioPost attachment,
even for a domain it serves or trusts. Other implementations may ignore
the recipient marking.

Have the server pass incoming mail to LMTP during the SMTP transaction.
Propagate refusals to the sender before accepting mail. Keep ordinary
delivery to the account as well. Suppress delivery to a list alias after
RadioPost takes it. Exclude the office's own SMTP submissions from this
path to avoid loops.

Strip every incoming `X-RP-DMARC`, `X-RP-DKIM` and `X-RP-Login` header
before adding the server's own. This is essential. Anyone who can supply
these headers can impersonate a signed-in account. For Internet mail set
`X-RP-DMARC` to `pass`, `none` or `fail` and `X-RP-DKIM` to the space-separated
domains that passed, empty if none. For signed-in submissions set
`X-RP-Login` to the authenticated address instead. Keep the socket private.
The server can report a read with `RPREAD address <message-id>` on that
socket for accounts with `radio_skips_read` enabled. To check whether the
office has recorded a pickup, send `RPPICKED address <message-id>`. The
reply is 250 for picked up, 550 otherwise.

## Work with other offices

Put only offices you trust in `~/club/network.toml`. Their gateways can
carry sessions and their authenticated mail passes the accept list.
Choose an HTTPS DNS resolver that answers JSON TXT queries. Restart after
editing the file. Removing the file removes the peer configuration.

```toml
resolver = "https://resolver.example/dns-query"
holder = "hill.example"
homes = ["hill.example"]
room_mb = 500

[peers."hill.example"]

[[routes]]
users_at = ["W2XYZ-1"]
via = "K1ABC-2"
```

Leave out `holder` unless another office will keep sealed copies for your
accounts. Each account opts in separately. Set `homes` and `room_mb` only
to hold mail for others. Each account takes one 50 MB slot for seven days.
The holder asks every 55 minutes. Removing a home deletes its copies.
An operator can restrict gateway logins to local registrations with
`listed = true` at the top of the file.

To look for other offices, set `discover = true` at the top. This sends
domains found in mail, credentials and peer lists to the resolver. The
`status` command lists offices seen in DNS. To trust one, add it to
`peers`. To exclude one, add its domain to `blocked = ["spam.example"]`
at the top and remove any links or storage arrangements with it.
Check `status` for rejected keys. It exits with status 1 for stopped peers.
`last_good_pass` gives the last successful network pass in Unix seconds.
It is null until the first success. Check the log if it stops advancing.

A permanent refusal puts a “Not delivered” message in the sender's mailbox.
The office retries temporary HTTPS failures after five minutes, doubling
the wait up to six hours. Queued deliveries to peers and SMTP deliveries
expire after seven days. If an SMTP reply is lost, the office sends the
e-mail again with the same Message-ID, and `hfmodem rp office status ~/club`
shows it as `unconfirmed` until then. To stop it, use
[drop](radiopost-forwarding.md), which affects all pending recipients of
the ID.

A route sends unacknowledged copies through `via` after 15 minutes without
a poll from a gateway in `users_at`. For a radio link between offices,
use the operator API or add a `[[links]]` table with `domain`, `gateway`,
`partner`, `dial_hz`, `every_s`, `at_s` and `length_s` from the partner's
schedule. Register the local gateway first. Remove a link through the API
and remove its table. For an offline peer put `fingerprints` in its
`[peers."hill.example"]` table as an array of 16-digit hex fingerprints
checked independently. DNS takes over when the keys agree. A mismatch
stops trust until you remove and reconfigure that peer.

See [Forward RadioPost mail by radio](radiopost-forwarding.md) to agree on
windows, exchange fingerprints, check a path or hold, retry or drop mail.

## Limits

Monitor free disk space. The office keeps filed mail until you remove it.
Picking it up does not delete it. There is no automatic mailbox cleanup.

The listener handles 32 connections at once and allows 30 seconds for
headers and uploads. The usual body limit is 64 KiB. Authenticated mail
batches, forms and signed handoffs from approved offices can be larger.
Credentials can use up to 4 KiB and device grants up to 8 KiB. The office
holds up to 4,096 unexpired login challenges and three pending applications
per device key, with 1,000 applications in all. After a 429 response,
wait for the number of seconds in `Retry-After` before trying again.

Each radio message can use 64 KiB on the air and expand to 256 KiB. A batch
can contain up to 1,000 messages and expand to 10 MiB.

One domain per office. Without the SMTP relay, signed gateway mail for
known offices goes by HTTPS. Other outgoing email waits in SQLite.
The server must supply the authentication fields. The adapter
does not update the mail server's read flags or Sent folder. Photos keep
their original encoding. Use a RadioPost gateway for radio sessions.
The office does not run a modem. Mail on the air is public.
