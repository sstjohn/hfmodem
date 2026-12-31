<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# Open Reticulum contacts

A Reticulum link is always encrypted. In an open contact, one station
transmits the key that deciphers the link, so anyone who recorded the
packets can read them. The other station needs no change. This page
gives the key packet, how to read a contact with it, and when it is sent.

## The key

A link or a single packet has a 64-byte derived key. Bytes 0 to 31
authenticate packets with HMAC-SHA-256. Bytes 32 to 63 encrypt them with
AES-256-CBC. Only bytes 32 to 63 are transmitted. They let a listener
read packets but not make one that either station accepts. Identity keys,
one-time private keys and the first 32 bytes stay at the station.

## The key packet

The key packet is a plain Reticulum data packet that asks for no reply.
Its destination name is `hfmodem.lxmf.open`.

| Bytes | Value |
|---|---|
| 0 to 1 | `08 00`: plain data, no hops |
| 2 to 17 | Destination hash `06dea8fc8cde98b90b980e883eb3bd1c` |
| 18 | `00`: context |
| 19 on | 1 to 12 entries of 36 bytes |

The destination hash is the first 16 bytes of SHA-256 over the first
10 bytes of SHA-256 of the name.

Each entry is a 4-byte reference followed by the 32 key bytes. The
reference is the start of one of these:

- the link ID, for everything on that link in both directions
- the packet hash, for a single packet
- the SHA-256 of the sealed message without its stamp, for mail left at a
  propagation node

A single packet that is sent again is sealed with a new key. Each key
packet then lists every copy sent so far.

A packet with one entry is 55 bytes. This one opens the link whose ID
starts `cd789254`:

```text
080006dea8fc8cde98b90b980e883eb3bd1c00cd789254daac8c26429e03aa44a99749df3c10423e78c4f7b3becb86f32f5483a916f2f0
```

## Reading a contact

1. Keep the data packets you hear. The key can follow them.
2. When a key packet arrives, find the packets whose link ID, packet hash
   or sealed message matches a reference.
3. Take the token. On a link it is the packet data. In a single packet
   it follows the 32-byte ephemeral public key. In sealed mail it
   follows the 16-byte recipient address and that key.
4. The token is a 16-byte IV, the ciphertext and a 32-byte HMAC. Drop
   the HMAC, decipher with AES-256-CBC and remove the PKCS #7 padding.
   A bad pad means that the key does not fit.
5. Check the LXMF signature against the sender's announce. The key packet
   is not signed and says nothing about who wrote a message.

A resource is enciphered as a whole. Join its parts before step 4. Link
packets with contexts `FA` (keepalive) and `08` (resource proof) are not
enciphered.

## When it is sent

The other station hears of the open contact before any key is sent. Its
announce name ends in this text, which is also the whole content of the
notice, an ordinary signed LXMF message:

```text
Open link. Anyone listening can read both sides.
```

| Contact | Notice | Key |
|---|---|---|
| We call a mailbox | Announce before the call, notice as the first message | After the notice is confirmed, and again at the close |
| A mailbox calls us | Announce with the link proof, notice once the caller has identified | After the notice is confirmed, and at the close |
| We send a single packet | Announce before it | With each copy |
| A single packet arrives | Announce after the proof | After the announce |
| Contact with a propagation node | Announce | After the first exchange, and again at the close |

If the caller never identifies or never confirms, the key is sent only at
the close. A station that receives this notice from its caller sends no
notice of its own.

## What stays sealed

- Mail a node holds for others, on every link that carries it.
- Mail collected from a node, because its writers have not been told.
- Mail carried from another network, except on a direct call to its
  recipient.

A ticket would let any reader send mail past the recipient's stamp check.
Never put one in an open contact.
