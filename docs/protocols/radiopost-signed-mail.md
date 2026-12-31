<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# Personal signatures on RadioPost mail

This extension lets two people who have exchanged public keys authenticate
mail across relays. It is outside RP-2. RP-2 §2 reserves key 0 without
assigning it. This extension uses that key and proposes its assignment for
personal signatures. It sorts ahead of key 1, so the signature arrives first.

## Keys

Use a personal Ed25519 key separate from the RP-1 device and post office keys.
Write its 32 public bytes as unpadded base64url (RFC 4648 §5) prefixed with
`rp1-`, all on one line. Require that exact spelling. The fingerprint is the
first 12 bytes of SHA-256 of the raw public key, in six space-separated groups
of four lowercase hex digits. Its first four groups match the RP-1 §7.6 format.

Keep each public key with the address checked through a trusted channel and
the date it was added. Compare addresses by folding only ASCII capitals
(RP-0 §6.2). Several keys may belong to one address.

## Signing

Finish the RP-2 message without key 0. Let `M` be the deterministic CBOR
encoding of that entire map, including unknown keys. Sign the following bytes
with pure Ed25519. The context is ASCII and `00` denotes one zero byte.

```text
"RadioPost-mail-v1" || 00 || M
```

Insert unsigned integer key 0 with a single 97-byte CBOR byte string.
Concatenate version byte `01`, the full public key (32 bytes) and the
signature (64 bytes). Compute the RP-2 content ID and air form from the
resulting map. The entry adds 100 bytes before compression, plus any growth
in the map length header.

## Reading

Check the complete RP-2 encoding and content ID. Require the local address
in To or Cc and file each ID once. The signed date records when the sender
wrote the message. It cannot establish when a carrier first received it.

Remove only key 0 from a copy and encode the remaining map again without
normalising any field. Check the type, length and version. Require strict
Ed25519 verification under RFC 8032 §5.1.7 with the enclosed key. Reject
the signature if its little-endian scalar S is greater than or equal to the
group order L. Report any failure as a mismatch.

Use the full key as its identifier. Confirm the sender only for a verified
signature whose key was added for that From address. Otherwise show the
unrecognised fingerprint or warn that the key belongs to another address.
Warn on an absent signature when the address has a key. Never learn trust
from a message or a credential.

## Test vector

The message uses CBOR diagnostic notation. The seed, signed encoding and
12-byte content ID are hexadecimal.

```text
seed = 000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f
message = {1: 1, 2: "a@b", 3: ["c@d"], 5: 1, 6: "", 7: "OK"}
signed =
a70058610103a107bff3ce10be1d70dd18e74bc09967e4d6309ba50d5f1ddc86
64125531b8989172a356e25b3cf9fc54019135042a854f4058b85a849eb8de4a
b86c27b9a5e58e832eb97b8fe5b589dabb987bb4a8d8bddbed78aa0c179bc107
f56f9aca02010102636140620381636340640501066007624f4b
content_id = e9eca1a510ce8ee86d21033c
```
