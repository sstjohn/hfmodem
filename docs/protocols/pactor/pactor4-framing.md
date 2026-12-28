<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# PACTOR-4 packet framing

The net packet is the source-coded data field, one status byte, then little-endian
CRC-16/X-25. Channel coding operates on the **whitened complete packet**; the
channel-code flush/tail is outside that byte transform. `shrike/p4frame.py`
implements this boundary without interpreting headers or advancing ARQ.

## Sources and coverage

- [PACTOR-4 protocol description](https://www.scs-pactor.com/assets/downloads/PACTOR-4%20Protocol.pdf),
  sections 5 and 11: field order, status layout, chirp dimensions and CRC.
- Packet whitening: state resets to `0x00B770CD` per packet,
  eight right-shift Galois steps per byte, feedback `0x48000000`, low-byte
  mask before advancing.
- Normal-short and normal-long recorded coverage: 43- and 206-byte fields, two
  CRC-valid frames of each, from N9VC and VE3KPG.
- Four recorded 25-byte chirp fields from VE3KPG in `tests/shrike/test_p4chirp.py`:
  the fixed normal-mode transform also yields standard X-25 CRCs on all four, with
  the same seed, packet boundary, bit order and CRC convention.

## Chirp correction

The old chirp renderer appended `X25(data + status) XOR 0x53E1` while leaving
data and status unwhitened. The constant is exactly the affine CRC effect of
the 25-byte whitening mask:

```
cd70b7506acf508d436b7dfe1563d9a0bb27616aa6819653c9
```

For any 23-byte input, append ordinary X-25 and whiten all 25 bytes: checking
the still-whitened bytes gives the old `0x53E1` discrepancy. Thus the discrepancy
does not require an alternative CRC initialization. The old renderer created
a codeword that could pass the receiver's CRC after dewhitening, but its data
and status would differ from the intended values. CRC agreement alone could
not detect that transmitter error.

The four recorded status bytes `f5 f6 f7 f5` were still whitened. They become
`63 60 61 63`: transparent source mode, SPUG protocol status, counters 3/0/1/3.
The corrected renderer appends ordinary X-25 and whitens the entire net field.
The historical constant remains available for analysis, never for encoding.
Tests independently check the uncomplemented X-25 residue `0xf0b8`, exact
re-encoding of all four recorded fields and single-bit error rejection.

This establishes a consistent chirp framing rule against the retained recording.
Other stations and successful setup exchanges remain necessary interoperability
evidence. Existing empty-field fill remains an explicitly inherited assumption.

## Status handling

The layout is `E / S1 S0 / M2 M1 M0 / C1 C0`. Bits 5–6 are one enumeration:
0 normal, 1 CLOSE (0x20), 2 CHANGEOVER (0x40), 3 speed-up (0xe2/0xe3).
The close and changeover names follow CRC-valid N9VC session bodies (0926);
these are an enumeration, not P3 independent control bits.
`Status` represents the enumeration explicitly. An extended-status bit is
reported but does not authorize stripping an unknown prefix. A CRC-valid
`Frame.data` is a source-coded field, not automatically mail or application data.
The host recognizes the three-byte prefix `01 01 01` on normal, changeover
and speed-up packets with E set. The prefix precedes the source-coded bits.
The raw field and status together identify a repeat, including the prefix.

Bits 2–4 select transparent bytes (0), Huffman (1/2), German PMC (4/5)
or English PMC (6/7). The second mode of each pair swaps ASCII case. Each
body, normal, long or chirp packet starts at the base tree. Read the bits
low bit first through the last byte, dropping decoded IDLE symbols (0x1e).
The final IDLE code can be partial. A literal 0x1e byte in the compressed
field can contain text. The transmitter uses mode 0.

The NC3Z robust-call fixture has four packets on one 1.25-second raster.
The body (0x10) carries `7 <AWQ>~#`. The two following packets (0x11, 0x92)
carry only IDLE after any prefix. The last (0x13) carries `6 <VW>~#`.
The numbers count bytes after the space through `~#` in each chat record.

The production receiver, turn machine and host implement entry,
robust controls, connected ARQ and host delivery.
See [P4 operation](../../pactor4-mail-experiment.md).

## Located normal-short reception

`p4short.decode_body` joins training-based channel estimation, finite equalization,
the measured component/symbol permutations, turbo decoding and this framing
boundary for normal-short BPSK (shared by SL5 and SL6). It requires 28800-Hz
baseband, a supplied first-training impulse coordinate and frequency offset.
It returns a frame only if exactly one of the two polarity interpretations
passes CRC; it does not classify headers or deliver source-coded data as mail.

Two recorded packets from N9VC decode to CRCs `ca1a` and `a6c2`. The receiver
erases the last eight bits of each parity field.

## Normal-short transmission

`p4shorttx.short_packet` renders 43 net bytes. The systematic field has five
padding bits and three C1 termination bits from zero initial states. Recorded
frames pass byte-exact round trips. The header array covers the retained variant;
its full meaning remains unspecified.

## Normal-long reception and transmission

`p4longtx` transmits SL5–10; `p4long` decodes the 206-byte BPSK form and
`p4longrates` decodes SL6–10, all with 4968 body symbols. SL6–10 use generated
C2 permutations and 160-chip transition-root headers 14, 15, 16, 11, 7; a
repeat/override uses root 10. `p4half` separately encodes and decodes the
unpublished 308-input, 310-net-byte BPSK 1/2 form with root 13. That codec has
no speed-level number and is unreachable from the state machine. The live receiver uses bounded
per-packet decoding. Header interpretation remains partial. Packet CRC,
source decoding, host delivery and peer acceptance are separate checks.

### Level-3 field sizes across all ten speed levels

Implemented net sizes include status and two CRC bytes. The data-field capacity
is net minus three; source coding and application overhead reduce user payload.
Short and long forms have different sizes even at the same speed level.

| Form / level | Net bytes | Data-field bytes |
|---|---|---|
| Chirp SL1 | 25 | 22 |
| Robust LONG SL2 SF16 | 43 | 40 |
| Robust LONG SL3 SF16 | 72 | 69 |
| Robust LONG SL4 SF8 | 144 | 141 |
| Normal SHORT SL5/6 BPSK | 43 | 40 |
| Normal SHORT SL7 QPSK | 87 | 84 |
| Normal SHORT SL8 8-PSK | 131 | 128 |
| Normal SHORT SL9/10 16-QAM | 175 | 172 |
| Normal LONG SL5 BPSK | 206 | 203 |
| Normal LONG SL6 | 517 | 514 |
| Normal LONG SL7 | 1034 | 1031 |
| Normal LONG SL8 | 1552 | 1549 |
| Normal LONG SL9 | 2069 | 2066 |
| Normal LONG SL10 | 2587 | 2584 |

The live receiver dispatches normal LONG SL5–10 with bounded decoding. Synthetic
audio tests cover these paths. Recorded chirp, robust and normal packets provide
form-specific checks; shared header assumptions do not establish on-air
acceptance at every level. Robust LONG TX supports SL2/3 SF16 and SL4 SF8. The
mail preset selects SL3.

## Robust-mode transmission

`p4robusttx` renders robust SHORT values. The SF16 form has 20 header
symbols, one phase reference and 64 datablock symbols at 1800 chips/s.
The six-bit value uses a 64-bit Walsh block. `p4robustlongtx` renders
SL2/3 SF16 and SL4 SF8 data. `p4waveforms` supplies the timed waveform adapter.
These are implemented transmit paths; delivered P4 mail has gone out as chirp
packets and as longs at SL2, SL3 and SL4.

### The datablock is a [64,6,32] Walsh code

In transmission order, the datablock is `p4robusttx.BLOCK_MASK` XOR a row of
the 64-point Sylvester Hadamard matrix. It carries six bits. Two different
values differ in 32 positions. Values select control behavior, not arbitrary
user data or a callsign field.

### Two headers, alternating

`p4robusttx.HEADER_DIBITS` holds A and B. A new value uses A; repeats can use B.
Not every header meaning is specified.

## Experimental changeover and turn handling

`p4breakintx` renders a 27-symbol Y27 head followed immediately by the
31-byte changeover field. `p4breakin` reads that field at 432 chips from the
head, returning bytes only after a unique CRC pass. The recorded KB5LZK and
VE3KPG greetings, and N9VC's SID, idle-changeover and close packets, are
regression fixtures. Carrier refinement uses the five known trainings within
±3 Hz; the returned likelihoods use decoder order.

`P4Receiver` owns the per-session emission registry. A provisional head can be
confirmed, contradicted or expired; a later complete envelope can extend a
word record once, and a decoded body enriches the same physical emission.
Its sample clock expects a packet 0.330 seconds after our answer word, or an
answer 0.923/3.403 seconds after our short/long packet. Normal packets are
identified by their training lattice without claiming payload bytes.

`P4Turn` keeps proposals separate from transmissions. Only an admitted key
spends a transmit attempt, and only a full accepted answer commits outgoing
bytes. Each received data copy must pass CRC and source-stream acceptance
before its own ACK deadline. Late bytes may be delivered, but cannot authorize
an ACK to another copy. Transparent escaping and supervisor state survive
packet boundaries. A reserved coding (3) or an unfinished run draws the
unread-packet answer. The receiver records the status and keeps the pending
source bytes and application session for the next copy.

The optional `--p4-link` driver starts after the robust entry shorts.
`--p4-data none|body|chirp|long` selects the data form and its ladder.
Body and none use no ladder; chirp uses v13/v49/v53. Long uses v49 at SL2,
v13/v60 at SL3 (default), or v8/v59 at SL4, selected by `--p4-long-level`.
`--p4-ladder-values V[,V...]` overrides those values. A rung is taken by any
word different from the last one heard, and U27 takes every rung that announces
a long. A changed U27 also takes a chirp or long whose status has neither more
bytes nor an offer of the turn; a repeated U27 does not.

The sender prepares the first chirp or long while it waits for U27. That word
starts the 3.75-second cycle even if the sender misses its first slot. The
sender listens for the repeated word and retries one long cycle later.

After the initial body c0, LONG counters continue at c1. `--p4-spug queued`
sets S=11 while more bytes remain (`off` is the alternative); the final LONG uses
S=10 and its accepted answer hands the turn to the peer. Later host output waits
for another turn. LONG retries retain the field, status, counter and level and use
the shared RQ header. A repeated word or silence calls for the same LONG again,
up to 30 copies. A Z27 to a repeat steps its bytes down to the next form, as far
as the chirp. `--p4-iss-u27 repeat|ack` defaults to repeat.

The last keyed long sets the timing for retries. If U27 was the last word
heard and three copies of a nonfinal long or chirp draw silence, the stock
link listens for one long cycle. A repeated U27 sets the timing for the
next copy without acknowledging any bytes. An offer or fill repeats every
3.75 seconds. A receiver that cannot read the next chirp repeats its
previous word in the answer slot.

After an unanswered long or chirp, the sender checks for a short reply to
the close body. If U27 opened the long cycle and no short reply arrives,
the sender waits for U27 in the long answer slot. The close repeats every
3.75 seconds while U27 continues there. Otherwise it repeats every 1.25
seconds. If X27 accepts the close, v37 follows the body by 1.25 seconds.

`--p4-hold-cycles` defaults to 6 (16 with the console's `--p4-mail`);
`--p4-link-timeout` is unset, so only loss of the peer ends the link.
The mail client supplies outbound payloads through `--mail-send`.
The normal radio admission and late-key checks remain authoritative.

These are experimental link policies. Recorded decoding and simulated-peer
traces establish offline behavior; device-loopback timing and the staged
gateway experiments are required before an interoperability claim. The link
driver always enables the placed chirp receiver.

### Higher LONG ladder (December 15, 2026)

`--p4-speed-ladder` / `--no-p4-speed-ladder` defaults on in both the console
and modem parsers. Once at SL5, an accepted T27 advances exactly one published
level through SL10 only when that level's C2 permutation is available. Released
wheels carry all five; a source install without them stops at SL5 until
[they are generated](pactor4-c2-derivation.md#fast-runtime-representation). Turning it off keeps SL5. The existing `--p4-normal-long`
option still controls entry from SL4 or a normal short to SL5. An unchanged
T27 retains the existing repeat semantics: it does not commit bytes or climb.
Rejected/missing answers retain unacknowledged bytes; stepping down uses the
preceding published level. The shared override header does not itself prove an
acknowledgement. SCS gateways have asked for these steps and taken longs up to SL8;
SL9 and SL10 are tested on synthetic audio.

H03 at sample 2,028,703 of the named
48-kHz recording decodes as SL6: 514 idle bytes (`1e`), status `40`, X-25
`ef36`. It supports the SL6 body and override header, not profile root 14.
The regression derives placement and carrier from training. Synthetic checks
cover all six codecs at high and low symbol SNR, full audio round trips, exact
field lengths and bits, generated bijections and every specified proposal count.
On-air evidence does not yet cover SL9, SL10, the unpublished profile, or the
separate 140-active-chip header family.
