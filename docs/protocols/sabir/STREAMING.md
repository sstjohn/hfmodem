<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# Sabir PCM transport

`StreamLinkModem(cfg: ArqConfig, dd: int = 1, session_id_factory=None)` starts
at sample zero and exchanges real mono PCM at 48 kHz. TX blocks are float32
with nominal active RMS 0.125. Call `fsm.on_host_listen`, `fsm.on_host_connect`,
`fsm.on_host_data`, and `fsm.on_host_disconnect` at the desired sample boundary.
Received application bytes accumulate in `delivered`.

```python
from hfmodem.sabir.arq import ArqConfig, StreamLinkModem

a = StreamLinkModem(ArqConfig(callsign="ALICE"))
b = StreamLinkModem(ArqConfig(callsign="BOB"))
b.fsm.on_host_listen(True)
a.fsm.on_host_data(b"hello")
a.fsm.on_host_connect("BOB")

def channel(start_sample, alice_tx, bob_tx):
    return 0.95 * bob_tx, 0.90 * alice_tx

a.exchange(b, 480, channel=channel)
opening = a.observe()
a.exchange(b, 35 * 48_000, channel=channel)
latest = a.observe(burst_offset=len(opening.bursts),
                   control_offset=len(opening.controls),
                   event_offset=len(opening.events))
assert bytes(b.delivered) == b"hello"
```

`exchange(peer, n_samples, *, channel=None)` accepts an arbitrary outer block
size. Both endpoints must share a clock and have a free PCM interval. It
subdivides the block internally, snapshots both TX blocks, calls
`channel(start_sample, local_tx, peer_tx)` if supplied, and consumes the
returned `(local_rx, peer_rx)` blocks. Return real one-dimensional arrays of
the same length as the inputs. The default is a direct exchange. Impaired
channels also supply receive samples during idle and turnaround intervals.

Split transports can call `read_tx(n_samples) -> np.ndarray`,
`receive_pcm(pcm) -> None`, and `advance(n_samples, *, eof=False) -> None`
in order with matching counts. Use a one-sample interval for a split transport
that needs a universally safe count. The scheduler can accept larger reads up
to its next decision boundary. `tx_pending` counts unconsumed TX PCM including
guards. To end a finite capture, pass `eof=True` with the last advance or call
`advance(0, eof=True)` once the final block has been committed. EOF closes the
endpoint. Continue supplying idle PCM when the endpoint needs to transmit a
reply to the final input.

## Observation

`observe(*, burst_offset: int = 0, control_offset: int = 0,
event_offset: int = 0) -> StreamObservation` returns an immutable snapshot.
Each offset is the number of entries already consumed from that log. Offsets
only slice the snapshot. Entries stay in the logs for the life of the endpoint.

| Field | Meaning |
| --- | --- |
| `sample: int` | Current committed sample. |
| `next_deadline: int \| None` | Due sample of the next protocol timer. RX leases and TX can defer service to a later boundary. |
| `state: SessionState`, `peer: str` | Session state and peer callsign. |
| `host_pending: int`, `arq_pending: int` | Application bytes waiting to be framed and bytes retained by the current ARQ frame, respectively. |
| `disconnect_reason: int \| None` | Last disconnect reason. `None` before the first disconnect. Codes are `DISC_LOCAL`, `DISC_REMOTE`, `DISC_LINK_FAILED`, and `DISC_REFUSED` from `hfmodem.sabir.arq.fsm`. |
| `rx_pending: bool` | A staged PCM interval or a validated header with samples still due. |
| `bursts: tuple[KeyedBurst, ...]` | TX reservations in enqueue order. |
| `controls: tuple[ControlFrameEvent, ...]` | TX and validated RX control blocks in the order the endpoint recorded them. |
| `events: tuple[str, ...]` | Endpoint log messages in order. |

`KeyedBurst(queued_sample, start_sample, end_sample, kinds, tier, mode)` gives a
half-open TX span including guards. `kinds` contains the wire types in on-air
order. `tier` is `floor` or `fast`. Modes use `control/<tier>`,
`control/floor+caps`, `data/<profile>/<tier>`, or `datagram/<profile>/<tier>`.
A piggybacked ACK uses `fast-ack` as the DATA mode's tier component. Adaptive
loading adds `/loaded` to a DATA mode when a nonzero loading nibble is sent.

`ControlFrameEvent(sample, direction, tier, frame)` records `tx` at the
reserved burst start and `rx` at the committed sample when the receiver
dispatches the frame. `frame` is a frozen `wire.Control`, `wire.Caps`,
`wire.Beacon` or `wire.DatagramHeader`. Blocks carried in the same burst share
a sample stamp. RX entries describe decoded headers, so session acceptance and
payload delivery can be observed through session state and `delivered`.
