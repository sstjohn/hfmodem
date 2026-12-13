# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Receive-only connected-field evidence for the watch digest."""
from hfmodem.shrike import compress, pchat_unproto, spec
from hfmodem.shrike.pchat_connected import Parser


def record_rows(records):
    for r in records:
        calls = list(r.callsigns)
        yield dict(offset_s=r.first_heard, end_offset_s=r.last_heard,
                   frame_type='P3 connected record', raw_hex=r.raw.hex(),
                   body=pchat_unproto.safe_text(r.body), body_hex=r.body.hex(),
                   direction=f'de {calls[0]}' if len(calls) == 1 else r.direction,
                   direction_basis='record identification; unverified' if len(calls) == 1
                   else 'transport direction unavailable', sender=calls[0] if len(calls) == 1 else None,
                   callsigns=calls, tags=[pchat_unproto.safe_text(t) for t in r.tags],
                   unknown_controls=[pchat_unproto.safe_text(t) for t in r.unknown_controls],
                   known_controls=[pchat_unproto.safe_text(t) for t in r.tags
                                   if t not in r.unknown_controls],
                   readable_text=pchat_unproto.safe_text(r.readable_text),
                   declared_count=r.declared_count, observed_body_bytes=len(r.body),
                   count_check=r.count_check, framing='body bytes + 2 hypothesis; boundaries provisional',
                   boundary=r.boundary, interrupted=r.interrupted)


class P3Stream:
    """One passive lane's tentative transport turn; never guess station identity.

    Packet counters alone cannot establish direction. Missing counters, more
    than one long cycle without a field, conflicts and repeats retire assembly.
    A changeover retires it too. Raw packets and exact decompressed text remain
    separate from provisional records, including empty fields and RF copies.
    """
    def __init__(self):
        self.parser = Parser('unknown')
        self.previous = None
        self._fresh()

    def _fresh(self):
        self.decoder = compress.Decoder()
        self.supervisor = compress.Supervisor(max_block_bytes=4096, max_block_seconds=30,
                                              max_blocks=32)

    def boundary(self, reason, at):
        rows = list(record_rows(self.parser.boundary(reason)))
        rows.append(dict(offset_s=at, frame_type='P3 connected gap', direction='unknown',
                         sender=None, raw_hex='', body='', reason=reason))
        self._fresh()
        self.previous = None
        return rows

    def feed(self, packet, at):
        rows = []
        signature = (packet.status, packet.payload)
        repeat = False
        if self.previous:
            old, then = self.previous
            repeat = signature == old
            reason = ('clock reset' if at < then else
                      'unobserved interval' if at - then > 4.2 else
                      'retransmission' if repeat else
                      'counter discontinuity' if packet.seq != ((old[0] & 3) + 1) % 4 else None)
            if reason:
                rows.extend(self.boundary(reason, at))
        self.previous = signature, at
        raw = dict(offset_s=at, frame_type='P3 retransmission' if repeat else 'P3 connected packet',
                   direction='unknown', sender=None, raw_hex=packet.payload.hex(),
                   body='', status=packet.status, seq=packet.seq, data_type=packet.data_type,
                   check='CRC valid', level=packet.sl,
                   changeover=bool(packet.status & spec.STATUS_CHANGEOVER),
                   qrt=bool(packet.status & spec.STATUS_QRT))
        if not repeat and not raw['qrt']:
            try:
                text = self.supervisor.feed(self.decoder.feed(packet.payload, packet.data_type,
                                                              spec.Protocol.PACTOR3), now=at)
            except compress.SupervisorLimitError as exc:
                text = exc.text
                rows.extend(record_rows(self.parser.feed(text, at)))
                rows.extend(self.boundary(str(exc), at))
            else:
                rows.extend(record_rows(self.parser.feed(text, at)))
            raw.update(body=pchat_unproto.safe_text(text), text_hex=text.hex(),
                       supervisor_blocks=[dict(code=c, params_hex=p.hex())
                                          for c, p in self.supervisor.blocks])
            self.supervisor.blocks.clear()
            if text:
                raw['frame_type'] = 'P3 connected text'
        rows.append(raw)
        if raw['changeover'] or raw['qrt']:
            rows.extend(self.boundary('QRT' if raw['qrt'] else 'changeover', at))
        return rows


def session_candidates(events):
    """Clip-local candidates, requiring observed call, two IDs/texts and QRT ACK.

    Identifications are application claims, so this is a triage flag, never an
    interoperability result. Unknown direction, mere silence/QSY, an unacked QRT,
    or losses cannot supply missing session evidence.
    """
    candidates = []
    for shift in {e.get('dial_shift_hz', 0) for e in events}:
        call, texts = None, {}
        for e in sorted((e for e in events if e.get('dial_shift_hz', 0) == shift),
                        key=lambda e: e['offset_s']):
            kind = e['frame_type']
            if kind == 'P1 call':
                if call is None or e['called'] != call['called'] or texts:
                    call, texts = e, {}
            elif kind == 'P3 connected gap' and e['reason'] not in ('changeover', 'retransmission', 'QRT', 'clip end'):
                call, texts = None, {}
            elif (call and kind == 'P3 connected record' and e.get('readable_text')
                  and e['offset_s'] >= call.get('end_offset_s', call['offset_s'])
                  and e.get('boundary') not in ('expiry', 'overflow', 'clock reset')):
                direction = e.get('direction', 'unknown')
                if direction != 'unknown' and e.get('callsigns'):
                    texts.setdefault(direction, e)
            elif call and kind == 'P1 close' and e.get('orderly'):
                calls = {c for row in texts.values() for c in row.get('callsigns', [])}
                shaped = any(r.get('known_controls') or 'SafecomLink' in r.get('body', '')
                             for r in texts.values())
                if len(texts) >= 2 and shaped and call['called'] in calls and e['recipient'] in calls:
                    candidates.append(dict(dial_shift_hz=shift, call_offset_s=call['offset_s'],
                                           close_offset_s=e['offset_s'], callsigns=sorted(calls),
                                           directions=sorted(texts),
                                           evidence='ordinary call, identified text both ways, addressed QRT and exact parity ACK'))
                call, texts = None, {}
    return candidates
