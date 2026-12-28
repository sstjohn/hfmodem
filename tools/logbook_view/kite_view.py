# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Aether HF frames and the in-order bytes they release to RadioPost."""
from dataclasses import replace

import link_view
from hfmodem.kite import draft, link, words
from hfmodem.kite.receiver import Receiver
from hfmodem.kite.session import Inbox
from hfmodem.radiopost import wire
from hfmodem.radiopost.errors import RadioPostError

RATE = draft.RATE
STEPS = {'CONNECT_REQ': ('call', 'Call'), 'ACCEPT': ('answer', 'Call answered'),
         'HEADER': ('poll', 'Poll'), 'ANSWER': ('acknowledgement', 'Acknowledgement'),
         'DATA': ('data', 'Data'), 'DISC': ('closing', 'Closing link'), 'DISC_ACK': ('closed', 'Link closed')}
intervals = link_view.intervals('Aether HF')


def frames(audio, bw):
    """Try a second sync grid for faint tones. Keep one checked copy per frame time."""
    found = []
    for shift in (0, RATE // 500):
        receiver = Receiver(RATE, airs=(bw,))
        for at in range(shift, len(audio), 800):
            for frame in receiver.feed(audio[at:at + 800]):
                start = shift + frame.start
                if not any(abs(old.start - start) < RATE // 50 for old in found):
                    found.append(replace(frame, start=start))
    return sorted(found, key=lambda f: f.start)


def packets(stream):
    """Name complete RadioPost units without copying their addressing into the summary."""
    reader = wire.Frames()
    reader.feed(stream)
    start = 0
    try:
        while packet := reader.next():
            kind, fields = wire.decode(packet)
            end = start + 2 + len(packet)
            label = kind.name
            if kind == wire.Pdu.MSG:
                label += f' · packet carrying message bytes {fields.offset + 1}–{fields.offset + len(fields.data)} of {fields.total}'
            yield start, end, label
            start = end
    except RadioPostError:
        return


class Stream:
    def __init__(self, compression):
        self.inbox = Inbox(compression)
        self.data = b''
        self.ends = {0: 0}

    def take(self, said):
        """A repeat can fill a gap and release several blocks together."""
        start = len(self.data)
        raw = self.inbox.take(said)
        self.data += raw
        self.ends[self.inbox.base] = len(self.data)
        return start, raw


def exchange(decoded, calls, keyed):
    call = streams = None
    rows = []
    for frame in decoded:
        try:
            said = link.read(frame)
        except ValueError:
            continue
        if said.kind not in STEPS:
            continue
        fields = said.fields
        if said.kind == 'CONNECT_REQ':
            if (fields['caller'], fields['called']) != tuple(calls):
                continue
            call = said
        elif not call:
            continue
        elif said.kind == 'ACCEPT':
            if said.session != call.session or fields['caller_code'] != link.caller_code(calls[0]):
                continue
            compression = call.fields['compression'] and fields['compression']
            if streams is None:
                streams = [Stream(compression), Stream(compression)]
        elif not streams or said.session != (call.session & 127 if frame.control else call.session):
            continue
        local = any(a <= (frame.start + frame.end) / (2 * RATE) < b for a, b in keyed)
        sender = 0 if local else 1
        span = streams[sender].take(said) if said.kind == 'DATA' else None
        rows.append((frame, said, sender, span))
    labels = [list(packets(s.data)) for s in streams] if streams and wire.opens_session(streams[0].data) else [[], []]
    for frame, said, sender, span in rows:
        kind, air = words._received(frame)
        width = air.width if air else kind.tones * 25 * kind.split
        step, name = STEPS[said.kind]
        burst = dict(sender=calls[sender], step=step, width_hz=width)
        waveform = words.waveform(kind, air)
        event = dict(id=f'aether-{frame.start}', t0=frame.start / RATE, t1=frame.end / RATE,
                     protocol='Aether HF', kind=name, frame_type='observation', direction='observed',
                     burst=burst, status='CRC pass', symbols=None, modulation=waveform,
                     waveform=f'{waveform} in {frame.length / RATE:.1f} s', origin='Aether HF audio receiver',
                     timing_precision='frame sync and length', snr_db=round(float(frame.snr_db), 1),
                     offset_hz=round(float(frame.offset_hz), 2), summary='', detail='')
        if sender == 0:
            link_view.ours(event, 'Aether HF')
        fields = said.fields
        if step == 'call':
            event['summary'] = f'{calls[0]} calls {calls[1]} at {fields["bandwidth"]} Hz'
        elif step == 'answer':
            event['summary'] = f'{calls[1]} accepts at {fields["bandwidth"]} Hz'
        elif span:
            start, raw = span
            event['summary'] = f'Block {said.seq}'
            if raw:
                end = start + len(raw)
                burst.update(start=start, end=end)
                event.update(link_view.data_fields([span], 'Aether HF payload'))
                event['kind'] = 'Data · ' + link_view.counted(len(raw), 'byte')
                event['summary'] += f' · releases bytes {start + 1}–{end} of {len(streams[sender].data)}'
                for a, b, label in labels[sender]:
                    if start < b and a < end:
                        event['summary'] += ' · RadioPost ' + label
            else:
                event['summary'] += ' · no new bytes in order'
        elif step in ('poll', 'acknowledgement'):
            other = streams[1 - sender]
            received = other.ends.get(fields['base'])
            if received is not None and not fields['bitmap'] & 1:
                burst.update(received=received, total=len(other.data))
                event['summary'] = link_view.confirmed(received, len(other.data), calls[1 - sender])
            if fields['count']:
                event['kind'] = 'Data header · ' + link_view.counted(fields['count'], 'part')
        yield event


def replay(audio, bw, calls, out, progress=print, tx=(), decode_tx=False, submitted_audio=None):
    submitted = submitted_audio(len(audio)) if submitted_audio else ()
    samples, keyed = link_view.heard_audio(audio, submitted)
    events = list(exchange(frames(samples, bw), calls, keyed))
    progress(f'  Aether HF: {len(events)} frames', flush=True)
    return events
