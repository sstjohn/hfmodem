# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from importlib import import_module

from ..core import rx_native
from . import p1rx, rxfront, spec


def scanner(audio, *, backend=None, allow_unadmitted=False,
            arithmetic_id=rx_native.DEFAULT_ARITHMETIC_ID, **options):
    owned = rx_native.owned_buffer(audio, len(audio), backend=backend,
                                  allow_unadmitted=allow_unadmitted,
                                  arithmetic_id=arithmetic_id)
    return import_module('hfmodem.core._dsp').RxP1Rolling(owned, **options)


def events(record):
    for r in record['observations']:
        t, kind = r['t'], r['kind']
        if kind in ('cs', 'unassigned'):
            index, _, sense = r['control']
            if r['acquired']:
                detail = 'acquired, PACTOR-1'
            elif kind == 'unassigned':
                detail = f"0 bit errors, PACTOR-1, shift {'inverted' if sense else 'normal'}"
            else:
                detail = '0 bit errors, PACTOR-1'
            yield rxfront.Event(t, kind, f'{spec.P1_CS_NAMES[index]}  ({detail})',
                                protocol='PACTOR-1', sense=sense,
                                **{('spare' if kind == 'unassigned' else 'cs'): index})
        elif kind in ('search', 'connect', 'callb'):
            cn = p1rx.Connect(*r['connect'])
            text = cn.report()
            if kind == 'search':
                text += f'  RX {cn.offset_hz:+g} Hz'
                if cn.errors:
                    text += f', {cn.errors} bit errors'
            yield rxfront.Event(t, 'connect' if kind == 'search' else kind, text,
                                protocol='PACTOR-1' if kind == 'callb' else None,
                                connect=cn)
        elif kind == 'packet':
            p = p1rx.Packet(r['payload'], r['status'], 0, r['baud'], False,
                            r['breakin'], r['start'])
            yield rxfront._p1_packet_event(p, r['start'])
        elif kind == 'fsk':
            yield rxfront.Event(t, kind,
                'energy at both FSK tones (1400/1600 Hz) -- shape only, '
                'no callsign, and a strong carrier near 1500 Hz reads the same')
        elif kind == 'p1reply':
            ms, concurrency, weaker = r['reply']
            yield rxfront.Event(t, kind,
                f'1400/1600 Hz burst {ms:.0f} ms, weaker tone '
                f'+{weaker:.1f} dB over guard, concurrency {concurrency:.2f} -- '
                'shape only, not decoded, not attributed (VARA and 500 Hz ARQ look the same)')
        else:
            raise ValueError(f'unknown rolling observation {kind!r}')
