# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Receive-only PACTOR chat message and advertised-station console view."""
from hfmodem.shrike.pchat_unproto import Envelope, StationList, beacon_tag, safe_text
from hfmodem.shrike import rup


class View:
    def __init__(self, max_stations=256):
        self.stations = StationList(max_stations)
        self.rf_copies = 0
        self.epoch = 0

    def spell(self, detection):
        meta = detection.monitor or {}
        event = meta.get('event')
        if event != 'fragment':
            self.epoch = meta.get('epoch', self.epoch)
        if event == 'observation':
            self.rf_copies += 1
            return None
        if event == 'rup':
            raw = bytes.fromhex(meta['raw'])
            obs = rup.Observation(raw, rup.decode_fields(raw), meta['first_sample'],
                                  meta['end_sample'], meta['frequency_offset'], meta['snr_db'],
                                  meta['source'], self.epoch)
            station = self.stations.heard_rup(obs, meta['fs'], detection.rf_hz)
            count = f'  heard {station.occurrences} occurrence(s)' if station else ''
            return ('pchat', obs.render() + count, False)
        if event == 'envelope':
            raw = bytes.fromhex(meta['raw'])
            message = Envelope(raw, tuple(bytes.fromhex(f) for f in meta['fields']),
                               meta['first_heard'], meta['last_heard'], meta['source'],
                               detection.rf_hz, epoch=self.epoch)
            station = self.stations.heard(message)
            return ('pchat', message.render() + f'  heard {station.occurrences} occurrence(s)', True)
        if event == 'fragment':
            return ('p1-frag', f"{meta['reason']}: {safe_text(bytes.fromhex(meta['raw']))}", True)
        if event == 'gap':
            return ('p1-gap', f"{meta['reason']}; {meta['lost_samples']} dropped samples", True)
        if event == 'text':
            return ('p1-text', safe_text(bytes.fromhex(meta['data'])), False)
        return None

    def station_rows(self, now):
        for station in reversed(self.stations.entries.values()):
            frequency = f'{station.frequency_hz/1000:.3f} kHz' if station.frequency_hz is not None else 'frequency unknown'
            age = station.age(now, self.epoch)
            heard = f"{age:.1f} s ago" if age is not None else "in a prior epoch"
            metadata = '|'.join(safe_text(f) for f in station.raw_metadata)
            tag = beacon_tag(safe_text(station.raw_metadata[0])) if station.last_type == b'1' else None
            services = f' rank {tag.rank} services {tag.services}' if tag else ''
            beacons = ''
            if station.p1_beacon:
                beacons += f'  P1 {safe_text(station.p1_beacon.raw)} check {station.p1_beacon.check_status}'
            if station.rup_beacon:
                obs = station.rup_beacon
                beacons += (f'  {obs.render()} offset {obs.frequency_offset:+.1f} Hz '
                            f'SNR {obs.snr_db:.1f} dB')
            yield (f'{safe_text(station.advertised_call)}  heard {heard}  '
                   f'first {station.first_heard:.3f} s / last {station.last_heard:.3f} s  '
                   f'epochs {station.first_epoch}/{station.epoch}  '
                   f'{frequency}  source {safe_text(station.source.encode())}  '
                   f'type {safe_text(station.last_type)}  locator {station.locator or "empty/unknown"}  '
                   f'possible slot {station.tentative_slot if station.tentative_slot is not None else "unknown"}  '
                   f'metadata {metadata!r}{services}  check {station.check_status}  '
                   f'{station.occurrences} occurrence(s){beacons}')
