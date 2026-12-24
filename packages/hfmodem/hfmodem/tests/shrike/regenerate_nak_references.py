# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Generate one NAK control's numerical references without invoking tests."""
import argparse
import json
from pathlib import Path
import resource
import signal
import sys

import pytest

from hfmodem.shrike import p4probe, p4robusttx, p4turn
from hfmodem.tests.float_reference import fingerprint
from hfmodem.tests.shrike import test_p4_normal_long_1049 as normal
from hfmodem.tests.shrike.p4_chirp_deadline_support import prerender, protocol_heard
from hfmodem.tests.shrike.p4_nak_qam_support import neutral_keys, waveform_keys, without_neutral_requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=('onair-1002-1013', 'onair-1001-1045'), required=True)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if sys.platform != 'darwin':
        parser.error('record references on macOS')
    path = Path(__file__).with_name('fixtures') / 'nak-stack1003e-controls.json'
    if path.exists() and not args.overwrite:
        parser.error(f'{path} exists; pass --overwrite explicitly')
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    signal.alarm(10)
    data = json.loads(path.read_text())
    records = {}
    for mode in ('on', 'off'):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(p4probe.EntryProbe, 'waveform_identity', staticmethod(fingerprint))
            if args.arm == 'onair-1002-1013':
                patch.setattr(p4turn.P4Turn, '_handback_seed', lambda self, reg, now: False)
            if mode == 'off':
                without_neutral_requests(patch)
                patch.setattr(p4turn.P4Turn, 'held_answer', lambda *a: None)
            with neutral_keys() as neutral, waveform_keys() as waves:
                result = normal.recorded(args.arm, (60 if args.arm == 'onair-1002-1013' else 77) * 48000)
            records[mode] = result, neutral, waves
    result, neutral, waves = records['on']
    neutral_at = {e['at'] for e in neutral}
    row = data[args.arm]
    row['ordinary_emission_reference'] = normal.trace_reference([
        e for e in prerender(result['emissions']) if e['audio_start'] not in neutral_at])
    row['ordinary_waveform_reference'] = normal.trace_reference([
        e for e in waves if e['at'] not in neutral_at])
    row['decision_digest'] = normal.trace_digest([
        (e['event'], e['at'], e.get('kind'), e.get('word'), e.get('state'), e.get('reason'))
        for e in result['events'] if e['event'] in ('Keyed', 'Decision')])
    row['without_requests_decision_digest'] = normal.trace_digest([
        (e['event'], e['at'], e.get('kind'), e.get('word'), e.get('state'), e.get('reason'))
        for e in records['off'][0]['events'] if e['event'] in ('Keyed', 'Decision')])
    row['neutral'] = neutral
    row['ordinary_emission_count'] = sum(
        e['audio_start'] not in neutral_at for e in result['emissions'])
    row['ordinary_waveform_count'] = sum(e['at'] not in neutral_at for e in waves)
    row['heard_reference'] = normal.trace_reference(protocol_heard(result['heard']))
    row['without_requests_heard_reference'] = normal.trace_reference(
        protocol_heard(records['off'][0]['heard']))
    data['onair-1003-1110']['word_waveform'] = dict(
        samples=11709, dtype='<f8', fingerprint=fingerprint(p4robusttx.robust_word('X27', word_render='stock')))
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    signal.alarm(0)


if __name__ == '__main__':
    main()
