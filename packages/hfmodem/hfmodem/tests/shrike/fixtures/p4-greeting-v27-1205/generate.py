# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Extract exact recorded packet/answer evidence; never overwrite implicitly."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--captures', type=Path, required=True)
parser.add_argument('--overwrite', action='store_true')
args = parser.parse_args()
output = Path(__file__).with_name('packets.json')
if output.exists() and not args.overwrite:
    parser.error('packets.json exists; pass --overwrite explicitly')
records = []
for tag in ['26d85339', '0de921a0', '6bd8e000', 'c17ee6c1', 'dc77d156', 'dc512885']:
    cap = next(args.captures.glob('*'+tag+'*'))
    probe = json.loads((cap/'p4-probe.json').read_text())
    frames = {}
    for h in probe['heard']:
        if h.get('crc_ok') and h.get('data'):
            frames[h['onset_sample']] = {k: h[k] for k in
                ('kind', 'onset_sample', 'received_at_sample', 'status', 'data', 'cfo_hz')}
    keys = [{k: e.get(k) for k in ('at', 'word', 'accepted_target', 'ack_identity',
                                  'current_slot_accepted', 'purpose', 'peer_control')}
            for e in probe['link_events'] if e['event'] == 'Keyed' and e['kind'] == 'word']
    # An expected byte stream, not an ARQ/decompressor-derived reference:
    # 01/01/01 is the observed extension; 1e is padding; identical fields repeat.
    source = b''
    previous = None
    for h in frames.values():
        identity = h['status'], h['data']
        if identity != previous:
            field = bytes.fromhex(h['data'])
            if h['status'] & 128:
                assert field[:3] == b'\x01\x01\x01'
                field = field[3:]
            source += field.rstrip(b'\x1e')
        previous = identity
    records.append(dict(capture=cap.name, frames=list(frames.values()), keys=keys,
                        source_hex=source.hex(), source_length=len(source)))
output.write_text(json.dumps(records, indent=2)+'\n')
