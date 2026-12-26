# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Default TX regression: exact frames/lengths and portable audio references.

References generated from the current renderer on macOS; original trunk frame
hashes and sample counts remain exact. See regenerate_float_references.py.
"""
from hashlib import sha256
import json
from pathlib import Path

from hfmodem.tests.float_reference import fingerprint, assert_fingerprint_values

# WHY: shared 1e-9 policy exceeds libm/SIMD last-place noise, not signal changes.

import numpy as np
import pytest

from hfmodem.kestrel.rx import beacon as rxbeacon, cq as rxcq, varaofdm, varatone
from hfmodem.kestrel.rx import varahf500 as rx500, varahf2300 as rx2300
from hfmodem.kestrel.tx import beacon, cq, varahf500_tx as tx500, varahf2300_tx as tx2300
from hfmodem.kestrel.tx import varaofdm_tx as ofdm, varatone_tx as tone
from hfmodem.kestrel.vara import vara_frames as vf
from hfmodem.kestrel.vara.vara_mfsk import synth_burst


LEVELS = ([(500, n) for n in range(1, 14)]
          + [(2300, n) for n in range(1, 17)]
          + [(2750, n) for n in range(1, 18)])
CASES = {f'data-{bw}-{level}': ('data', bw, level) for bw, level in LEVELS}
CASES.update({f'double-{bw}-{level}': ('double', bw, level)
              for (bw, level), row in varaofdm.ROWS.items() if row.qam})
for bw in (500, 2300, 2750):
    CASES[f'cq-{bw}'] = ('cq', bw, 0)
    CASES[f'request-{bw}'] = ('request', bw, 0)
    for level in range(1, 5):
        CASES[f'response-{bw}-{level}'] = ('response', bw, level)
        CASES[f'setup-{bw}-{level}'] = ('setup', bw, level)
CASES['beacon'] = ('beacon', 500, 0)


def render_case(case):
    kind, bw, level = case
    payload = bytes((37 * i + 11) % 256 for i in range(7))
    if kind == 'cq':
        frame = rxcq.build_frame('W9SSJ', bw)
        return [frame], cq.synth_cq('W9SSJ', bw)
    if kind == 'beacon':
        text = 'W9SSJ PARITY'
        frame = tx500.build_l3_frame(rxbeacon.build_payload(text), 0, level=rxbeacon.LEVEL)
        return [frame], beacon.synth_beacon(text)
    if kind in ('request', 'response'):
        burst = vf.connect_request(str(bw)) if kind == 'request' else vf.connect_response(str(bw), level)
        # Control MFSK has tone indices rather than a byte payload: pin those too.
        return [bytes(vf.handshake_tones('W9SSJ', burst))], synth_burst('W9SSJ', burst)
    if kind == 'setup':
        frame = vf.link_setup_frame('W9SSJ', str(bw), level)
    elif bw == 500 and level <= 4:
        frame = (tx500.build_frame(payload.ljust(43, b'\0'), 0x82) if level == 4
                 else tx500.build_l3_frame(payload.ljust(rx500.INDEX_RECORDS[level].frame - 3, b'\0'), 0x82, level))
    elif level <= 4:
        rec = level - 1 + (100 if bw == 2750 else 0)
        frame = tx2300.build_frame(payload.ljust(rx2300.payload_bytes(rec), b'\0'), rec)
    else:
        rnd = tx2300.VB6Rnd(123)
        if (bw, level) in varatone.ROWS:
            frame = tone.build_frame(payload, 0x82, varatone.ROWS[bw, level], caller='W9SSJ')
            return [frame], tone.synth_frames([frame], bw, level, rnd)
        frame = ofdm.build_frame(payload, 0x82, bw, level, caller='W9SSJ')
        frames = [frame]
        if kind == 'double':
            frames.append(ofdm.build_frame(payload[::-1], 0x83, bw, level, caller='W9SSJ'))
        return frames, ofdm.render(frames, bw, level, rnd)
    if bw == 500:
        audio = (tx500.synth_burst(frame) if level == 4
                 else tx500.synth_l3_burst(frame, level=level))
    else:
        audio = tx2300.synth_frame(frame, level - 1 + (100 if bw == 2750 else 0), over=0)
    return [frame], audio


def digests(case):
    frames, audio = render_case(case)
    framed = b''.join(len(f).to_bytes(4, 'little') + f for f in frames)
    samples = np.asarray(audio)
    assert samples.ndim == 1 and samples.dtype == np.dtype('float64')
    return (sha256(framed).hexdigest(), len(samples),
            fingerprint(samples))


REFERENCES = Path(__file__).with_name('default_bank_references.json')
GOLDEN = json.loads(REFERENCES.read_text()) if REFERENCES.exists() else {}

@pytest.mark.parametrize('name', CASES)
def test_default_bank_tx_matches_trunk(name):
    from hfmodem.kestrel import banks

    # Exercise the actual unselected process default, without installing or
    # binding BUILTIN and thereby hiding a changed default-selection policy.
    assert banks.current() is banks.BUILTIN
    frame, length, signal = digests(CASES[name])
    expected_frame, expected_length, reference = GOLDEN[name]
    assert (frame, length) == (expected_frame, expected_length)
    assert_fingerprint_values(signal, reference)


def test_default_bank_reference_rejects_changed_block():
    _, audio = render_case(CASES['data-500-1'])
    reference = fingerprint(audio)
    changed = audio.copy()
    start = max(0, int(np.argmax(np.abs(changed))) - 24)
    changed[start:start + 48] *= 1.001
    with pytest.raises(AssertionError):
        assert_fingerprint_values(fingerprint(changed), reference)
