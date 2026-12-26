# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Default-bank audio stays within numerical tolerance; bits stay exact."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.kestrel.broadcast import Broadcast
from hfmodem.kestrel.rx import varahf500, varahf2300
from hfmodem.kestrel.tx import beacon, broadcast, cq as txcq
from hfmodem.kestrel.vara import vara_frames as vf
from hfmodem.kestrel.vara.vara_mfsk import synth_burst
from .bank_link import LEVELS, render
from hfmodem.tests.float_reference import fingerprint, assert_fingerprint

FIXTURES = Path(__file__).parents[1] / 'fixtures'
CALLS = ('W9SSJ', 'N5YYF', 'VK3XYZ')
BANDWIDTHS = ('500', '2300', '2750')


def digest(data):
    return sha256(data).hexdigest()[:16]


def audio_digest(audio):
    # WHY: shared 1e-9 policy clears libm/SIMD last bits and detects signal changes.
    return fingerprint(audio)


def kinds(bw):
    base = sorted({k for k in vars(vf).values() if isinstance(k, vf.BurstKind)}, key=lambda k: k.name)
    return ([vf.for_bw(k, bw) for k in base]
            + [vf.connect_response(bw, level) for level in range(1, 5)]
            + [vf.chat_setup_response(bw, level) for level in range(1, 5)])


def control_tones(bw):
    out = []
    for call in CALLS:
        out += [tuple(vf.handshake_tones(call, kind)) for kind in kinds(bw)]
        out += [vf.control_bursts(call, bw, frame) for frame in range(3)]
        out += [vf.over_continue(call, bw), vf.turn_grant(call, bw), vf.caller_turn_grant(call, bw),
                vf.idle_answer(call, bw), vf.lead_state(call, False, bw), vf.lead_state(call, True, bw)]
        out += [vf.answer_pairs(call, seed, bw, 7 * i) for seed in vf._ANSWER_SEED for i in range(3)]
    return repr(out).encode()


def ui(info):
    return broadcast.synth_broadcast(Broadcast(1, 'W9SSJ', 'CQ', info))


def fixture(path):
    if not path.is_file():
        pytest.skip(f'fixture absent: {path}')
    rate, x = wavfile.read(path)
    assert rate == 48000
    return np.asarray(x, float)


def decoded(result):
    return digest(repr((bool(result.crc_ok), bytes(result.frame_bytes))).encode())


RENDERS = {f'bw{bw}-L{level}': (lambda bw=bw, level=level: render(bw, level)[1]) for bw, level in LEVELS}
RENDERS |= {f'cq-bw{bw}': (lambda bw=bw: txcq.synth_cq('W9SSJ', bw)) for bw in (500, 2300, 2750)}
RENDERS |= {'beacon': lambda: beacon.synth_beacon('W9SSJ IDENTITY'),
            'ui1': lambda: ui(b'one'),
            'ui2': lambda: ui(b'identity check, level two'),
            'ui4': lambda: ui(b'identity check at the widest UI level, sixty bytes long....')}
RENDERS |= {f'control-bw{bw}-{kind.name}': (lambda bw=bw, kind=kind: synth_burst('W9SSJ', kind))
            for bw in BANDWIDTHS for kind in kinds(bw)}

DECODES = {
    'bw2750-floor/record100-v0': lambda x: decoded(varahf2300.decode_over(x, 0, len(x), level=100)),
    'bw2750-floor/record100-v1': lambda x: decoded(varahf2300.decode_over(x, 0, len(x), level=100)),
    'weak-data-0920/kc9ghz-record101': lambda x: decoded(varahf2300.decode_over(x / 32768, 0, len(x), level=101)),
    'bw500-tx-native/greeting-heldout': lambda x: digest(repr([
        (f.crc_ok, bytes(f.frame_bytes)) for f in varahf500.decode_stream(x).data_frames]).encode()),
    'bw500-tx-native/fetch-heldout': lambda x: digest(repr([
        (f.crc_ok, bytes(f.frame_bytes)) for f in varahf500.decode_stream(x).data_frames]).encode()),
}

SHORT_DISCONNECT = {
    '500': (
        (62, 60, 72, 54, 76, 60, 52, 62, 56, 76, 56, 56, 58, 54, 54, 58),
        (62, 74, 70, 54, 74, 58, 76, 74, 58, 64, 56, 72, 74, 54, 54, 52),
        (62, 52, 52, 60, 72, 76, 62, 70, 50, 76, 72, 68, 54, 76, 64, 52),
    ),
    '2300': (
        (62, 40, 93, 48, 97, 54, 59, 70, 49, 98, 35, 36, 65, 34, 61, 66),
        (62, 82, 63, 48, 81, 66, 83, 96, 51, 72, 49, 94, 95, 34, 33, 46),
        (62, 32, 59, 68, 79, 84, 69, 78, 29, 70, 93, 90, 47, 98, 71, 32),
    ),
    '2750': (
        (62, 33, 100, 55, 90, 61, 52, 63, 56, 91, 28, 43, 58, 27, 54, 59),
        (62, 75, 70, 41, 88, 59, 76, 103, 58, 79, 42, 87, 102, 27, 26, 39),
        (62, 25, 52, 61, 86, 77, 62, 71, 22, 77, 86, 97, 54, 105, 64, 25),
    ),
}

GOLDEN = {
    'tones-bw500': '893fd50cd49709be',
    'tones-bw2300': '76b55222fae6805f',
    'tones-bw2750': 'a2ce6d976c1e183e',
    'decode-bw2750-floor/record100-v0': '149bb96c17f9ce5c',
    'decode-bw2750-floor/record100-v1': '27fa8e34411482c1',
    'decode-weak-data-0920/kc9ghz-record101': '590777fbfe6507c5',
    'decode-bw500-tx-native/greeting-heldout': '1d32135135712d6b',
    'decode-bw500-tx-native/fetch-heldout': '57c75e7e840a9444',
}
if __name__ != '__main__':
    GOLDEN.update(json.loads(Path(__file__).with_name('builtin_audio_reference.json').read_text()))


@pytest.mark.parametrize('name', RENDERS)
def test_rendered_audio(name):
    assert audio_digest(RENDERS[name]()) == GOLDEN[name]


@pytest.mark.parametrize('bw', BANDWIDTHS)
def test_control_tones(bw):
    kind = vf.for_bw(vf.SESSION_DISCONNECT_REQ_SHORT, bw)
    assert tuple(tuple(vf.handshake_tones(call, kind)) for call in CALLS) == SHORT_DISCONNECT[bw]
    assert digest(control_tones(bw)) == GOLDEN[f'tones-bw{bw}']


@pytest.mark.parametrize('name', DECODES)
def test_fixture_decodes(name):
    assert DECODES[name](fixture(FIXTURES / f'{name}.wav')) == GOLDEN[f'decode-{name}']


def test_audio_reference_rejects_changed_block():
    audio = np.asarray(RENDERS['bw500-L1']()).copy()
    at = int(np.argmax(np.abs(audio)))
    audio[max(0, at-24):at+24] *= 1.001
    with pytest.raises(AssertionError):
        assert_fingerprint(audio, GOLDEN['bw500-L1'])


def regenerate(*, overwrite=False):
    """Render decimal references on this host without running tests."""
    import sys
    if sys.platform != 'darwin':
        raise SystemExit('record references on macOS')
    path = Path(__file__).with_name('builtin_audio_reference.json')
    if path.exists() and not overwrite:
        raise SystemExit(f'{path} exists; pass --overwrite explicitly')
    rows = {name: fingerprint(render()) for name, render in RENDERS.items()}
    path.write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Regenerate built-in audio references')
    parser.add_argument('--overwrite', action='store_true')
    regenerate(overwrite=parser.parse_args().overwrite)
