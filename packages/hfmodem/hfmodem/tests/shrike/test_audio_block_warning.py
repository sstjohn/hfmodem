# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike import onair
from hfmodem.tests.shrike.test_clockfit import _FakeStream, _Status, _Times


@pytest.mark.parametrize('asked, reported, frames', [
    (128, 128, 128), (512, 512, 512), (1024, 1024, 1024), (128, 1024, 1024), (0, 0, 1024)])
def test_live_block_warning(asked, reported, frames):
    opened = []

    class Card(_FakeStream):
        def __init__(self, callback, blocksize, **kwargs):
            super().__init__(callback)
            opened.append(blocksize)
            self.blocksize = reported

        def start(self):
            self.callback(np.zeros((frames, 1), np.float32), frames, _Times(0, 0), _Status())

    with patch.dict('sys.modules', sounddevice=SimpleNamespace(InputStream=Card)), redirect_stdout(StringIO()) as out:
        onair._LiveInput('fake', blocksize=asked).close()
    assert opened == [asked]
    warnings = [line for line in out.getvalue().splitlines() if 'Audio blocks of' in line]
    assert warnings == ([onair.ptt_lead_warning(1024)] if frames > 512 else [])


def test_main_warns_before_run():
    def run(args):
        assert args.audio_block == 1024
        assert out.getvalue().count('Audio blocks of 1024 frames') == 1
        with patch.dict('sys.modules', sounddevice=SimpleNamespace(
                InputStream=lambda callback, **kw: _FakeStream(callback))):
            onair._LiveInput('fake', blocksize=args.audio_block, block_warned=args._block_warned).close()
        assert out.getvalue().count('Audio blocks of 1024 frames') == 1
        return 0

    with patch('sys.argv', ['onair', '--audio-block', '1024']), patch.object(onair, 'run', run), \
            patch.object(onair, 'flight_defaults', lambda args: args), \
            patch.object(onair.config, 'mail_password', return_value=''), redirect_stdout(StringIO()) as out:
        assert onair.main() == 0


@pytest.mark.parametrize('lead_ms', [40, 60, 61, 75])
@pytest.mark.parametrize('options,uses_p1', [
    (['--dxcall', 'N0DX'], True),
    (['--answer', '1'], True),
    (['--dxcall', 'N0DX', '--connect', 'robust'], False),
    (['--dxcall', '%N0DX'], False),
    (['--dxcall', 'N0DX', '--connect', 'robust', '--after-robust', 'p1'], True),
    (['--dxcall', 'N0DX', '--connect', 'robust', '--connect-fallback-after', '2'], True),
])
def test_p1_lead_at_session_start(tmp_path, monkeypatch, lead_ms, options, uses_p1):
    monkeypatch.delenv('HFMODEM_STATION', raising=False)
    monkeypatch.setenv('HFMODEM_RIG', 'generic')
    monkeypatch.setattr(onair, '_CAPTURE_ROOTS', {})
    monkeypatch.setitem(onair.RIGS['generic'], 'settle', lead_ms / 1000)
    args = onair.build_parser().parse_args([
        '--mycall', 'W1TEST', '--outdir', str(tmp_path / 'call'), *options])
    args.rig = 'generic'
    onair._connect_defaults(args)
    with patch.object(onair, '_drive_session', return_value=0) as start, redirect_stdout(StringIO()) as out:
        assert onair._run(args) == 0
    assert start.call_args.kwargs['tx'].settle == lead_ms / 1000
    lines = [line for line in out.getvalue().splitlines() if line.startswith('PTT lead of')]
    expected = (f'PTT lead of {lead_ms} ms: PACTOR-1 has room for about 60 ms, so calls can slow down '
                'or stop. Shorten [rig.ptt] settle_s if the radio allows it.')
    assert lines == ([expected] if uses_p1 and lead_ms > 60 else [])
