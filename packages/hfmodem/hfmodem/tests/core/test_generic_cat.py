# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Generic CAT ownership and recovery use only the existing fake seams."""
import pytest

from hfmodem.core import config, rigs
from hfmodem.core.cat import RigctldCat
from hfmodem.core.generic_cat import GenericCat
from hfmodem.core.rig import RigError
from hfmodem.station.process import cat_driver


@pytest.mark.parametrize('ptt_type,accepted', [('RIG', True), ('RIG_MICDATA', True),
                                             ('None', False), ('RTS', False), ('DTR', False)])
def test_generic_daemon_ptt_method(monkeypatch, ptt_type, accepted):
    cat = GenericCat('fixture', 45678, profile=rigs.RIGS['generic'])
    cat._ready.set()
    monkeypatch.setattr(cat, 'get_conf', lambda *a, **kw: f'ptt_type={ptt_type}\n')
    if accepted:
        notes = []
        assert cat.sole_ptt_owner(notes)
        assert 'unverified' in notes[0]
    else:
        with pytest.raises(RigError, match='requires rigctld'):
            cat.sole_ptt_owner([])


def test_generic_recovery_never_uses_raw_serial(monkeypatch):
    from hfmodem.core import x6100_pc
    cat = GenericCat('fixture', 45678, profile=rigs.RIGS['generic'])
    monkeypatch.setattr(x6100_pc, 'recover', lambda *a, **kw: pytest.fail('raw recovery'))
    calls = []
    from contextlib import nullcontext
    monkeypatch.setattr(RigctldCat, '_connect', lambda self, deadline: nullcontext(object()))
    def wire(self, sock, line, deadline):
        calls.append((self.host, self.port, line))
        return 'get_ptt: 0\nPTT: 0\nRPRT 0'
    monkeypatch.setattr(RigctldCat, '_wire', wire)
    assert 'accepted recovery OFF' in cat.fatal_cleanup()
    assert cat.fatal_cleanup() == cat._recovery_result
    assert calls == [('fixture', 45678, 'T 0')]


def test_generic_recovery_failure_is_not_confirmation(monkeypatch):
    cat = GenericCat('fixture', 45678)
    def connect(*args):
        raise OSError('OFF unavailable')
    monkeypatch.setattr(RigctldCat, '_connect', connect)
    with pytest.raises(RigError, match='OFF unavailable'):
        cat.fatal_cleanup()


def test_station_generic_cat_driver_needs_no_local_model():
    cfg = config.parse({'schema': 1, 'station': {'control': 'local',
        'regulatory': 'unregulated', 'because': 'fake'},
        'rig': {'model': 'generic', 'host': 'fixture', 'port': 45678, 'max_watts': 200}}, environ={})
    cat = cat_driver(cfg)
    assert isinstance(cat, GenericCat)
    assert cat.profile["max_watts"] == 200
    assert cat._helper_config() == dict(external=True, host='fixture', port=45678,
        endpoint='fixture:45678', maximum=180., label='CAT', recoverable=False)


@pytest.mark.parametrize('site', ['cli', 'voice', 'preflight'])
def test_cat_entrypoint_passes_its_claim_before_open(monkeypatch, tools, site):
    from types import SimpleNamespace as NS
    from hfmodem import cli
    from hfmodem.core import ptt
    from hfmodem.station import process, preflight
    from consolelib import voice
    cfg = config.parse({'schema': 1, 'station': {'control': 'local', 'mycall': 'W1TEST',
        'transmit': True, 'regulatory': 'unregulated', 'because': 'fake'},
        'rig': {'model': 'generic', 'host': 'fixture', 'port': 45678}}, environ={})
    driver = cat_driver(cfg)
    class OpenBoundary(BaseException):
        pass
    def opened():
        assert driver.claim_fd == 41
        raise OpenBoundary
    monkeypatch.setattr(driver, 'open', opened)
    monkeypatch.setattr(process, 'cat_driver', lambda cfg: driver)
    monkeypatch.setattr(preflight, 'cat_driver', lambda cfg: driver)
    monkeypatch.setattr(ptt, 'RtsPtt', lambda *a, **kw: pytest.fail('CAT opened a line'))
    owner = None
    try:
        with pytest.raises(OpenBoundary):
            if site == 'cli':
                cli._claimed_rig(NS(arm=True, preflight=False, _rig_claim=41), cfg)
            elif site == 'voice':
                owner = NS(cfg=cfg, claim_fd=41, rig=None)
                voice.radio(owner, 7102000)
            else:
                owner = preflight.Preflight(cfg)
                owner.claim_fd = 41
                owner._rig()
    finally:
        if owner is not None and owner.rig is not None:
            owner.rig.close()
