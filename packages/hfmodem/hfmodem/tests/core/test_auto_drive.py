# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import pytest

from hfmodem.core import config


def station(**audio):
    return config.parse({'schema': 1, 'station': {'control': 'local', 'mycall': 'W1TEST', 'regulatory': 'unregulated', 'because': 'fixture'},
                         'rig': {'power_w': 40}, 'audio': {'chains': {'ftdx10_usb': audio}}},
                        rig_name='ftdx10', environ={})


@pytest.mark.parametrize('volume, drive', [(-23, .0501), (-43, .5012), (-37, .2512), (-60, 1.)])
def test_automatic_drive(volume, drive):
    assert station().contact_drive(volume_db=volume) == pytest.approx(drive, abs=.0001)


def test_written_drive_wins_and_warns():
    said = []
    assert station(tx_drive=.6).contact_drive(volume_db=-23, warn=said.append) == .6
    assert 'ALC' in said[0] and '0.050' in said[0]


def test_power_only_scales_down_and_volume_is_read_once(monkeypatch):
    from hfmodem.core import volume
    calls = []
    monkeypatch.setattr(volume, 'output_db', lambda device: calls.append(device) or -43)
    cfg = station()
    assert cfg.contact_drive(power_w=10) == pytest.approx(.25059, abs=.0001)
    assert calls == [cfg.audio.output]
    assert cfg.contact_drive(volume_db=-43, power_w=80) == pytest.approx(.5603, abs=.0001)


def test_unreadable_volume_preserves_existing_drive_and_warns():
    for audio, expected in [({}, .6), ({'tx_drive': .31}, .31)]:
        said = []
        assert station(**audio).contact_drive(volume_db=None, warn=said.append) == expected
        assert 'unreadable' in said[0]


def test_selected_chain_and_mode_have_priority():
    cfg = station(tx_level_dbfs=-51., tx_level_power_w=40, p4_drive=.12)
    assert cfg.contact_drive(volume_db=-43, preset='p4') == .12
    assert cfg.contact_drive(volume_db=-43) == pytest.approx(.3981, abs=.0001)
    assert cfg.contact_drive(.2, volume_db=-43, preset='p4') == .2


def test_the_station_file_reaches_the_contact_resolver(tmp_path, monkeypatch):
    from hfmodem.core import volume
    path = tmp_path / 'station.toml'
    path.write_text('schema = 1\n[station]\ncontrol="local"\nregulatory="unregulated"\nbecause="fixture"\n'
                    '[rig]\nmodel="ftdx10"\npower_w=40\n')
    monkeypatch.setenv(config.STATION_ENV, str(path))
    monkeypatch.delenv('HFMODEM_RIG', raising=False)
    monkeypatch.setattr(volume, 'output_db', lambda device: -23)
    assert config.tx_drive() == pytest.approx(.05012, abs=.0001)


def test_station_refreshes_only_between_contacts(monkeypatch):
    from types import SimpleNamespace
    from hfmodem.core import volume
    from hfmodem.station.arbiter import TxArbiter
    from hfmodem.station.process import Station
    cfg = station()
    arb = TxArbiter(SimpleNamespace(samples=0), SimpleNamespace(asynchronous=False), drive=.5)
    service = SimpleNamespace(cfg=cfg, arbiter=arb, _idle=lambda: True)
    calls = []
    monkeypatch.setattr(volume, 'output_db', lambda device: calls.append(device) or -23.)
    token = arb.claim_contact('vara')
    assert token is not None
    Station._refresh_drive(service)
    assert arb.drive == .5 and not calls
    arb.release_contact('vara', token)
    Station._refresh_drive(service)
    assert arb.drive == pytest.approx(.05012, abs=.0001) and calls == [cfg.audio.output]
    monkeypatch.setattr(volume, 'output_db', lambda device: None)
    Station._refresh_drive(service)
    assert arb.drive == pytest.approx(.05012, abs=.0001)


def test_contact_claimed_during_read_keeps_its_level(monkeypatch):
    from types import SimpleNamespace
    from hfmodem.core import volume
    from hfmodem.station.arbiter import TxArbiter
    from hfmodem.station.process import Station
    arb = TxArbiter(SimpleNamespace(samples=0), SimpleNamespace(asynchronous=False), drive=.5)
    def read(device):
        assert arb.claim_contact('pactor') is not None
        return -23.
    monkeypatch.setattr(volume, 'output_db', read)
    Station._refresh_drive(SimpleNamespace(cfg=station(), arbiter=arb, _idle=lambda: True))
    assert arb.drive == .5


def test_vox_lead_uses_the_automatic_drive(monkeypatch):
    from hfmodem.core import keying, volume
    monkeypatch.setattr(volume, 'output_db', lambda device: -23)
    assert keying._vox_level(station()) == pytest.approx(.05012, abs=.0001)


def test_only_the_builtin_codec_inherits_the_ftdx10_level():
    cfg = station(output='External DAC')
    assert cfg.tx_level is None
    assert cfg.contact_drive(volume_db=-23) == .6
    assert station(output='USB Audio Codec').contact_drive(volume_db=-23) == pytest.approx(.05012, abs=.0001)
    measured = station(output='External DAC', tx_level_dbfs=-43., tx_level_power_w=40)
    assert measured.contact_drive(volume_db=-23) == pytest.approx(.1)


@pytest.mark.parametrize('preset', ['p3', 'p4'])
def test_name_the_selected_drive(preset):
    said = []
    cfg = station(**{preset + '_drive': .6})
    assert cfg.contact_drive(preset=preset, volume_db=-23, warn=said.append) == .6
    assert f'{preset}_drive = 0.050' in said[0]


@pytest.mark.parametrize('device', [
    'USB AUDIO  CODEC: - (hw:2,0)', 'USB Audio Codec (hw:12,0)',
    'USB AUDIO CODEC: USB Audio (hw:3,0)', 'hw:CARD=CODEC',
    'plughw:CARD=CODEC,DEV=0', 'hw:CODEC,0',
])
def test_linux_codec_drive(device, monkeypatch):
    from dataclasses import replace
    from hfmodem.core import volume
    cfg = station(output=device)
    monkeypatch.setattr(volume, 'output_db', lambda name: -43 if name == device else None)
    assert cfg.contact_drive() == pytest.approx(.50119, abs=.0001)
    assert replace(cfg, selected_rig='ft891').tx_level is None
    assert station(output=device, tx_drive=.2).contact_drive() == .2


@pytest.mark.parametrize('device', [
    'USB Audio Device: - (hw:2,0)', 'USB AUDIO CODEC Pro (hw:2,0)',
    'Other USB AUDIO CODEC: - (hw:2,0)', 'USB AUDIO CODEC: - (hw:OTHER,0)',
    'hw:2,0', 'hw:CARD=CODEC2', 'plughw:CARD=OtherCODEC,DEV=0',
    'default:CARD=CODEC', 'hw:CARD=CODEC,DEV=0 extra',
])
def test_unrelated_linux_outputs_keep_their_drive(device):
    cfg = station(output=device)
    assert cfg.tx_level is None
    assert cfg.contact_drive(volume_db=-23) == .6


@pytest.mark.parametrize('watts, dbfs', [(40, -49.), (50, -48.03), (100, -48.03)])
def test_the_ftdx10_level_follows_the_power_up_to_fifty_watts(watts, dbfs):
    from hfmodem.core.config import _FTDX10_USB_LEVEL
    assert _FTDX10_USB_LEVEL.target(watts) == pytest.approx(dbfs, abs=.01)
