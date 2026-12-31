# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Emission profiles: the mechanism, and the two profiles shipped.

These tests check acceptance and refusal against the selected profile's limits.
"""
from __future__ import annotations

import pytest

from hfmodem.core import band
from hfmodem.core.regulatory import (
    Control, Emission, NotPermitted, Profile, Unregulated, centred, profile,
)
from hfmodem.core.regulatory.part97 import Licence, Part97

GENERAL = Part97(licence=Licence.GENERAL)
EXTRA = Part97(licence=Licence.EXTRA)


def em(centre_khz: float, bw: float, **kw) -> Emission:
    """A symmetric emission at a published channel centre."""
    return centred(band.dial_hz(centre_khz * 1000), bw, **kw)


# --- the mechanism ------------------------------------------------------------

def test_there_is_no_default_profile():
    with pytest.raises(ValueError, match="unknown regulatory profile"):
        profile("")
    with pytest.raises(ValueError, match="unknown regulatory profile"):
        profile("fcc")


def test_both_shipped_profiles_satisfy_the_interface():
    assert isinstance(profile("unregulated", because="bench"), Profile)
    assert isinstance(profile("part97", licence="general"), Profile)


def test_a_profile_reports_permission_by_raising_not_returning():
    """A check that returns a boolean gets used in an ``if`` and then ignored."""
    assert GENERAL.check(em(14105, 500), control=Control.LOCAL) is None


def test_the_span_comes_from_the_real_passband_not_an_assumed_centre():
    """An asymmetric emission must retain both stated edges."""
    dial = 14_100_000
    lo, hi = 205.0, 2965.0
    asymmetric = Emission(dial, lo, hi, drift_hz=0)
    symmetric = centred(dial, hi - lo, drift_hz=0)
    assert asymmetric.span != symmetric.span
    assert asymmetric.span[1] - symmetric.span[1] == pytest.approx(85.0)


def test_drift_is_charged_against_the_emission_on_both_sides():
    """A few ppm on a portable HF radio is 40–90 Hz at 14 MHz."""
    e = centred(14_100_000, 2300, drift_hz=100)
    lo, hi = e.span
    assert lo == 14_100_000 + 350 - 100
    assert hi == 14_100_000 + 2650 + 100


# --- the unregulated profile --------------------------------------------------

def test_the_unregulated_profile_costs_a_stated_reason():
    """It is the override flag. A station running unchecked should not look, in
    its config and its logs, like one that made a considered choice."""
    with pytest.raises(TypeError):
        Unregulated()
    for blank in ("", "   "):
        with pytest.raises(ValueError, match="stated reason"):
            Unregulated(because=blank)


def test_the_unregulated_profile_permits_everything_and_records_why():
    p = Unregulated(because="dummy load, no antenna connected")
    assert p.name == "unregulated"
    assert "dummy load" in p.because
    for control in Control:
        assert p.check(em(14080, 2750), control=control) is None
    assert p.check(Emission(5_000_000, 0, 60_000), control=Control.AUTOMATIC) is None


def test_it_is_not_called_open():
    """In a project built on open protocols that word reads as a virtue and
    would be doing unearned work for what is in effect the override flag."""
    with pytest.raises(ValueError, match="unknown regulatory profile"):
        profile("open", because="bench")


# --- part97: bandwidth --------------------------------------------------------

def test_hf_data_is_capped_at_2800_hz():
    """The profile applies its 2800 Hz ceiling to both local and automatic control."""
    EXTRA.check(em(14105, 2750), control=Control.LOCAL)
    with pytest.raises(NotPermitted, match=r"part97 bandwidth"):
        EXTRA.check(em(14105, 20_000), control=Control.LOCAL)
    with pytest.raises(NotPermitted, match=r"part97 bandwidth"):
        EXTRA.check(em(28155, 60_000), control=Control.AUTOMATIC)


def test_2800_exactly_is_permitted_and_2801_is_not():
    EXTRA.check(centred(14_100_000, 2800, drift_hz=0), control=Control.LOCAL)
    with pytest.raises(NotPermitted, match=r"part97 bandwidth"):
        EXTRA.check(centred(14_100_000, 2801, drift_hz=0), control=Control.LOCAL)


# --- part97: technique metadata does not affect these checks ------------------

@pytest.mark.parametrize("technique", ["pactor", "ardop", "sabir", "vara", "something-new"])
def test_no_technique_is_refused_on_documentation_grounds(technique):
    """The profile does not filter technique names or judge their documentation."""
    GENERAL.check(em(14105, 500, technique=technique), control=Control.LOCAL)


# --- part97: selected data segments -------------------------------------------

def test_a_technician_has_no_hf_data_below_ten_metres():
    tech = Part97(licence=Licence.TECHNICIAN)
    with pytest.raises(NotPermitted, match=r"part97 placement"):
        tech.check(em(14105, 500), control=Control.LOCAL)
    tech.check(em(28125, 500, power_w=100), control=Control.LOCAL)


@pytest.mark.parametrize("licence", list(Licence))
@pytest.mark.parametrize("control", list(Control))
def test_six_metre_data_including_automatic_calls(licence, control):
    station = Part97(licence)
    station.check(centred(50_330_000, 2750), control=control)
    for centre in (50100.35, 53999.65):
        station.check(em(centre, 500), control=control)
    for centre in (50100.349, 53999.651):
        with pytest.raises(NotPermitted, match="part97 placement"):
            station.check(em(centre, 500), control=control, responding=True)


def test_a_general_is_refused_the_extra_only_segment():
    with pytest.raises(NotPermitted, match=r"part97 placement"):
        GENERAL.check(em(14010, 500), control=Control.LOCAL)
    EXTRA.check(em(14010, 500), control=Control.LOCAL)


def test_one_sixty_metres_is_available():
    """The general setting includes the 160 m data segment."""
    GENERAL.check(em(1840, 500), control=Control.LOCAL)


@pytest.mark.parametrize("licence", list(Licence))
def test_outside_the_amateur_bands_entirely_is_refused_for_everyone(licence):
    with pytest.raises(NotPermitted, match=r"part97 placement"):
        Part97(licence=licence).check(em(13000, 500), control=Control.LOCAL)


@pytest.mark.parametrize("licence,low75,low40,low20,low15", [
    ("general", 3800, 7175, 14225, 21275),
    ("advanced", 3700, 7125, 14175, 21225),
    ("extra", 3600, 7125, 14150, 21200),
])
def test_phone_segments_include_the_whole_emission_with_drift(licence, low75, low40, low20, low15):
    station = Part97(licence)
    for lo, hi in [(1800, 2000), (low75, 4000), (low40, 7300), (low20, 14350),
                   (18110, 18168), (low15, 21450), (24930, 24990), (28300, 29700)]:
        for dial, outside in [(lo * 1000 - 200, -1), (hi * 1000 - 2800, 1)]:
            station.check(Emission(dial, 300, 2700, designator="2K40J3E"), control=Control.LOCAL)
            with pytest.raises(NotPermitted, match=f"phone segments.*licence={licence}.*Nearest"):
                station.check(Emission(dial + outside, 300, 2700, designator="2K40J3E"), control=Control.LOCAL)


def test_voice_and_radev2_use_their_own_sideband_and_passband():
    from hfmodem.contact.digital_voice import RadeV2Waveform
    from hfmodem.contact.waveforms import VoiceWaveform

    def over(wave, dial):
        return Emission(dial, *wave.emission_edges(dial), designator=wave.designator)

    ssb, radev2 = VoiceWaveform(), RadeV2Waveform()
    GENERAL.check(over(ssb, 7_177_800), control=Control.LOCAL)
    with pytest.raises(NotPermitted, match="phone segments.*7.1750"):
        GENERAL.check(over(ssb, 7_177_799), control=Control.LOCAL)
    for control in Control:
        GENERAL.check(over(radev2, 7_178_500), control=control)
        GENERAL.check(over(radev2, 14_236_000), control=control)
        GENERAL.check(over(ssb, 14_225_000), control=control)
        with pytest.raises(NotPermitted, match="phone segments"):
            EXTRA.check(over(radev2, 10_140_000), control=control)
        with pytest.raises(NotPermitted, match="data segments"):
            GENERAL.check(em(14236, 500, technique="voice", designator="500HJ2DE"), control=control)


@pytest.mark.parametrize("designator", ["J3E", "2K40R3E"])
def test_technician_phone_is_ssb_only_on_ten_metres(designator):
    tech = Part97("technician")
    for centre in (28301.3, 28498.7):
        tech.check(em(centre, 2400, designator=designator, power_w=200), control=Control.LOCAL)
    for centre in (28301.299, 28498.701, 14236):
        with pytest.raises(NotPermitted, match="phone segments"):
            tech.check(em(centre, 2400, designator=designator, power_w=5), control=Control.LOCAL)
    for watts in (None, 201):
        with pytest.raises(NotPermitted, match="200 W"):
            tech.check(em(28400, 2400, designator=designator, power_w=watts), control=Control.LOCAL)
    with pytest.raises(NotPermitted, match="phone segment.*J3E and R3E"):
        tech.check(em(28400, 965, designator="965HJ2E", power_w=5), control=Control.LOCAL)
    tech.check(em(50330, 965, designator="965HJ2E"), control=Control.LOCAL)


def test_phone_keeps_the_power_and_sixty_metre_limits():
    GENERAL.check(em(5359, 2400, designator="J3E", power_w=9), control=Control.LOCAL)
    with pytest.raises(NotPermitted, match="automatic control"):
        GENERAL.check(em(5359, 2400, designator="J3E", power_w=9), control=Control.AUTOMATIC)
    for centre, watts in [(5359, 10), (14236, 1501)]:
        with pytest.raises(NotPermitted, match="part97 power"):
            GENERAL.check(em(centre, 2400, designator="J3E", power_w=watts), control=Control.LOCAL)


# --- part97: 60 m segment -----------------------------------------------------

def test_the_sixty_metre_band_is_an_ordinary_data_segment():
    """The profile includes 5351.5–5366.5 kHz as a continuous segment at up to 2.8 kHz."""
    GENERAL.check(em(5359, 2800, power_w=9.15), control=Control.LOCAL)
    EXTRA.check(em(5359, 2800, power_w=9.15), control=Control.LOCAL)


def test_the_retired_fifth_channel_is_now_inside_the_band():
    """A 2800 Hz emission centred at 5358.5 kHz fits inside the profile's 60 m segment."""
    GENERAL.check(em(5358.5, 2800, power_w=5), control=Control.LOCAL)


def test_the_band_edges_hold():
    GENERAL.check(em(5353, 2800, power_w=5), control=Control.LOCAL)
    with pytest.raises(NotPermitted, match=r"part97 placement"):
        GENERAL.check(em(5352.9, 2800, power_w=5), control=Control.LOCAL)
    GENERAL.check(em(5365, 2800, power_w=5), control=Control.LOCAL)
    with pytest.raises(NotPermitted, match=r"part97 placement"):
        GENERAL.check(em(5365.1, 2800, power_w=5), control=Control.LOCAL)


@pytest.mark.parametrize("centre", [5332.0, 5348.0, 5373.0, 5405.0])
def test_the_four_discrete_channels_are_still_not_offered(centre):
    """The profile omits these four channel centres. A fixed 2K80J2D passband
    with the carrier 1.5 kHz below centre needs an exact-placement check;
    a segment table only expresses ranges."""
    with pytest.raises(NotPermitted, match=r"part97 placement"):
        GENERAL.check(em(centre, 2800, power_w=100), control=Control.LOCAL)


def test_the_sixty_metre_band_is_capped_at_nine_point_one_five_watts():
    """The profile compares power_w to 9.15, modelling ERP with a 0 dBd dipole.
    ERP is PEP times linear gain over a dipole; antenna gain is unknown here.
    The refusal must explain that assumption and retain the ERP unit."""
    with pytest.raises(NotPermitted, match=r"9\.15 W ERP.*presumed 0 dBd dipole"):
        GENERAL.check(em(5359, 2800, power_w=100), control=Control.LOCAL)
    with pytest.raises(NotPermitted, match="does not state its power"):
        GENERAL.check(em(5359, 2800), control=Control.LOCAL)


def test_automatic_control_is_still_out_of_the_whole_of_sixty_metres():
    """The profile excludes automatic control on its whole 60 m segment,
    including the narrow-response route."""
    with pytest.raises(NotPermitted, match=r"part97 automatic control"):
        GENERAL.check(em(5359, 2800, power_w=5), control=Control.AUTOMATIC)
    with pytest.raises(NotPermitted, match=r"part97 automatic control"):
        GENERAL.check(em(5359, 500, power_w=5), control=Control.AUTOMATIC,
                      responding=True)


def test_a_technician_has_no_sixty_metres():
    """The technician setting omits the 60 m segment."""
    with pytest.raises(NotPermitted, match=r"part97 placement"):
        Part97(licence=Licence.TECHNICIAN).check(
            em(5359, 2800, power_w=5), control=Control.LOCAL)


# --- part97: power ------------------------------------------------------------

def test_thirty_metres_is_capped_at_200_watts():
    """The selected profile applies a 200 W ceiling on 30 m."""
    GENERAL.check(em(10145, 500, power_w=100), control=Control.LOCAL)
    with pytest.raises(NotPermitted, match=r"part97 power"):
        GENERAL.check(em(10145, 500, power_w=500), control=Control.LOCAL)


def test_a_power_limited_band_refuses_an_emission_that_will_not_say():
    with pytest.raises(NotPermitted, match="does not state its power"):
        GENERAL.check(em(10145, 500), control=Control.LOCAL)


def test_a_technician_is_capped_on_the_bands_the_rule_names():
    tech = Part97(licence=Licence.TECHNICIAN)
    tech.check(em(28125, 500, power_w=200), control=Control.LOCAL)
    with pytest.raises(NotPermitted, match=r"part97 power"):
        tech.check(em(28125, 500, power_w=1000), control=Control.LOCAL)


# --- part97: automatic control ------------------------------------------------

def test_local_control_is_not_confined_to_the_automatic_sub_bands():
    GENERAL.check(em(14080, 2300), control=Control.LOCAL)


def test_automatic_control_is_confined():
    with pytest.raises(NotPermitted, match=r"part97 automatic control"):
        GENERAL.check(em(14080, 2300), control=Control.AUTOMATIC)


def test_the_narrow_sub_bands_are_what_actually_bite():
    """7.100–7.105 and 18.105–18.110 are 5 kHz wide."""
    GENERAL.check(em(7104, 500), control=Control.AUTOMATIC)
    with pytest.raises(NotPermitted, match=r"part97 automatic control"):
        GENERAL.check(em(7104, 2300), control=Control.AUTOMATIC)
    for bw in (500, 2300, 2750):
        GENERAL.check(em(14110, bw), control=Control.AUTOMATIC)


def test_an_emission_may_not_straddle_the_gap_at_14_100():
    """The profile lists 14.0950–14.0995 and 14.1005–14.112 MHz separately.
    Merging them would lose the 1 kHz gap in its automatic-control check."""
    with pytest.raises(NotPermitted, match=r"part97 automatic control"):
        GENERAL.check(em(14100, 2300), control=Control.AUTOMATIC)


def test_responding_narrow_is_allowed_outside_the_sub_bands():
    GENERAL.check(em(14080, 500), control=Control.AUTOMATIC, responding=True)
    with pytest.raises(NotPermitted, match="exceeds"):
        GENERAL.check(em(14080, 2300), control=Control.AUTOMATIC, responding=True)


def test_the_profile_name_is_not_caller_settable():
    """It is what a log says the selected profile was. It should not be an argument."""
    with pytest.raises(TypeError):
        Part97(licence=Licence.GENERAL, name="part97-audited")


def test_a_capped_band_is_reachable_once_the_station_states_its_power():
    """The profile selects 200 W PEP on 30 m and refuses an emission
    that does not say what it runs — the alternative is an unknown amount into a
    limited band.

    But there was no way to say it. No configuration key, nothing passing one, so
    every protocol was refused on 30 m and no setting could fix it: a profile limit
    with no way to supply the required value, which reads to an operator as a broken radio.
    """
    import tomllib
    from pathlib import Path
    from hfmodem.core import config
    from hfmodem.station.link import LINKS
    root = Path(__file__).resolve().parents[5]
    raw = tomllib.loads((root / "examples" / "station.toml").read_text())
    raw["rig"]["power_w"] = 100.0
    cfg = config.parse(raw)
    assert cfg.rig.power_w == 100.0, "the key exists but did not parse"

    p = profile("part97", licence="general")
    dial = 10_145_500 - 1500                       # a 30 m gateway, centre minus offset
    for name, cls in LINKS.items():
        stated = cls.waveform.emission(dial, power_w=cfg.rig.power_w)
        p.check(stated, control=Control.AUTOMATIC, responding=False)

        silent = cls.waveform.emission(dial)
        with pytest.raises(NotPermitted, match="part97 power"):
            p.check(silent, control=Control.AUTOMATIC, responding=False)

        with pytest.raises(NotPermitted, match="part97 power"):
            p.check(cls.waveform.emission(dial, power_w=500.0),
                    control=Control.AUTOMATIC, responding=False)


def test_norav2_uses_its_own_phone_edges():
    from hfmodem.contact.waveforms import select_waveform
    wave = select_waveform('norav2')
    assert wave.sideband(7_177_000) == 'USB' and wave.designator == '800HJ2E'
    assert wave.emission_edges(None) == (1100, 1900)
    for dial in (7_174_000, 14_348_000):
        GENERAL.check(Emission(dial, *wave.emission_edges(dial), designator=wave.designator), control=Control.LOCAL)
    for dial in (7_173_999, 14_348_001, 10_140_000):
        with pytest.raises(NotPermitted, match='phone segments'):
            GENERAL.check(Emission(dial, *wave.emission_edges(dial), designator=wave.designator), control=Control.LOCAL)


def test_pacev1_uses_the_phone_segments():
    from hfmodem.contact.waveforms import select_waveform
    wave = select_waveform('pacev1')
    assert wave.sideband(7_177_000) == 'USB' and wave.designator == '600HJ2E'
    assert wave.emission_edges(None) == (1200, 1800)
    for dial in (7_177_000, 14_236_000):
        GENERAL.check(Emission(dial, *wave.emission_edges(dial), designator=wave.designator), control=Control.LOCAL)
    with pytest.raises(NotPermitted, match='phone segments'):
        GENERAL.check(Emission(10_140_000, *wave.emission_edges(None), designator=wave.designator), control=Control.LOCAL)
