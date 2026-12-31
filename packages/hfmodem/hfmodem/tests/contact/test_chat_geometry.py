# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import asdict, replace
import json

import pytest

from hfmodem.contact.chat_channels import Channel, Channels
from hfmodem.contact.chat_geometry import FORMS, TransmitForm, modem_caps, placement
from hfmodem.contact.chat_roam import bands, builtin
from hfmodem.contact.vchat import CALLING_HZ, DEFAULT_CODEC
from hfmodem.contact.pchat import CALLING_HZ as PCHAT_HZ


@pytest.mark.parametrize('band', CALLING_HZ)
@pytest.mark.parametrize('form', [f for f in FORMS.values() if f.nominal_hz <= 500])
def test_every_narrow_form_fits_every_narrow_chat_slot(band, form):
    channel = builtin(f'varac{band}')
    for _, dial in channel.slot_dials:
        assert placement(channel, form, dial) == []


def test_builtins_keep_wire_slot_numbers_and_physical_offsets():
    for prefix, calling, width, spacing, cf in (
        ('varac', CALLING_HZ, 500, 750, 'vara-500-cq'),
        ('scl', PCHAT_HZ, 2500, 2500, 'p4-wide'),
    ):
        for band, dial in calling.items():
            channel = builtin(f'{prefix}{band}')
            assert (channel.dial_hz, channel.calling_hz) == (dial, dial)
            assert (channel.slot_width_hz, channel.spacing_hz, channel.cf_widest) == (width, spacing, cf)
            assert channel.slot_numbers == DEFAULT_CODEC.slots
            assert tuple((hz - dial) // spacing for _, hz in channel.slot_dials) == (-1, -2, -3, -4, -5, 1, 2, 3, 4, 5)
            assert channel.slot_dials == tuple((n, dial + DEFAULT_CODEC.offset_hz(n, spacing))
                                          for n in DEFAULT_CODEC.slots)


def test_wide_chat_cf_protects_the_p4_extent_at_plus_750():
    channel = builtin('scl20')
    form = FORMS['p1-unproto-200']
    warnings = placement(channel, form, channel.dial_hz + 750)
    assert any('overlaps' in w and 'P4 wide on the calling frequency' in w for w in warnings)
    assert any(w.startswith('slot conventions:') for w in warnings)
    assert not any('allows' in w or 'this channel has' in w for w in warnings)
    assert placement(channel, form, channel.dial_hz) == []
    for _, dial in channel.slot_dials:
        assert placement(channel, form, dial) == []
    assert tuple(channel.dial_hz + 1500 + edge for edge in FORMS[channel.cf_widest].extent_hz) == (
        channel.dial_hz + 360, channel.dial_hz + 2610)


@pytest.mark.parametrize('form', [f for f in FORMS.values() if f.nominal_hz > 500])
def test_wide_forms_warn_about_narrow_chat_ceiling(form):
    channel = builtin('varac40')
    assert placement(channel, form, channel.slot_dials[0][1])[0] == (
        f'{form.name} is {form.nominal_hz} Hz wide; {channel.id} allows 500 Hz')


def test_checks_run_in_order_and_warn_without_changing_channel():
    channel = builtin('varac40')
    before = asdict(channel)
    warnings = placement(channel, 'p4-wide', channel.dial_hz + 751)
    assert warnings[0] == f'P4 wide is 2400 Hz wide; {channel.id} allows 500 Hz'
    assert any('overlaps slot ' in w for w in warnings[1:-1])
    assert warnings[-1].startswith('slot conventions:')
    assert asdict(channel) == before


@pytest.mark.parametrize('band', bands())
def test_caps_per_builtin_channel(band):
    if band in CALLING_HZ:
        assert modem_caps(builtin(f'varac{band}')) == dict(
            vara='BW500', ardop='500MAX', pactor=1, mercury='BW500', data2g='BW500', aether='BW500', ion=None, modem73=None, ohf2800='BW500',
             js8=50, rpr='BW500', packet='BW500', sitor=500, sabir='BW500')
    if band in PCHAT_HZ:
        assert modem_caps(builtin(f'scl{band}')) == dict(
            vara='BW2300', ardop='2000MAX', pactor=4, mercury='BW2300', data2g='BW1200', aether='BW500', ion=None, modem73=None, ohf2800='BW500',
             js8=50, rpr='BW500', packet='BW500', sitor=500, sabir='BW1500')


def test_pactor_two_leaves_room_for_the_opening_call():
    channel = builtin('vchat20')
    assert modem_caps(channel)['pactor'] == 1
    assert modem_caps(channel, answer_bw=500)['pactor'] == 2
    assert modem_caps(replace(channel, spacing_hz=500), answer_bw=500)['pactor'] == 1


def test_caps_use_measured_edges_as_well_as_nominal_class():
    channel = replace(builtin('scl20'), slot_width_hz=2750, spacing_hz=3000)
    assert modem_caps(channel)['vara'] == 'BW2750'
    assert modem_caps(channel)['mercury'] == 'BW2750'
    cramped = replace(channel, spacing_hz=2000)
    assert modem_caps(cramped) == dict(
        vara='BW500', ardop='1000MAX', pactor=1, mercury='BW500', data2g='BW500', aether='BW500', ion=None, modem73=None, ohf2800='BW500',
             js8=50, rpr='BW500', packet='BW500', sitor=500, sabir='BW500')
    assert modem_caps(replace(channel, slot_width_hz=100, spacing_hz=750)) == dict.fromkeys(
        ('vara', 'ardop', 'pactor', 'mercury', 'data2g', 'aether', 'ion', 'ohf2800', 'modem73', 'rpr', 'packet', 'sitor', 'sabir')) | {'js8': 50}


def test_extent_bound_and_neighbour_windows_include_asymmetric_edges():
    channel = builtin('varac20')
    dial = channel.slot_dials[-1][1]
    edge = TransmitForm('edge', 'ardop', 500, (-110, 500))
    assert placement(channel, edge, dial) == []
    assert placement(channel, replace(edge, extent_hz=(-110, 501)), dial)[0] == (
        'edge takes 1390-2001 Hz, outside the 1000-2000 Hz this channel has')
    # A changed slot may be closer than the regular raster.
    channel = replace(channel, slots=((11, channel.dial_hz + 750), (12, channel.dial_hz + 1200)))
    assert any('slot 12' in w for w in placement(channel, '4FSK.500.100', channel.slot_dials[0][1]))


def test_vara_offsets_use_ten_hz_units_and_still_check_neighbours():
    channel = builtin('varac20')
    dial = channel.slot_dials[-1][1]
    assert placement(channel, 'vara-500-cq', dial + 10) == []
    assert any(w.startswith('slot conventions:') for w in placement(channel, 'vara-500-cq', dial + 1))
    assert any(w.startswith('slot conventions:') for w in placement(channel, 'p1-unproto-100', dial + 10))


@pytest.mark.parametrize('name', ['varac40', 'scl20'])
def test_old_saved_channels_get_builtin_geometry_and_keep_identity(tmp_path, name):
    channel = builtin(name)
    row = asdict(channel)
    for field in ('slot_width_hz', 'spacing_hz', 'cf_widest'):
        del row[field]
    if name.startswith('scl'):
        row['slots'] = []
        row['profile'] = 'scl'
    row['id'] = 'saved'
    path = tmp_path / 'channels.json'
    path.write_text(json.dumps(dict(version=1, channels=[row])))
    store = Channels(path)
    assert store.select('saved') == replace(channel, id='saved')
    store.save(replace(store.selected, spacing_hz=3000, slot_width_hz=2000, cf_widest='ardop-2000',
                       revision=2))
    assert Channels(path).select('saved') == store.entries['saved']


def test_saved_geometry_does_not_restrict_the_default_mode(tmp_path):
    channel = replace(builtin('varac40'), protocol='pactor', profile='pchat')
    assert channel.profile_for('vara') == 'vchat'
    assert channel.profile_for('pactor') == 'pchat'
    assert channel.profile_for('ardop') == 'achat'
    assert placement(channel, '4FSK.500.100', channel.slot_dials[-1][1]) == []
    store = Channels(tmp_path / 'channels.json')
    store.save(channel)
    assert Channels(store.path).select(channel.id) == channel


def test_a_saved_channel_can_override_the_calling_and_slot_plan():
    channel = replace(builtin('varac20'), calling_hz=14120000, dial_hz=14120000,
                      slots=((1, 14117500),), slot_width_hz=2500, spacing_hz=2500, cf_widest='p4-wide')
    assert placement(channel, 'p4-wide', channel.slot_dials[0][1]) == []
    with pytest.raises(ValueError, match='profile'):
        replace(channel, profile='pchat')


def test_a_wider_cf_override_keeps_its_full_extent():
    channel = replace(builtin('varac20'), cf_widest='vara-2750')
    assert any('overlaps VARA 2750 on the calling frequency' in w for w in placement(channel, 'p1-unproto-100', channel.slot_dials[0][1]))


def test_an_old_custom_plan_without_slots_keeps_its_explicit_empty_plan(tmp_path):
    row = asdict(Channel('agreed', 'vara', 20, 14120000, 14120000, 'vchat'))
    for field in ('slot_width_hz', 'spacing_hz', 'cf_widest'):
        del row[field]
    path = tmp_path / 'channels.json'
    path.write_text(json.dumps(dict(version=1, channels=[row])))
    channel = Channels(path).select('agreed')
    assert channel.slots == ()
    assert (channel.slot_width_hz, channel.spacing_hz) == (500, 750)


def test_pactor_chat_keeps_an_empty_slot_plan_while_placement_sees_wide_chat_slots():
    channel = builtin('scl20')
    assert channel.slots == ()
    assert [hz - channel.calling_hz for _, hz in channel.slot_dials] == [
        -2500, -5000, -7500, -10000, -12500, 2500, 5000, 7500, 10000, 12500]
    assert any('P4 wide on the calling frequency' in w for w in placement(channel, '4FSK.500.100', channel.calling_hz + 750))


def test_generated_slots_warn_when_the_dial_or_emission_crosses_the_band_edge():
    channel = Channel('edge20', 'vara', 20, 14_347_000, 14_347_000, 'vchat')
    assert channel.slots == ()
    assert dict(channel.slot_dials)[15] == 14_350_750
    assert placement(channel, '4FSK.500.100', 14_350_750) == [
        'band edge: ARDOP FEC 4FSK.500.100 at 14350750 Hz does not fit the 20 m band']
    assert any(w.startswith('band edge:') for w in placement(
        channel, '4FSK.500.100', dict(channel.slot_dials)[12]))
    assert placement(channel, '4FSK.500.100', dict(channel.slot_dials)[11]) == []
    bottom = replace(channel, dial_hz=14_000_000, calling_hz=14_000_000)
    assert any(w.startswith('band edge:') for w in placement(
        bottom, '4FSK.500.100', dict(bottom.slot_dials)[1]))


def test_sabir_uses_only_forms_inside_the_slot_and_neighbour_windows():
    from hfmodem.contact.chat_channels import CARRIERS
    mode = CARRIERS['sabir']
    narrow, wide = builtin('vchat20'), builtin('pchat20')
    assert mode.ceiling(narrow) == 'BW500'
    assert mode.ceiling(wide) == 'BW1500'
    assert mode.ceiling(replace(wide, slot_width_hz=2750, spacing_hz=3000)) == 'BW2750'
    assert mode.ceiling(replace(narrow, slot_width_hz=200)) is None
    for _, dial in narrow.slot_dials:
        assert not placement(narrow, mode.form('call', 500), dial)
        assert placement(narrow, mode.form('call', 1500), dial)
