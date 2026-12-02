# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A callsign is packed and reported in its on-air spelling: a numeric SSID
without leading zeros, and the four letter SSIDs T, R, X and L as codes 16 to 19.
It keys bursts and trailers as dialled.

The host takes ``-01`` and ``-19`` as a VARA HF station does; ``-19`` and
``-L`` are one SSID."""
import pytest

from hfmodem.kestrel.vara import vara_frames as F

SPELLINGS = [('W1AW-01', 'W1AW-1'), ('w1aw-7', 'W1AW-7'), ('W1AW-T', 'W1AW-T'),
             ('W1AW-16', 'W1AW-T'), ('W1AW-17', 'W1AW-R'), ('W1AW-18', 'W1AW-X'),
             ('W1AW-19', 'W1AW-L'), ('W1AW-15', 'W1AW-15'), ('W1AW', 'W1AW')]


@pytest.mark.parametrize('spelled,on_air', SPELLINGS)
def test_the_on_air_spelling(spelled, on_air):
    assert F.on_air_callsign(spelled) == on_air


@pytest.mark.parametrize('ssid,code', [('T', 16), ('R', 17), ('X', 18), ('L', 19), ('1', 1),
                                       ('01', 1), ('15', 15), ('19', 19)])
def test_the_ssid_packs_its_code_and_unpacks_on_air(ssid, code):
    setup = F.link_setup_frame(f'N0CALL-{ssid}', '500', level=4)
    assert setup[5] & 0x3F == code
    assert F.caller_from_link_setup(setup) == F.on_air_callsign(f'N0CALL-{ssid}')
    assert F.is_link_setup(setup)


def test_a_zero_padded_ssid_keys_its_dialled_spelling():
    """Both open VARA-compatible peers key W1AW-01 apart from W1AW-1, and a
    link where both ends spell it -01 connects only so (interop kits, 2026-11-30)."""
    kind = F.for_bw(F.SESSION_LINK_SETUP_NAK, '500')
    assert F.payload_bins('W1AW-01', kind) != F.payload_bins('W1AW-1', kind)


@pytest.mark.parametrize('call', ['N0CALL', 'N0CALL-1', 'N0CALL-15', 'N0CALL-19', 'N0CALL-T',
                                  'N0CALL-L', 'N0CALL1R', 'n0call', 'ABCDEFG-9', 'N0CALL-01',
                                  'N0CALL-X'])
def test_valid_host_calls(call):
    assert F.valid_callsign(call)


@pytest.mark.parametrize('call', ['N0CALL-0', 'N0CALL-', 'N0CALL-20', 'N0CALL-A', 'N0/CALL',
                                  'N0CALLXYZ', 'N0CALL-1A', ''])
def test_invalid_host_calls(call):
    assert not F.valid_callsign(call)


def test_connected_names_the_caller_as_packed_and_the_called_as_dialled():
    """The caller's call comes off the link-setup in its packed spelling; the
    called station's is the MYCALL or the dialled one, as the open peer reports."""
    from .test_varac_answer_1020 import host
    session, modem, cmd, _ = host()
    modem.station.io.connected('KD9ABC-01', 'N1XYZ-01', '2300')
    assert b'CONNECTED KD9ABC-1 N1XYZ-01 2300\r' in cmd.data
