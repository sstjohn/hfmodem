# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""ENTRYType, the experiment knob for the NC3Z A/B: the P3 entry's declared data type.

KJ5XF's recorded PACTOR chat entry, which NC3Z acquired on air on 12-11,
is status 0x12 -- seq 2,
type 4, PMC German -- over info 0f8f87c7c3. Ours is 0x1a, type 6, over the same info.
"""
import pytest

from hfmodem.shrike import compress, spec
from hfmodem.shrike.ptc import Protocol
from hfmodem.tests.test_pending_terminal_grant import _connected, _grant

KJ5XF_ENTRY_STATUS, KJ5XF_ENTRY_INFO = 0x12, bytes.fromhex('0f8f87c7c3')


def keyed_entry(*commands):
    host, seam = _connected()
    for command in commands:
        assert host._command(command) == b''
    _grant(host)
    assert host.protocol is Protocol.PACTOR3 and host.arq.entry_pending
    entries = [args for name, args, _ in seam.calls if name == 'send_entry_packet']
    assert entries
    sl, field, status = entries[-1]
    return sl, field, status


def test_entry_type_4_keys_kj5xfs_entry_status_over_the_same_field():
    sl, field, status = keyed_entry('ENTRYT 4')
    assert (sl, field, status) == (1, b'', KJ5XF_ENTRY_STATUS)
    assert status & spec.STATUS_SEQ == 2 and status >> 2 & 7 == 4
    # The renderer fills the empty field with the template, whose first five
    # bytes are KJ5XF's info; it reads empty under type 4 as under type 6.
    assert spec.TEMPLATE[:5] == KJ5XF_ENTRY_INFO
    assert (compress.decompress(KJ5XF_ENTRY_INFO, 4, Protocol.PACTOR3)
            == compress.decompress(KJ5XF_ENTRY_INFO, 6, Protocol.PACTOR3) == b'')


@pytest.mark.parametrize('commands', [(), ('ENTRYT 4', 'ENTRYT 6')])
def test_without_the_knob_or_once_restored_the_entry_is_0x1a(commands):
    assert keyed_entry(*commands) == (1, b'', 0x1a)


def test_entry_type_takes_4_or_6_only():
    host, _ = _connected()
    assert host._command('ENTRYT 1').startswith(b'*** ERROR: ENTRYType must be 4 or 6')
    assert 'ENTRYTYPE' not in host.settings
