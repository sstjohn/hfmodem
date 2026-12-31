# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from importlib.resources import files
from pkgutil import resolve_name
import tomllib


def compat():
    rows = tomllib.loads(files('hfmodem').joinpath('compat.toml').read_text(encoding='utf-8'))
    del rows['checked']
    return rows


def test_protocol_versions():
    rows = compat()
    pinned = {key for key, row in rows.items() if 'pin' in row}
    assert pinned >= {'data2g', 'aether', 'mercury', 'sabir'}
    for key in pinned:
        row = rows[key]
        assert str(resolve_name(row['pin'])) == row['speaks'], key


def test_other_versions_sent_over_the_air():
    from hfmodem.osprey import frames
    from hfmodem.peregrine import pdu
    from hfmodem.sabir.arq import wire
    from hfmodem.sabir.frame import datagram, reporting

    rows = compat()
    assert frames.REVISION == rows['mercury']['revision']
    sabir = rows['sabir']
    assert wire.PROBE_VERSION == sabir['probe']
    assert datagram.VERSION == sabir['datagram']
    assert wire.DatagramHeader(1, 1, 1, 1, bytes(8)).pack()[1] == sabir['header']
    assert reporting.PropagationReport(0, 7100000, 0, 'EN61').pack()[0] == sabir['report']
    assert pdu.Squitter.version == rows['hfdl']['squitter']
    assert pdu.Performance.version == rows['hfdl']['performance']
