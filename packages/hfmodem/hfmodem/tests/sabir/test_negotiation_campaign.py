# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from pathlib import Path

from hfmodem.sabir.sim import negotiation_campaign


def test_the_campaign_prints_its_table_and_writes_no_file(monkeypatch, capsys):
    def write(self, *args, **kwargs):
        raise AssertionError(f'wrote {self}')
    monkeypatch.setattr(Path, 'write_text', write)
    monkeypatch.setattr(negotiation_campaign, 'handshake', lambda *args: dict(ok=True, air=1., idle=0., elapsed=1.5))
    negotiation_campaign.main()
    table = capsys.readouterr().out.splitlines()
    assert sum('10/10' in line for line in table) == 10
