# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"Sign the logbook's completed contacts for LoTW and upload them, without TQSL."
import argparse
from datetime import UTC, date, datetime
from pathlib import Path


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--p12', type=Path, required=True, help='callsign certificate exported from TQSL')
    ap.add_argument('--locations', type=Path, required=True, help='JSON station locations keyed by grid, with DXCC and GRIDSQUARE')
    ap.add_argument('--root', type=Path, default=None, help='operator data directory')
    ap.add_argument('--since', type=date.fromisoformat, help='only QSOs on or after this UTC date')
    ap.add_argument('--limit', type=int, help='sign at most this many (the oldest new ones)')
    ap.add_argument('--out', type=Path, default=Path(f'lotw-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.tq8'))
    ap.add_argument('--upload', action='store_true', help='send to LoTW after confirmation')
    return ap
