# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import os

import pytest

from hfmodem.kahu import tables
from hfmodem.tests import hermetic


@pytest.fixture(autouse=True)
def pexit_compiler(monkeypatch):
    command = tables._compiler_command

    def admitted(library):
        argv = command(library)
        hermetic.guard.admit(argv, os.environ, exact=True)
        return argv

    monkeypatch.setattr(tables, '_compiler_command', admitted)
