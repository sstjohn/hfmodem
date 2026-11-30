# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.kestrel import banks

from . import synthetic


@pytest.fixture(autouse=True)
def builtin_process_bank():
    assert banks.current() is banks.BUILTIN, 'a test left a bank installed'
    yield
    banks.install(banks.BUILTIN)


@pytest.fixture(scope='session')
def alternate():
    return synthetic.bank()
