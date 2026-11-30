# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Operator macOS gates; run under the BBS lane/heavy locks."""
import os
from pathlib import Path

import pytest

from hfmodem.bbs.recipes.lord_smoke import Realm
from hfmodem.bbs.recipes import lord_acceptance as acceptance
from .lord_runtime_helpers import skip_native_lord_if_guarded

INSTALL=os.environ.get('HFMODEM_BBS_LORD_INSTALL')
pytestmark=pytest.mark.skipif(not INSTALL,reason='BLOCKING M2 acceptance requires operator HFMODEM_BBS_LORD_INSTALL; run on macOS under lane/heavy locks')


@pytest.fixture(autouse=True)
def native_lord():
    skip_native_lord_if_guarded()


@pytest.fixture
def realm(tmp_path):
    with Realm(Path(INSTALL),tmp_path) as realm:
        yield realm


def test_real_shared_realm_a_b_a_and_kill_a_enter_b(realm):
    acceptance.check_shared_realm_a_b_a_and_kill_a_enter_b(realm)


@pytest.mark.parametrize('shop', ['armour','weapons','healer','bank'])
def test_real_nonexpert_shop_progression_and_reentry(realm,shop):
    acceptance.check_nonexpert_shop_progression_and_reentry(realm,shop)


def test_real_mail_logical_lines_projection_wrapping_and_blank(realm):
    acceptance.check_mail_logical_lines_projection_wrapping_and_blank(realm)


def test_real_no_local_idle_timer_and_deadline_wins(realm):
    acceptance.check_no_local_idle_timer_and_deadline_wins(realm)


def test_real_mail_hello_blank_and_projection_through_stream(tmp_path):
    acceptance.check_mail_hello_blank_and_projection_through_stream(Path(INSTALL),tmp_path)


def test_real_bbs_idle_authority_during_delivery_paging_then_idle(tmp_path):
    acceptance.check_bbs_idle_authority_during_delivery_paging_then_idle(Path(INSTALL),tmp_path)
