# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import os
from pathlib import Path
import shutil

import pytest

from hfmodem.bbs.recipes import lord_hook

SOURCE=os.environ.get('HFMODEM_BBS_LORD_SOURCE')
INSTALL=os.environ.get('HFMODEM_BBS_LORD_INSTALL')


@pytest.fixture
def patched(tmp_path):
    if not SOURCE: pytest.skip('M2 hook gate requires operator HFMODEM_BBS_LORD_SOURCE (pinned source directory)')
    target=tmp_path/'source'
    shutil.copytree(SOURCE,target,ignore=shutil.ignore_patterns('node_modules','.git'))
    lord_hook.apply(target)
    return target


def test_exact_edits_fail_atomically_on_drift(tmp_path):
    if not SOURCE: pytest.skip('M2 source drift gate requires HFMODEM_BBS_LORD_SOURCE')
    shutil.copytree(SOURCE,tmp_path/'source',ignore=shutil.ignore_patterns('node_modules','.git'))
    root=tmp_path/'source'
    path=root/'src/core/Mail.ts'
    path.write_text(path.read_text()+'\n')
    before={str(p.relative_to(root)):p.read_bytes() for p in root.rglob('*.ts')}
    with pytest.raises(ValueError,match='drift'): lord_hook.apply(root)
    assert before=={str(p.relative_to(root)):p.read_bytes() for p in root.rglob('*.ts')}


@pytest.mark.parametrize('site',range(11))
def test_all_pause_sites_are_patched(patched,site):
    path,read=lord_hook.PAUSES[site]
    source=(patched/path).read_text()
    assert read in source
    assert 'hfRequest' in source


@pytest.mark.parametrize('site',range(11))
def test_all_pause_sites_have_one_outer_owner(patched,site):
    from .lord_runtime_helpers import skip_native_lord_if_guarded
    skip_native_lord_if_guarded()
    if not INSTALL: pytest.skip('native hook proof requires HFMODEM_BBS_LORD_INSTALL')
    from hfmodem.bbs.recipes import lord_hook_checks
    lord_hook_checks.check_all_pause_sites_have_one_outer_owner(patched,Path(INSTALL),site)


def test_owner_nesting_retries_buffered_input_and_finally(patched):
    from .lord_runtime_helpers import skip_native_lord_if_guarded
    skip_native_lord_if_guarded()
    if not INSTALL: pytest.skip('native hook proof requires HFMODEM_BBS_LORD_INSTALL')
    from hfmodem.bbs.recipes import lord_hook_checks
    lord_hook_checks.check_owner_nesting_retries_buffered_input_and_finally(patched,Path(INSTALL))


@pytest.mark.parametrize('editor', ['door','console','websocket','stdio','auth','god','mail'])
def test_editor_helpers_consume_through_cr_and_release_owner(patched,editor):
    from .lord_runtime_helpers import skip_native_lord_if_guarded
    skip_native_lord_if_guarded()
    if not INSTALL: pytest.skip('native hook proof requires HFMODEM_BBS_LORD_INSTALL')
    from hfmodem.bbs.recipes import lord_hook_checks
    lord_hook_checks.check_editor_helpers_consume_through_cr_and_release_owner(patched,Path(INSTALL),editor)


def test_hook_disables_only_local_idle_and_skips_intro_probe(patched):
    source=(patched/'src/core/io/Input.ts').read_text()
    assert "!hfEnabled && now - startTime >= this.timeout" in source
    assert 'tl < 1' in source and 'this.user.noTimeout = true' not in source
    assert 'hfLine(this.session)' in source
    assert 'if (hfEnabled) return;' in (patched/'src/core/Game.ts').read_text()
    assert '!hfEnabled && await ctx.io.detectRip(5000)' in (patched/'door.ts').read_text()


def test_mail_wrap_preserves_whitespace_and_real_line_termination(patched):
    from .lord_runtime_helpers import skip_native_lord_if_guarded
    skip_native_lord_if_guarded()
    if not INSTALL: pytest.skip('native hook proof requires HFMODEM_BBS_LORD_INSTALL')
    from hfmodem.bbs.recipes import lord_hook_checks
    lord_hook_checks.check_mail_wrap_preserves_whitespace_and_real_line_termination(patched,Path(INSTALL))


def test_more_checks_mail_before_pause_and_early_return_emits_no_pause(patched):
    from .lord_runtime_helpers import skip_native_lord_if_guarded
    skip_native_lord_if_guarded()
    if not INSTALL: pytest.skip('native hook proof requires HFMODEM_BBS_LORD_INSTALL')
    from hfmodem.bbs.recipes import lord_hook_checks
    lord_hook_checks.check_more_checks_mail_before_pause_and_early_return_emits_no_pause(patched,Path(INSTALL))
