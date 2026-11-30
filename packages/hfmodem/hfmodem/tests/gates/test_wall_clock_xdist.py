# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A `wall_clock` test is a visible skip under xdist and runs everywhere else.

The inner session takes the repo-root conftest's hooks the way a package
conftest does, so the pin covers the one implementation every rootdir shares.
"""
import os
import re
import subprocess
import sys
import textwrap

import pytest

from hfmodem.tests import hermetic
from hfmodem.tests.evidence import TREE

REASON = "wall_clock runs serially at nice 0 (heavy-int wallclock slot)"

pytestmark = pytest.mark.skipif(not (TREE / "conftest.py").is_file(),
                                reason="needs the repo-root conftest (source checkout only)")


def _session(tmp_path, *args, **env):
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers =\n    wall_clock: budgeted\n")
    (tmp_path / "conftest.py").write_text(textwrap.dedent(f"""
        import importlib.util
        _spec = importlib.util.spec_from_file_location("_repo_conftest", {str(TREE / "conftest.py")!r})
        _repo = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_repo)
        pytest_collection_modifyitems = _repo.pytest_collection_modifyitems
    """))
    (tmp_path / "test_inner.py").write_text(textwrap.dedent("""
        import pytest

        @pytest.mark.wall_clock
        def test_budgeted():
            pass

        def test_plain():
            pass
    """))
    child = {**os.environ, **env}
    argv = [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
            "-p", "no:randomly", *args, str(tmp_path)]
    hermetic.guard.admit(argv, child)
    r = subprocess.run(argv, cwd=tmp_path, env=child, capture_output=True, text=True, timeout=120)
    return r.returncode, r.stdout + r.stderr


def test_under_xdist_a_wall_clock_test_is_skipped_with_the_serial_slot_reason(tmp_path):
    code, out = _session(tmp_path, "-n", "2")
    assert code == 0, out
    assert "1 passed, 1 skipped" in out, out
    assert re.search(rf"SKIPPED \[1\] \S*test_inner\.py:\d+: {re.escape(REASON)}$", out, re.M), out


def test_without_xdist_a_wall_clock_test_runs_even_from_inside_a_worker(tmp_path):
    code, out = _session(tmp_path, PYTEST_XDIST_WORKER="gw0")
    assert code == 0, out
    assert "2 passed" in out and "skipped" not in out, out
