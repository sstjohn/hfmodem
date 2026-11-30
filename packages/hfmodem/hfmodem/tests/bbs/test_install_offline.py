# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline command diagnostics; runnable with stdlib unittest as well as pytest."""
from pathlib import Path
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from hfmodem.bbs.install import InstallError, run_offline


class OfflineCommandTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.cwd = Path(self.temporary.name)
        # run_offline intentionally strips the operator environment. Only this
        # test's Python fixtures inherit the guard startup and test identity.
        run = subprocess.run
        def protected_python(argv, **kwargs):
            self.assertEqual(Path(argv[0]).resolve(), Path(sys.executable).resolve())
            kwargs['env'].update({key: os.environ[key] for key in
                                 ('PYTHONPATH', 'HERMETIC_WORK', 'HERMETIC_TAG') if key in os.environ})
            return run(argv, **kwargs)
        self.runner = self.enterContext(patch('hfmodem.bbs.install.subprocess.run', side_effect=protected_python))

    def test_failure_reports_command_and_last_40_stderr_lines(self):
        script = self.cwd / "failed build.py"
        script.write_text(
            "import sys\n"
            "print('stdout must not displace stderr')\n"
            "for i in range(60): print(f'diagnostic-{i:02d}', file=sys.stderr)\n"
            "sys.exit(7)\n"
        )
        command = [sys.executable, str(script)]
        with self.assertRaises(InstallError) as raised:
            run_offline(command, cwd=self.cwd)
        message = str(raised.exception)
        self.assertIn(shlex.join(command), message)
        self.assertIn("exit status 7", message)
        self.assertEqual(message.split("at most 16 KiB):\n")[1].splitlines(),
                         [f"diagnostic-{i:02d}" for i in range(20, 60)])
        self.assertNotIn("stdout must not displace stderr", message)
        self.assertIsInstance(raised.exception.__cause__, subprocess.CalledProcessError)

    def test_single_long_stderr_line_is_bounded(self):
        with self.assertRaises(InstallError) as raised:
            run_offline([sys.executable, "-c",
                         "import sys; sys.stderr.write('x'*100000+'END'); sys.exit(1)"],
                        cwd=self.cwd)
        self.assertIn("at most 16 KiB):\n", str(raised.exception))
        tail = str(raised.exception).split("at most 16 KiB):\n", 1)[1]
        self.assertLessEqual(len(tail), 16384)
        self.assertTrue(tail.endswith("END"))

    def test_launch_error_reports_command_and_cause(self):
        command = [str(self.cwd / "missing compiler")]
        # Exercise the launch-error formatter without attempting an opaque
        # native launch, which the hermetic guard correctly refuses.
        self.runner.side_effect = FileNotFoundError(2, 'No such file or directory', command[0])
        with self.assertRaises(InstallError) as raised:
            run_offline(command, cwd=self.cwd)
        self.assertIn(shlex.join(command), str(raised.exception))
        self.assertIn("No such file", str(raised.exception))
        self.assertIsInstance(raised.exception.__cause__, FileNotFoundError)

    def test_timeout_reports_stderr(self):
        with self.assertRaises(InstallError) as raised:
            run_offline([sys.executable, "-c",
                         "import sys,time; print('before timeout',file=sys.stderr,flush=True); time.sleep(30)"],
                        cwd=self.cwd, timeout=1)
        self.assertIn("timed out", str(raised.exception))
        self.assertTrue(str(raised.exception).endswith("before timeout"))

    def test_success_retains_stdout_and_stderr(self):
        result = run_offline([sys.executable, "-c",
                              "import sys; print('output'); print('warning',file=sys.stderr)"],
                             cwd=self.cwd)
        self.assertEqual(result, "output\nwarning\n")


if __name__ == "__main__":
    unittest.main()
