# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Deterministic coverage of Darwin's exit/probe race, without native launches."""
import os
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from hfmodem.bbs.games.door import ProcessAdapter


@skipUnless(os.name == 'posix', 'POSIX process-group retirement')
class RetirementTests(TestCase):
    def test_zombie_group_permission_error_is_retried_after_reaping(self):
        adapter = ProcessAdapter(['/unused/python'])
        process = Mock(pid=12345)
        process.stdin.closed = False
        process.poll.return_value = 0
        with patch('hfmodem.bbs.games.door.os.killpg', side_effect=[
                PermissionError(), ProcessLookupError(), ProcessLookupError(), ProcessLookupError()]):
            adapter._retire(process)
        process.stdin.close.assert_called_once()
        process.wait.assert_called_once()
        self.assertFalse(adapter._cleanup_failed)
        self.assertTrue(adapter._retired.is_set())

    def test_live_group_permission_failure_still_fails_and_waits(self):
        adapter = ProcessAdapter(['/unused/python'])
        process = Mock(pid=12345)
        process.stdin.closed = False
        process.poll.return_value = None
        with patch('hfmodem.bbs.games.door.os.killpg', side_effect=PermissionError()):
            adapter._retire(process)
        self.assertTrue(adapter._cleanup_failed)
        process.wait.assert_called_once()

    def test_denied_group_after_reap_remains_uncertain(self):
        adapter = ProcessAdapter(['/unused/python'])
        process = Mock(pid=12345)
        process.stdin.closed = False
        process.poll.return_value = 0
        with patch('hfmodem.bbs.games.door.os.killpg', side_effect=PermissionError()):
            adapter._retire(process)
        self.assertTrue(adapter._cleanup_failed)
        process.wait.assert_called_once()
