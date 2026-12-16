"""Exercise launcher cleanup without starting NPU workers."""

import io
import signal
import unittest
from unittest.mock import Mock, call, patch

from scriptsv034 import launch_online_dp as launcher


class TestWorkerShutdown(unittest.TestCase):
    def test_group_exit_race_does_not_skip_other_ranks(self):
        first, second = Mock(pid=40), Mock(pid=41)
        # First group is exiting during both the probe and the TERM signal.
        results = [PermissionError(), None, PermissionError(), None,
                   ProcessLookupError(), ProcessLookupError(),
                   ProcessLookupError(), ProcessLookupError()]
        with patch.object(launcher.os, "killpg", side_effect=results) as killpg, \
                patch("sys.stderr", new_callable=io.StringIO) as errors:
            launcher.stop_workers([first, second])
        self.assertIn("SIGTERM to group 40", errors.getvalue())
        self.assertIn(call(41, signal.SIGTERM), killpg.call_args_list)
        first.wait.assert_called_once()
        second.wait.assert_called_once()
