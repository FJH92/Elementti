"""Check Windows build decisions without installing packages or using certificates."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from elementti import build, resources


class BuildTests(unittest.TestCase):
    def test_existing_and_missing_build_dependency(self):
        with (
            patch.object(build, "needs_internet", return_value=False),
            patch.object(build, "_build_run") as call,
        ):
            build.ensure_pyinstaller(Mock())
            call.assert_not_called()
        with (
            patch.object(build, "needs_internet", side_effect=[True, False]),
            patch.object(build, "_build_run", return_value=(0, "")) as call,
        ):
            build.ensure_pyinstaller(Mock())
            self.assertIn("pyinstaller", call.call_args.args[0])
        with (
            patch.object(build, "needs_internet", return_value=True),
            patch.object(build, "_build_run", return_value=(1, "offline")),
        ):
            with self.assertRaisesRegex(RuntimeError, "offline"):
                build.ensure_pyinstaller(Mock())

    def test_signing_choices_are_simulated(self):
        with (
            patch.object(build, "is_windows", return_value=True),
            patch.object(build, "find_signtool", return_value="test-tool"),
            patch.object(build, "has_code_signing_certificate", return_value=False) as available,
            patch.object(build, "_build_run", return_value=(0, "")) as call,
            patch.object(os, "environ", {build.SIGN_CERT_ENV: ""}),
        ):
            self.assertIn("Not signed", build.sign_exe("test.exe", Mock()))
            call.assert_not_called()
            available.return_value = True
            self.assertIn("Signed", build.sign_exe("test.exe", Mock()))
            self.assertIn("/a", call.call_args.args[0])
            os.environ[build.SIGN_CERT_ENV] = "example"
            call.return_value = (1, "test failure")
            self.assertIn("test failure", build.sign_exe("test.exe", Mock()))
            self.assertIn("example", call.call_args.args[0])

    def test_frozen_resource_directory_and_icon_priority(self):
        self.assertTrue(Path(resources.resource_path("assets/logo.png")).is_file())
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(sys, "frozen", True, create=True),
            patch.object(sys, "_MEIPASS", folder, create=True),
        ):
            self.assertEqual(resources.find_app_icon_path(), "")
            fallback = Path(folder) / "icoElementti_test.ico"
            fallback.write_bytes(b"test")
            self.assertEqual(Path(resources.find_app_icon_path()), fallback)
            preferred = Path(folder) / "icoElementti.ico"
            preferred.write_bytes(b"test")
            self.assertEqual(Path(resources.find_app_icon_path()), preferred)
