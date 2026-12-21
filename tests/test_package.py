"""Exercise the installed package with a small synthetic project."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from elementti import (
    AppState,
    FileReadSettings,
    OutputDisplaySettings,
    ProcessingEngine,
    build,
    cli,
    export_project,
    open_project,
    read_project_file,
    resources,
)


class ProjectTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.file = self.root / "signal.csv"
        self.file.write_text("Data Type,AT%\n0,100\n300,400\n", encoding="utf-8")
        path = str(self.file)
        state = AppState(
            selected_file_paths=[path],
            renamed_names_by_path={path: "Signal"},
            file_processing_settings={
                path: FileReadSettings(manual_rows="1", scale_factor="0.01", pixel_size_um="1")
            },
            selected_maps=["Signal"],
            display_settings={"Signal": OutputDisplaySettings()},
            output_folder=str(self.root / "first"),
            save_png=False,
            save_word=False,
        )
        engine = ProcessingEngine(state)
        engine.compute_output_stats()
        self.project = Path(engine.generate_outputs()[0])
        self.output = self.root / "second"

    def run_cli(self):
        args = ["elementti", "--project", str(self.project), "--output", str(self.output)]
        with patch.object(sys, "argv", args), contextlib.redirect_stderr(io.StringIO()) as errors:
            with contextlib.redirect_stdout(io.StringIO()):
                result = cli.main()
        return result, errors.getvalue()

    def test_api_and_command_use_the_same_arrays(self):
        state = open_project(self.project)
        self.assertEqual(state.output_folder, "")
        expected = ProcessingEngine(state).build_output_arrays()["Signal"]
        np.testing.assert_array_equal(expected, [[0, 1], [3, 4]])
        result, errors = self.run_cli()
        self.assertEqual(result, 0, errors)
        actual = np.loadtxt(self.output / "Signal.csv", delimiter=",")
        np.testing.assert_array_equal(actual, expected)
        (saved,) = self.output.glob("*.elementti.json")
        self.assertEqual(
            read_project_file(saved)["output_options"]["output_folder"], str(self.output)
        )

    def test_missing_and_changed_inputs_stop_before_export(self):
        for content in (None, "Data Type,AT%\n1,2\n3,4\n"):
            with self.subTest(content=content):
                folder = self.root / ("missing" if content is None else "changed")
                folder.mkdir()
                if content:
                    (folder / self.file.name).write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "verified copy"):
                    export_project(self.project, self.output, data_dir=folder)
                self.assertFalse(self.output.exists())

    def test_incomplete_settings_require_review(self):
        value = read_project_file(self.project)
        del value["files"][0]["settings"]["scale_factor"]
        del value["area_analysis_settings"]
        self.project = self.root / "incomplete.json"
        self.project.write_text(json.dumps(value), encoding="utf-8")
        status, message = self.run_cli()
        self.assertEqual(status, 2)
        self.assertIn("area analysis", message)
        self.assertIn("import settings", message)
        self.assertFalse(self.output.exists())

    def test_destination_is_protected(self):
        self.output.mkdir()
        with self.assertRaises(ValueError):
            export_project(self.project, self.output)
        self.assertFalse(list(self.output.iterdir()))

    def test_failed_export_leaves_no_visible_results(self):
        with patch.object(
            ProcessingEngine, "generate_outputs", side_effect=ValueError("Invalid input")
        ):
            with self.assertRaisesRegex(ValueError, "Invalid input"):
                export_project(self.project, self.output)
        self.assertFalse(self.output.exists())


class PackageTests(unittest.TestCase):
    def test_resources(self):
        self.assertTrue(resources.logo_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(resources.icon_bytes()[:4], b"\0\0\1\0")

    def test_engine_and_command_do_not_load_qt(self):
        program = (
            "import sys, elementti, elementti.cli\n"
            "assert not any(k.startswith(('PySide6', 'matplotlib.backends.backend_qt')) "
            "for k in sys.modules)\n"
        )
        subprocess.run([sys.executable, "-B", "-c", program], check=True)

    def test_builder_packages_the_assets_without_running_external_tools(self):
        def simulate(command, log, cwd):
            self.assertEqual(command[command.index("--collect-data") + 1], "elementti")
            self.assertEqual((cwd / "elementti.ico").read_bytes(), resources.icon_bytes())
            (cwd / "dist").mkdir()
            (cwd / "dist" / target.name).write_bytes(b"test")
            return 0, ""

        with tempfile.TemporaryDirectory() as folder:
            target = build.exe_path(__file__, folder)
            with (
                patch.object(build, "ensure_pyinstaller") as install,
                patch.object(build, "_build_run", side_effect=simulate),
                patch.object(build, "sign_exe", return_value="Test") as sign,
            ):
                result, note = build.build_exe(__file__, out_dir=folder)
                install.assert_called_once()
                sign.assert_called_once()
                self.assertEqual((result, note), (target, "Test"))
                self.assertEqual(result.read_bytes(), b"test")


if __name__ == "__main__":
    unittest.main()
