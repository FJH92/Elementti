"""Verify the import, source review, saved project and command line contracts."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from map_fixtures import MapCase

from elementti import (
    AppState,
    ProcessingEngine,
    SourceVerificationError,
    accept_reviewed_sources,
    inspect_source_files,
    open_project,
    read_project_file,
    state_from_project,
)
from elementti.calibration import detect_pixel_size_um_from_file
from elementti.grids import area_spatial_grid
from elementti.inspection import (
    inspect_import_files,
    propose_acquisition_groups,
    verify_suggestion_sources,
)
from elementti.paths import (
    is_safe_demo_sample_folder,
    make_unique_output_path,
    path_is_inside_folder,
)
from elementti.projects import find_files_in_folder, missing_project_files, project_dict
from elementti.readers import parse_manual_index_list
from elementti.sources import source_entries, valid_source_identity


class ReaderTests(MapCase):
    def test_one_based_crop_and_original_indices(self):
        self.assertEqual(parse_manual_index_list("[2-4],1;4", "Rows"), [0, 1, 2, 3])
        for bad in ("0", "-1", "3-1", "[2-x]"):
            with self.assertRaises(ValueError):
                parse_manual_index_list(bad, "Rows")
        key = str(self.files["A"])
        config = self.state.file_processing_settings[key]
        config.manual_rows = "[1-5],7"
        config.manual_columns = "2"
        config.scale_factor = "0.5"
        np.testing.assert_array_equal(self.engine.load_raw_arrays()["A"], [[0.5, 1.5], [3.5, 4.5]])
        grid = area_spatial_grid(key, config, (2, 2))
        self.assertEqual(grid["spatial_rows"], [0, 2])
        self.assertEqual(grid["spatial_columns"], [0, 2])
        with self.assertRaises(ValueError):
            area_spatial_grid(key, config, (3, 3))

    def test_ragged_rows_and_bad_coordinates(self):
        convert = self.engine.convert_cells_to_numeric_array
        np.testing.assert_array_equal(
            convert([["1", ""], ["2"], ["3", "4"]], "test"), [[1, np.nan], [2, np.nan], [3, 4]]
        )
        for rows in ([], [[]], [["1,5"]]):
            with self.assertRaises(ValueError):
                convert(rows, "test")
        with self.assertRaisesRegex(ValueError, "row 2, column 2"):
            convert([["1", "2"], ["3", "bad"]], "test")

    def test_acquisition_checks_and_conflicting_calibration(self):
        infos = inspect_import_files(self.state.selected_file_paths, self.state)
        self.assertEqual(len(infos), 3)
        verify_suggestion_sources(infos)
        for record in infos:
            record["metadata"]["acquisition id"] = "one"
        (group,) = propose_acquisition_groups(infos)
        self.assertEqual(group["references"], [str(self.files["Grey"])])
        self.assertFalse(group["issues"])
        infos[0]["pixel"] = "2"
        self.assertIn("Conflicting pixel sizes", propose_acquisition_groups(infos)[0]["issues"])
        path = self.root / "conflict.csv"
        path.write_text("Pixel Width,1 um\nPixel Height,2 um\n1,2\n3,4\n", encoding="utf-8")
        self.assertEqual(float(detect_pixel_size_um_from_file(str(path))), 1)
        self.assertFalse(inspect_import_files([str(path)], AppState())[0]["pixel"])
        self.files["A"].write_bytes(b"changed")
        with self.assertRaises((ValueError, SourceVerificationError)):
            verify_suggestion_sources(infos)

    def test_names_and_reserved_paths(self):
        used = set()
        a = make_unique_output_path(str(self.root), "table", "csv", used)
        b = make_unique_output_path(str(self.root), "table", "csv", used)
        self.assertEqual([Path(x).name for x in (a, b)], ["table.csv", "table_2.csv"])
        self.assertTrue(path_is_inside_folder(a, str(self.root)))
        self.assertFalse(path_is_inside_folder(str(self.root.parent), str(self.root)))
        self.assertFalse(is_safe_demo_sample_folder(str(self.root)))

    def test_source_review_states_and_recheck(self):
        entries = source_entries(self.state)
        rows = inspect_source_files(entries)
        self.assertEqual([r["status"] for r in rows], ["Unchanged"] * 3)
        self.assertEqual(
            rows[0]["current"]["sha256"], hashlib.sha256(self.files["A"].read_bytes()).hexdigest()
        )
        self.assertFalse(valid_source_identity(dict(sha256="0" * 64, size_bytes=True)))
        self.files["A"].write_bytes(b"changed")
        entries[1]["path"] = str(self.root / "missing.csv")
        entries[2]["source_identity"] = None
        self.assertEqual(
            [r["status"] for r in inspect_source_files(entries)],
            ["Changed", "Missing", "Unverified"],
        )
        with self.assertRaisesRegex(SourceVerificationError, "while the review"):
            accept_reviewed_sources(self.state, rows, "Review")
        with self.assertRaises(SourceVerificationError):
            self.engine.load_raw_arrays()
        with patch(
            "elementti.sources.fingerprint_source_file", side_effect=PermissionError("busy")
        ):
            locked = inspect_source_files(entries)
        self.assertEqual(locked[0]["status"], "Unreadable")
        with self.assertRaises(SourceVerificationError):
            accept_reviewed_sources(self.state, locked, "Review")

    def test_grid_identity_is_required_for_existing_outlines(self):
        self.area.grid_signature = {}
        with self.assertRaisesRegex(ValueError, "no recorded grid"):
            self.regional_result()


class ProjectRoundTrips(MapCase):
    def test_incomplete_region_colour_requires_review(self):
        self.area.regions[0].color = ""
        project = self.save_small_project()
        with self.assertRaisesRegex(ValueError, "area analysis settings"):
            open_project(project)

    def test_complete_relocated_project_and_template(self):
        project = self.save_small_project()
        data = read_project_file(project)
        self.assertEqual(data["project_format"], 4)
        self.assertFalse(missing_project_files(data))
        new = self.root / "new"
        new.mkdir()
        for source in self.files.values():
            shutil.copyfile(source, new / source.name)
        paths, missing = find_files_in_folder(data, str(new))
        self.assertFalse(missing)
        restored = open_project(project, data_dir=new)
        self.assertEqual(
            [Path(p) for p in restored.selected_file_paths], [Path(p).resolve() for p in paths]
        )
        self.assertEqual(restored.source_dataset_id, self.state.source_dataset_id)
        self.assertEqual(
            restored.area_analysis_settings.regions[0].region_id, self.area.regions[0].region_id
        )
        actual = ProcessingEngine(restored).build_output_arrays()
        for name, expected in self.engine.build_output_arrays().items():
            np.testing.assert_array_equal(actual[name], expected)
        template = state_from_project(data, paths, use_as_template=True)
        self.assertEqual(template.source_mode, "template")
        self.assertNotEqual(template.source_dataset_id, restored.source_dataset_id)
        self.assertFalse(template.source_fingerprints)

    def test_legacy_projects_and_incomplete_entries(self):
        record = project_dict(self.state)
        for file in record["files"]:
            file.pop("source_identity")
            file["settings"]["retired_option"] = 1
        record.pop("source_provenance", None)
        for version in (1, 2, 3):
            record["project_format"] = version
            path = self.root / f"legacy-{version}.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            restored = state_from_project(read_project_file(path), self.state.selected_file_paths)
            self.assertEqual(restored.source_mode, "legacy")
            self.assertFalse(restored.source_fingerprints)
            np.testing.assert_array_equal(
                ProcessingEngine(restored).build_output_arrays()["Sum"],
                [[1, 3, 4], [6, 7, 8], [10, 11, 13]],
            )
            with self.assertRaisesRegex(ValueError, "wizard"):
                open_project(path)
        with self.assertRaises(ValueError):
            state_from_project(record, [])

    def test_invalid_project_files(self):
        bad = self.root / "broken.json"
        for value in (
            "{",
            "[]",
            json.dumps(dict(app="Elementti", files=[])),
            json.dumps(dict(app="Elementti", files=[{}], project_format=5)),
            json.dumps(dict(app="Elementti", files=[dict(source_identity={"sha256": "1"})])),
        ):
            bad.write_text(value, encoding="utf-8")
            with self.assertRaises(ValueError):
                read_project_file(bad)

    def test_unattended_export_lists_missing_choices(self):
        project = self.save_small_project()
        data = read_project_file(project)
        del data["scale_bar_settings"], data["line_profile_settings"]
        self.assertIn("name", data["files"][0])
        modified = self.root / "partial.json"
        modified.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(ValueError) as error:
            open_project(modified)
        self.assertIn("scale bar settings", str(error.exception))
        self.assertIn("line profile settings", str(error.exception))

    def test_command_line_as_a_separate_process(self):
        project = self.save_small_project()
        output = self.root / "cli output"
        cmd = [sys.executable, "-B", "-m", "elementti"]

        def run(*options):
            return subprocess.run(
                cmd + list(map(str, options)), text=True, capture_output=True, timeout=60
            )

        self.assertEqual(run("--version").stdout.strip(), "Elementti 1.1.1")
        self.assertEqual(run("--project", project).returncode, 2)
        result = run("--project", project, "--data-dir", self.root, "--output", output)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(Path(result.stdout.strip()).is_file())
        for file in Path(self.state.output_folder).glob("*.csv"):
            self.assertEqual(file.read_bytes(), (output / file.name).read_bytes())
        self.files["B"].write_bytes(b"changed")
        result = run("--project", project, "--output", self.root / "failed")
        self.assertEqual(result.returncode, 2)
        self.assertIn("changed", result.stderr)
        self.assertFalse((self.root / "failed").exists())
