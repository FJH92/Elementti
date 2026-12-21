"""Exercise wizard actions with synthetic data and offscreen Qt widgets."""

import os
import unittest
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from map_fixtures import MapCase

from elementti import GrayscaleMaskRule
from elementti.projects import project_dict

HAS_QT = find_spec("PySide6") is not None
if HAS_QT:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox

    from elementti.gui import app, exports
    from elementti.gui import help as guide
    from elementti.gui.dialogs import MatchFilesDialog
    from elementti.gui.wizard import ElementtiWizard, ui
    from elementti.gui.workers import run_in_worker


@unittest.skipUnless(HAS_QT, "The desktop tests need the desktop extra.")
class WizardTests(MapCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        super().setUp()
        self.state.save_png = self.state.save_word = False
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.warnings = stack.enter_context(patch.object(QMessageBox, "warning"))
        self.alerts = stack.enter_context(patch.object(ui, "warn"))
        self.questions = stack.enter_context(patch.object(ui, "ask", return_value=False))
        stack.enter_context(patch.object(ui, "info"))
        stack.enter_context(patch.object(QDialog, "exec", return_value=0))
        self.wizard = ElementtiWizard()
        self.wizard.set_state(self.state)
        self.addCleanup(self.close_window)

    def close_window(self):
        self.wizard.close()
        self.wizard.deleteLater()
        self.application.processEvents()

    def test_complete_run_and_back_navigation(self):
        wizard = self.wizard
        wizard.restart()
        self.assertEqual(len(wizard.pageIds()), 13)
        for page in [0, 1, 2, 3, 4, 5, 7, 8, 10]:
            self.assertEqual(wizard.currentId(), page)
            self.assertTrue(wizard.currentPage().isComplete())
            wizard.next()
            self.assertEqual(self.warnings.call_count, 0, str(self.warnings.call_args))
        self.assertEqual(wizard.currentId(), wizard.PAGE_GENERATE)
        self.assertTrue(wizard.currentPage().validatePage())
        wizard.accept()
        self.alerts.assert_not_called()
        self.assertTrue(list(Path(self.state.output_folder).glob("*.elementti.json")))
        self.assertTrue((Path(self.state.output_folder) / "A.csv").is_file())
        wizard.go_to_step(6)
        self.assertEqual(wizard.currentId(), wizard.PAGE_DISPLAY)
        self.assertEqual(wizard.step_of_page(wizard.PAGE_AREA_ANALYSIS), 8)

    def test_optional_rules_and_line_export(self):
        ms = self.state.masking_and_noise_settings
        ms.enabled = ms.grayscale_enabled = True
        ms.grayscale_rules = [GrayscaleMaskRule(source_name="Grey", value_a="40")]
        rules = self.wizard.page(self.wizard.PAGE_MASKING_SETTINGS)
        rules.initializePage()
        self.assertTrue(rules.validatePage(), str(self.warnings.call_args))
        self.assertEqual(ms.grayscale_rules[0].value_a, "40")
        lp = self.state.line_profile_settings
        lp.enabled = True
        lp.base_output_name = "A"
        lp.selected_output_names = ["A", "A / B"]
        lp.start_x, lp.start_y, lp.end_x, lp.end_y = 0, 0, 2, 2
        page = self.wizard.page(self.wizard.PAGE_LINE_PROFILE)
        page.initializePage()
        self.assertTrue(page.validatePage(), str(self.warnings.call_args))
        self.assertEqual(page.current_line_coords(), (0, 0, 2, 2))
        path = self.root / "profile.csv"
        with patch.object(exports, "choose_quick_export_path", return_value=str(path)):
            page.export_profile_csv()
        self.assertIn("distance_pixels", path.read_text(encoding="utf-8-sig"))
        page.start_x_edit.setText("invalid")
        page.on_coordinate_text_changed()
        self.assertEqual(self.state.line_profile_settings.start_x, 0)

    def test_area_outline_edit_and_detail_export(self):
        self.area.enabled = True
        self.area.plot_selection_initialized = True
        self.area.detail_enabled = True
        self.area.detail_bounds = [-0.5, 1.5, -0.5, 1.5]
        page = self.wizard.page(self.wizard.PAGE_AREA_ANALYSIS)
        page.initializePage()
        self.assertTrue(page.validatePage(), str(self.warnings.call_args))
        self.assertEqual(page._last_result["regions"][0]["pixels"], 9)
        self.assertIn("All", page.results_as_text())
        self.assertEqual(page.clamp_point_to_base_array(-1, 5), (0, 2))
        page.finish_region("Rectangle", [[0, 0], [1, 1]])
        self.assertEqual(len(self.area.regions), 2)
        page.undo_area_edit()
        self.assertEqual(len(self.area.regions), 1)
        page.redraw_all()
        for export in (
            page.export_area_regions_csv,
            page.export_detail_regions_csv,
            page.export_area_chart_csv,
        ):
            path = self.root / (export.__name__ + ".csv")
            with patch.object(exports, "choose_quick_export_path", return_value=str(path)):
                export()
            self.assertIn("All", path.read_text(encoding="utf-8-sig"))

    def test_dialogs_and_quick_export_cancel(self):
        selected = self.state.selected_file_paths
        dialog = MatchFilesDialog(project_dict(self.state), selected[::-1], self.wizard)
        self.assertEqual(dialog.paths(), selected)
        page = self.wizard.page(self.wizard.PAGE_DISPLAY)
        with patch.object(QFileDialog, "getSaveFileName", return_value=("", "")):
            self.assertFalse(exports.run_quick_export(page, "Map", "csv", lambda _: self.fail()))
        with patch.object(
            QFileDialog, "getSaveFileName", return_value=(str(self.root / "table"), "")
        ):
            path = exports.choose_quick_export_path(page, "Map")
            self.assertTrue(path.endswith("table.csv"))
        with patch.object(guide, "show_help") as show:
            button = guide.how_button(page, "area_analysis")
            button.click()
            show.assert_called_once()

    def test_load_review_and_reopen(self):
        from elementti.gui.imports import AcquisitionGroupsDialog, ImportSuggestionsDialog
        from elementti.inspection import inspect_import_files

        page = self.wizard.page(self.wizard.PAGE_UPLOAD)
        page.initializePage()
        infos = inspect_import_files(self.state.selected_file_paths, self.state)
        for record in infos:
            record["metadata"]["acquisition id"] = "one"
        dialog = AcquisitionGroupsDialog(page, infos)
        self.assertEqual(len(dialog.groups), 1)
        dialog.choose_group()
        dialog.apply_selection()
        self.assertEqual(self.state.acquisition_reference_path, str(self.files["Grey"]))
        process = self.wizard.page(self.wizard.PAGE_PROCESSING)
        process.initializePage()
        suggestions = ImportSuggestionsDialog(process, infos)
        suggestions.check_available(True)
        self.assertTrue(suggestions.changes)
        suggestions.apply_changes()
        page.review_source_files()
        project = self.save_small_project()
        with (
            patch.object(QFileDialog, "getOpenFileName", return_value=(str(project), "")),
            patch.object(ui, "choose", return_value=0),
        ):
            page.open_project()
        self.alerts.assert_not_called()
        self.assertIsNot(self.wizard.state, self.state)
        self.assertEqual(self.wizard.state.source_mode, "original")
        self.assertEqual(self.wizard.state.selected_ratios, [("A", "B")])
        self.assertIn("verified", page.status_label.text())

    def test_display_copy_and_quick_export(self):
        from elementti.gui.display import GroupFormattingDialog

        self.state.display_settings["A"].tick_label_size = "12"
        page = self.wizard.page(self.wizard.PAGE_DISPLAY)
        page.initializePage()
        self.warnings.assert_not_called()
        dialog = GroupFormattingDialog(page)
        dialog.source_combo.setCurrentIndex(0)
        dialog.set_targets_checked(True)
        self.assertEqual(dialog.selected_target_rows(), [1, 2, 3, 4])
        untouched = page.build_display_settings_from_row(2)
        page.apply_group_formatting(0, [1], ["tick_label_size"])
        self.assertEqual(page.build_display_settings_from_row(1).tick_label_size, "12")
        self.assertEqual(page.build_display_settings_from_row(2), untouched)
        with self.assertRaises(ValueError):
            page.apply_group_formatting(0, [0], ["tick_label_size"])
        with self.assertRaises(ValueError):
            page.apply_group_formatting(0, [1], ["missing"])
        page.draw_selected_output_preview()
        path = self.root / "display.csv"
        with patch.object(exports, "choose_quick_export_path", return_value=str(path)):
            page.export_display_csv()
        self.assertIn("Image Name", path.read_text(encoding="utf-8-sig"))
        self.assertTrue(page.validatePage())

    def test_drawing_and_navigation_on_the_map(self):
        from types import SimpleNamespace

        self.area.enabled = True
        self.area.regions = []
        self.area.plot_selection_initialized = True
        page = self.wizard.page(self.wizard.PAGE_AREA_ANALYSIS)
        page.initializePage()

        def event(x, y, button=1):
            px, py = page.map_ax.transData.transform([x, y])
            return SimpleNamespace(
                x=px, y=py, xdata=x, ydata=y, inaxes=page.map_ax, button=button, dblclick=False
            )

        page.shape_combo.setCurrentText("Rectangle")
        page.on_mouse_press(event(0, 0))
        page.on_mouse_move(event(2, 2))
        page.on_mouse_release(event(2, 2))
        self.assertEqual(len(self.area.regions), 1)
        page.shape_combo.setCurrentText("Polygon")
        for point in [(0, 0), (2, 0), (0, 2)]:
            page.on_mouse_press(event(*point))
        page.on_mouse_press(event(0, 2, 3))
        self.assertEqual(len(self.area.regions), 2)
        self.assertEqual(page._last_result["regions"][1]["pixels"], 6)
        page.on_area_scroll(event(1, 1, "up"))
        page.fit_area_view()
        self.area.detail_enabled = True
        self.area.detail_bounds = [-0.5, 2.5, -0.5, 2.5]
        page.refresh_detail_views()
        page.on_area_scroll(event(1, 1, "up"))
        self.assertAlmostEqual(self.area.detail_bounds[1] - self.area.detail_bounds[0], 2.4)
        page.detail_box_press(event(1, 1))
        page.detail_box_release(event(0, 0))
        self.assertIsNone(page._detail_drag)
        self.assertEqual(page.valid_detail_bounds()[0], -0.5)
        page.reset_detail_view()
        self.assertTrue(page.validatePage(), str(self.warnings.call_args))

    def test_worker_result_and_failure(self):
        self.assertEqual(run_in_worker(self.wizard, "Test", lambda: 42), 42)
        with self.assertRaises(ZeroDivisionError):
            run_in_worker(self.wizard, "Test", lambda: 1 / 0)

    def test_entry_point_without_starting_an_event_loop(self):
        with (
            patch.object(app, "QApplication") as qt,
            patch.object(app, "ElementtiWizard") as wizard,
            patch.object(app, "set_windows_app_user_model_id"),
        ):
            qt.return_value.exec.return_value = 0
            self.assertEqual(app.launch(), 0)
            wizard.return_value.show.assert_called_once()
