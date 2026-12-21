"""Review suggested settings, group acquisitions and open projects."""

import copy
import os
import tempfile

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWizardPage,
)

from elementti.demo import create_sample_data_files
from elementti.gui.dialogs import MatchFilesDialog, SourceReviewDialog
from elementti.gui.steps import step_title
from elementti.gui.widgets import add_compact_help_row, set_compact_layout, set_page_layout, ui
from elementti.gui.workers import run_in_worker
from elementti.inspection import (
    inspect_import_files,
    propose_acquisition_groups,
    verify_suggestion_sources,
)
from elementti.metadata import DEFAULT_SAMPLE_SEED
from elementti.paths import cleanup_demo_sample_folder, cleanup_unused_demo_sample_folder
from elementti.projects import (
    find_files_in_folder,
    missing_project_files,
    read_project_file,
    state_from_project,
)
from elementti.settings import AppState
from elementti.sources import (
    SourceVerificationError,
    accept_reviewed_sources,
    fingerprint_source_file,
    inspect_source_files,
    source_entries,
    source_key,
    source_time,
)


class ImportSuggestionsDialog(QDialog):
    """Review detected file settings before applying selected suggestions."""

    def __init__(self, page, infos):
        super().__init__(page)
        self.page, self.infos = page, infos
        self.setWindowTitle("Review import suggestions")
        self.resize(1080, 590)
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Check only the settings you want to replace. Current table edits are preserved for every unchecked setting. "
            "Unknown settings have no proposed value. You can edit applied values afterward."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Apply", "File / setting", "Current value", "Suggested value", "Evidence / review"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.changes = []
        for row, info in enumerate(infos):
            name = page.table.item(row, 0).text()
            proposals = [
                (
                    1,
                    "Rows to remove",
                    None
                    if info["header"] is None
                    else (f"[1-{info['header']}]" if info["header"] else ""),
                    "Verified numeric grid: " + str(info["shape"]),
                ),
                (
                    2,
                    "Columns to remove",
                    None if info["columns"] is None else ("1" if info["columns"] else ""),
                    "Verified grid and label/index column",
                ),
                (
                    3,
                    "Scale factor",
                    info["scale"],
                    "Data Type: " + info["metadata"].get("data type", "unknown"),
                ),
                (
                    4,
                    "Pixel size (µm/pixel)",
                    info["pixel"],
                    "Explicit pixel-size unit converted to µm/pixel",
                ),
            ]
            for column, title, value, evidence in proposals:
                index = self.table.rowCount()
                self.table.insertRow(index)
                check = QCheckBox()
                check.setEnabled(value is not None and not info.get("error"))
                self.table.setCellWidget(index, 0, check)
                old = page.table.cellWidget(row, column).text()
                for col, content in enumerate(
                    [
                        name + " / " + title,
                        old or "(blank)",
                        "(unknown)" if value is None else value or "(blank)",
                        "; ".join(info["issues"]) if value is None else evidence,
                    ],
                    1,
                ):
                    item = QTableWidgetItem(content)
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    item.setToolTip(info["path"] + "\n" + content)
                    self.table.setItem(index, col, item)
                self.changes.append((check, row, column, value, info))
        layout.addWidget(self.table)
        actions = QHBoxLayout()
        self.all_button = QPushButton("Check available suggestions")
        self.clear_button = QPushButton("Clear checks")
        self.all_button.clicked.connect(lambda: self.check_available(True))
        self.clear_button.clicked.connect(lambda: self.check_available(False))
        actions.addWidget(self.all_button)
        actions.addWidget(self.clear_button)
        actions.addStretch()
        layout.addLayout(actions)
        self.status = QLabel("Nothing changes until you click Apply.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.apply_button = buttons.addButton("Apply checked settings", QDialogButtonBox.AcceptRole)
        self.apply_button.setEnabled(False)
        for check, *_ in self.changes:
            check.toggled.connect(self.update_apply)
        buttons.accepted.connect(self.apply_changes)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def check_available(self, checked):
        """Mark the available suggestions for review."""
        for check, *_ in self.changes:
            check.setChecked(checked and check.isEnabled())

    def update_apply(self):
        """Update whether the selected suggestions can be applied."""
        self.apply_button.setEnabled(
            any(check.isEnabled() and check.isChecked() for check, *_ in self.changes)
        )

    def apply_changes(self):
        """Check the inspected bytes before applying chosen settings."""
        selected = [
            change for change in self.changes if change[0].isEnabled() and change[0].isChecked()
        ]
        if not selected:
            return
        try:
            infos = {info["path"]: info for _, _, _, _, info in selected}
            verify_suggestion_sources(infos.values())
        except (OSError, ValueError) as error:
            self.status.setText(str(error))
            return
        for _, row, column, value, _ in selected:
            self.page.table.cellWidget(row, column).setText(value)
        self.page.status_label.setText(
            f"{len(selected)} import suggestions applied. Review the values, then click Next."
        )
        self.accept()


class AcquisitionGroupsDialog(QDialog):
    """Review candidate acquisitions and their reference maps."""

    def __init__(self, page, infos):
        super().__init__(page)
        self.page, self.infos = page, infos
        self.groups = propose_acquisition_groups(infos)
        self.setWindowTitle("Review acquisition groups")
        self.resize(1000, 620)
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Choose a proposed acquisition, review its checked files and reference image, then use that selection. "
            "You can tick additional files or untick incorrect matches. Changing the active files resets later analysis selections. "
            "Other files remain available in this window during this session; saved projects contain the active selection."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.group_combo = QComboBox()
        for i, group in enumerate(self.groups):
            self.group_combo.addItem(f"{group['name']} ({len(group['infos'])} files)", i)
        layout.addWidget(self.group_combo)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.table = QTableWidget(len(infos), 5)
        self.table.setHorizontalHeaderLabels(
            ["Use", "File", "Map dimensions", "Pixel size (µm/pixel)", "Suggested group / review"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.checks = []
        for row, info in enumerate(infos):
            check = QCheckBox()
            check.setEnabled(not info.get("error"))
            self.checks.append(check)
            self.table.setCellWidget(row, 0, check)
            group = next(g for g in self.groups if info in g["infos"])
            texts = [
                os.path.basename(info["path"]),
                str(info["shape"] or "Unverified"),
                info.get("pixel") or "Unknown",
                group["name"] + " — " + ("; ".join(group["issues"]) or group["basis"]),
            ]
            for col, text in enumerate(texts, 1):
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                item.setToolTip(info["path"] + "\n" + "; ".join(info["issues"]))
                self.table.setItem(row, col, item)
        layout.addWidget(self.table)
        refrow = QHBoxLayout()
        refrow.addWidget(QLabel("Reference image:"))
        self.reference_combo = QComboBox()
        refrow.addWidget(self.reference_combo, 1)
        layout.addLayout(refrow)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.apply_button = buttons.addButton("Use checked files", QDialogButtonBox.AcceptRole)
        buttons.accepted.connect(self.apply_selection)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        for check in self.checks:
            check.toggled.connect(self.update_selection)
        self.group_combo.currentIndexChanged.connect(self.choose_group)
        self.choose_group()

    def choose_group(self, *_):
        """Show the files in the chosen acquisition group."""
        group = self.groups[self.group_combo.currentData()]
        self.summary.setText(
            group["basis"]
            + ". "
            + (
                "Review: " + "; ".join(group["issues"])
                if group["issues"]
                else "Dimensions and pixel sizes agree."
            )
        )
        for check, info in zip(self.checks, self.infos):
            check.blockSignals(True)
            check.setChecked(check.isEnabled() and info in group["infos"])
            check.blockSignals(False)
        self.update_selection()
        if len(group["references"]) == 1:
            index = self.reference_combo.findData(group["references"][0])
            if index >= 0:
                self.reference_combo.setCurrentIndex(index)

    def update_selection(self, *_):
        """Refresh the group selection and its reference options."""
        old = self.reference_combo.currentData()
        selected = [
            info
            for check, info in zip(self.checks, self.infos)
            if check.isEnabled() and check.isChecked()
        ]
        self.reference_combo.clear()
        self.reference_combo.addItem("None / choose manually later", "")
        for info in selected:
            self.reference_combo.addItem(os.path.basename(info["path"]), info["path"])
        index = self.reference_combo.findData(old)
        if index >= 0:
            self.reference_combo.setCurrentIndex(index)
        self.apply_button.setEnabled(bool(selected))
        shapes = {i["shape"] for i in selected if i["shape"]}
        pixels = [float(i["pixel"]) for i in selected if i.get("pixel")]
        conflict = len(shapes) > 1 or (
            pixels and any(not np.isclose(pixels[0], p, rtol=1e-6, atol=0) for p in pixels)
        )
        self.status.setText(
            "Conflicting dimensions or pixel sizes: revise the checked files before applying."
            if conflict
            else f"{len(selected)} file(s) checked. Review uncertain matches before applying."
        )
        self.apply_button.setEnabled(bool(selected) and not conflict)

    def apply_selection(self):
        """Apply the reviewed set of files and reference."""
        if not self.apply_button.isEnabled():
            return
        selected = [
            info
            for check, info in zip(self.checks, self.infos)
            if check.isChecked() and check.isEnabled()
        ]
        try:
            verify_suggestion_sources(selected)
            self.page.apply_acquisition_selection(
                selected, self.reference_combo.currentData() or ""
            )
        except (OSError, ValueError) as error:
            self.status.setText(str(error))
            return
        self.accept()


class UploadPage(QWizardPage):
    """Select map files or restore a saved project."""

    def review_acquisition_groups(self):
        """Open the acquisition group review dialog."""
        self.refresh_group_pool()
        if not self._available_files:
            return
        checked_state = copy.deepcopy(self.state)
        checked_state.source_fingerprints.update(self._available_fingerprints)
        infos = run_in_worker(
            self,
            "Inspecting acquisition files",
            lambda: inspect_import_files(self._available_files, checked_state),
        )
        AcquisitionGroupsDialog(self, infos).exec()

    def refresh_group_pool(self):
        """Refresh candidate paths for grouping."""
        if getattr(self, "_pool_state", None) is not self.state:
            self._pool_state = self.state
            self._available_files = []
            self._available_fingerprints = {}
        for path in self.state.selected_file_paths:
            if path not in self._available_files:
                self._available_files.append(path)
        self._available_fingerprints.update(copy.deepcopy(self.state.source_fingerprints))

    def apply_acquisition_selection(self, infos, reference):
        """Use the selected acquisition files in the wizard."""
        paths = [info["path"] for info in infos]
        if not paths or any(path not in self._available_files for path in paths):
            raise ValueError("Choose files from the available list.")
        if reference and reference not in paths:
            raise ValueError("The reference must be one of the checked files.")
        if paths != self.state.selected_file_paths:
            self.state.selected_file_paths = paths
            self.state.reset_all_dependent_settings()
            self.state.source_fingerprints.update(
                {
                    source_key(info["path"]): copy.deepcopy(
                        self._available_fingerprints.get(source_key(info["path"]))
                        or dict(
                            sha256=info["sha256"],
                            size_bytes=info["size_bytes"],
                            recorded_utc=source_time(),
                            baseline_kind="Selected acquisition",
                        )
                    )
                    for info in infos
                }
            )
        self.state.acquisition_reference_path = reference
        if reference in self.state.renamed_names_by_path:
            name = self.state.renamed_names_by_path[reference]
            self.state.line_profile_settings.base_output_name = name
            self.state.area_analysis_settings.base_output_name = name
        self.refresh_list()
        self.status_label.setText(
            f"{len(paths)} files active. {len(self._available_files)} files available in Review acquisition groups. "
            "Click Next to review names and settings."
        )
        self.completeChanged.emit()

    def __init__(self):
        super().__init__()
        self.setTitle(step_title(1, "Files"))
        self.setSubTitle("Add the CSV files, load the demo, or open a saved project.")

        layout = QVBoxLayout()
        set_compact_layout(layout)

        add_compact_help_row(
            layout,
            self,
            "Add CSV files, load the built-in demo data, or open a saved project.",
            "Upload help",
            "Use this page to add the CSV files that contain your exported SEM-EDS map data. Each CSV file should normally correspond to one elemental map or one reference image, such as Cl, Fe, O, or greyscale.\n\n"
            "Click 'Choose CSV files' to select one or more files from your computer. You can return to the button and add more files if needed. Duplicate file paths are ignored.\n\n"
            "The demo button creates built-in example CSV files so that you can test the workflow without your own SEM-EDS data. The demo is fixed, so it loads the same example maps each time. The demo CSV files include five metadata rows and a detected pixel size, matching the default preprocessing settings.\n\n"
            "If you remove or clear files, Elementti resets later selections such as names, ratios, masking, display settings, and line-profile and area-analysis settings, because those settings depend on the selected input files.\n\n"
            "## Open a saved project\n"
            "Every time you click Generate, Elementti saves a project file (Project.elementti.json) with the outputs. "
            "'Open project' reads it back with every setting of every step. Choose 'Its own map files' to make the same "
            "outputs again (if the files were moved, Elementti asks for the folder that contains them), or 'Other map files' "
            "to use the same settings with new maps, for example another sample measured the same way. Then click Next "
            "through the steps: every setting is already filled in, and you can check or change it. "
            "Original analyses verify the CSV contents using SHA-256 fingerprints. Changed files need an explicit review; "
            "older projects without fingerprints are marked unverified. Review source files shows full fingerprints in cell tooltips. "
            "Using settings with new maps starts a new dataset and records that choice.",
        )

        row = QHBoxLayout()
        self.choose_button = QPushButton("Choose CSV files")
        self.demo_sample_button = QPushButton("Load demo data")
        self.remove_button = QPushButton("Remove selected file")
        self.clear_button = QPushButton("Clear all")
        self.open_project_button = QPushButton("Open project")
        self.open_project_button.setToolTip("Open a saved Elementti project with all its settings")
        self.open_project_button.clicked.connect(self.open_project)
        self.review_sources_button = QPushButton("Review source files")
        self.review_sources_button.setToolTip(
            "Check which CSV contents are unchanged, changed, missing or not yet fingerprinted."
        )
        self.review_sources_button.clicked.connect(self.review_source_files)

        self.choose_button.clicked.connect(self.choose_files)
        self.demo_sample_button.clicked.connect(self.load_demo_sample_data)
        self.remove_button.clicked.connect(self.remove_selected_file)
        self.clear_button.clicked.connect(self.clear_all_files)

        row.addWidget(self.choose_button)
        row.addWidget(self.demo_sample_button)
        row.addWidget(self.remove_button)
        row.addWidget(self.clear_button)
        row.addSpacing(16)
        row.addWidget(self.open_project_button)
        row.addWidget(self.review_sources_button)
        row.addStretch()
        layout.addLayout(row)

        group_row = QHBoxLayout()
        self.group_files_button = QPushButton("Review acquisition groups…")
        self.group_files_button.clicked.connect(self.review_acquisition_groups)
        group_row.addWidget(self.group_files_button)
        group_hint = QLabel(
            "Optional: review suggested map groups and choose their reference image."
        )
        group_hint.setWordWrap(True)
        group_row.addWidget(group_hint, 1)
        layout.addLayout(group_row)
        self.file_list = QListWidget()
        self.file_list.setSelectionMode(QAbstractItemView.SingleSelection)
        layout.addWidget(self.file_list)

        self.status_label = QLabel("No files uploaded yet.")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        set_page_layout(self, layout)

    @property
    def state(self) -> AppState:
        """Return the current input and project settings."""
        return self.wizard().state

    def initializePage(self):
        """Refresh the file list when the page opens."""
        self.refresh_list()

    def isComplete(self):
        """Check whether inputs are available for the next step."""
        return len(self.state.selected_file_paths) > 0

    def refresh_list(self):
        """Rebuild the displayed list of input files."""
        self.refresh_group_pool()
        self.group_files_button.setEnabled(bool(self._available_files))
        self.file_list.clear()
        self.review_sources_button.setEnabled(bool(self.state.selected_file_paths))
        for path in self.state.selected_file_paths:
            item = QListWidgetItem(os.path.basename(path))
            item.setData(Qt.UserRole, path)
            self.file_list.addItem(item)

    def choose_files(self):
        """Ask for CSV files and check their source records."""
        file_names, _ = QFileDialog.getOpenFileNames(
            self,
            "Choose one or more CSV files",
            "",
            "CSV Files (*.csv);;All Files (*)",
        )
        if not file_names:
            return

        added = 0
        new_paths = [path for path in file_names if path not in self.state.selected_file_paths]
        try:
            fingerprints = run_in_worker(
                self,
                "Recording source-file fingerprints",
                lambda: {
                    source_key(path): dict(
                        fingerprint_source_file(path),
                        recorded_utc=source_time(),
                        baseline_kind="Selected input",
                    )
                    for path in new_paths
                },
            )
        except (OSError, ValueError) as exc:
            ui.warn(self, "Files not added", str(exc))
            return
        for path in file_names:
            if path not in self.state.selected_file_paths:
                self.state.selected_file_paths.append(path)
                added += 1

        if added > 0:
            self.state.sample_data_mode = ""
            self.state.sample_data_seed = None
            self.state.reset_all_dependent_settings()
            self.state.source_fingerprints.update(fingerprints)

        self.refresh_list()
        self.status_label.setText(
            f"{added} new file(s) added. Click Next when you are done."
            if added > 0
            else "Those files were already added."
        )
        self.completeChanged.emit()

    def load_demo_sample_data(self):
        """Create and select the demonstration inputs."""
        self._load_sample_data()

    def _load_sample_data(self):
        try:
            # Use a fresh temporary folder for each demo load. This avoids
            # overwriting files that may still be referenced by previews or by
            # the operating system, which can be fragile on Windows.
            self._pool_state = None
            self.state.acquisition_reference_path = ""
            old_sample_folder = self.state.sample_data_folder
            sample_folder = tempfile.mkdtemp(prefix="elementti_demo_")
            sample_paths, used_seed = create_sample_data_files(
                sample_folder, seed=DEFAULT_SAMPLE_SEED
            )

            self.state.selected_file_paths = list(sample_paths)
            self.state.renamed_names_by_path = {}
            self.state.file_processing_settings = {}
            self.state.sample_data_folder = sample_folder
            self.state.sample_data_mode = "demo"
            self.state.sample_data_seed = used_seed
            self.state.reset_all_dependent_settings()
            if old_sample_folder and os.path.abspath(old_sample_folder) != os.path.abspath(
                sample_folder
            ):
                cleanup_demo_sample_folder(old_sample_folder)

            self.refresh_list()
            self.status_label.setText(
                f"{len(sample_paths)} demo file(s) loaded. The demo data include "
                f"grayscale_demo.csv, element1_demo.csv, and element2_demo.csv "
                f"with five metadata rows, a detected pixel size, and 384 × 512 data pixels."
            )
            self.completeChanged.emit()

        except Exception as e:
            QMessageBox.warning(
                self,
                "Could not create demo data",
                f"The app could not create the demo CSV files.\n\n{str(e)}",
            )

    def remove_selected_file(self):
        """Remove the highlighted file from the input selection."""
        row = self.file_list.currentRow()
        if row < 0:
            QMessageBox.warning(self, "No file selected", "Please select a file first.")
            return

        item = self.file_list.item(row)
        path = item.data(Qt.UserRole)

        if path in self.state.selected_file_paths:
            self.state.selected_file_paths.remove(path)

        if path in self._available_files:
            self._available_files.remove(path)
        self._available_fingerprints.pop(source_key(path), None)
        if self.state.acquisition_reference_path == path:
            self.state.acquisition_reference_path = ""
        self.state.renamed_names_by_path.pop(path, None)
        self.state.file_processing_settings.pop(path, None)
        self.state.reset_all_dependent_settings()

        if not self.state.selected_file_paths:
            cleanup_demo_sample_folder(self.state.sample_data_folder)
            self.state.sample_data_folder = ""
            self.state.sample_data_mode = ""
            self.state.sample_data_seed = None
        else:
            cleanup_unused_demo_sample_folder(self.state)

        self.refresh_list()
        self.status_label.setText("One file was removed.")
        self.completeChanged.emit()

    def clear_all_files(self):
        """Clear the selected input paths and their dependent settings."""
        if not self.state.selected_file_paths:
            return

        count = len(self.state.selected_file_paths)
        if ui.ask(
            self,
            "Remove all files",
            f"Remove all {count} file{'s' if count != 1 else ''} from the list? The settings of the later steps "
            "are cleared too.",
            yes="Remove all files",
            no="Keep them",
        ):
            old_sample_folder = self.state.sample_data_folder
            self._pool_state = None
            self.state.acquisition_reference_path = ""
            self.state.selected_file_paths.clear()
            self.state.renamed_names_by_path.clear()
            self.state.file_processing_settings.clear()
            self.state.sample_data_folder = ""
            self.state.sample_data_mode = ""
            self.state.sample_data_seed = None
            self.state.reset_all_dependent_settings()
            cleanup_demo_sample_folder(old_sample_folder)
            self.refresh_list()
            self.status_label.setText("All uploaded files were cleared.")
            self.completeChanged.emit()

    def open_project(self):
        """Restore a project after reviewing its source files."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open an Elementti project",
            "",
            "Elementti projects (*.elementti.json);;JSON files (*.json)",
        )
        if not path:
            return
        try:
            data = read_project_file(path)
        except ValueError as exc:
            ui.warn(self, "Project not opened", exc)
            return
        demo_folder = ""
        template = False
        if data.get("demo"):
            demo_folder = tempfile.mkdtemp(prefix="elementti_demo_")
            paths, _ = create_sample_data_files(demo_folder, seed=DEFAULT_SAMPLE_SEED)
            if len(paths) != len(data["files"]):
                cleanup_demo_sample_folder(demo_folder)
                ui.warn(
                    self, "Project not opened", "The demo files do not match this saved project."
                )
                return
        else:
            choice = ui.choose(
                self,
                "Open project",
                "Reopen the original analysis and verify its source files, or apply the settings to a new dataset?",
                ["Reopen original analysis", "Use settings with new maps", "Cancel"],
            )
            if choice not in (0, 1):
                return
            template = choice == 1
            if template:
                paths, _ = QFileDialog.getOpenFileNames(
                    self,
                    "Choose the new dataset",
                    os.path.dirname(path),
                    "CSV files (*.csv);;All files (*)",
                )
                if not paths:
                    return
                dialog = MatchFilesDialog(data, paths, self)
                if dialog.exec() != QDialog.Accepted:
                    return
                paths = dialog.paths()
            else:
                paths = [entry.get("path", "") for entry in data["files"]]
                missing = missing_project_files(data)
                if missing:
                    names = [
                        entry.get("file_name", "")
                        for entry in data["files"]
                        if not os.path.isfile(entry.get("path", ""))
                    ]
                    if not ui.ask(
                        self,
                        "Missing source files",
                        "Missing:\n"
                        + "\n".join(names)
                        + "\n\nChoose the folder containing the original files.",
                        yes="Locate folder",
                        no="Cancel",
                    ):
                        return
                    folder = QFileDialog.getExistingDirectory(
                        self, "Locate original map files", os.path.dirname(path)
                    )
                    if not folder:
                        return
                    paths, missing_names = find_files_in_folder(data, folder)
                    if missing_names:
                        ui.warn(
                            self,
                            "Some file names differ",
                            "Select and match the current files. Their contents will still be verified.",
                        )
                        candidates, _ = QFileDialog.getOpenFileNames(
                            self,
                            "Locate and match original map files",
                            folder,
                            "CSV files (*.csv);;All files (*)",
                        )
                        if not candidates:
                            return
                        dialog = MatchFilesDialog(data, candidates, self)
                        if dialog.exec() != QDialog.Accepted:
                            return
                        paths = dialog.paths()
        try:
            rows = run_in_worker(
                self,
                "Checking source-file contents",
                lambda: inspect_source_files(data["files"], paths),
            )
            if any(row["status"] in ("Missing", "Unreadable") for row in rows):
                SourceReviewDialog(rows, self, opening=True).exec()
                raise SourceVerificationError("Some source files are missing or unreadable.")
            new_state = state_from_project(data, paths, use_as_template=template)
            if template:
                accept_reviewed_sources(
                    new_state,
                    rows,
                    "Saved settings were intentionally applied to a new dataset.",
                    template=True,
                    project_name=os.path.basename(path),
                )
            elif any(row["status"] in ("Changed", "Unverified") for row in rows):
                dialog = SourceReviewDialog(rows, self, opening=True)
                if dialog.exec() != QDialog.Accepted:
                    if demo_folder:
                        cleanup_demo_sample_folder(demo_folder)
                    return
                accept_reviewed_sources(
                    new_state, rows, dialog.reason(), project_name=os.path.basename(path)
                )
            else:
                accept_reviewed_sources(
                    new_state,
                    rows,
                    "Original file contents verified.",
                    project_name=os.path.basename(path),
                )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if demo_folder:
                cleanup_demo_sample_folder(demo_folder)
            ui.warn(self, "Project not opened", str(exc))
            return
        if demo_folder:
            new_state.sample_data_folder = demo_folder
            new_state.sample_data_mode = "demo"
            new_state.sample_data_seed = DEFAULT_SAMPLE_SEED
        old_folder = self.state.sample_data_folder
        self.wizard().set_state(new_state)
        if old_folder and os.path.abspath(old_folder) != os.path.abspath(demo_folder or "."):
            cleanup_demo_sample_folder(old_folder)
        self.refresh_list()
        if template:
            message = "Settings applied to a new dataset. Its source fingerprints were recorded. Review the retained region positions on the new maps."
        else:
            message = (
                f"{len(rows)} original source files verified."
                if all(r["status"] == "Unchanged" for r in rows)
                else "Current source files were explicitly accepted and recorded. The review is included in the project and reports."
            )
        self.status_label.setText(message + " Click Next to review the analysis settings.")
        self.completeChanged.emit()

    def review_source_files(self):
        """Review input identities and record the accepted decision."""
        if not self.state.selected_file_paths:
            return
        try:
            rows = run_in_worker(
                self,
                "Checking source-file contents",
                lambda: inspect_source_files(source_entries(self.state)),
            )
            dialog = SourceReviewDialog(rows, self)
            if dialog.exec() != QDialog.Accepted:
                return
            if any(row["status"] in ("Missing", "Unreadable") for row in rows):
                self.status_label.setText(
                    "Missing or unreadable source files remain. Locate them before continuing."
                )
                return
            if any(row["status"] in ("Changed", "Unverified") for row in rows):
                updated = copy.deepcopy(self.state)
                accept_reviewed_sources(updated, rows, dialog.reason())
                self.wizard().set_state(updated)
                self.status_label.setText(
                    "Source review recorded. Continue through the settings to reload the accepted files and review region positions."
                )
            else:
                self.status_label.setText("All source files match their accepted fingerprints.")
        except (OSError, ValueError) as exc:
            ui.warn(self, "Source files not accepted", str(exc))
