"""Match missing files and review the identity of each input."""

import os
from typing import List

from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from elementti.gui.widgets import ui


class MatchFilesDialog(QDialog):
    """Match replacement files to project entries. Only identical filenames are preselected."""

    def __init__(self, data: dict, new_paths: List[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Use the project's settings with these files")
        self.resize(760, 160 + 36 * len(data["files"]))
        v = QVBoxLayout(self)
        intro = QLabel(
            "Choose the file to use for each map of the project. The settings of that map (rows and "
            "columns to remove, scale factor, pixel size, masks, colour scale and so on) are used for it."
        )
        intro.setWordWrap(True)
        v.addWidget(intro)
        grid = QGridLayout()
        grid.addWidget(QLabel("<b>Map in the project</b>"), 0, 0)
        grid.addWidget(QLabel("<b>Its file in the project</b>"), 0, 1)
        grid.addWidget(QLabel("<b>File to use now</b>"), 0, 2)
        self.combos = []
        by_name = {os.path.basename(p): p for p in new_paths}
        for i, entry in enumerate(data["files"], start=1):
            grid.addWidget(QLabel(str(entry.get("name", ""))), i, 0)
            grid.addWidget(QLabel(str(entry.get("file_name", ""))), i, 1)
            combo = QComboBox()
            combo.addItem("Choose a file", "")
            for p in new_paths:
                combo.addItem(os.path.basename(p), p)
            same = by_name.get(entry.get("file_name", ""))
            if same:
                combo.setCurrentIndex(combo.findData(same))
            grid.addWidget(combo, i, 2)
            self.combos.append(combo)
        v.addLayout(grid)
        v.addStretch(1)
        buttons = QDialogButtonBox()
        self.use_button = buttons.addButton("Use these files", QDialogButtonBox.AcceptRole)
        buttons.addButton("Cancel", QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        v.addWidget(buttons)

    def paths(self) -> List[str]:
        """Return the input paths selected in the dialog."""
        return [c.currentData() for c in self.combos]

    def _accept(self):
        chosen = self.paths()
        if not all(chosen):
            ui.warn(self, "A map has no file", "Choose a file for every map of the project.")
            return
        if len(set(chosen)) != len(chosen):
            ui.warn(self, "A file is used twice", "Each file can be used for one map only.")
            return
        self.accept()


class SourceReviewDialog(QDialog):
    """Display source changes before adopting a different baseline."""

    def __init__(self, rows, parent=None, opening=False):
        super().__init__(parent)
        self.rows = rows
        self.setWindowTitle("Review source files")
        self.resize(1100, 490)
        layout = QVBoxLayout(self)
        changed = any(row["status"] == "Changed" for row in rows)
        unverified = any(row["status"] == "Unverified" for row in rows)
        missing = any(row["status"] in ("Missing", "Unreadable") for row in rows)
        text = (
            "Changed files contain different bytes from the accepted sources. Accepting them records a new baseline and a decision; "
            "it does not reproduce the previous input data."
            if changed
            else "Some files have no saved fingerprints. Their earlier contents cannot be verified. "
            "You can record the current files as a baseline for future checks."
            if unverified
            else "All available files match their accepted content fingerprints."
        )
        if missing:
            text = "Some source files are missing or unreadable. Locate them before continuing."
        label = QLabel(text)
        label.setWordWrap(True)
        layout.addWidget(label)
        self.table = QTableWidget(len(rows), 5)
        self.table.setHorizontalHeaderLabels(
            ["Map", "Current file", "Status", "Reference SHA-256", "Current SHA-256"]
        )
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        for i, row in enumerate(rows):
            expected = row["expected"] or {}
            current = row["current"] or {}
            values = [
                row["name"],
                os.path.basename(row["path"]),
                row["status"],
                expected.get("sha256", "Not recorded"),
                current.get("sha256", "Unavailable"),
            ]
            for j, value in enumerate(values):
                item = QTableWidgetItem(value[:16] + "…" if j >= 3 and len(value) == 64 else value)
                item.setToolTip(str(value) + ("\n" + row["message"] if row["message"] else ""))
                self.table.setItem(i, j, item)
        layout.addWidget(self.table)
        self.reason_edit = QLineEdit()
        self.reason_edit.setPlaceholderText("Optional note explaining the accepted change")
        self.reason_edit.setVisible(changed or unverified)
        layout.addWidget(self.reason_edit)
        buttons = QDialogButtonBox()
        if changed or unverified:
            self.accept_button = buttons.addButton(
                "Use these changed files" if changed else "Use current files as baseline",
                QDialogButtonBox.AcceptRole,
            )
            self.accept_button.setEnabled(not missing)
            buttons.addButton("Cancel", QDialogButtonBox.RejectRole)
        else:
            self.accept_button = None
            buttons.addButton(
                "Continue" if opening and not missing else "Close", QDialogButtonBox.AcceptRole
            )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def reason(self):
        """Return the reason entered for the source decision."""
        return (
            self.reason_edit.text().strip()
            or "The source-file comparison was reviewed and the displayed current files were explicitly accepted."
        )
