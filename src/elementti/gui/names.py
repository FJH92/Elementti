"""Assign a unique name to each input map."""

import os

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QHeaderView,
    QLabel,
    QMessageBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWizardPage,
)

from elementti.gui.steps import step_title
from elementti.gui.widgets import add_compact_help_row, set_compact_layout, set_page_layout
from elementti.paths import suggest_name
from elementti.settings import AppState


class RenamePage(QWizardPage):
    """Choose distinct map names for formulas and output labels."""

    def __init__(self):
        super().__init__()
        self.setTitle(step_title(2, "Names"))
        self.setSubTitle("Assign short names.")

        layout = QVBoxLayout()
        set_compact_layout(layout)

        add_compact_help_row(
            layout,
            self,
            "Give each imported file a short unique name used later in the workflow.",
            "Rename help",
            "Use this page to give each imported CSV file a short, meaningful name. These names are used throughout the rest of Elementti: for selecting maps, defining ratios, setting masks, choosing display settings, creating line profiles, and naming exported files.\n\n"
            "The left column shows the original file name. The right column contains the name that Elementti will use internally. Examples are Cl, Fe, O, Ca, P, greyscale, Cl500X, or Fe100X.\n\n"
            "Each name must be unique. Avoid using the same name for two different files. If you change names after later settings have already been selected, Elementti resets dependent settings so that ratios and masks do not refer to old names.",
        )

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Original CSV file", "Name to use in the app"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectItems)
        self.table.setEditTriggers(QAbstractItemView.AllEditTriggers)
        self.table.cellClicked.connect(self.start_editing_name_cell)
        layout.addWidget(self.table)

        self.status_label = QLabel("Click a cell in the right column to rename it.")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        set_page_layout(self, layout)

    @property
    def state(self) -> AppState:
        """Return the shared input settings."""
        return self.wizard().state

    def initializePage(self):
        """Restore assigned names on entry."""
        self.populate_table()

    def populate_table(self):
        """Pair each filename with an editable name."""
        self.table.setRowCount(0)
        used_names = set()

        for path in self.state.selected_file_paths:
            row = self.table.rowCount()
            self.table.insertRow(row)

            original_name = os.path.basename(path)
            original_item = QTableWidgetItem(original_name)
            original_item.setFlags(original_item.flags() & ~Qt.ItemIsEditable)
            original_item.setData(Qt.UserRole, path)

            chosen_name = self.state.renamed_names_by_path.get(path)
            if chosen_name is None:
                chosen_name = suggest_name(original_name, used_names)

            used_names.add(chosen_name)

            self.table.setItem(row, 0, original_item)
            self.table.setItem(row, 1, QTableWidgetItem(chosen_name))

    def start_editing_name_cell(self, row, column):
        """Begin editing the current map name."""
        if column != 1:
            return
        item = self.table.item(row, column)
        if item is None:
            return
        self.table.editItem(item)
        QTimer.singleShot(0, self.select_all_editor_text)

    def select_all_editor_text(self):
        """Select the current text for replacement."""
        editor = QApplication.focusWidget()
        if editor is not None and hasattr(editor, "selectAll"):
            editor.selectAll()

    def validatePage(self):
        """Check and store names for the selected files."""
        names = []
        result = {}

        for row in range(self.table.rowCount()):
            original_item = self.table.item(row, 0)
            chosen_item = self.table.item(row, 1)

            if original_item is None or chosen_item is None:
                QMessageBox.warning(self, "Incomplete row", "One row is incomplete.")
                return False

            original_name = original_item.text()
            path = original_item.data(Qt.UserRole)
            chosen_name = chosen_item.text().strip()

            if not chosen_name:
                QMessageBox.warning(
                    self, "Empty name", f"Please enter a name for '{original_name}'."
                )
                return False

            names.append(chosen_name)
            result[path] = chosen_name

        old_names_by_path = dict(self.state.renamed_names_by_path)

        if len(names) != len(set(names)):
            QMessageBox.warning(self, "Duplicate names", "Each chosen name must be unique.")
            return False

        self.state.renamed_names_by_path = result

        if old_names_by_path != result:
            self.state.reset_all_dependent_settings()

        self.status_label.setText("Renaming finished successfully.")
        return True
