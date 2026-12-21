"""Choose the maps, ratios and formulas to calculate."""

from typing import List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWizardPage,
)

from elementti.formulas import compile_formula_expression
from elementti.gui.steps import step_title
from elementti.gui.widgets import add_compact_help_row, set_compact_layout, set_page_layout
from elementti.settings import AppState, FormulaOutput


class OutputsPage(QWizardPage):
    """Select direct maps and define ratios and formula outputs."""

    def __init__(self):
        super().__init__()
        self.setTitle(step_title(3, "Outputs"))
        self.setSubTitle("Select maps, ratios, and custom formulas.")

        layout = QVBoxLayout()
        set_compact_layout(layout)

        add_compact_help_row(
            layout,
            self,
            "Select direct maps, ratio maps, and optional custom formula maps to generate.",
            "Output selection help",
            "Use this page to decide which outputs Elementti should generate. Direct maps are the individual imported arrays, such as Cl, Fe, or greyscale. Ratio maps are calculated from two selected arrays, for example Cl / Fe or Ca / P.\n\n"
            "Tick a file name if you want Elementti to generate it as a direct map. To create a ratio map, choose the numerator and denominator from the drop-down boxes and click 'Add ratio'.\n\n"
            "Custom formulas let you create calculated maps such as X + Y / Z, (X + Y) / Z, X / (Y + Z), sqrt(X), or log10(X). Use input-map names directly when they are simple names like Cl or Fe. For names with spaces or symbols, write the exact input name in square brackets or braces, for example [My map] / Fe or {My map} / Fe. Supported operators are +, -, *, /, **, parentheses, unary +/- and the functions sqrt(), log(), ln(), log10(), log2(), exp(), abs(), sin(), cos(), tan(), min(), max(), minimum(), maximum(), and clip().\n\n"
            "Choose ratios and formulas carefully: very small denominator values can create unstable or very large values. Later pages allow low-value protection, conditional replacement, and display masking to help manage these cases. Non-finite results, such as division by zero or invalid logarithms, are stored as NaN.",
            how_keys=[("ratios_formulas", "How ratios and formulas work")],
        )

        layout.addWidget(QLabel("Maps to plot:"))
        self.maps_list = QListWidget()
        self.maps_list.itemChanged.connect(self.on_maps_changed)
        layout.addWidget(self.maps_list)

        layout.addWidget(QLabel("Ratios to create:"))

        ratio_row = QHBoxLayout()
        self.numerator_combo = QComboBox()
        self.denominator_combo = QComboBox()
        self.add_ratio_button = QPushButton("Add ratio")
        self.add_ratio_button.clicked.connect(self.add_ratio)

        ratio_row.addWidget(QLabel("Numerator"))
        ratio_row.addWidget(self.numerator_combo)
        ratio_row.addWidget(QLabel("Denominator"))
        ratio_row.addWidget(self.denominator_combo)
        ratio_row.addWidget(self.add_ratio_button)
        layout.addLayout(ratio_row)

        self.ratio_list = QListWidget()
        self.ratio_list.setSelectionMode(QAbstractItemView.SingleSelection)
        layout.addWidget(self.ratio_list)

        ratio_remove_row = QHBoxLayout()
        self.remove_ratio_button = QPushButton("Remove selected ratio")
        self.remove_ratio_button.clicked.connect(self.remove_selected_ratio)
        ratio_remove_row.addWidget(self.remove_ratio_button)
        ratio_remove_row.addStretch()
        layout.addLayout(ratio_remove_row)

        layout.addWidget(QLabel("Custom formulas:"))

        formula_row = QHBoxLayout()
        self.formula_name_edit = QLineEdit()
        self.formula_name_edit.setPlaceholderText("Output name, e.g. Cl_plus_Fe_over_O")
        self.formula_expression_edit = QLineEdit()
        self.formula_expression_edit.setPlaceholderText("Formula, e.g. (Cl + Fe) / O")
        self.add_formula_button = QPushButton("Add formula")
        self.add_formula_button.clicked.connect(self.add_formula)
        formula_row.addWidget(QLabel("Name"))
        formula_row.addWidget(self.formula_name_edit, stretch=1)
        formula_row.addWidget(QLabel("Expression"))
        formula_row.addWidget(self.formula_expression_edit, stretch=2)
        formula_row.addWidget(self.add_formula_button)
        layout.addLayout(formula_row)

        self.formula_list = QListWidget()
        self.formula_list.setSelectionMode(QAbstractItemView.SingleSelection)
        layout.addWidget(self.formula_list)

        formula_remove_row = QHBoxLayout()
        self.remove_formula_button = QPushButton("Remove selected formula")
        self.remove_formula_button.clicked.connect(self.remove_selected_formula)
        formula_remove_row.addWidget(self.remove_formula_button)
        formula_remove_row.addStretch()
        layout.addLayout(formula_remove_row)

        self.status_label = QLabel("Choose at least one map, ratio, or formula.")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        set_page_layout(self, layout)

    @property
    def state(self) -> AppState:
        """Return the current output settings."""
        return self.wizard().state

    def initializePage(self):
        """Restore map and expression selections on entry."""
        self.populate_maps_list()
        self.populate_ratio_combos()
        self.populate_ratio_list()
        self.populate_formula_list()
        self.update_status()

    def isComplete(self):
        """Check whether at least one output has been selected."""
        return (
            len(self.get_selected_maps()) > 0
            or len(self.state.selected_ratios) > 0
            or len(self.state.selected_formulas) > 0
        )

    def populate_maps_list(self):
        """Show the available input maps with their selection states."""
        self.maps_list.blockSignals(True)
        self.maps_list.clear()
        for name in self.state.get_ordered_names():
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if name in self.state.selected_maps else Qt.Unchecked)
            self.maps_list.addItem(item)
        self.maps_list.blockSignals(False)

    def populate_ratio_combos(self):
        """Fill the numerator and denominator choices."""
        names = self.state.get_ordered_names()
        self.numerator_combo.clear()
        self.denominator_combo.clear()
        self.numerator_combo.addItems(names)
        self.denominator_combo.addItems(names)

    def populate_ratio_list(self):
        """Display the selected ratios in order."""
        self.ratio_list.clear()
        for num, den in self.state.selected_ratios:
            self.ratio_list.addItem(f"{num} / {den}")

    def populate_formula_list(self):
        """Display the named formula expressions."""
        self.formula_list.clear()
        for formula in self.state.selected_formulas:
            self.formula_list.addItem(f"{formula.name} = {formula.expression}")

    def get_selected_maps(self) -> List[str]:
        """Read the checked direct maps."""
        selected = []
        for i in range(self.maps_list.count()):
            item = self.maps_list.item(i)
            if item.checkState() == Qt.Checked:
                selected.append(item.text())
        return selected

    def on_maps_changed(self, _item):
        """Update the output selection after a map is toggled."""
        self.state.selected_maps = self.get_selected_maps()
        self.update_status()
        self.completeChanged.emit()

    def current_output_names_without_formula_row(
        self, formula_row_to_ignore: Optional[int] = None
    ) -> set:
        """Collect output names except the formula being edited."""
        names = set(self.get_selected_maps())
        names.update(f"{num} / {den}" for num, den in self.state.selected_ratios)
        for idx, formula in enumerate(self.state.selected_formulas):
            if formula_row_to_ignore is not None and idx == formula_row_to_ignore:
                continue
            formula_name = formula.name.strip()
            if formula_name:
                names.add(formula_name)
        return names

    def validate_formula_output_name(
        self, formula_name: str, formula_row_to_ignore: Optional[int] = None
    ) -> bool:
        """Check a proposed formula name against other outputs."""
        if formula_name == "":
            QMessageBox.warning(
                self, "Missing formula name", "Please enter an output name for the formula."
            )
            return False
        if formula_name.lower() == "all outputs":
            QMessageBox.warning(
                self,
                "Invalid formula name",
                "'All outputs' is reserved for masking rules. Please choose another formula name.",
            )
            return False
        if any(ch in formula_name for ch in "[]{}=\n\r\t"):
            QMessageBox.warning(
                self,
                "Invalid formula name",
                "Formula output names cannot contain [, ], {, }, =, tabs, or line breaks.",
            )
            return False
        if formula_name in self.state.get_ordered_names():
            QMessageBox.warning(
                self,
                "Formula name conflicts with input map",
                f"'{formula_name}' is already an input-map name. Please choose a different formula output name.",
            )
            return False
        if formula_name in self.current_output_names_without_formula_row(formula_row_to_ignore):
            QMessageBox.warning(
                self,
                "Duplicate output name",
                f"'{formula_name}' is already selected as a map, ratio, or formula output. Please choose a unique name.",
            )
            return False
        return True

    def add_ratio(self):
        """Add a numerator and denominator pair to the selection."""
        num = self.numerator_combo.currentText().strip()
        den = self.denominator_combo.currentText().strip()

        if not num or not den:
            QMessageBox.warning(
                self, "Missing selection", "Please choose both numerator and denominator."
            )
            return

        if num == den:
            QMessageBox.warning(
                self, "Invalid ratio", "Numerator and denominator cannot be the same."
            )
            return

        ratio = (num, den)
        ratio_name = f"{num} / {den}"
        if ratio in self.state.selected_ratios:
            QMessageBox.warning(self, "Duplicate ratio", "That ratio has already been added.")
            return
        if any(formula.name.strip() == ratio_name for formula in self.state.selected_formulas):
            QMessageBox.warning(
                self,
                "Duplicate output name",
                f"A custom formula already uses the output name '{ratio_name}'. Rename or remove that formula first.",
            )
            return

        self.state.selected_ratios.append(ratio)
        self.populate_ratio_list()
        self.update_status()
        self.completeChanged.emit()

    def remove_selected_ratio(self):
        """Remove the highlighted ratio."""
        row = self.ratio_list.currentRow()
        if row < 0:
            QMessageBox.warning(self, "No ratio selected", "Please select a ratio first.")
            return

        del self.state.selected_ratios[row]
        self.populate_ratio_list()
        self.update_status()
        self.completeChanged.emit()

    def add_formula(self, _checked=False) -> bool:
        """Check and add the proposed formula."""
        formula_name = self.formula_name_edit.text().strip()
        expression = self.formula_expression_edit.text().strip()

        if not self.validate_formula_output_name(formula_name):
            return False
        if expression == "":
            QMessageBox.warning(self, "Missing formula", "Please enter a formula expression.")
            return False

        try:
            compile_formula_expression(expression, self.state.get_ordered_names())
        except ValueError as e:
            QMessageBox.warning(self, "Invalid formula", str(e))
            return False

        self.state.selected_formulas.append(FormulaOutput(name=formula_name, expression=expression))
        self.formula_name_edit.clear()
        self.formula_expression_edit.clear()
        self.populate_formula_list()
        self.update_status()
        self.completeChanged.emit()
        return True

    def remove_selected_formula(self):
        """Remove the highlighted formula."""
        row = self.formula_list.currentRow()
        if row < 0:
            QMessageBox.warning(self, "No formula selected", "Please select a formula first.")
            return

        del self.state.selected_formulas[row]
        self.populate_formula_list()
        self.update_status()
        self.completeChanged.emit()

    def validatePage(self):
        """Check the expressions and save the selected outputs."""
        self.state.selected_maps = self.get_selected_maps()

        if self.formula_name_edit.text().strip() or self.formula_expression_edit.text().strip():
            if not self.add_formula():
                return False

        seen_formula_names = set()
        for idx, formula in enumerate(self.state.selected_formulas):
            formula_name = formula.name.strip()
            expression = formula.expression.strip()
            if formula_name in seen_formula_names:
                QMessageBox.warning(
                    self,
                    "Duplicate formula name",
                    f"Formula name '{formula_name}' is used more than once.",
                )
                return False
            seen_formula_names.add(formula_name)
            if not self.validate_formula_output_name(formula_name, formula_row_to_ignore=idx):
                return False
            try:
                compile_formula_expression(expression, self.state.get_ordered_names())
            except ValueError as e:
                QMessageBox.warning(
                    self, "Invalid formula", f"Formula '{formula_name}' is invalid.\n\n{str(e)}"
                )
                return False

        if (
            not self.state.selected_maps
            and not self.state.selected_ratios
            and not self.state.selected_formulas
        ):
            QMessageBox.warning(
                self, "Nothing selected", "Please choose at least one map, ratio, or formula."
            )
            return False

        self.state.prune_display_settings_to_current_outputs()
        return True

    def update_status(self):
        """Refresh the summary of selected outputs."""
        self.status_label.setText(
            f"Selected maps: {len(self.get_selected_maps())}    "
            f"Selected ratios: {len(self.state.selected_ratios)}    "
            f"Selected formulas: {len(self.state.selected_formulas)}"
        )
