"""Configure greyscale masks, minimum values and replacement rules."""

from typing import List, Optional

from matplotlib.colors import is_color_like
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWizardPage,
)

from elementti.gui.help import how_button
from elementti.gui.steps import PageIds, step_title
from elementti.gui.widgets import add_compact_help_row, set_compact_layout, set_page_layout
from elementti.numbers import parse_float_user_text
from elementti.settings import (
    CONDITIONAL_OPERATORS,
    GRAYSCALE_CONDITIONS,
    AppState,
    ConditionalReplacementRule,
    GrayscaleMaskRule,
    LowValueRule,
    normalize_conditional_operator,
    normalize_grayscale_condition,
)


class MaskingIntroPage(QWizardPage):
    """Ask whether to configure masks and numerical rules."""

    def __init__(self):
        super().__init__()
        self.setTitle(step_title(5, "Masking and noise removal"))
        self.setSubTitle("Choose whether to configure optional preprocessing rules.")

        layout = QVBoxLayout()
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(12)

        card = QFrame()
        card.setObjectName("optionalDecisionCard")
        card.setMinimumWidth(760)
        card.setMaximumWidth(1100)
        card.setMinimumHeight(220)
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        card.setStyleSheet(
            "QFrame#optionalDecisionCard { background: white; border: 1px solid #d6d6d6; border-radius: 8px; }"
        )
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(22, 18, 22, 18)
        card_layout.setSpacing(14)

        title_label = QLabel("Optional masking and noise removal")
        title_label.setStyleSheet("font-weight: 700; font-size: 15px;")
        card_layout.addWidget(title_label)

        summary_label = QLabel(
            "Choose Yes if your maps need optional cleaning or conditioning before figure export. "
            "You can mask background or pores using a greyscale image, protect very small values before ratio calculations, "
            "or apply a conditional rule such as setting Cl to zero where Fe is above a chosen threshold. "
            "Choose No if you only want direct maps, ratios, custom formulas, and normal visualization without these extra processing rules."
        )
        summary_label.setWordWrap(True)
        summary_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        card_layout.addWidget(summary_label)

        choice_row = QHBoxLayout()
        choice_row.setSpacing(10)
        choice_row.addWidget(QLabel("Apply masking and noise removal:"))
        self.enable_combo = QComboBox()
        self.enable_combo.addItems(["No", "Yes"])
        self.enable_combo.setMinimumWidth(110)
        choice_row.addWidget(self.enable_combo)
        choice_row.addStretch()
        card_layout.addLayout(choice_row)

        layout.addWidget(card, 0, Qt.AlignTop)
        layout.addStretch()

        set_page_layout(self, layout, scrollable=False)

    @property
    def state(self) -> AppState:
        """Return the shared project settings."""
        return self.wizard().state

    def initializePage(self):
        """Restore the choice to use processing rules."""
        self.enable_combo.setCurrentText(
            "Yes" if self.state.masking_and_noise_settings.enabled else "No"
        )

    def validatePage(self):
        """Record the switch for masking and noise controls."""
        self.state.masking_and_noise_settings.enabled = self.enable_combo.currentText() == "Yes"
        return True

    def nextId(self):
        """Visit the rule editor or continue to display settings."""
        if self.enable_combo.currentText() == "Yes":
            return PageIds.PAGE_MASKING_SETTINGS
        return PageIds.PAGE_DISPLAY


class MaskingSettingsPage(QWizardPage):
    """Edit low-value floors, replacements and grayscale overlays."""

    def __init__(self):
        super().__init__()
        self.setTitle(step_title(5, "Masking and noise-removal settings"))
        self.setSubTitle("Configure optional rules.")

        layout = QVBoxLayout()
        set_compact_layout(layout)

        add_compact_help_row(
            layout,
            self,
            "Set optional masking/noise rules. All thresholds are interpreted after scaling.",
            "Masking settings help",
            "Use this page to configure optional masking and noise-removal rules. You may use only one method or combine several methods in the same run. All threshold values, limits, and replacement values are interpreted after the scale factors from the preprocessing page have been applied. For example, if Fe values were scaled by 0.01, then a threshold of 70 means 70 after scaling, not 7000 in the original CSV.\n\n"
            "Method 1, greyscale masking, is useful when a greyscale or reference image identifies regions that should not be visually interpreted, such as empty background, pores, cracks, shadowed regions, or areas outside the sample. Greyscale masking hides pixels in figures and affects automatic visible min/max values, but it does not modify the processed numerical arrays saved as CSV.\n\n"
            "Method 2, low-value protection, replaces finite values that are less than or equal to a chosen minimum allowed value. This can reduce unstable ratios caused by very small denominator values. Because it changes the processed numerical array for the selected file, it can affect exported processed CSV files, ratio maps, and custom formula maps.\n\n"
            "Method 3, conditional replacement, modifies a selected target array before ratio calculation. For example, you can define rules such as: if Fe is above 70, set Cl = 0. The condition-source file and target file must have the same array shape. Use this only when the rule has a clear physical or analytical meaning for the dataset.",
        )

        layout.addWidget(QLabel("Method 1: Grayscale masking"))

        row = QHBoxLayout()
        row.addWidget(QLabel("Use this method:"))
        self.grayscale_enable_combo = QComboBox()
        self.grayscale_enable_combo.addItems(["No", "Yes"])
        self.grayscale_enable_combo.currentTextChanged.connect(self.update_enabled_state)
        row.addWidget(self.grayscale_enable_combo)
        row.addSpacing(12)
        row.addWidget(how_button(self, "grayscale_mask"))
        row.addStretch()
        layout.addLayout(row)

        self.grayscale_table = QTableWidget(0, 7)
        self.grayscale_table.setHorizontalHeaderLabels(
            [
                "Use rule",
                "Source file",
                "Apply to output",
                "Condition",
                "Value A",
                "Value B",
                "Mask color",
            ]
        )
        self.grayscale_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeToContents
        )
        self.grayscale_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.grayscale_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.grayscale_table.horizontalHeader().setSectionResizeMode(
            3, QHeaderView.ResizeToContents
        )
        self.grayscale_table.horizontalHeader().setSectionResizeMode(
            4, QHeaderView.ResizeToContents
        )
        self.grayscale_table.horizontalHeader().setSectionResizeMode(
            5, QHeaderView.ResizeToContents
        )
        self.grayscale_table.horizontalHeader().setSectionResizeMode(6, QHeaderView.Stretch)
        self.grayscale_table.verticalHeader().setVisible(False)
        layout.addWidget(self.grayscale_table)

        row = QHBoxLayout()
        self.add_grayscale_rule_button = QPushButton("Add grayscale rule")
        self.remove_grayscale_rule_button = QPushButton("Remove selected grayscale rule")
        self.add_grayscale_rule_button.clicked.connect(self.add_grayscale_rule)
        self.remove_grayscale_rule_button.clicked.connect(self.remove_selected_grayscale_rule)
        row.addWidget(self.add_grayscale_rule_button)
        row.addWidget(self.remove_grayscale_rule_button)
        row.addStretch()
        layout.addLayout(row)

        layout.addWidget(QLabel("Method 2: Low-value protection"))

        row = QHBoxLayout()
        row.addWidget(QLabel("Use this method:"))
        self.low_value_enable_combo = QComboBox()
        self.low_value_enable_combo.addItems(["No", "Yes"])
        self.low_value_enable_combo.currentTextChanged.connect(self.update_enabled_state)
        row.addWidget(self.low_value_enable_combo)
        row.addSpacing(12)
        row.addWidget(how_button(self, "low_value"))
        row.addStretch()
        layout.addLayout(row)

        self.low_value_table = QTableWidget(0, 3)
        self.low_value_table.setHorizontalHeaderLabels(
            ["File", "Use protection", "Minimum allowed value (after scaling)"]
        )
        self.low_value_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.low_value_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeToContents
        )
        self.low_value_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.low_value_table.verticalHeader().setVisible(False)
        layout.addWidget(self.low_value_table)

        layout.addWidget(QLabel("Method 3: Conditional replacement"))

        row = QHBoxLayout()
        row.addWidget(QLabel("Use this method:"))
        self.conditional_enable_combo = QComboBox()
        self.conditional_enable_combo.addItems(["No", "Yes"])
        self.conditional_enable_combo.currentTextChanged.connect(self.update_enabled_state)
        row.addWidget(self.conditional_enable_combo)
        row.addSpacing(12)
        row.addWidget(how_button(self, "conditional"))
        row.addStretch()
        layout.addLayout(row)

        self.conditional_table = QTableWidget(0, 7)
        self.conditional_table.setHorizontalHeaderLabels(
            [
                "Use rule",
                "If file",
                "Condition",
                "Value A",
                "Value B",
                "Then set file",
                "To value",
            ]
        )
        self.conditional_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeToContents
        )
        self.conditional_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.conditional_table.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeToContents
        )
        self.conditional_table.horizontalHeader().setSectionResizeMode(
            3, QHeaderView.ResizeToContents
        )
        self.conditional_table.horizontalHeader().setSectionResizeMode(
            4, QHeaderView.ResizeToContents
        )
        self.conditional_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        self.conditional_table.horizontalHeader().setSectionResizeMode(
            6, QHeaderView.ResizeToContents
        )
        self.conditional_table.verticalHeader().setVisible(False)
        layout.addWidget(self.conditional_table)

        row = QHBoxLayout()
        self.add_rule_button = QPushButton("Add rule")
        self.remove_rule_button = QPushButton("Remove selected rule")
        self.add_rule_button.clicked.connect(self.add_conditional_rule)
        self.remove_rule_button.clicked.connect(self.remove_selected_conditional_rule)
        row.addWidget(self.add_rule_button)
        row.addWidget(self.remove_rule_button)
        row.addStretch()
        layout.addLayout(row)

        self.status_label = QLabel(
            "Choose the masking and noise-removal settings you want, then click Next."
        )
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        set_page_layout(self, layout)

    @property
    def state(self) -> AppState:
        """Return the current analysis settings."""
        return self.wizard().state

    def initializePage(self):
        """Load the rule tables for the current inputs."""
        self.populate_grayscale_table()
        self.populate_low_value_table()
        self.populate_conditional_table()

        settings = self.state.masking_and_noise_settings
        self.grayscale_enable_combo.setCurrentText("Yes" if settings.grayscale_enabled else "No")
        self.low_value_enable_combo.setCurrentText("Yes" if settings.low_value_enabled else "No")
        self.conditional_enable_combo.setCurrentText(
            "Yes" if settings.conditional_enabled else "No"
        )

        self.update_enabled_state()

    def ensure_default_low_value_settings_exist(self):
        """Create missing floor entries for the available maps."""
        settings = self.state.masking_and_noise_settings
        for name in self.state.get_ordered_names():
            settings.low_value_by_name.setdefault(name, LowValueRule())

    def populate_low_value_table(self):
        """Show the enabled inputs and their lower limits."""
        self.ensure_default_low_value_settings_exist()
        self.low_value_table.setRowCount(0)

        for name in self.state.get_ordered_names():
            row = self.low_value_table.rowCount()
            self.low_value_table.insertRow(row)

            name_item = QTableWidgetItem(name)
            name_item.setFlags(name_item.flags() & ~Qt.ItemIsEditable)
            self.low_value_table.setItem(row, 0, name_item)

            rule = self.state.masking_and_noise_settings.low_value_by_name[name]

            use_combo = QComboBox()
            use_combo.addItems(["No", "Yes"])
            use_combo.setCurrentText("Yes" if rule.enabled else "No")
            use_combo.currentTextChanged.connect(self.update_enabled_state)
            self.low_value_table.setCellWidget(row, 1, use_combo)

            floor_edit = QLineEdit(rule.floor)
            floor_edit.setPlaceholderText("Example: 0.05")
            self.low_value_table.setCellWidget(row, 2, floor_edit)

    def read_low_value_table_to_settings(self):
        """Store each lower limit with its input name."""
        result = {}
        for row in range(self.low_value_table.rowCount()):
            name = self.low_value_table.item(row, 0).text()
            use_combo = self.low_value_table.cellWidget(row, 1)
            floor_edit = self.low_value_table.cellWidget(row, 2)
            result[name] = LowValueRule(
                enabled=(use_combo.currentText() == "Yes"),
                floor=floor_edit.text().strip(),
            )
        self.state.masking_and_noise_settings.low_value_by_name = result

    def populate_grayscale_table(self):
        """Fill the grayscale table in rule order."""
        self.grayscale_table.setRowCount(0)
        names = self.state.get_ordered_names()
        output_names = self.state.get_output_names()
        rules = self.state.masking_and_noise_settings.grayscale_rules

        for rule in rules:
            self.add_grayscale_rule_row(rule, names, output_names)

    def add_grayscale_rule_row(
        self,
        rule: Optional[GrayscaleMaskRule] = None,
        names: Optional[List[str]] = None,
        output_names: Optional[List[str]] = None,
    ):
        """Add controls for one grayscale rule."""
        if names is None:
            names = self.state.get_ordered_names()
        if output_names is None:
            output_names = self.state.get_output_names()

        if rule is None:
            source_default = names[0] if names else ""
            rule = GrayscaleMaskRule(
                enabled=True,
                source_name=source_default,
                target_output_name="All outputs",
                condition="below",
                value_a="",
                value_b="",
                color="white",
            )

        row = self.grayscale_table.rowCount()
        self.grayscale_table.insertRow(row)

        use_combo = QComboBox()
        use_combo.addItems(["No", "Yes"])
        use_combo.setCurrentText("Yes" if rule.enabled else "No")
        use_combo.currentTextChanged.connect(
            lambda _text, r=row: self.update_grayscale_row_state(r)
        )
        self.grayscale_table.setCellWidget(row, 0, use_combo)

        source_combo = QComboBox()
        source_combo.addItems(names)
        if rule.source_name:
            idx = source_combo.findText(rule.source_name)
            if idx >= 0:
                source_combo.setCurrentIndex(idx)
        self.grayscale_table.setCellWidget(row, 1, source_combo)

        target_combo = QComboBox()
        target_combo.addItems(["All outputs"] + output_names)
        target_name = rule.target_output_name.strip() or "All outputs"
        if target_combo.findText(target_name) < 0:
            target_combo.addItem(target_name)
        target_combo.setCurrentText(target_name)
        self.grayscale_table.setCellWidget(row, 2, target_combo)

        condition_combo = QComboBox()
        condition_combo.addItems(GRAYSCALE_CONDITIONS)
        condition_combo.setCurrentText(normalize_grayscale_condition(rule.condition) or "below")
        condition_combo.currentTextChanged.connect(
            lambda _text, r=row: self.update_grayscale_row_state(r)
        )
        self.grayscale_table.setCellWidget(row, 3, condition_combo)

        value_a_edit = QLineEdit(rule.value_a)
        value_a_edit.setPlaceholderText("Example: 20")
        self.grayscale_table.setCellWidget(row, 4, value_a_edit)

        value_b_edit = QLineEdit(rule.value_b)
        value_b_edit.setPlaceholderText("Only for between/outside")
        self.grayscale_table.setCellWidget(row, 5, value_b_edit)

        color_edit = QLineEdit(rule.color)
        color_edit.setPlaceholderText("Example: black or #000000")
        self.grayscale_table.setCellWidget(row, 6, color_edit)

        self.update_grayscale_row_state(row)

    def read_grayscale_table_to_settings(self):
        """Read grayscale conditions and output targets in table order."""
        rules = []
        for row in range(self.grayscale_table.rowCount()):
            use_combo = self.grayscale_table.cellWidget(row, 0)
            source_combo = self.grayscale_table.cellWidget(row, 1)
            target_combo = self.grayscale_table.cellWidget(row, 2)
            condition_combo = self.grayscale_table.cellWidget(row, 3)
            value_a_edit = self.grayscale_table.cellWidget(row, 4)
            value_b_edit = self.grayscale_table.cellWidget(row, 5)
            color_edit = self.grayscale_table.cellWidget(row, 6)

            rules.append(
                GrayscaleMaskRule(
                    enabled=(use_combo.currentText() == "Yes"),
                    source_name=source_combo.currentText().strip(),
                    target_output_name=target_combo.currentText().strip(),
                    condition=normalize_grayscale_condition(condition_combo.currentText().strip()),
                    value_a=value_a_edit.text().strip(),
                    value_b=value_b_edit.text().strip(),
                    color=color_edit.text().strip(),
                )
            )

        self.state.masking_and_noise_settings.grayscale_rules = rules

    def add_grayscale_rule(self):
        """Append a grayscale rule to the editor."""
        self.read_grayscale_table_to_settings()
        names = self.state.get_ordered_names()
        source_default = names[0] if names else ""

        self.state.masking_and_noise_settings.grayscale_rules.append(
            GrayscaleMaskRule(
                enabled=True,
                source_name=source_default,
                target_output_name="All outputs",
                condition="below",
                value_a="",
                value_b="",
                color="white",
            )
        )
        self.populate_grayscale_table()
        self.update_enabled_state()

    def remove_selected_grayscale_rule(self):
        """Remove the selected overlay rule."""
        row = self.grayscale_table.currentRow()
        if row < 0:
            QMessageBox.warning(
                self, "No grayscale rule selected", "Please select a grayscale rule first."
            )
            return

        self.read_grayscale_table_to_settings()
        del self.state.masking_and_noise_settings.grayscale_rules[row]
        self.populate_grayscale_table()
        self.update_enabled_state()

    def update_grayscale_row_state(self, row: int):
        """Enable the limits needed by this grayscale condition."""
        if row < 0 or row >= self.grayscale_table.rowCount():
            return

        method_enabled = self.grayscale_enable_combo.currentText() == "Yes"
        use_combo = self.grayscale_table.cellWidget(row, 0)
        source_combo = self.grayscale_table.cellWidget(row, 1)
        target_combo = self.grayscale_table.cellWidget(row, 2)
        condition_combo = self.grayscale_table.cellWidget(row, 3)
        value_a_edit = self.grayscale_table.cellWidget(row, 4)
        value_b_edit = self.grayscale_table.cellWidget(row, 5)
        color_edit = self.grayscale_table.cellWidget(row, 6)

        rule_enabled = method_enabled and use_combo.currentText() == "Yes"
        needs_two_values = condition_combo.currentText() in ("between", "outside")

        use_combo.setEnabled(method_enabled)
        source_combo.setEnabled(rule_enabled)
        target_combo.setEnabled(rule_enabled)
        condition_combo.setEnabled(rule_enabled)
        value_a_edit.setEnabled(rule_enabled)
        value_b_edit.setEnabled(rule_enabled and needs_two_values)
        color_edit.setEnabled(rule_enabled)

    def populate_conditional_table(self):
        """Restore the ordered list of replacement rules."""
        self.conditional_table.setRowCount(0)
        names = self.state.get_ordered_names()
        rules = self.state.masking_and_noise_settings.conditional_rules

        for rule in rules:
            self.add_conditional_rule_row(rule, names)

    def add_conditional_rule_row(
        self, rule: Optional[ConditionalReplacementRule] = None, names: Optional[List[str]] = None
    ):
        """Add controls for one conditional replacement."""
        if names is None:
            names = self.state.get_ordered_names()

        if rule is None:
            source_default = names[0] if names else ""
            target_default = names[0] if names else ""
            rule = ConditionalReplacementRule(
                enabled=True,
                condition_source_name=source_default,
                condition_operator="above",
                value_a="",
                value_b="",
                target_name=target_default,
                replacement_value="",
            )

        row = self.conditional_table.rowCount()
        self.conditional_table.insertRow(row)

        use_combo = QComboBox()
        use_combo.addItems(["No", "Yes"])
        use_combo.setCurrentText("Yes" if rule.enabled else "No")
        use_combo.currentTextChanged.connect(
            lambda _text, r=row: self.update_conditional_row_state(r)
        )
        self.conditional_table.setCellWidget(row, 0, use_combo)

        source_combo = QComboBox()
        source_combo.addItems(names)
        if rule.condition_source_name:
            idx = source_combo.findText(rule.condition_source_name)
            if idx >= 0:
                source_combo.setCurrentIndex(idx)
        self.conditional_table.setCellWidget(row, 1, source_combo)

        operator_combo = QComboBox()
        operator_combo.addItems(CONDITIONAL_OPERATORS)
        operator_combo.setCurrentText(
            normalize_conditional_operator(rule.condition_operator) or "above"
        )
        operator_combo.currentTextChanged.connect(
            lambda _text, r=row: self.update_conditional_row_state(r)
        )
        self.conditional_table.setCellWidget(row, 2, operator_combo)

        value_a_edit = QLineEdit(rule.value_a)
        value_a_edit.setPlaceholderText("Example: 90")
        self.conditional_table.setCellWidget(row, 3, value_a_edit)

        value_b_edit = QLineEdit(rule.value_b)
        value_b_edit.setPlaceholderText("Only for between")
        self.conditional_table.setCellWidget(row, 4, value_b_edit)

        target_combo = QComboBox()
        target_combo.addItems(names)
        if rule.target_name:
            idx = target_combo.findText(rule.target_name)
            if idx >= 0:
                target_combo.setCurrentIndex(idx)
        self.conditional_table.setCellWidget(row, 5, target_combo)

        replacement_edit = QLineEdit(rule.replacement_value)
        replacement_edit.setPlaceholderText("Example: 0")
        self.conditional_table.setCellWidget(row, 6, replacement_edit)

        self.update_conditional_row_state(row)

    def read_conditional_table_to_settings(self):
        """Read replacement rules in their execution order."""
        rules = []
        for row in range(self.conditional_table.rowCount()):
            use_combo = self.conditional_table.cellWidget(row, 0)
            source_combo = self.conditional_table.cellWidget(row, 1)
            operator_combo = self.conditional_table.cellWidget(row, 2)
            value_a_edit = self.conditional_table.cellWidget(row, 3)
            value_b_edit = self.conditional_table.cellWidget(row, 4)
            target_combo = self.conditional_table.cellWidget(row, 5)
            replacement_edit = self.conditional_table.cellWidget(row, 6)

            rules.append(
                ConditionalReplacementRule(
                    enabled=(use_combo.currentText() == "Yes"),
                    condition_source_name=source_combo.currentText().strip(),
                    condition_operator=normalize_conditional_operator(
                        operator_combo.currentText().strip()
                    ),
                    value_a=value_a_edit.text().strip(),
                    value_b=value_b_edit.text().strip(),
                    target_name=target_combo.currentText().strip(),
                    replacement_value=replacement_edit.text().strip(),
                )
            )

        self.state.masking_and_noise_settings.conditional_rules = rules

    def add_conditional_rule(self):
        """Append a replacement rule to the editor."""
        self.read_conditional_table_to_settings()
        names = self.state.get_ordered_names()
        source_default = names[0] if names else ""
        target_default = names[0] if names else ""

        self.state.masking_and_noise_settings.conditional_rules.append(
            ConditionalReplacementRule(
                enabled=True,
                condition_source_name=source_default,
                condition_operator="above",
                value_a="",
                value_b="",
                target_name=target_default,
                replacement_value="",
            )
        )
        self.populate_conditional_table()
        self.update_enabled_state()

    def remove_selected_conditional_rule(self):
        """Remove the highlighted replacement."""
        row = self.conditional_table.currentRow()
        if row < 0:
            QMessageBox.warning(self, "No rule selected", "Please select a rule first.")
            return

        self.read_conditional_table_to_settings()
        del self.state.masking_and_noise_settings.conditional_rules[row]
        self.populate_conditional_table()
        self.update_enabled_state()

    def update_conditional_row_state(self, row: int):
        """Enable the controls required by this comparison."""
        if row < 0 or row >= self.conditional_table.rowCount():
            return

        method_enabled = self.conditional_enable_combo.currentText() == "Yes"
        use_combo = self.conditional_table.cellWidget(row, 0)
        source_combo = self.conditional_table.cellWidget(row, 1)
        operator_combo = self.conditional_table.cellWidget(row, 2)
        value_a_edit = self.conditional_table.cellWidget(row, 3)
        value_b_edit = self.conditional_table.cellWidget(row, 4)
        target_combo = self.conditional_table.cellWidget(row, 5)
        replacement_edit = self.conditional_table.cellWidget(row, 6)

        rule_enabled = method_enabled and use_combo.currentText() == "Yes"
        is_between = operator_combo.currentText() == "between"

        use_combo.setEnabled(method_enabled)
        source_combo.setEnabled(rule_enabled)
        operator_combo.setEnabled(rule_enabled)
        value_a_edit.setEnabled(rule_enabled)
        value_b_edit.setEnabled(rule_enabled and is_between)
        target_combo.setEnabled(rule_enabled)
        replacement_edit.setEnabled(rule_enabled)

    def update_enabled_state(self, *_args):
        """Enable fields for the currently selected rule groups."""
        grayscale_enabled = self.grayscale_enable_combo.currentText() == "Yes"
        low_value_enabled = self.low_value_enable_combo.currentText() == "Yes"
        conditional_enabled = self.conditional_enable_combo.currentText() == "Yes"

        self.grayscale_table.setEnabled(grayscale_enabled)
        self.add_grayscale_rule_button.setEnabled(grayscale_enabled)
        self.remove_grayscale_rule_button.setEnabled(grayscale_enabled)
        for row in range(self.grayscale_table.rowCount()):
            self.update_grayscale_row_state(row)

        self.low_value_table.setEnabled(low_value_enabled)
        for row in range(self.low_value_table.rowCount()):
            use_combo = self.low_value_table.cellWidget(row, 1)
            floor_edit = self.low_value_table.cellWidget(row, 2)
            use_combo.setEnabled(low_value_enabled)
            floor_edit.setEnabled(low_value_enabled and use_combo.currentText() == "Yes")

        self.conditional_table.setEnabled(conditional_enabled)
        self.add_rule_button.setEnabled(conditional_enabled)
        self.remove_rule_button.setEnabled(conditional_enabled)
        for row in range(self.conditional_table.rowCount()):
            self.update_conditional_row_state(row)

    def validatePage(self):
        """Check the active rules and store the choices."""
        self.read_grayscale_table_to_settings()
        self.read_low_value_table_to_settings()
        self.read_conditional_table_to_settings()

        settings = self.state.masking_and_noise_settings

        grayscale_enabled = self.grayscale_enable_combo.currentText() == "Yes"
        low_value_enabled = self.low_value_enable_combo.currentText() == "Yes"
        conditional_enabled = self.conditional_enable_combo.currentText() == "Yes"

        if not grayscale_enabled and not low_value_enabled and not conditional_enabled:
            QMessageBox.warning(
                self,
                "No method selected",
                "Please turn on at least one method, or go back and choose 'No' for masking and noise removal.",
            )
            return False

        if grayscale_enabled:
            active_grayscale_rules = [rule for rule in settings.grayscale_rules if rule.enabled]
            if not active_grayscale_rules:
                QMessageBox.warning(
                    self,
                    "No grayscale rule",
                    "Grayscale masking is enabled, but there is no active grayscale rule.",
                )
                return False

            available_targets = set(self.state.get_output_names()) | {"All outputs"}

            for idx, rule in enumerate(active_grayscale_rules, start=1):
                condition = normalize_grayscale_condition(rule.condition)

                if rule.source_name.strip() == "":
                    QMessageBox.warning(
                        self,
                        "Missing grayscale source",
                        f"Grayscale rule {idx}: please choose the source file.",
                    )
                    return False

                if rule.target_output_name.strip() == "":
                    QMessageBox.warning(
                        self,
                        "Missing target output",
                        f"Grayscale rule {idx}: please choose which output this mask should apply to.",
                    )
                    return False

                if rule.target_output_name.strip() not in available_targets:
                    QMessageBox.warning(
                        self,
                        "Invalid target output",
                        f"Grayscale rule {idx}: target output '{rule.target_output_name}' is not available.",
                    )
                    return False

                if rule.color.strip() == "":
                    QMessageBox.warning(
                        self,
                        "Missing mask color",
                        f"Grayscale rule {idx}: please enter the mask color.",
                    )
                    return False

                if not is_color_like(rule.color.strip()):
                    QMessageBox.warning(
                        self,
                        "Invalid mask color",
                        f"Grayscale rule {idx}: '{rule.color}' is not a valid color.",
                    )
                    return False

                if condition in ("below", "above"):
                    if rule.value_a.strip() == "":
                        QMessageBox.warning(
                            self,
                            "Missing threshold",
                            f"Grayscale rule {idx}: please enter Value A.",
                        )
                        return False
                    try:
                        parse_float_user_text(rule.value_a, "Value A")
                    except ValueError:
                        QMessageBox.warning(
                            self,
                            "Invalid threshold",
                            f"Grayscale rule {idx}: Value A must be a number.",
                        )
                        return False

                elif condition in ("between", "outside"):
                    if rule.value_a.strip() == "" or rule.value_b.strip() == "":
                        QMessageBox.warning(
                            self,
                            "Missing range values",
                            f"Grayscale rule {idx}: '{condition}' requires both Value A and Value B.",
                        )
                        return False
                    try:
                        parse_float_user_text(rule.value_a, "Value A")
                        parse_float_user_text(rule.value_b, "Value B")
                    except ValueError:
                        QMessageBox.warning(
                            self,
                            "Invalid range values",
                            f"Grayscale rule {idx}: Value A and Value B must be numbers.",
                        )
                        return False
                else:
                    QMessageBox.warning(
                        self,
                        "Invalid grayscale condition",
                        f"Grayscale rule {idx}: '{rule.condition}' is not a valid condition.",
                    )
                    return False

        if low_value_enabled:
            any_row_enabled = False
            for name, rule in settings.low_value_by_name.items():
                if not rule.enabled:
                    continue

                any_row_enabled = True
                floor_text = rule.floor.strip()

                if floor_text == "":
                    QMessageBox.warning(
                        self,
                        "Missing minimum value",
                        f"Please enter the minimum allowed value for '{name}'.",
                    )
                    return False
                try:
                    floor_value = parse_float_user_text(floor_text, "Low-value floor")
                    if floor_value < 0:
                        raise ValueError
                except ValueError:
                    QMessageBox.warning(
                        self,
                        "Invalid minimum value",
                        f"The minimum allowed value for '{name}' must be a number greater than or equal to 0.",
                    )
                    return False

            if not any_row_enabled:
                QMessageBox.warning(
                    self,
                    "No file selected",
                    "Low-value protection is enabled, but no file is selected for protection.",
                )
                return False

        if conditional_enabled:
            enabled_rules = [rule for rule in settings.conditional_rules if rule.enabled]
            if not enabled_rules:
                QMessageBox.warning(
                    self,
                    "No conditional rule",
                    "Conditional replacement is enabled, but there is no active rule.",
                )
                return False

            for idx, rule in enumerate(enabled_rules, start=1):
                operator = normalize_conditional_operator(rule.condition_operator)

                if rule.condition_source_name.strip() == "":
                    QMessageBox.warning(
                        self, "Missing source file", f"Rule {idx}: please choose the source file."
                    )
                    return False
                if rule.target_name.strip() == "":
                    QMessageBox.warning(
                        self, "Missing target file", f"Rule {idx}: please choose the target file."
                    )
                    return False
                if rule.replacement_value.strip() == "":
                    QMessageBox.warning(
                        self,
                        "Missing replacement value",
                        f"Rule {idx}: please enter the replacement value.",
                    )
                    return False
                try:
                    parse_float_user_text(rule.replacement_value, "Replacement value")
                except ValueError:
                    QMessageBox.warning(
                        self,
                        "Invalid replacement value",
                        f"Rule {idx}: replacement value must be a number.",
                    )
                    return False

                if operator == "between":
                    if rule.value_a.strip() == "" or rule.value_b.strip() == "":
                        QMessageBox.warning(
                            self,
                            "Missing condition values",
                            f"Rule {idx}: 'between' requires both Value A and Value B.",
                        )
                        return False
                    try:
                        parse_float_user_text(rule.value_a, "Value A")
                        parse_float_user_text(rule.value_b, "Value B")
                    except ValueError:
                        QMessageBox.warning(
                            self,
                            "Invalid condition values",
                            f"Rule {idx}: Value A and Value B must be numbers.",
                        )
                        return False
                elif operator in ("above", "below"):
                    if rule.value_a.strip() == "":
                        QMessageBox.warning(
                            self, "Missing condition value", f"Rule {idx}: please enter Value A."
                        )
                        return False
                    try:
                        parse_float_user_text(rule.value_a, "Value A")
                    except ValueError:
                        QMessageBox.warning(
                            self,
                            "Invalid condition value",
                            f"Rule {idx}: Value A must be a number.",
                        )
                        return False
                else:
                    QMessageBox.warning(
                        self,
                        "Invalid condition",
                        f"Rule {idx}: '{rule.condition_operator}' is not a valid condition.",
                    )
                    return False

        settings.enabled = True
        settings.grayscale_enabled = grayscale_enabled
        settings.low_value_enabled = low_value_enabled
        settings.conditional_enabled = conditional_enabled

        return True
