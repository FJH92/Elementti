"""Share the toolbar, page layouts, icons and message boxes."""

from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from PySide6.QtCore import Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
    QWizardPage,
)

from elementti.gui.help import how_button, show_help
from elementti.resources import logo_bytes

INTERACTION_STYLE = """
QPushButton:enabled:hover, QToolButton:enabled:hover {
    background-color: #EAF3FD; color: #0F172A;
}
QPushButton:enabled:pressed, QToolButton:enabled:pressed {
    background-color: #C6DDF6; color: #0F172A;
}
QPushButton:checked, QToolButton:checked {
    background-color: #DCEBFA; color: #0F172A;
}
QPushButton:checked:hover, QToolButton:checked:hover {
    background-color: #C6DDF6; color: #0F172A;
}
QAbstractSpinBox:enabled:hover, QLineEdit:enabled:hover {
    background-color: #F0F6FE; color: #0F172A;
}
QCheckBox:enabled:hover, QRadioButton:enabled:hover {
    background-color: #EAF3FD; color: #0F172A;
}
QListView, QTableView, QTreeView, QComboBox QAbstractItemView {
    selection-background-color: #DCEBFA; selection-color: #0F172A;
}
QListView::item:hover:!selected, QTableView::item:hover:!selected,
QTreeView::item:hover:!selected {
    background-color: #EAF3FD; color: #0F172A;
}
QListView::item:selected, QTableView::item:selected,
QTreeView::item:selected {
    background-color: #DCEBFA; color: #0F172A;
}
QListView::item:selected:!active, QTableView::item:selected:!active,
QTreeView::item:selected:!active {
    background-color: #E8F1FB; color: #0F172A;
}
QTabBar::tab:hover:!selected {
    background-color: #EAF3FD; color: #0F172A;
}
QTabBar::tab:selected {
    background-color: #DCEBFA; color: #0F172A;
}
QLabel#interactionMode {
    background-color: #DCEBFA; color: #0F172A;
    border: 1px solid #9BBDE2; border-radius: 4px;
    padding: 4px 8px; font-weight: 600;
}
QToolTip {
    background-color: #F0F6FE; color: #0F172A;
    border: 1px solid #9BBDE2; padding: 5px;
}
"""


class InteractionToolbar(NavigationToolbar2QT):
    """Notify the page when mouse navigation changes, including shortcuts."""

    modeChanged = Signal()

    def pan(self, *args):
        """Toggle the plot panning tool."""
        super().pan(*args)
        self.modeChanged.emit()

    def zoom(self, *args):
        """Toggle the plot zoom tool."""
        super().zoom(*args)
        self.modeChanged.emit()


def set_compact_layout(layout: QVBoxLayout) -> None:
    """Apply compact spacing to a layout."""
    layout.setContentsMargins(8, 8, 8, 8)
    layout.setSpacing(6)


def add_compact_help_row(
    layout: QVBoxLayout,
    parent: QWidget,
    summary_text: str,
    help_title: str,
    help_text: str,
    how_keys=(),
) -> None:
    """Add a help control to a compact row."""
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(6)

    label = QLabel(summary_text)
    label.setWordWrap(True)
    label.setStyleSheet("font-weight: 600;")
    row.addWidget(label, 1)

    for key, text in how_keys:
        row.addWidget(how_button(parent, key, text), 0)

    help_button = QPushButton("Read instructions")
    help_button.setFixedWidth(130)
    help_button.setToolTip("Read detailed instructions for this step")
    help_button.clicked.connect(
        lambda _checked=False, p=parent, title=help_title, msg=help_text: show_help(
            p, title, "## This page\n" + msg
        )
    )
    row.addWidget(help_button, 0)
    layout.addLayout(row)


def set_page_layout(
    page: QWizardPage, content_layout: QVBoxLayout, scrollable: bool = True
) -> None:
    """Attach the page content to its container."""
    if not scrollable:
        page.setLayout(content_layout)
        return

    container = QWidget()
    container.setLayout(content_layout)

    scroll_area = QScrollArea()
    scroll_area.setWidgetResizable(True)
    scroll_area.setFrameShape(QFrame.NoFrame)
    scroll_area.setWidget(container)

    outer = QVBoxLayout()
    outer.setContentsMargins(0, 0, 0, 0)
    outer.setSpacing(0)
    outer.addWidget(scroll_area)
    page.setLayout(outer)


def logo_pixmap() -> QPixmap:
    """Load the packaged logo for Qt."""
    pix = QPixmap()
    pix.loadFromData(logo_bytes())
    return pix


def app_icon() -> QIcon:
    """Build the application icon from the packaged image."""
    pix = logo_pixmap()
    return QIcon(pix) if not pix.isNull() else QIcon()


def _box(icon, parent, title, text, buttons=QMessageBox.Ok):
    """The whole message is always shown."""
    return QMessageBox(icon, title, str(text).strip(), buttons, parent)


class _UI:
    def info(self, parent, title, text):
        """Show an informational message."""
        _box(QMessageBox.Information, parent, title, text).exec()

    def warn(self, parent, title, text):
        """Show a warning to the user."""
        _box(QMessageBox.Warning, parent, title, text).exec()

    def ask(self, parent, title, text, yes="Yes", no="No", default_yes=False) -> bool:
        """Return true when the user chooses the first of two actions."""
        box = _box(QMessageBox.Question, parent, title, text, QMessageBox.NoButton)
        b_yes = box.addButton(yes, QMessageBox.YesRole)
        b_no = box.addButton(no, QMessageBox.NoRole)
        box.setDefaultButton(b_yes if default_yes else b_no)
        box.setEscapeButton(b_no)
        box.exec()
        return box.clickedButton() is b_yes

    def choose(self, parent, title, text, options) -> int:
        """Return the index of the selected action. The last choice cancels."""
        box = _box(QMessageBox.Question, parent, title, text, QMessageBox.NoButton)
        buttons = []
        for i, label in enumerate(options):
            role = QMessageBox.RejectRole if i == len(options) - 1 else QMessageBox.AcceptRole
            buttons.append(box.addButton(label, role))
        box.setDefaultButton(buttons[0])
        box.setEscapeButton(buttons[-1])
        box.exec()
        clicked = box.clickedButton()
        return buttons.index(clicked) if clicked in buttons else len(options) - 1


ui = _UI()
