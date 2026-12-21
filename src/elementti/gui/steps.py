"""Define wizard page identifiers, the step list and the progress window."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFrame, QLabel, QProgressDialog, QVBoxLayout

from elementti.gui.widgets import logo_pixmap
from elementti.metadata import APP_NAME

STEP_NAMES = [
    "Files",
    "Names",
    "Outputs",
    "Preprocessing",
    "Masking and noise",
    "Display",
    "Line profile",
    "Area analysis",
    "Generate",
]


def step_title(number: int, title: str) -> str:
    """Include the current step and the total in a page title."""
    return f"Step {number} of {len(STEP_NAMES)}: {title}"


class StepList(QFrame):
    """The steps on the left: done (click to go back), current, still to come."""

    def __init__(self):
        super().__init__()
        self.setObjectName("stepList")
        self.setFixedWidth(205)
        self.setStyleSheet(
            "QFrame#stepList { background:#20334B; } QLabel { color:#C9D6E5; background:transparent; }"
        )
        v = QVBoxLayout(self)
        v.setContentsMargins(16, 18, 12, 18)
        v.setSpacing(4)
        logo = QLabel()
        logo.setAlignment(Qt.AlignCenter)
        pix = logo_pixmap()
        if not pix.isNull():
            logo.setPixmap(pix.scaledToWidth(140, Qt.SmoothTransformation))
        v.addWidget(logo)
        name = QLabel(APP_NAME)
        name.setAlignment(Qt.AlignCenter)
        name.setStyleSheet("color:#FFFFFF; font-weight:700; font-size:17px;")
        v.addWidget(name)
        v.addSpacing(18)
        self.labels = []
        self.on_click = None
        for _ in STEP_NAMES:
            label = QLabel()
            label.setTextFormat(Qt.RichText)
            label.setWordWrap(True)
            label.setOpenExternalLinks(False)
            label.linkActivated.connect(self._clicked)
            v.addWidget(label)
            self.labels.append(label)
        v.addStretch(1)

    def _clicked(self, link: str):
        if self.on_click and link.startswith("step:"):
            self.on_click(int(link[5:]))

    def show_state(self, current_step: int, skipped=()):
        """Mark completed and skipped steps. Step zero is the welcome page."""
        for i, title in enumerate(STEP_NAMES):
            n = i + 1
            label = self.labels[i]
            if n == current_step:
                text = f'<span style="color:#FFFFFF; font-size:15px; font-weight:700;">&#9654;&nbsp; {n}. {title}</span>'
                tip = ""
            elif n < current_step:
                colour = (
                    "#8DA2BA" if n in skipped else "#9FD6A8"
                )  # an optional step that was not used: softer
                text = (
                    f'<a href="step:{n}" style="color:{colour}; font-size:14px; text-decoration:none;">'
                    f"&#10003;&nbsp; {n}. {title}</a>"
                )
                tip = (
                    f"Not used. Click to go back to {title}"
                    if n in skipped
                    else f"Go back to {title}"
                )
            else:
                text = f'<span style="color:#8DA2BA; font-size:14px;">&nbsp;&nbsp;&nbsp;&nbsp;{n}. {title}</span>'
                tip = ""
            label.setText(text)
            label.setToolTip(tip)
            label.setCursor(Qt.PointingHandCursor if tip else Qt.ArrowCursor)


class Progress:
    """A progress window that keeps Elementti responsive while figures are made (matplotlib draws in this thread)."""

    def __init__(self, parent, title: str, total: int):
        self.dialog = QProgressDialog(title, None, 0, max(int(total), 1), parent)
        self.dialog.setWindowTitle(title)
        self.dialog.setWindowModality(Qt.WindowModal)
        self.dialog.setMinimumDuration(0)
        self.dialog.setMinimumWidth(460)
        self.dialog.setAutoClose(False)
        self.dialog.setAutoReset(False)
        self.dialog.setValue(0)
        QApplication.processEvents()

    def __call__(self, done: int, total: int, text: str):
        self.dialog.setMaximum(max(int(total), 1))
        self.dialog.setLabelText(text)
        self.dialog.setValue(min(int(done), max(int(total), 1)))
        QApplication.processEvents()

    def close(self):
        """Close the progress dialog and schedule it for disposal."""
        self.dialog.close()
        self.dialog.deleteLater()


class PageIds:
    """Keep the wizard page indices used by navigation in one place."""

    PAGE_WELCOME = 0
    PAGE_UPLOAD = 1
    PAGE_RENAME = 2
    PAGE_OUTPUTS = 3
    PAGE_PROCESSING = 4
    PAGE_MASKING_INTRO = 5
    PAGE_MASKING_SETTINGS = 6
    PAGE_DISPLAY = 7
    PAGE_LINE_PROFILE_INTRO = 8
    PAGE_LINE_PROFILE = 9
    PAGE_AREA_ANALYSIS_INTRO = 10
    PAGE_AREA_ANALYSIS = 11
    PAGE_GENERATE = 12
