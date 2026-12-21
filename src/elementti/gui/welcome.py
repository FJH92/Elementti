"""Show the opening page and the software citation."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget, QWizard, QWizardPage

from elementti.gui.widgets import logo_pixmap
from elementti.metadata import APP_DEVELOPER_TEXT, APP_NAME, APP_TAGLINE, APP_VERSION


class WelcomePage(QWizardPage):
    """Introduce the software and its citation before file selection."""

    def __init__(self):
        super().__init__()
        self.setTitle(f"Welcome to {APP_NAME}")
        self.setSubTitle(f"Version {APP_VERSION}")
        self.setButtonText(QWizard.NextButton, "Start >")

        outer = QVBoxLayout()
        row = QHBoxLayout()
        column = QWidget()
        column.setMaximumWidth(860)
        v = QVBoxLayout(column)
        v.setContentsMargins(0, 0, 0, 0)
        row.addStretch(1)
        row.addWidget(column, 100)
        row.addStretch(1)
        outer.addStretch(1)
        outer.addLayout(row)
        outer.addStretch(2)

        self.logo_label = QLabel()
        self.logo_label.setAlignment(Qt.AlignCenter)
        pixmap = logo_pixmap()
        if not pixmap.isNull():
            self.logo_label.setPixmap(
                pixmap.scaled(380, 380, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )
        v.addWidget(self.logo_label)
        v.addSpacing(10)

        def label(text, style):
            lab = QLabel(text)
            lab.setWordWrap(True)
            lab.setAlignment(Qt.AlignCenter)
            lab.setStyleSheet(style)
            v.addWidget(lab)
            return lab

        self.name_label = label(
            APP_NAME, "font-size:44px; font-weight:700; color:#20334B; letter-spacing:1px;"
        )
        self.tagline_label = label(APP_TAGLINE, "font-size:20px; color:#64748B; font-style:italic;")
        v.addSpacing(18)
        self.credits_label = label(APP_DEVELOPER_TEXT, "color:#334155; font-size:16px;")
        self.setLayout(outer)
