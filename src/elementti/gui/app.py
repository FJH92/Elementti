"""Start the Qt desktop application."""

import sys

from PySide6.QtWidgets import QApplication

from .widgets import app_icon
from .wizard import ElementtiWizard, set_windows_app_user_model_id


def launch() -> int:
    """Open the wizard with the original application and window icons."""
    set_windows_app_user_model_id()
    app = QApplication(sys.argv)
    icon = app_icon()
    app.setWindowIcon(icon)
    wizard = ElementtiWizard()
    wizard.setWindowIcon(icon)
    wizard.show()
    return app.exec()
