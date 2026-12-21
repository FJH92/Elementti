"""Run a long operation while the wizard displays its progress."""

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QDialog, QLabel, QVBoxLayout


def run_in_worker(parent, title: str, fn):
    """Run work that never touches Qt (building the program) in a worker thread, with a busy window."""
    # Import the submodule directly: with Python 3.15 and PySide6 6.12, 'from concurrent.futures import
    # ThreadPoolExecutor' inside a function can return an unresolved lazy import.
    import concurrent.futures as _futures
    import concurrent.futures.thread as _thread

    executor = _thread.ThreadPoolExecutor(max_workers=1, thread_name_prefix="elementti-work")
    try:
        future = executor.submit(fn)
        _futures.wait([future], timeout=0.15)
        if not future.done():
            dialog = QDialog(parent)
            dialog.setWindowTitle(title)
            dialog.setWindowFlags(Qt.Dialog | Qt.WindowTitleHint | Qt.CustomizeWindowHint)
            layout = QVBoxLayout(dialog)
            layout.addWidget(QLabel(title))
            from PySide6.QtWidgets import QProgressBar

            bar = QProgressBar()
            bar.setRange(0, 0)
            layout.addWidget(bar)
            dialog.setMinimumWidth(420)
            dialog.reject = lambda: None  # cannot be closed while the work runs
            timer = QTimer(dialog)
            timer.setInterval(40)
            timer.timeout.connect(lambda: dialog.done(0) if future.done() else None)
            timer.start()
            dialog.exec()
            timer.stop()
            dialog.deleteLater()
        return future.result()
    finally:
        executor.shutdown(wait=False)
