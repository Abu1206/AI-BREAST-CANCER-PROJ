from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from app.main_window import MainWindow
from app.theme import APP_QSS


import utils.transport
import utils.session
def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Luma | Imaging Workbench")
    app.setStyle("Fusion")
    app.setStyleSheet(APP_QSS)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
