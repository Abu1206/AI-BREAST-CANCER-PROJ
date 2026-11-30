from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QFrame, QHBoxLayout, QLabel, QMainWindow, QPushButton,
    QScrollArea, QStackedWidget, QVBoxLayout, QWidget,
)

from app.pages import AnalyzePage, DashboardPage, DatasetPage, EvaluationPage, ExplainabilityPage, _quit_if_idle


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        app = QApplication.instance()
        if app and not app.property("luma_lifecycle_ready"):
            app.setQuitOnLastWindowClosed(False)
            app.lastWindowClosed.connect(_quit_if_idle)
            app.setProperty("luma_lifecycle_ready", True)
        self.setWindowTitle("Luma | Imaging Workbench")
        self.resize(1280, 820)
        self.setMinimumSize(850, 600)
        shell = QWidget()
        self.setCentralWidget(shell)
        layout = QHBoxLayout(shell)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(218)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(16, 22, 16, 18)
        side.setSpacing(8)
        brand = QLabel("LUMA")
        brand.setObjectName("BrandMark")
        brand_sub = QLabel("IMAGING WORKBENCH")
        brand_sub.setObjectName("BrandSub")
        side.addWidget(brand)
        side.addWidget(brand_sub)
        side.addSpacing(24)
        section = QLabel("WORKSPACE")
        section.setObjectName("BrandSub")
        side.addWidget(section)
        self.stack = QStackedWidget()
        self.pages = [
            DashboardPage(), AnalyzePage(), EvaluationPage(), DatasetPage(), ExplainabilityPage(),
        ]
        self.pages[0].go_analyze.clicked.connect(lambda: self.navigate(1))
        names = ["Overview", "Image review", "Evaluation", "Dataset explorer", "Explainability"]
        self.nav_buttons: list[QPushButton] = []
        for index, (name, page) in enumerate(zip(names, self.pages)):
            button = QPushButton(name)
            button.setObjectName("NavButton")
            button.setProperty("active", index == 0)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda checked=False, i=index: self.navigate(i))
            self.nav_buttons.append(button)
            side.addWidget(button)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setWidget(page)
            self.stack.addWidget(scroll)
        side.addStretch(1)
        footer = QLabel("RESEARCH PROTOTYPE\nLocal files stay on this device")
        footer.setObjectName("Muted")
        footer.setWordWrap(True)
        side.addWidget(footer)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        topbar = QFrame()
        topbar.setStyleSheet("background: #101922; border-bottom: 1px solid #1d2b36;")
        top_layout = QHBoxLayout(topbar)
        top_layout.setContentsMargins(26, 12, 26, 12)
        context = QLabel("BREAST IMAGING  /  RESEARCH")
        context.setObjectName("BrandSub")
        status = QLabel("LOCAL WORKSPACE")
        status.setObjectName("GoodPill")
        top_layout.addWidget(context)
        top_layout.addStretch(1)
        top_layout.addWidget(status)
        content_layout.addWidget(topbar)
        content_layout.addWidget(self.stack, 1)
        layout.addWidget(sidebar)
        layout.addWidget(content, 1)
        self.navigate(0)

    def navigate(self, index: int):
        self.stack.setCurrentIndex(index)
        for i, button in enumerate(self.nav_buttons):
            button.setProperty("active", i == index)
            button.style().unpolish(button)
            button.style().polish(button)
        if index == 0:
            self.pages[0].refresh()
        if index == 3:
            self.pages[3].refresh()

    def closeEvent(self, event):  # noqa: N802
        for page in (self.pages[0], self.pages[3]):
            thread = page._inventory_thread
            if thread is not None and thread.isRunning():
                thread.requestInterruption()
                thread.quit()
        super().closeEvent(event)
