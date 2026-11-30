from __future__ import annotations

from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QColor, QPainter, QPen, QFont
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget


def card(parent=None) -> QFrame:
    frame = QFrame(parent)
    frame.setProperty("card", True)
    return frame


def heading(text: str, parent=None) -> QLabel:
    label = QLabel(text, parent)
    label.setObjectName("CardTitle")
    return label


def muted(text: str, parent=None) -> QLabel:
    label = QLabel(text, parent)
    label.setObjectName("Muted")
    label.setWordWrap(True)
    return label


class BarChart(QWidget):
    """Compact chart that only draws supplied measured values."""
    def __init__(self, values: dict[str, float] | None = None, parent=None):
        super().__init__(parent)
        self.values = values or {}
        self.setMinimumHeight(190)

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#121c25"))
        if not self.values:
            painter.setPen(QColor("#81919c"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                             "Evaluation metrics will appear here after a run is recorded.")
            return
        margin_left, margin_bottom, margin_top = 14, 32, 12
        area = QRectF(margin_left, margin_top, self.width() - margin_left - 12, self.height() - margin_bottom - margin_top)
        painter.setPen(QPen(QColor("#2b3b45"), 1))
        for i in range(5):
            y = area.bottom() - i * area.height() / 4
            painter.drawLine(int(area.left()), int(y), int(area.right()), int(y))
        count = len(self.values)
        gap = 14
        bar_width = max(12, (area.width() - gap * (count + 1)) / count)
        for i, (name, raw) in enumerate(self.values.items()):
            value = max(0.0, min(float(raw), 1.0))
            x = area.left() + gap + i * (bar_width + gap)
            height = area.height() * value
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#52d3b2" if i % 2 == 0 else "#6d9cda"))
            painter.drawRoundedRect(QRectF(x, area.bottom() - height, bar_width, height), 4, 4)
            painter.setPen(QColor("#c8d3d9"))
            painter.setFont(QFont("Segoe UI", 8))
            painter.drawText(QRectF(x - 10, area.bottom() + 5, bar_width + 20, 22), Qt.AlignmentFlag.AlignHCenter, name)
            painter.setPen(QColor("#f0f4f6"))
            painter.drawText(QRectF(x - 8, area.bottom() - height - 21, bar_width + 16, 18), Qt.AlignmentFlag.AlignHCenter, f"{value:.0%}")


class ConfusionMatrix(QWidget):
    def __init__(self, matrix: list[list[int]] | None = None, labels=None, parent=None):
        super().__init__(parent)
        self.matrix = matrix
        self.labels = labels or ["Benign", "Malignant"]
        self.setMinimumHeight(205)

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#121c25"))
        if not self.matrix:
            painter.setPen(QColor("#81919c"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                             "Confusion matrix is unavailable until evaluation results are provided.")
            return
        side = min(112, (self.width() - 72) // 2, (self.height() - 38) // 2)
        x0, y0 = 46, 22
        max_value = max((max(row) for row in self.matrix), default=1) or 1
        for row in range(2):
            for col in range(2):
                value = self.matrix[row][col]
                shade = int(35 + 115 * value / max_value)
                painter.setBrush(QColor(20, shade, 91 if row == col else 68))
                painter.setPen(QPen(QColor("#344954"), 1))
                rect = QRectF(x0 + col * side, y0 + row * side, side, side)
                painter.drawRoundedRect(rect, 6, 6)
                painter.setPen(QColor("#f4f7f8"))
                painter.setFont(QFont("Segoe UI", 14, QFont.Weight.DemiBold))
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, str(value))
        painter.setPen(QColor("#95a5af"))
        painter.setFont(QFont("Segoe UI", 8))
        for i, label in enumerate(self.labels[:2]):
            painter.drawText(QRectF(x0 + i * side, y0 + side * 2 + 6, side, 20), Qt.AlignmentFlag.AlignCenter, f"Pred. {label}")
            painter.drawText(QRectF(0, y0 + i * side, 44, side), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, str(label))
