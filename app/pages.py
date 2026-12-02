from __future__ import annotations

import json
import io
import os
import sys
from pathlib import Path

from PIL import Image

from PySide6.QtCore import QObject, QThread, Qt, Signal, QSize
from PySide6.QtGui import QImageReader, QPixmap
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QPushButton, QVBoxLayout, QWidget,
)

from app.inference import MODEL_PATH, MODEL_PROFILE, PREPROCESSOR_ACCEPTS_MASK, ModelUnavailable, load_model, predict
from app.busi_preprocessing import prepare_busi_image
from app.widgets import BarChart, ConfusionMatrix, card, heading, muted

ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
ACTIVE_INFERENCE_JOBS: dict[QThread, "InferenceWorker"] = {}
ACTIVE_INVENTORY_JOBS: dict[QThread, "InventoryWorker"] = {}


def default_sample_directory() -> Path:
    """Find bundled or project-local demo ultrasound images."""
    bundle_root = Path(getattr(sys, "_MEIPASS", ROOT))
    candidates = [ROOT / "samples" / "ultrasound", bundle_root / "samples" / "ultrasound"]
    if getattr(sys, "frozen", False):
        candidates.append(ROOT.parent.parent / "samples" / "ultrasound")
    return next((path for path in candidates if path.is_dir()), ROOT)


def find_matching_lesion_mask(image_path: str | Path) -> Path | None:
    """Find a same-folder mask named <stem>_mask or <stem>_image -> <stem>_mask."""
    image = Path(image_path)
    stem = image.stem
    if stem.lower().endswith("_mask"):
        return None
    if stem.lower().endswith("_image"):
        stem = stem[:-6]
    mask_stem = f"{stem}_mask"
    extensions = dict.fromkeys((image.suffix, ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"))
    for extension in extensions:
        candidate = image.with_name(mask_stem + extension)
        if candidate.is_file():
            return candidate
    return None


def _quit_if_idle():
    app = QApplication.instance()
    if app and not ACTIVE_INFERENCE_JOBS and not ACTIVE_INVENTORY_JOBS and not any(widget.isVisible() for widget in app.topLevelWidgets()):
        app.quit()


def _release_inference_job(thread: QThread):
    ACTIVE_INFERENCE_JOBS.pop(thread, None)
    thread.deleteLater()
    _quit_if_idle()


def _release_inventory_job(thread: QThread):
    ACTIVE_INVENTORY_JOBS.pop(thread, None)
    thread.deleteLater()
    _quit_if_idle()


def page_header(kicker: str, title: str, subtitle: str):
    layout = QVBoxLayout()
    layout.setSpacing(7)
    eyebrow = QLabel(kicker.upper())
    eyebrow.setObjectName("Eyebrow")
    title_label = QLabel(title)
    title_label.setObjectName("PageTitle")
    subtitle_label = QLabel(subtitle)
    subtitle_label.setObjectName("PageSubtitle")
    subtitle_label.setWordWrap(True)
    layout.addWidget(eyebrow)
    layout.addWidget(title_label)
    layout.addWidget(subtitle_label)
    layout.addSpacing(12)
    return layout


class MetricCard(QFrame):
    def __init__(self, title: str, value: str, caption: str, parent=None):
        super().__init__(parent)
        self.setProperty("card", True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        label = QLabel(title.upper())
        label.setObjectName("MetricCaption")
        number = QLabel(value)
        number.setObjectName("MetricValue")
        note = QLabel(caption)
        note.setObjectName("MetricCaption")
        layout.addWidget(label)
        layout.addWidget(number)
        layout.addWidget(note)


class InventoryWorker(QObject):
    completed = Signal(object, str)

    def __init__(self, root: Path):
        super().__init__()
        self.root = root

    def run(self):
        if not self.root.is_dir():
            self.completed.emit(None, "")
            return
        counts: dict[str, int] = {}
        try:
            for current, dirs, files in os.walk(self.root, onerror=lambda error: None):
                if QThread.currentThread().isInterruptionRequested():
                    self.completed.emit(counts, "Inventory scan cancelled because the window is closing.")
                    return
                current_path = Path(current)
                relative = current_path.relative_to(self.root)
                if not relative.parts:
                    dirs[:] = [name for name in dirs if name in {"train", "val", "test"}]
                    continue
                split = relative.parts[0]
                if split not in {"train", "val", "test"}:
                    dirs[:] = []
                    continue
                class_name = relative.parts[1] if len(relative.parts) > 1 else "(unclassified)"
                key = f"{split}/{class_name}"
                image_count = sum(Path(name).suffix.lower() in IMAGE_EXTENSIONS for name in files)
                if image_count:
                    counts[key] = counts.get(key, 0) + image_count
        except OSError:
            self.completed.emit(counts, "Some folders could not be read; showing the accessible files.")
            return
        self.completed.emit(counts, "")


def launch_inventory(owner: QWidget, callback):
    if not (ROOT / "data").is_dir():
        callback(None, "")
        return
    thread = owner._inventory_thread
    if thread is not None and thread.isRunning():
        return
    thread = QThread()
    worker = InventoryWorker(ROOT / "data")
    worker.moveToThread(thread)
    ACTIVE_INVENTORY_JOBS[thread] = worker
    thread.started.connect(worker.run)
    worker.completed.connect(callback)
    worker.completed.connect(thread.quit, Qt.ConnectionType.DirectConnection)
    thread.finished.connect(worker.deleteLater)
    thread.finished.connect(lambda t=thread: _release_inventory_job(t))
    thread.finished.connect(lambda: setattr(owner, "_inventory_thread", None))
    thread.finished.connect(lambda: setattr(owner, "_inventory_worker", None))
    owner._inventory_thread = thread
    owner._inventory_worker = worker
    thread.start()


class DashboardPage(QWidget):
    def __init__(self):
        super().__init__()
        self._inventory_thread = None
        self._inventory_worker = None
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(32, 28, 32, 28)
        self.layout.addLayout(page_header("Research workspace", "Imaging overview", "A clear workspace for image review, model inference, and evaluation."))
        grid = QGridLayout()
        grid.setSpacing(14)
        self.dataset_metric = MetricCard("Dataset images", "—", "Checking local dataset…")
        self.model_metric = MetricCard("Model status", "Checking", "Saved weights")
        self.result_metric = MetricCard("Evaluation", "No run", "No recorded results")
        grid.addWidget(self.dataset_metric, 0, 0)
        grid.addWidget(self.model_metric, 0, 1)
        grid.addWidget(self.result_metric, 0, 2)
        self.layout.addLayout(grid)

        row = QHBoxLayout()
        row.setSpacing(16)
        welcome = card()
        welcome_layout = QVBoxLayout(welcome)
        welcome_layout.setContentsMargins(22, 20, 22, 20)
        welcome_layout.addWidget(heading("Start an image review"))
        welcome_layout.addWidget(muted("Select a local image to preview it. If a compatible trained checkpoint is available, inference can run in the background."))
        self.go_analyze = QPushButton("Open image review  →")
        self.go_analyze.setObjectName("Primary")
        welcome_layout.addWidget(self.go_analyze, 0, Qt.AlignmentFlag.AlignLeft)
        status = card()
        status_layout = QVBoxLayout(status)
        status_layout.setContentsMargins(22, 20, 22, 20)
        status_layout.addWidget(heading("Model readiness"))
        self.model_status = muted("Checking saved model…")
        self.model_status.setWordWrap(True)
        self.model_pill = QLabel("CHECKING")
        self.model_pill.setObjectName("StatusPill")
        status_layout.addWidget(self.model_status)
        status_layout.addWidget(self.model_pill, 0, Qt.AlignmentFlag.AlignLeft)
        row.addWidget(welcome, 3)
        row.addWidget(status, 2)
        self.layout.addSpacing(16)
        self.layout.addLayout(row)
        self.layout.addSpacing(16)
        note = card()
        note_layout = QVBoxLayout(note)
        note_layout.setContentsMargins(22, 18, 22, 18)
        note_layout.addWidget(heading("Research use"))
        note_layout.addWidget(muted("This workspace is a research prototype. Predictions are model outputs and are not a clinical diagnosis."))
        self.layout.addWidget(note)
        self.layout.addStretch(1)

    def refresh(self):
        self.dataset_metric.findChild(QLabel, "MetricValue").setText("Scanning…")
        self.dataset_metric.findChildren(QLabel)[2].setText("Local inventory")
        launch_inventory(self, self._inventory_done)
        if MODEL_PATH.is_file():
            self.model_metric.findChild(QLabel, "MetricValue").setText("Available")
            self.model_metric.findChildren(QLabel)[2].setText(MODEL_PROFILE)
            self.model_status.setText(f"{MODEL_PROFILE} detected at {MODEL_PATH}. It loads only when inference is requested.")
            self.model_pill.setText("READY TO LOAD")
            self.model_pill.setObjectName("GoodPill")
        else:
            self.model_metric.findChild(QLabel, "MetricValue").setText("Not found")
            self.model_metric.findChildren(QLabel)[2].setText("Inference unavailable")
            self.model_status.setText(f"No saved model at {MODEL_PATH}. Add a compatible checkpoint to enable inference.")
            self.model_pill.setText("NO CHECKPOINT")
        self.model_pill.style().unpolish(self.model_pill)
        self.model_pill.style().polish(self.model_pill)
        result_path = ROOT / "results" / "evaluation.json"
        if result_path.is_file():
            self.result_metric.findChild(QLabel, "MetricValue").setText("Recorded")
            self.result_metric.findChildren(QLabel)[2].setText("Evaluation file found")

    def _inventory_done(self, counts, warning: str):
        if counts is None:
            self.dataset_metric.findChild(QLabel, "MetricValue").setText("—")
            self.dataset_metric.findChildren(QLabel)[2].setText("Dataset folder not found")
        else:
            self.dataset_metric.findChild(QLabel, "MetricValue").setText(str(sum(counts.values())))
            self.dataset_metric.findChildren(QLabel)[2].setText(warning or "Images found")


class InferenceWorker(QObject):
    finished = Signal(str, float)
    failed = Signal(str)

    def __init__(self, image_path: str, mask_path: str | None = None):
        super().__init__()
        self.image_path = image_path
        self.mask_path = mask_path

    def run(self):
        try:
            model = load_model()
            label, score = predict(model, self.image_path, self.mask_path)
            self.finished.emit(label, score)
        except ModelUnavailable as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"Inference failed: {exc}")


class AnalyzePage(QWidget):
    def __init__(self):
        super().__init__()
        self.image_path: str | None = None
        self.mask_path: str | None = None
        self.preview_source: QPixmap | None = None
        self.processed_preview_source: QPixmap | None = None
        self.thread: QThread | None = None
        self.worker: InferenceWorker | None = None
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 28, 32, 28)
        subtitle = ("BUSI ultrasound patch classification. Add an optional lesion mask to apply the training ROI crop; without one, the full image is used."
                    if MODEL_PROFILE.startswith("MMFM BUSI") else
                    "Preview a supported image and run inference when a compatible saved model is available.")
        root.addLayout(page_header("Image review", "Analyze an image", subtitle))
        row = QHBoxLayout()
        row.setSpacing(16)
        image_card = card()
        left = QVBoxLayout(image_card)
        left.setContentsMargins(18, 18, 18, 18)
        left.addWidget(heading("Image review"))
        previews = QHBoxLayout()
        previews.setSpacing(12)
        source_panel = QVBoxLayout()
        self.source_caption = muted("UPLOADED IMAGE")
        source_panel.addWidget(self.source_caption)
        self.preview = QLabel("Choose an image to preview\n\nPNG · JPG · TIFF · BMP · WEBP")
        self.preview.setObjectName("DropZone")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(170, 270)
        self.preview.setWordWrap(True)
        self.preview.setScaledContents(False)
        source_panel.addWidget(self.preview, 1)
        processed_panel = QVBoxLayout()
        self.processed_caption = muted("MODEL INPUT · 224 × 224")
        processed_panel.addWidget(self.processed_caption)
        self.processed_preview = QLabel("The model input view\nwill appear here")
        self.processed_preview.setObjectName("DropZone")
        self.processed_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.processed_preview.setMinimumSize(170, 270)
        self.processed_preview.setWordWrap(True)
        self.processed_preview.setScaledContents(False)
        processed_panel.addWidget(self.processed_preview, 1)
        previews.addLayout(source_panel, 1)
        previews.addLayout(processed_panel, 1)
        left.addLayout(previews, 1)
        self.preview_note = muted("Optional mask overlay shows the preprocessing ROI; it is not a model attention map.")
        left.addWidget(self.preview_note)
        buttons = QHBoxLayout()
        self.upload = QPushButton("Choose image")
        self.upload.setObjectName("Secondary")
        self.mask_button = QPushButton("Choose lesion mask")
        self.mask_button.setObjectName("Secondary")
        self.mask_button.setEnabled(False)
        self.run_button = QPushButton("Run inference")
        self.run_button.setObjectName("Primary")
        self.run_button.setEnabled(False)
        buttons.addWidget(self.upload)
        buttons.addWidget(self.mask_button)
        buttons.addStretch(1)
        buttons.addWidget(self.run_button)
        left.addLayout(buttons)
        result = card()
        right = QVBoxLayout(result)
        right.setContentsMargins(20, 20, 20, 20)
        right.addWidget(heading("Model output"))
        self.result_state = QLabel("Awaiting image")
        self.result_state.setObjectName("StatusPill")
        right.addWidget(self.result_state, 0, Qt.AlignmentFlag.AlignLeft)
        self.prediction = QLabel("No inference result")
        self.prediction.setObjectName("MetricValue")
        self.prediction.setWordWrap(True)
        right.addWidget(self.prediction)
        self.confidence = muted("A score will appear after a successful model run.")
        right.addWidget(self.confidence)
        self.mask_note = muted("No lesion mask selected. The model will process the full image.")
        right.addWidget(self.mask_note)
        right.addSpacing(14)
        right.addWidget(heading("Model availability"))
        self.model_note = muted("Inference loads saved weights only when requested. No training runs during application startup.")
        right.addWidget(self.model_note)
        right.addStretch(1)
        right.addWidget(muted("Research prototype · not a clinical diagnosis"))
        row.addWidget(image_card, 3)
        row.addWidget(result, 2)
        root.addLayout(row, 1)
        self.upload.clicked.connect(self.choose_image)
        self.mask_button.clicked.connect(self.choose_mask)
        self.run_button.clicked.connect(self.run_inference)

    def choose_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose an image", str(default_sample_directory()),
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp)",
        )
        if not path:
            return
        self.display_image(path)

    def choose_mask(self):
        if not self.image_path:
            self.mask_note.setText("Choose an ultrasound image before its lesion mask.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a lesion mask", str(Path(self.image_path).parent),
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)",
        )
        if not path:
            return
        if QPixmap(path).isNull():
            self.mask_path = None
            self.mask_note.setText("Could not open this mask image. Choose a valid image file.")
            self._refresh_preprocessing_preview()
            return
        self.mask_path = path
        self.mask_note.setText(f"Lesion mask: {Path(path).name}")
        self._refresh_preprocessing_preview()

    def display_image(self, path: str):
        reader = QImageReader(path)
        reader.setAutoTransform(True)
        original_size = reader.size()
        if original_size.isValid():
            target = QSize(max(1, self.preview.width() * 2), max(1, self.preview.height() * 2))
            reader.setScaledSize(original_size.scaled(target, Qt.AspectRatioMode.KeepAspectRatio))
        image = reader.read()
        pixmap = QPixmap.fromImage(image) if not image.isNull() else QPixmap()
        if pixmap.isNull():
            self.image_path = None
            self.mask_path = None
            self.preview_source = None
            self.processed_preview_source = None
            self.preview.clear()
            self.processed_preview.clear()
            self.mask_button.setEnabled(False)
            self.run_button.setEnabled(False)
            self.result_state.setText("IMAGE ERROR")
            self.prediction.setText("Could not open image")
            self.confidence.setText("Choose a valid image file and try again.")
            return
        self.image_path = path
        self.mask_path = None
        self.mask_button.setEnabled(PREPROCESSOR_ACCEPTS_MASK)
        self.preview_source = pixmap
        self._set_preview_pixmap(self.preview, pixmap)
        self.preview.setToolTip(Path(path).name)
        self.result_state.setText("IMAGE READY")
        self.prediction.setText(Path(path).name)
        self.confidence.setText("Preview loaded. Run inference when a trained checkpoint is available.")
        self.mask_note.setText("No lesion mask selected. The model will process the full image.")
        self._refresh_preprocessing_preview()
        self.run_button.setEnabled(True)

    def _auto_select_matching_mask(self):
        if not self.image_path or self.mask_path or not PREPROCESSOR_ACCEPTS_MASK:
            return
        mask = find_matching_lesion_mask(self.image_path)
        if mask is None:
            self.mask_note.setText("No matching lesion mask found. The model will process the full image.")
            return
        self.mask_path = str(mask)
        self.mask_note.setText(f"Automatically selected matching lesion mask: {mask.name}")
        self._refresh_preprocessing_preview()

    @staticmethod
    def _set_preview_pixmap(label: QLabel, pixmap: QPixmap | None):
        if pixmap and not pixmap.isNull():
            label.setPixmap(pixmap.scaled(label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    @staticmethod
    def _pixmap_from_pil(image: Image.Image) -> QPixmap:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        pixmap = QPixmap()
        pixmap.loadFromData(buffer.getvalue(), "PNG")
        return pixmap

    def _refresh_preprocessing_preview(self):
        self.processed_preview_source = None
        if not self.image_path:
            self.processed_preview.setText("The model input view\nwill appear here")
            return
        if not MODEL_PROFILE.startswith("MMFM BUSI"):
            self.processed_preview.setText("Preprocessing view is not exposed for this model profile.")
            return
        try:
            with Image.open(self.image_path) as image:
                mask_context = Image.open(self.mask_path) if self.mask_path else None
                try:
                    source_view, model_input, cropped = prepare_busi_image(image, mask_context)
                    self.preview_source = self._pixmap_from_pil(source_view)
                    self._set_preview_pixmap(self.preview, self.preview_source)
                    self.processed_preview_source = self._pixmap_from_pil(model_input)
                    self._set_preview_pixmap(self.processed_preview, self.processed_preview_source)
                    self.processed_caption.setText("MODEL INPUT · ROI CROP" if cropped else "MODEL INPUT · FULL FRAME")
                    self.preview.setToolTip("Uploaded ultrasound with supplied lesion mask overlay" if self.mask_path else "Uploaded ultrasound")
                finally:
                    if mask_context:
                        mask_context.close()
        except (OSError, ValueError) as exc:
            self.processed_preview_source = None
            self.processed_preview.setText("Could not prepare preview")
            self.mask_note.setText(f"Could not read the selected image or mask: {exc}")

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        if self.preview_source and not self.preview_source.isNull():
            self._set_preview_pixmap(self.preview, self.preview_source)
        if self.processed_preview_source and not self.processed_preview_source.isNull():
            self._set_preview_pixmap(self.processed_preview, self.processed_preview_source)

    def run_inference(self):
        if not self.image_path or self.thread and self.thread.isRunning():
            return
        self._auto_select_matching_mask()
        self.run_button.setEnabled(False)
        self.upload.setEnabled(False)
        self.mask_button.setEnabled(False)
        self.result_state.setText("RUNNING")
        self.prediction.setText("Inference in progress…")
        self.confidence.setText("The interface remains responsive while the model runs.")
        self.thread = QThread()
        self.worker = InferenceWorker(self.image_path, self.mask_path)
        self.worker.moveToThread(self.thread)
        ACTIVE_INFERENCE_JOBS[self.thread] = self.worker
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self._inference_done)
        self.worker.failed.connect(self._inference_failed)
        self.worker.finished.connect(self.thread.quit, Qt.ConnectionType.DirectConnection)
        self.worker.failed.connect(self.thread.quit, Qt.ConnectionType.DirectConnection)
        self.thread.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(lambda t=self.thread: _release_inference_job(t))
        self.thread.finished.connect(self._thread_finished)
        self.thread.start()

    def _inference_done(self, label: str, score: float):
        self.result_state.setText("MODEL OUTPUT")
        self.prediction.setText(label.capitalize())
        self.confidence.setText(f"Model score: {score:.1%}. This score reflects model output, not a diagnosis.")

    def _inference_failed(self, message: str):
        self.result_state.setText("MODEL UNAVAILABLE")
        self.prediction.setText("No result")
        self.confidence.setText(message)

    def _thread_finished(self):
        self.run_button.setEnabled(bool(self.image_path))
        self.upload.setEnabled(True)
        self.mask_button.setEnabled(bool(self.image_path) and PREPROCESSOR_ACCEPTS_MASK)
        self.worker = None
        self.thread = None


class EvaluationPage(QWidget):
    def __init__(self):
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 28, 32, 28)
        root.addLayout(page_header("Model evaluation", "Evaluation results", "Visualizations are populated only from recorded evaluation output; no metrics are fabricated."))
        path = ROOT / "results" / "evaluation.json"
        data = self._load(path)
        self.source = muted(f"Source: {path}" if data else f"No evaluation file found at {path}")
        root.addWidget(self.source)
        grid = QGridLayout()
        grid.setSpacing(16)
        metrics_card = card()
        m = QVBoxLayout(metrics_card)
        m.setContentsMargins(18, 18, 18, 18)
        m.addWidget(heading("Classification metrics"))
        self.chart = BarChart(data.get("metrics", {}) if data else {})
        m.addWidget(self.chart)
        matrix_card = card()
        cm = QVBoxLayout(matrix_card)
        cm.setContentsMargins(18, 18, 18, 18)
        cm.addWidget(heading("Confusion matrix"))
        matrix = data.get("confusion_matrix") if data else None
        self.matrix = ConfusionMatrix(matrix, data.get("classes") if data else None)
        cm.addWidget(self.matrix)
        grid.addWidget(metrics_card, 0, 0)
        grid.addWidget(matrix_card, 0, 1)
        root.addLayout(grid)
        root.addStretch(1)

    @staticmethod
    def _load(path: Path):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            metrics = data.get("metrics", {})
            if not isinstance(metrics, dict) or any(not isinstance(v, (float, int)) or not 0 <= v <= 1 for v in metrics.values()):
                return None
            cm = data.get("confusion_matrix")
            if cm is not None and (len(cm) != 2 or any(len(row) != 2 or any(not isinstance(v, int) or v < 0 for v in row) for row in cm)):
                return None
            return data
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError, TypeError):
            return None


class DatasetPage(QWidget):
    def __init__(self):
        super().__init__()
        self._inventory_thread = None
        self._inventory_worker = None
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 28, 32, 28)
        root.addLayout(page_header("Data inventory", "Dataset explorer", "A local inventory of image files. Missing folders are shown as an empty state."))
        info = card()
        body = QVBoxLayout(info)
        body.setContentsMargins(20, 20, 20, 20)
        body.addWidget(heading("Local dataset"))
        body.addWidget(muted(f"Expected root: {ROOT / 'data'}"))
        self.inventory = QLabel("Loading inventory…")
        self.inventory.setObjectName("MetricValue")
        body.addWidget(self.inventory)
        self.breakdown = muted("")
        body.addWidget(self.breakdown)
        self.refresh_button = QPushButton("Refresh inventory")
        self.refresh_button.setObjectName("Secondary")
        body.addWidget(self.refresh_button, 0, Qt.AlignmentFlag.AlignLeft)
        root.addWidget(info)
        root.addStretch(1)
        self.refresh_button.clicked.connect(self.refresh)
        self.refresh()

    def refresh(self):
        self.inventory.setText("Scanning local folders…")
        self.breakdown.setText("Inventory runs in the background so the window remains responsive.")
        launch_inventory(self, self._inventory_done)

    def _inventory_done(self, counts, warning: str):
        if counts is None:
            self.inventory.setText("No dataset folder")
            self.breakdown.setText("Create data/train and data/val with class subfolders to use the standalone training command.")
            return
        total = sum(counts.values())
        self.inventory.setText(f"{total} image{'s' if total != 1 else ''} found")
        detail = "\n".join(f"{name}: {count}" for name, count in sorted(counts.items())) if counts else "No images found in train, val, or test class folders."
        self.breakdown.setText(f"{warning}\n{detail}" if warning else detail)


class ExplainabilityPage(QWidget):
    def __init__(self):
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 28, 32, 28)
        root.addLayout(page_header("Optional analysis", "Explainability", "Attribution methods can be added once a model and validated explainability workflow are available."))
        panel = card()
        box = QVBoxLayout(panel)
        box.setContentsMargins(22, 22, 22, 22)
        box.addWidget(heading("No attribution available"))
        box.addWidget(muted("This view is an empty state. No heatmap or explanation is generated until an explainability method is implemented and connected to a trained model."))
        root.addWidget(panel)
        root.addStretch(1)
