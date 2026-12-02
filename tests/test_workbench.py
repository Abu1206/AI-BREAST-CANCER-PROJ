from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import torch
from PIL import Image
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

import app.inference as inference
import app.pages as pages
from app.main_window import MainWindow
from app.model import BreastImageClassifier, image_to_tensor
from app.widgets import BarChart, ConfusionMatrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class WorkbenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt_app = QApplication.instance() or QApplication([])

    def test_navigation_cta_and_image_preview(self):
        window = MainWindow()
        window.show()
        self.qt_app.processEvents()
        self.assertEqual(window.stack.count(), 5)
        window.pages[0].go_analyze.click()
        self.assertEqual(window.stack.currentIndex(), 1)

        with tempfile.TemporaryDirectory(prefix=".test-workbench-", dir=PROJECT_ROOT) as temp_dir:
            image_path = Path(temp_dir) / "preview.png"
            Image.new("RGB", (120, 80), (25, 80, 60)).save(image_path)
            analyze_page = window.pages[1]
            with patch.object(pages.QFileDialog, "getOpenFileName", return_value=(str(image_path), "")):
                analyze_page.upload.click()
            self.qt_app.processEvents()
            self.assertEqual(analyze_page.image_path, str(image_path))
            self.assertFalse(analyze_page.preview.pixmap().isNull())
            self.assertTrue(analyze_page.run_button.isEnabled())
        window.close()

    def test_choose_image_starts_in_sample_directory(self):
        page = pages.AnalyzePage()
        sample_dir = PROJECT_ROOT / "samples" / "ultrasound"
        with patch.object(pages, "default_sample_directory", return_value=sample_dir):
            with patch.object(pages.QFileDialog, "getOpenFileName", return_value=("", "")) as dialog:
                page.choose_image()
        self.assertEqual(dialog.call_args.args[2], str(sample_dir))
        page.close()

    def test_matching_mask_is_selected_automatically(self):
        with tempfile.TemporaryDirectory(prefix=".test-workbench-", dir=PROJECT_ROOT) as temp_dir, \
             patch.object(pages, "PREPROCESSOR_ACCEPTS_MASK", True):
            image_path = Path(temp_dir) / "benign_001_image.jpg"
            mask_path = Path(temp_dir) / "benign_001_mask.jpg"
            Image.new("RGB", (48, 40), (85, 75, 65)).save(image_path)
            Image.new("L", (48, 40), 0).save(mask_path)
            page = pages.AnalyzePage()
            page.display_image(str(image_path))
            page._auto_select_matching_mask()
            self.assertEqual(page.mask_path, str(mask_path))
            self.assertIn("Automatically selected", page.mask_note.text())
            page.close()

    def test_reference_checkpoint_load_and_predict(self):
        with tempfile.TemporaryDirectory(prefix=".test-workbench-", dir=PROJECT_ROOT) as temp_dir:
            root = Path(temp_dir)
            checkpoint = root / "reference.pt"
            image_path = root / "image.png"
            torch.save({"model_state_dict": BreastImageClassifier().state_dict()}, checkpoint)
            Image.new("RGB", (64, 48), (110, 90, 75)).save(image_path)
            with patch.object(inference, "MODEL_FACTORY", "app.model:BreastImageClassifier"), \
                 patch.object(inference, "PREPROCESSOR", "app.model:image_to_tensor"), \
                 patch.object(inference, "PREPROCESSOR_ACCEPTS_MASK", False):
                model = inference.load_model(checkpoint)
                label, score = inference.predict(model, image_path)
            self.assertIn(label, {"benign", "malignant"})
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

    def test_external_factory_and_preprocessor(self):
        class ExternalClassifier(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = torch.nn.Linear(3, 2)

            def forward(self, tensor):
                return self.head(tensor.mean(dim=(2, 3)))

        fixture = types.ModuleType("fixture_model")
        fixture.ExternalClassifier = ExternalClassifier
        fixture.preprocess = lambda image: image_to_tensor(image, size=32)
        with tempfile.TemporaryDirectory(prefix=".test-workbench-", dir=PROJECT_ROOT) as temp_dir:
            checkpoint = Path(temp_dir) / "external.pt"
            image_path = Path(temp_dir) / "image.png"
            torch.save({"model_state_dict": ExternalClassifier().state_dict(), "classes": ["negative", "positive"]}, checkpoint)
            Image.new("RGB", (42, 30), (100, 80, 60)).save(image_path)
            with patch.dict(sys.modules, {"fixture_model": fixture}), \
                 patch.object(inference, "MODEL_FACTORY", "fixture_model:ExternalClassifier"), \
                 patch.object(inference, "PREPROCESSOR", "fixture_model:preprocess"), \
                 patch.object(inference, "PREPROCESSOR_ACCEPTS_MASK", False), \
                 patch.object(inference, "IMAGE_SIZE_SETTING", "32"):
                model = inference.load_model(checkpoint)
                label, score = inference.predict(model, image_path)
            self.assertIn(label, {"negative", "positive"})
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

    def test_public_busi_checkpoint_and_mask_inference(self):
        checkpoint = Path(inference.MODEL_PATH)
        if not checkpoint.is_file() or checkpoint.name != "busi_resnet18_fold1.pth":
            self.skipTest("The public BUSI checkpoint has not been downloaded")
        with tempfile.TemporaryDirectory(prefix=".test-workbench-", dir=PROJECT_ROOT) as temp_dir:
            root = Path(temp_dir)
            image_path = root / "ultrasound.png"
            mask_path = root / "lesion-mask.png"
            Image.new("RGB", (128, 96), (96, 90, 88)).save(image_path)
            mask = Image.new("L", (128, 96), 0)
            from PIL import ImageDraw
            ImageDraw.Draw(mask).ellipse((40, 25, 90, 75), fill=255)
            mask.save(mask_path)
            model = inference.load_model(checkpoint)
            label, score = inference.predict(model, image_path, mask_path)
            self.assertIn(label, {"benign", "malignant"})
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

    def test_mask_picker_is_available_after_image_selection(self):
        with tempfile.TemporaryDirectory(prefix=".test-workbench-", dir=PROJECT_ROOT) as temp_dir, patch.object(pages, "PREPROCESSOR_ACCEPTS_MASK", True):
            root = Path(temp_dir)
            image_path = root / "ultrasound.png"
            mask_path = root / "mask.png"
            Image.new("RGB", (30, 24), (80, 70, 60)).save(image_path)
            Image.new("L", (30, 24), 255).save(mask_path)
            page = pages.AnalyzePage()
            page.display_image(str(image_path))
            self.assertTrue(page.mask_button.isEnabled())
            with patch.object(pages.QFileDialog, "getOpenFileName", return_value=(str(mask_path), "")):
                page.mask_button.click()
            self.assertEqual(page.mask_path, str(mask_path))
            self.assertFalse(page.preview.pixmap().isNull())
            if pages.MODEL_PROFILE.startswith("MMFM BUSI"):
                self.assertFalse(page.processed_preview.pixmap().isNull())
                self.assertIn("ROI CROP", page.processed_caption.text())
            page.close()

    def test_missing_checkpoint_is_reported(self):
        with tempfile.TemporaryDirectory(prefix=".test-workbench-", dir=PROJECT_ROOT) as temp_dir:
            with self.assertRaises(inference.ModelUnavailable):
                inference.load_model(Path(temp_dir) / "missing.pt")

    def test_closing_window_during_inference_is_nonblocking(self):
        with tempfile.TemporaryDirectory(prefix=".test-workbench-", dir=PROJECT_ROOT) as temp_dir:
            image_path = Path(temp_dir) / "image.png"
            Image.new("RGB", (24, 24), (80, 90, 100)).save(image_path)
            started = threading.Event()
            release = threading.Event()

            def slow_load():
                started.set()
                release.wait(3)
                return object()

            window = MainWindow()
            page = window.pages[1]
            page.display_image(str(image_path))
            with patch.object(pages, "load_model", side_effect=slow_load), \
                 patch.object(pages, "predict", return_value=("benign", 0.8)):
                page.run_inference()
                thread = page.thread
                self.assertTrue(started.wait(1))
                window.close()
                self.assertTrue(thread.isRunning())
                release.set()
                self.assertTrue(thread.wait(3000))
                self.qt_app.processEvents()
                self.assertNotIn(thread, pages.ACTIVE_INFERENCE_JOBS)

    def test_dataset_inventory_runs_in_background(self):
        with tempfile.TemporaryDirectory(prefix=".test-workbench-", dir=PROJECT_ROOT) as temp_dir:
            root = Path(temp_dir)
            sample_dir = root / "data" / "train" / "benign"
            sample_dir.mkdir(parents=True)
            Image.new("RGB", (16, 16), (20, 40, 60)).save(sample_dir / "sample.png")
            with patch.object(pages, "ROOT", root):
                page = pages.DatasetPage()
                loop = QEventLoop()
                poll = QTimer()
                poll.setInterval(10)
                poll.timeout.connect(lambda: loop.quit() if page._inventory_thread is None else None)
                poll.start()
                QTimer.singleShot(5000, loop.quit)
                if page._inventory_thread is not None:
                    loop.exec()
                self.assertEqual(page.inventory.text(), "1 image found")
                self.assertIn("train/benign: 1", page.breakdown.text())
                page.close()

    def test_evaluation_reader_uses_only_valid_measured_shape(self):
        with tempfile.TemporaryDirectory(prefix=".test-workbench-", dir=PROJECT_ROOT) as temp_dir:
            result = Path(temp_dir) / "evaluation.json"
            result.write_text(json.dumps({
                "metrics": {"accuracy": 0.75},
                "confusion_matrix": [[3, 1], [1, 3]],
                "classes": ["Benign", "Malignant"],
            }), encoding="utf-8")
            self.assertIsNotNone(pages.EvaluationPage._load(result))
            result.write_text(json.dumps({"metrics": {"accuracy": 1.2}}), encoding="utf-8")
            self.assertIsNone(pages.EvaluationPage._load(result))

    def test_evaluation_visualizations_render(self):
        chart = BarChart({"accuracy": 0.8, "recall": 0.7})
        chart.resize(480, 220)
        chart.show()
        matrix = ConfusionMatrix([[8, 2], [1, 9]])
        matrix.resize(340, 220)
        matrix.show()
        self.qt_app.processEvents()
        self.assertFalse(chart.grab().isNull())
        self.assertFalse(matrix.grab().isNull())
        chart.close()
        matrix.close()


if __name__ == "__main__":
    unittest.main()
