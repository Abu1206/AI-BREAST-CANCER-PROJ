# Luma Imaging Workbench

A local PySide6 desktop research workbench. It loads a public BUSI ultrasound checkpoint when present, supports compatible external PyTorch models, and never trains a model on application startup. Empty evaluation states remain empty; the app does not invent metrics.

## Set up

Use Python 3.10 or newer. From this project directory, create and activate a virtual environment, then install dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

## Train the reference model

Place images in ImageFolder layout. Class folder names and order must be `benign` and `malignant`:

```text
data/
  train/
    benign/
    malignant/
  val/
    benign/
    malignant/
```

Run the training command separately from the application:

```powershell
python -m app.training --data data --epochs 10 --batch-size 16 --seed 42
```

Training writes `artifacts/breast_cnn.pt` and validation metrics to `results/evaluation.json`. The reference trainer uses `app/model.py`; it remains a separate CLI workflow. Because the public BUSI model takes precedence when both weight files are present, select the reference model explicitly when launching it:

```powershell
$env:BREAST_MODEL_PATH = "artifacts\breast_cnn.pt"
$env:BREAST_MODEL_FACTORY = "app.model:BreastImageClassifier"
$env:BREAST_PREPROCESSOR = "app.model:image_to_tensor"
python -m app.main
```

## Public ultrasound checkpoint

The app uses `artifacts/busi_resnet18_fold1.pth` by default when that file exists. It is a single-fold ResNet-18 checkpoint for binary benign/malignant BUSI ultrasound classification, published under CC BY 4.0. The model card reports a five-fold mean accuracy of 0.884 ± 0.038; that aggregate is not the measured performance of this individual fold, so the app does not display it as a result. The publisher documents limitations including one-dataset evaluation and possible image-level split leakage. This is for research and education, not clinical use. See the [checkpoint model card](https://huggingface.co/noe95/mmfm-breast-imaging-checkpoints) and [MMFM source repository](https://github.com/NouranFadlallah/MMFM).

Download the exact checkpoint and verify its SHA-256 checksum:

```powershell
python -m app.download_model
```

The checkpoint is 45,845,687 bytes (about 45.8 MB). It is stored under the ignored `artifacts/` folder and is not committed with the application code. The inference preprocessing follows the source validation path: grayscale conversion, 3×3 median filter, resize to 224×224, scaling to [0, 1], and three-channel replication. A lesion mask is optional; supplying one applies the source's 5% margin ROI crop. Without a mask, the full image is processed.

### Connect another separately developed model

The UI accepts a TorchScript model, or a state-dict checkpoint with an importable PyTorch model factory. The factory must be a `module:ClassName` that constructs the model; checkpoints may contain `model_state_dict`, `state_dict`, or a raw state dict. Model output must be a `[batch, classes]` logits tensor. Set the class order and preprocessing to match the training pipeline:

```powershell
$env:PYTHONPATH = "C:\path\to\your\model"
$env:BREAST_MODEL_PATH = "C:\path\to\your\model\best.pt"
$env:BREAST_MODEL_FACTORY = "model.network:BreastClassifier"
$env:BREAST_PREPROCESSOR = "model.transforms:preprocess_image"
$env:BREAST_MODEL_CLASSES = "benign,malignant"
$env:BREAST_IMAGE_SIZE = "224"
python -m app.main
```

The preprocessor is an optional `module:function` that accepts a PIL image and returns a CHW tensor. Without it, the UI resizes RGB images to the configured square size and scales pixel values to `[-1, 1]`. TorchScript models use the configured class names. Weights load only when **Run inference** is selected.

## Launch the desktop UI

```powershell
python -m app.main
```

Or, after installing the package, use `breast-ui`. The model loads only after selecting **Run inference**. Without a checkpoint, image previews and navigation remain available and the inference view explains the missing model.

## Build a Windows executable

Install the project dependencies and PyInstaller, download the optional BUSI model, then build a self-contained app folder:

```powershell
python -m pip install -e . pyinstaller
python -m app.download_model
.\build_windows.ps1
```

Run `dist\AI BREAST CANCER PROJ\AI BREAST CANCER PROJ.exe`. Keep the whole `AI BREAST CANCER PROJ` app folder together when copying or sharing it; the app bundles its Python, Qt, PyTorch, and the BUSI checkpoint. Dataset and evaluation files are read from `data` and `results` folders beside the executable. PyInstaller builds for the operating system and Python architecture where it runs.

The build also bundles the attributed demo images under `samples\ultrasound`. **Choose image** opens that folder by default. When **Run inference** is clicked, the app looks in the image's folder for a matching `<stem>_mask` file (for example, `benign_001_image.jpg` pairs with `benign_001_mask.jpg`) and selects it automatically. If none is found, it uses the full image; a mask can also be selected manually.

## Dataset and evaluation formats

The dataset explorer looks for images under `data/train`, `data/val`, and `data/test`, grouped by class folders. Missing folders are presented as an empty state.

The evaluation page reads `results/evaluation.json`. It expects a `metrics` object with normalized numeric values from 0 to 1, a 2×2 integer `confusion_matrix`, and optional class labels. The standalone trainer writes this file from the validation split. Only measured results should be stored there; the application itself never supplies example values as results.

## Checks

Run the UI, model adapter, dataset inventory, and evaluation reader tests with:

```powershell
python -m unittest discover -s tests -v
```

This is a research prototype, not a diagnostic device.
