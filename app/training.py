"""Standalone trainer. Expects data/train/{benign,malignant} and data/val/..."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from app.model import image_transform


class ImageFolderDataset(Dataset):
    """Minimal ImageFolder reader; class names are sorted alphabetically."""
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

    def __init__(self, root: Path):
        self.root = Path(root)
        self.classes = sorted(p.name for p in self.root.iterdir() if p.is_dir())
        self.class_to_idx = {name: index for index, name in enumerate(self.classes)}
        self.samples = [
            (path, self.class_to_idx[class_name])
            for class_name in self.classes
            for path in sorted((self.root / class_name).rglob("*"))
            if path.is_file() and path.suffix.lower() in self.extensions
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return image_transform(image), label


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the research image classifier.")
    parser.add_argument("--data", type=Path, default=Path("data"), help="ImageFolder root with train/ and val/ class folders")
    parser.add_argument("--output", type=Path, default=Path("artifacts/breast_cnn.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch size, and learning rate must be positive")
    if not (args.data / "train").is_dir() or not (args.data / "val").is_dir():
        parser.error(f"Dataset folders are required: {args.data}/train and {args.data}/val (each with benign/ and malignant/)")
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from app.model import BreastImageClassifier, image_transform

    train_set = ImageFolderDataset(args.data / "train")
    val_set = ImageFolderDataset(args.data / "val")
    expected = ["benign", "malignant"]
    if train_set.classes != expected or val_set.classes != expected:
        parser.error(f"Class folders must be named and ordered {expected}; got train={train_set.classes}, val={val_set.classes}")
    if not len(train_set) or not len(val_set):
        parser.error("Training and validation folders must each contain at least one supported image")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BreastImageClassifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
        model.eval()
        confusion = [[0, 0], [0, 0]]
        with torch.inference_mode():
            for images, labels in val_loader:
                logits = model(images.to(device))
                for truth, predicted in zip(labels.tolist(), logits.argmax(1).cpu().tolist()):
                    confusion[truth][predicted] += 1
        correct = confusion[0][0] + confusion[1][1]
        count = sum(sum(row) for row in confusion)
        print(f"epoch {epoch + 1}/{args.epochs}  train_loss={total_loss / len(train_set):.4f}  val_accuracy={correct / max(count, 1):.4f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    training_config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
    }
    torch.save({
        "model_state_dict": model.cpu().state_dict(),
        "classes": expected,
        "image_size": 224,
        "training_config": training_config,
    }, args.output)
    tn, fp = confusion[0]
    fn, tp = confusion[1]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    report_path = Path("results") / "evaluation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({
        "dataset_split": "val",
        "training_config": training_config,
        "classes": ["Benign", "Malignant"],
        "metrics": {
            "accuracy": correct / max(count, 1),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        },
        "confusion_matrix": confusion,
    }, indent=2), encoding="utf-8")
    print(f"Saved model to {args.output}")
    print(f"Saved validation metrics to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
