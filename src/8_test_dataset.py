import argparse
import sys
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import importlib.util
import warnings; warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

def _load_module(filename: str, module_name: str):
    spec = importlib.util.spec_from_file_location(
        module_name, str(PROJECT_ROOT / "src" / filename))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

_models   = _load_module("3_train_models.py", "models_module")
_engine   = _load_module("5_train_engine.py", "engine_module")
_report   = _load_module("6_train_report.py", "report_module")
_preproc  = _load_module("1_preprocess.py",   "preprocess_module")

build_model                  = _models.build_model
evaluate_with_predictions    = _engine.evaluate_with_predictions
custom_classification_report = _report.classification_report

if hasattr(_preproc, "get_inference_transform"):
    _get_transforms = _preproc.get_inference_transform
elif hasattr(_preproc, "get_test_transforms"):
    _get_transforms = _preproc.get_test_transforms
else:
    def _get_transforms(image_size: int = 224) -> transforms.Compose:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

def setup_logger(log_dir: Path, name: str = "MeatScanTest") -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s - %(message)s")
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    fh = logging.FileHandler(log_dir / "test.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.handlers.clear()
    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger

def save_confusion_matrix(y_true, y_pred, labels, path: Path, title: str) -> list:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, colorbar=True, cmap="Blues", values_format="d")
    ax.set_title(title, fontsize=13, pad=12)
    plt.tight_layout()
    fig.savefig(str(path), dpi=150)
    plt.close(fig)
    return cm.tolist()

def evaluate_one(
    ckpt_path: Path,
    test_dir: Path,
    device: torch.device,
    logger: logging.Logger,
    reports_dir: Path,
    dataset_label: str = "",
    override_batch_size: Optional[int] = None,
) -> dict:

    run_name = ckpt_path.parent.parent.name
    logger.info(f"\n── Đánh giá: {run_name}  |  Dataset: {dataset_label or test_dir.name} ──")

    # Load checkpoint
    ckpt          = torch.load(ckpt_path, map_location=device, weights_only=False)
    config        = ckpt["config"]
    model_classes = ckpt["class_names"]
    model_name    = config.get("model_name", "resnet50")
    image_size    = config.get("image_size", 224)
    batch_size    = override_batch_size or config.get("batch_size", 32)

    logger.info(f"  Model        : {model_name}")
    logger.info(f"  Model classes: {model_classes}")
    logger.info(f"  Image size   : {image_size}  |  Batch size: {batch_size}")

    # Dataset
    dataset = datasets.ImageFolder(
        str(test_dir),
        transform=_get_transforms(image_size),
    )
    ds_classes = dataset.classes
    logger.info(f"  Dataset classes (folder): {ds_classes}")
    logger.info(f"  Tổng ảnh test: {len(dataset)}")

    # Remap label nếu tên class không khớp
    if [c.lower() for c in ds_classes] != [c.lower() for c in model_classes]:
        logger.warning("  Tên class không khớp → remap label theo model_classes")
        class_to_idx = {cls.lower(): i for i, cls in enumerate(model_classes)}
        new_targets = []
        for img_path, _ in dataset.samples:
            label_name = Path(img_path).parent.name.lower()
            if label_name not in class_to_idx:
                raise ValueError(f"Class '{label_name}' không tồn tại trong model_classes")
            new_targets.append(class_to_idx[label_name])
        dataset.targets = new_targets

    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=(device.type == "cuda"),
    )

    # Build & load model
    model = build_model(model_name, num_classes=len(model_classes))
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()

    # Inference
    logger.info("  Đang chạy inference...")
    criterion = nn.CrossEntropyLoss()
    metrics, y_true, y_pred, y_prob = evaluate_with_predictions(
        model, dataloader, criterion, device)

    logger.info(f"  Loss    : {metrics['loss']:.4f}")
    logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")

    report = custom_classification_report(y_true, y_pred, model_classes)
    logger.info(f"  Macro F1: {report['macro_f1']:.4f}")
    for cls, m in report["per_class"].items():
        logger.info(
            f"    {cls}: P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}")

    # Confusion matrix
    label_slug = (dataset_label or test_dir.name).replace(" ", "_")
    cm_filename = f"{run_name}_{label_slug}_confusion_matrix.png"
    cm_path  = reports_dir / cm_filename
    cm_data  = save_confusion_matrix(
        y_true, y_pred, model_classes, cm_path,
        f"Confusion Matrix\n{model_name} | {run_name}\nDataset: {dataset_label or test_dir.name}")
    logger.info(f"  Confusion matrix → {cm_path}")
    logger.info(f"  {np.array(cm_data)}")

    return {
        "run_name":              run_name,
        "model_name":            model_name,
        "dataset_label":         dataset_label or test_dir.name,
        "test_dir":              str(test_dir),
        "num_test_images":       len(dataset),
        "metrics":               metrics,
        "classification_report": report,
        "confusion_matrix":      cm_data,
        "class_names":           model_classes,
        "checkpoint":            str(ckpt_path),
    }

def run_test(
    test_dir: Path,
    checkpoints: List[Path],
    reports_dir: Path,
    logger: logging.Logger,
    dataset_label: str = "",
    override_batch_size: Optional[int] = None,
) -> list:
    """
    Chạy đánh giá toàn bộ checkpoint trên test_dir.
    Trả về danh sách dict kết quả.
    Có thể gọi từ main_meatscan_pipeline.py hoặc main.py.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device      : {device}")
    logger.info(f"Test dir    : {test_dir}")
    logger.info(f"Reports dir : {reports_dir}")
    logger.info(f"Checkpoints : {len(checkpoints)} model(s)")

    reports_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    results = []
    for ckpt in checkpoints:
        try:
            r = evaluate_one(
                ckpt_path=ckpt,
                test_dir=test_dir,
                device=device,
                logger=logger,
                reports_dir=reports_dir,
                dataset_label=dataset_label,
                override_batch_size=override_batch_size,
            )
            results.append(r)
        except Exception as e:
            logger.error(f"Lỗi [{ckpt.parent.parent.name}]: {e}", exc_info=True)

    # Summary JSON
    summary_path = reports_dir / "summary_report.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp":    ts,
            "test_dir":     str(test_dir),
            "dataset_label": dataset_label or test_dir.name,
            "results":      results,
        }, f, indent=4, ensure_ascii=False)

    logger.info(f"\nXONG!  Summary → {summary_path}")

    # Bảng tóm tắt
    logger.info("─" * 60)
    logger.info(f"{'Model/Run':<25} {'Accuracy':<12} {'Macro-F1':<12} {'Loss':<10}")
    logger.info("─" * 60)
    for r in results:
        logger.info(
            f"{r['model_name']:<25} "
            f"{r['metrics']['accuracy']:<12.4f} "
            f"{r['classification_report']['macro_f1']:<12.4f} "
            f"{r['metrics']['loss']:<10.4f}"
        )

    return results

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
            description="Đánh giá chung các model đã train trên tập test mới",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--test-dir",
        required=True,
        help="Thư mục chứa ảnh test theo cấu trúc ImageFolder (class/image.jpg)",
    )
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="Thư mục chứa các run đã train (mặc định: output/runs)",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=None,
        metavar="PATH",
        help="Đường dẫn cụ thể tới file best.pt (có thể chỉ nhiều file). Ghi đè --runs-dir.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Thư mục lưu báo cáo. "
            "Mặc định: output/test_reports/<dataset_name>_<timestamp>"
        ),
    )
    parser.add_argument(
        "--dataset-name",
        default=None,
        help="Tên nhãn dataset dùng trong báo cáo (mặc định: tên thư mục --test-dir)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Ghi đè batch size của checkpoint khi inference",
    )
    return parser

def main():
    parser = build_parser()
    args   = parser.parse_args()

    # Resolve test_dir
    test_dir = Path(args.test_dir)
    if not test_dir.is_absolute():
        test_dir = PROJECT_ROOT / test_dir
    if not test_dir.exists():
        print(f"[ERROR] Không tìm thấy test_dir: {test_dir}", file=sys.stderr)
        sys.exit(1)

    # Dataset label
    dataset_label = args.dataset_name or test_dir.name

    # Resolve reports_dir
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_dir:
        reports_dir = Path(args.output_dir)
        if not reports_dir.is_absolute():
            reports_dir = PROJECT_ROOT / args.output_dir
    else:
        slug = dataset_label.replace(" ", "_")
        reports_dir = PROJECT_ROOT / "output" / "cross_test" / f"{slug}_{ts}"

    # Setup logger
    logger = setup_logger(reports_dir)
    logger.info("═" * 60)
    logger.info("TEST CHUNG — 8_test_meatscan.py")
    logger.info(f"  Test dataset : {test_dir}")
    logger.info(f"  Dataset label: {dataset_label}")
    logger.info(f"  Reports dir  : {reports_dir}")
    logger.info("═" * 60)

    # Resolve checkpoints
    if args.checkpoints:
        checkpoints = [Path(c) for c in args.checkpoints]
        missing = [c for c in checkpoints if not c.exists()]
        if missing:
            for m in missing:
                logger.error(f"Không tìm thấy checkpoint: {m}")
            sys.exit(1)
    else:
        # Tự tìm trong runs_dir
        if args.runs_dir:
            runs_dir = Path(args.runs_dir)
            if not runs_dir.is_absolute():
                runs_dir = PROJECT_ROOT / runs_dir
        else:
            # Mặc định: output/runs (chứa tất cả model đã train)
            runs_dir = PROJECT_ROOT / "output" / "runs"

        checkpoints = sorted(runs_dir.glob("train_*/checkpoints/best.pt"))

        # Lọc chỉ lấy best checkpoint mới nhất của mỗi model_name
        latest_ckpts: dict = {}
        for ckpt in checkpoints:
            # Lấy model_name từ tên thư mục, ví dụ: train_mobilenet_v2_20260506_...
            parts = ckpt.parent.parent.name.split("_")
            # Tìm model name: ghép từ phần tử sau "train" đến trước timestamp
            try:
                model_key = "_".join(parts[1:-2])  # bỏ "train" đầu và timestamp cuối
            except Exception:
                model_key = ckpt.parent.parent.name
            # Giữ lại checkpoint mới nhất (sort theo tên thư mục có timestamp)
            if model_key not in latest_ckpts or \
               str(ckpt) > str(latest_ckpts[model_key]):
                latest_ckpts[model_key] = ckpt

        checkpoints = sorted(latest_ckpts.values())

        if not checkpoints:
            logger.error(f"Không tìm thấy checkpoint nào trong: {runs_dir}")
            sys.exit(1)

        logger.info("Checkpoint sẽ được test:")
        for ckpt in checkpoints:
            logger.info(f"  {ckpt}")

    logger.info(f"Tìm thấy {len(checkpoints)} checkpoint(s).")

    # Run test
    run_test(
        test_dir=test_dir,
        checkpoints=checkpoints,
        reports_dir=reports_dir,
        logger=logger,
        dataset_label=dataset_label,
        override_batch_size=args.batch_size,
    )

if __name__ == "__main__":
    main()