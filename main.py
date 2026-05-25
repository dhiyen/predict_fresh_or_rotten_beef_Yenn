import argparse
import importlib.util
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

def _load_module(filename: str, module_name: str):
    module_path = Path(__file__).parent / "src" / filename
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module file: {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

_preprocess_module = _load_module("1_preprocess.py", "preprocess_module")
_config_module = _load_module("2_train_config.py", "train_config_module")
_models_module = _load_module("3_train_models.py", "train_models_module")
_pipeline_module = _load_module("7_train_pipeline.py", "train_pipeline_module")

preprocess_dataset = _preprocess_module.preprocess_dataset
TrainConfig = _config_module.TrainConfig
SUPPORTED_MODELS = _models_module.SUPPORTED_MODELS
train_and_evaluate = _pipeline_module.train_and_evaluate

def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def _collect_latest_train_results(output_root: Path) -> Dict[str, Dict[str, object]]:
    runs_root = output_root / "runs"
    if not runs_root.exists():
        return {}

    per_model: Dict[str, List[Dict[str, object]]] = {}
    for run_dir in runs_root.iterdir():
        if not run_dir.is_dir() or not run_dir.name.startswith("train_"):
            continue
        report_path = run_dir / "report" / "report.json"
        if not report_path.exists():
            continue
        try:
            with report_path.open("r", encoding="utf-8") as f:
                report = json.load(f)
        except Exception:
            continue

        config = report.get("config", {})
        test_metrics = report.get("test_metrics", {})
        cls_report = report.get("classification_report", {})
        model_name = str(config.get("model_name", "")).strip()
        if not model_name:
            continue
        result = {
            "model_name": model_name,
            "run_dir": str(run_dir),
            "report_json": str(report_path),
            "best_epoch": report.get("best_epoch", 0),
            "best_val_accuracy": float(report.get("best_val_accuracy", 0.0)),
            "test_accuracy": float(test_metrics.get("accuracy", 0.0)),
            "test_loss": float(test_metrics.get("loss", 0.0)),
            "test_macro_f1": float(cls_report.get("macro_f1", 0.0)),
        }
        per_model.setdefault(model_name, []).append(result)

    latest_per_model: Dict[str, Dict[str, object]] = {}
    for model_name, items in per_model.items():
        items.sort(key=lambda item: str(item["run_dir"]), reverse=True)
        latest_per_model[model_name] = items[0]
    return latest_per_model

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Meat freshness project runner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    preprocess_parser = subparsers.add_parser("preprocess", help="Run image preprocessing pipeline")
    preprocess_parser.add_argument("--input", default="Data_Raw", help="Input dataset root")
    preprocess_parser.add_argument("--output", default="output", help="Output root directory")
    preprocess_parser.add_argument("--size", type=int, default=224, help="Output image size")
    preprocess_parser.add_argument("--qc-threshold", type=float, default=0.45, help="Risk score threshold for QC candidate")
    preprocess_parser.add_argument(
        "--keep-last-runs",
        type=int,
        default=5,
        help="Number of latest preprocess runs to keep under output/runs",
    )
    preprocess_parser.add_argument(
        "--disable-leakage-cleanup",
        action="store_true",
        help="Disable removing duplicated images between train and test splits",
    )
    preprocess_parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Do not clear existing output/preprocessed folder",
    )

    train_parser = subparsers.add_parser("train", help="Train image classification model")
    train_parser.add_argument(
        "--model",
        default="efficientnet_b0",
        choices=list(SUPPORTED_MODELS),
        help="Model architecture name",
    )
    train_parser.add_argument(
        "--data",
        nargs="+",
        default=["output/preprocessed"],
        metavar="DATA_DIR",
    )
    train_parser.add_argument("--output", default="output", help="Output root directory")
    train_parser.add_argument("--size", type=int, default=224, help="Input image size")
    train_parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    train_parser.add_argument("--epochs", type=int, default=15, help="Number of epochs")
    train_parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    train_parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    train_parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio from train")
    train_parser.add_argument("--seed", type=int, default=42, help="Random seed")
    train_parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers")
    train_parser.add_argument("--keep-last-runs", type=int, default=5, help="Number of latest train runs to keep under output/runs")
    train_parser.add_argument(
        "--no-markdown-report",
        action="store_true",
        help="Do not generate report.md (keep report.json and chart images)",
    )

    return parser

def main() -> None:
    args = build_parser().parse_args()
    if args.command == "preprocess":
        result = preprocess_dataset(
            input_dir=Path(args.input),
            output_dir=Path(args.output),
            image_size=args.size,
            clean_existing=not args.no_clean,
            qc_risk_threshold=args.qc_threshold,
            leakage_cleanup_enabled=not args.disable_leakage_cleanup,
            keep_last_runs=args.keep_last_runs,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "train":
        data_roots = [Path(d) for d in args.data]
        cfg = TrainConfig(
            data_roots=data_roots,
            output_root=Path(args.output),
            model_name=args.model,
            image_size=args.size,
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            val_ratio=args.val_ratio,
            seed=args.seed,
            num_workers=args.num_workers,
            keep_last_runs=args.keep_last_runs,
            generate_markdown_report=not args.no_markdown_report,
        )
        result = train_and_evaluate(cfg)
        # data_roots là list[Path] — cần chuyển sang str trước khi serialize JSON
        result["data_roots"] = [str(r) for r in data_roots]
        print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()