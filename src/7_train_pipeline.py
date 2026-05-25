import random
import importlib.util
import json
import shutil
from pathlib import Path
from typing import Dict, List
import logging

import numpy as np
import torch
import torch.nn as nn

def _load_module(filename: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, Path(__file__).with_name(filename))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

_cfg_module = _load_module("2_train_config.py", "cfg_module")
_models_module = _load_module("3_train_models.py", "models_module")
_data_module = _load_module("4_train_data.py", "data_module")
_engine_module = _load_module("5_train_engine.py", "engine_module")
_report_module = _load_module("6_train_report.py", "report_module")

TrainConfig = _cfg_module.TrainConfig
build_model = _models_module.build_model
make_dataloaders = _data_module.make_dataloaders
evaluate_with_predictions = _engine_module.evaluate_with_predictions
run_epoch = _engine_module.run_epoch
classification_report = _report_module.classification_report
timestamp = _report_module.timestamp
write_report = _report_module.write_report

logger = logging.getLogger("train_pipeline")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)
logger.propagate = False
RUNS_DIRNAME = "runs"

def _attach_run_file_logger(run_dir: Path) -> Path:
    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "train.log"
    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            logger.removeHandler(handler)
            handler.close()
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(file_handler)
    return log_path

def _update_latest_run_pointer(output_root: Path, run_manifest_path: Path, pointer_name: str) -> Path:
    pointer_path = output_root / RUNS_DIRNAME / pointer_name
    payload = {
        "updated_at": timestamp(),
        "manifest_file": str(run_manifest_path),
    }
    with pointer_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return pointer_path

def _prune_old_runs(output_root: Path, run_prefix: str, keep_last_runs: int) -> int:
    runs_root = output_root / RUNS_DIRNAME
    if keep_last_runs <= 0 or not runs_root.exists():
        return 0
    run_dirs = [p for p in runs_root.iterdir() if p.is_dir() and p.name.startswith(run_prefix)]
    
    def _run_sort_key(p: Path) -> str:
        name = p.name
        
        parts = name.split("_")
        if len(parts) >= 2:
            return "_".join(parts[-2:]) 
        return name
    run_dirs.sort(key=_run_sort_key, reverse=True)
    removed = 0
    for old_dir in run_dirs[keep_last_runs:]:
        shutil.rmtree(old_dir, ignore_errors=True)
        removed += 1
    return removed

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def train_and_evaluate(cfg: TrainConfig) -> Dict[str, object]:
    set_seed(cfg.seed)

    run_id = f"train_{cfg.model_name}_{timestamp()}"
    run_dir = cfg.output_root / RUNS_DIRNAME / run_id
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log_path = _attach_run_file_logger(run_dir)

    train_loader, val_loader, test_loader, class_names = make_dataloaders(cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.model_name, num_classes=len(class_names)).to(device)

    logger.info("Start training model=%s on device=%s", cfg.model_name, device)
    logger.info("Transfer learning: using torchvision pretrained weights (DEFAULT)")
    logger.info("Data roots (%d): %s", len(cfg.data_roots), [str(r) for r in cfg.data_roots])
    logger.info(
        "Dataset sizes | train=%d | val=%d | test=%d",
        len(train_loader.dataset),
        len(val_loader.dataset),
        len(test_loader.dataset),
    )

    # LOSS & OPTIMIZER
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay
    )

    # LR SCHEDULER
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',   # theo dõi val_loss
        factor=0.3,
        patience=2
    )

    history: List[Dict[str, float]] = []
    best_val_acc = -1.0
    best_epoch = 0

    # EARLY STOPPING
    patience = 5
    no_improve_epochs = 0

    # TRAIN LOOP
    for epoch in range(1, cfg.epochs + 1):

        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_metrics = run_epoch(model, val_loader, criterion, device, optimizer=None)

        epoch_info = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
        }
        history.append(epoch_info)

        logger.info(
            "Epoch %d/%d | train_loss=%.4f | train_acc=%.4f | val_loss=%.4f | val_acc=%.4f",
            epoch,
            cfg.epochs,
            train_metrics["loss"],
            train_metrics["accuracy"],
            val_metrics["loss"],
            val_metrics["accuracy"],
        )

        # UPDATE LR
        scheduler.step(val_metrics["loss"])
        current_lr = optimizer.param_groups[0]['lr']
        logger.info("Current learning rate: %.6f", current_lr)

        # SAVE BEST
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_epoch = epoch
            no_improve_epochs = 0

            logger.info("New best checkpoint at epoch %d (val_acc=%.4f)", epoch, best_val_acc)

            # serialize cfg: chuyển Path -> str để torch.save không phụ thuộc pickle Path
            cfg_dict = {k: ([str(v) for v in val] if k == "data_roots" else
                            (str(val) if isinstance(val, Path) else val))
                        for k, val in cfg.__dict__.items()}
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "config": cfg_dict,
                    "epoch": epoch,
                    "val_accuracy": best_val_acc,
                },
                ckpt_dir / "best.pt",
            )
        else:
            no_improve_epochs += 1

        # EARLY STOPPING
        if no_improve_epochs >= patience:
            logger.info("Early stopping at epoch %d", epoch)
            break

    # LOAD BEST MODEL 
    best_ckpt = torch.load(
        ckpt_dir / "best.pt",
        map_location=device,
        weights_only=False   
    )

    model.load_state_dict(best_ckpt["model_state_dict"])

    # TEST
    test_metrics, y_true, y_pred, y_prob = evaluate_with_predictions(
        model, test_loader, criterion, device
    )

    cls_report = classification_report(y_true, y_pred, class_names)

    logger.info(
        "Test results | loss=%.4f | acc=%.4f | macro_f1=%.4f",
        test_metrics["loss"],
        test_metrics["accuracy"],
        cls_report["macro_f1"],
    )

    # SAVE LAST MODEL
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "config": cfg.__dict__,
            "epoch": cfg.epochs,
            "test_metrics": test_metrics,
        },
        ckpt_dir / "last.pt",
    )

    # REPORT
    write_report(
        output_dir=run_dir,
        config=cfg,
        history=history,
        best_epoch=best_epoch,
        val_best_acc=best_val_acc,
        test_metrics=test_metrics,
        cls_report=cls_report,
        class_names=class_names,
        y_true=y_true,
        y_prob=y_prob,
        generate_markdown_report=cfg.generate_markdown_report,
        model=model,
        test_loader=test_loader,
        device=device,
        n_train=len(train_loader.dataset),
        n_val=len(val_loader.dataset),
        n_test=len(test_loader.dataset),
    )

    report_md_path = run_dir / "report" / "report.md"
    manifest_path = run_dir / "manifest.json"

    manifest = {
        "run_id": run_id,
        "type": "train",
        "artifacts": {
            "log_file": str(log_path),
            "best_checkpoint": str(ckpt_dir / "best.pt"),
            "last_checkpoint": str(ckpt_dir / "last.pt"),
            "report_json": str(run_dir / "report" / "report.json"),
            "report_markdown": str(report_md_path) if report_md_path.exists() else None,
            "training_curves": str(run_dir / "report" / "training_curves.png"),
            "confusion_matrix": str(run_dir / "report" / "confusion_matrix.png"),
            "roc_curve": str(run_dir / "report" / "roc_curve.png") if len(class_names) == 2 else None,
        },
    }

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    latest_pointer_path = _update_latest_run_pointer(
        cfg.output_root, manifest_path, "latest_train.json"
    )

    pruned_runs = _prune_old_runs(
        cfg.output_root, "train_", cfg.keep_last_runs
    )

    logger.info("Training completed. Report saved at: %s", run_dir / "report")
    logger.info("Run manifest saved at: %s", manifest_path)
    logger.info("Latest pointer saved at: %s", latest_pointer_path)

    if pruned_runs > 0:
        logger.info("Pruned %d old train runs (keep_last_runs=%d)", pruned_runs, cfg.keep_last_runs)

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "best_checkpoint": str(ckpt_dir / "best.pt"),
        "last_checkpoint": str(ckpt_dir / "last.pt"),
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": cls_report["macro_f1"],
        "latest_pointer_file": str(latest_pointer_path),
        "pruned_old_runs": pruned_runs,
    }