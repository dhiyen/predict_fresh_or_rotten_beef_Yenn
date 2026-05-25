import json
import importlib.util
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from PIL import Image

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (roc_curve, auc, classification_report as sklearn_classification_report, confusion_matrix as sklearn_confusion_matrix, accuracy_score, precision_recall_fscore_support,)
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

_cfg_spec = importlib.util.spec_from_file_location("cfg_module", Path(__file__).with_name("2_train_config.py"))
if _cfg_spec is None or _cfg_spec.loader is None:
    raise ImportError("Cannot load 2_train_config.py")
_cfg_module = importlib.util.module_from_spec(_cfg_spec)
_cfg_spec.loader.exec_module(_cfg_module)
TrainConfig = _cfg_module.TrainConfig


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def classification_report(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]) -> Dict[str, object]:
    # Confusion matrix via sklearn
    cm = sklearn_confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    # Per-class precision / recall / f1 / support
    precision_arr, recall_arr, f1_arr, support_arr = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )

    per_class = {}
    for idx, name in enumerate(class_names):
        per_class[name] = {
            "precision": float(precision_arr[idx]),
            "recall":    float(recall_arr[idx]),
            "f1":        float(f1_arr[idx]),
            "support":   int(support_arr[idx]),
        }

    accuracy    = float(accuracy_score(y_true, y_pred))
    macro_f1    = float(np.mean(f1_arr))

    # Weighted F1 (accounts for class imbalance)
    total       = int(support_arr.sum())
    weighted_f1 = float(
        np.sum(f1_arr * support_arr) / total if total > 0 else 0.0
    )

    # Full sklearn text report (useful for copy-pasting into thesis)
    sklearn_text = sklearn_classification_report(
        y_true, y_pred,
        target_names=class_names,
        zero_division=0,
    )

    return {
        "accuracy":       accuracy,
        "macro_f1":       macro_f1,
        "weighted_f1":    weighted_f1,
        "confusion_matrix": cm.tolist(),
        "per_class":      per_class,
        "sklearn_report": sklearn_text,   # full text report
    }

def _save_training_curves(report_dir: Path, history: List[Dict[str, float]]) -> None:
    epochs = [item["epoch"] for item in history]
    train_loss = [item["train_loss"] for item in history]
    val_loss = [item["val_loss"] for item in history]
    train_acc = [item["train_accuracy"] for item in history]
    val_acc = [item["val_accuracy"] for item in history]

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_loss, label="train_loss")
    plt.plot(epochs, val_loss, label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_acc, label="train_acc")
    plt.plot(epochs, val_acc, label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(report_dir / "training_curves.png", dpi=180)
    plt.close()

def _save_confusion_matrix(report_dir: Path, cm: List[List[int]], class_names: List[str]) -> None:
    cm_array = np.array(cm, dtype=np.int64)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm_array, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")

    max_value = cm_array.max() if cm_array.size else 0
    for i in range(cm_array.shape[0]):
        for j in range(cm_array.shape[1]):
            color = "white" if cm_array[i, j] > max_value / 2.0 else "black"
            plt.text(j, i, str(cm_array[i, j]), ha="center", va="center", color=color)
    plt.tight_layout()
    plt.savefig(report_dir / "confusion_matrix.png", dpi=180)
    plt.close()

def _save_roc_curve(report_dir: Path, y_true: np.ndarray, y_prob: np.ndarray, class_names: List[str]) -> None:
    if len(class_names) != 2:
        return  # Only plot ROC for binary classification
    
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(report_dir / "roc_curve.png", dpi=180)
    plt.close()

def get_target_layers(model_name: str, model: nn.Module) -> list:
    """Return the list of layers to use for Grad-CAM for a given architecture."""
    if model_name == "efficientnet_b0":
        return [model.features[-1]]
    elif model_name == "resnet50":
        return [model.layer4[-1]]
    elif model_name == "mobilenet_v2":
        return [model.features[-1]]
    raise ValueError(f"Unknown model for Grad-CAM target layers: {model_name}")

def predict_and_cam(
    image_path: str,
    ckpt_path: str,
    output_path: str = "gradcam_output.jpg",
) -> None:

    _spec = importlib.util.spec_from_file_location(
        "models_module", Path(__file__).with_name("3_train_models.py")
    )
    if _spec is None or _spec.loader is None:
        raise ImportError("Cannot load 3_train_models.py")
    _models_module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_models_module)
    build_model = _models_module.build_model

    from torchvision import transforms as _transforms

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    class_names = ckpt["class_names"]
    model_name = ckpt["config"]["model_name"]
    print(f"Model: {model_name} | Classes: {class_names}")

    model = build_model(model_name, num_classes=len(class_names))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tf = _transforms.Compose([
        _transforms.Resize((224, 224)),
        _transforms.ToTensor(),
        _transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    img_pil = Image.open(image_path).convert("RGB")
    img_pil_resized = img_pil.resize((224, 224))
    rgb_img = np.float32(img_pil_resized) / 255

    tensor = tf(img_pil).unsqueeze(0)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]

    pred_idx = probs.argmax().item()
    pred_class = class_names[pred_idx]

    print("\nKết quả:")
    for name, prob in zip(class_names, probs):
        bar = "\u2588" * int(prob.item() * 30)
        print(f"  {name:10s}: {prob:.4f}  {bar}")
    print(f"\n\u2192 Dự đoán: {pred_class}")

    target_layers = get_target_layers(model_name, model)
    cam = GradCAM(model=model, target_layers=target_layers)
    targets = [ClassifierOutputTarget(pred_idx)]
    grayscale_cam = cam(input_tensor=tensor, targets=targets)[0, :]

    visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
    Image.fromarray(visualization).save(output_path)
    print(f"\nĐã lưu ảnh Grad-CAM tại: {output_path}")

def _save_grad_cam_samples(
    report_dir: Path,
    model: nn.Module,
    test_loader,
    device: torch.device,
    class_names: List[str],
    config: TrainConfig,
    num_samples: int = 4
) -> None:
    if model is None or test_loader is None or device is None:
        return

    try:
        target_layers = get_target_layers(config.model_name, model)
    except ValueError:
        return

    cam = GradCAM(model=model, target_layers=target_layers)
    
    # Get a batch
    images, labels = next(iter(test_loader))
    images, labels = images.to(device), labels.to(device)
    
    # Take a few samples
    samples_to_plot = min(num_samples, len(images))
    images = images[:samples_to_plot]
    labels = labels[:samples_to_plot]
    
    with torch.no_grad():
        preds = model(images).argmax(dim=1)
    
    plt.figure(figsize=(15, 4 * samples_to_plot))
    
    # Denormalize for display
    # Mean and std from transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)
    
    for i in range(samples_to_plot):
        img_tensor = images[i:i+1] # batch size 1
        pred_idx = preds[i].item()
        true_idx = labels[i].item()
        
        # Calculate CAM
        targets = [ClassifierOutputTarget(pred_idx)]
        grayscale_cam = cam(input_tensor=img_tensor, targets=targets)[0, :]
        
        # Convert image to RGB for show_cam_on_image
        img_rgb = img_tensor[0] * std + mean
        img_rgb = img_rgb.permute(1, 2, 0).cpu().numpy()
        img_rgb = np.clip(img_rgb, 0, 1)
        
        visualization = show_cam_on_image(img_rgb, grayscale_cam, use_rgb=True)
        
        plt.subplot(samples_to_plot, 2, i * 2 + 1)
        plt.imshow(img_rgb)
        plt.title(f"Original - True: {class_names[true_idx]}")
        plt.axis('off')
        
        plt.subplot(samples_to_plot, 2, i * 2 + 2)
        plt.imshow(visualization)
        plt.title(f"Grad-CAM - Pred: {class_names[pred_idx]}")
        plt.axis('off')
        
    plt.tight_layout()
    plt.savefig(report_dir / "grad_cam_samples.png", dpi=180)
    plt.close()

def write_report(
    output_dir: Path,
    config: TrainConfig,
    history: List[Dict[str, float]],
    best_epoch: int,
    val_best_acc: float,
    test_metrics: Dict[str, float],
    cls_report: Dict[str, object],
    class_names: List[str],
    y_true: np.ndarray = None,
    y_prob: np.ndarray = None,
    generate_markdown_report: bool = True,
    model: nn.Module = None,
    test_loader = None,
    device: torch.device = None,
    # Data split counts (optional, for documentation)
    n_train: int = None,
    n_val: int = None,
    n_test: int = None,
) -> None:
    report_dir = output_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    # Data split summary (for thesis documentation)
    total_samples = (n_train or 0) + (n_val or 0) + (n_test or 0)
    def _pct(n):
        return round(100.0 * n / total_samples, 1) if total_samples > 0 else 0.0

    data_split_info = {
        "note": (
            "Dataset was pre-split into train/test by the original source. "
            "Validation set is split from the train folder at runtime using val_ratio."
        ),
        "val_ratio_from_train": config.val_ratio,
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
        "pct_train": _pct(n_train) if n_train else None,
        "pct_val":   _pct(n_val)   if n_val   else None,
        "pct_test":  _pct(n_test)  if n_test  else None,
    }

    payload = {
        "run_at": timestamp(),
        "config": {
            "model_name": config.model_name,
            "data_roots": [str(r) for r in config.data_roots],
            "data_root": str(config.data_root),      # backward-compat alias
            "image_size": config.image_size,
            "batch_size": config.batch_size,
            "epochs": config.epochs,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "val_ratio": config.val_ratio,
            "seed": config.seed,
        },
        "data_split": data_split_info,
        "best_epoch": best_epoch,
        "best_val_accuracy": val_best_acc,
        "test_metrics": test_metrics,
        "classification_report": cls_report,
        "history": history,
        "chart_files": {
            "training_curves": "training_curves.png",
            "confusion_matrix": "confusion_matrix.png",
            "roc_curve": "roc_curve.png" if len(class_names) == 2 else None,
            "grad_cam": "grad_cam_samples.png" if model is not None else None,
        },
    }
    with (report_dir / "report.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    _save_training_curves(report_dir, history)
    _save_confusion_matrix(report_dir, cls_report["confusion_matrix"], class_names)
    
    if y_true is not None and y_prob is not None and len(class_names) == 2:
        _save_roc_curve(report_dir, y_true, y_prob, class_names)

    if model is not None and test_loader is not None and device is not None:
        _save_grad_cam_samples(report_dir, model, test_loader, device, class_names, config)

    if generate_markdown_report:
        per_class = cls_report["per_class"]
        sklearn_text = cls_report.get("sklearn_report", "")
        weighted_f1 = cls_report.get("weighted_f1", 0.0)
        ds = data_split_info

        lines = [
            f"# Training Report ({config.model_name})",
            "",
            "## Data Split",
            f"> {ds['note']}",
            "",
            f"| Split | Samples | % of total |",
            f"|-------|---------|------------|",
        ]
        if ds["n_train"] is not None:
            lines.append(f"| Train | {ds['n_train']} | {ds['pct_train']}% |")
        if ds["n_val"] is not None:
            lines.append(f"| Validation (from train) | {ds['n_val']} | {ds['pct_val']}% |")
        if ds["n_test"] is not None:
            lines.append(f"| Test | {ds['n_test']} | {ds['pct_test']}% |")
        lines.extend([
            f"",
            f"- `val_ratio` = {config.val_ratio} (split from train folder at runtime, seed={config.seed})",
            "",
            "## Summary",
            f"- Best epoch: {best_epoch}",
            f"- Best val accuracy: {val_best_acc:.4f}",
            f"- Test loss: {test_metrics['loss']:.4f}",
            f"- Test accuracy: {test_metrics['accuracy']:.4f}",
            f"- Test macro F1: {cls_report['macro_f1']:.4f}",
            f"- Test weighted F1: {weighted_f1:.4f}",
            "",
            "## Classification Report (sklearn)",
            "```",
            sklearn_text.strip(),
            "```",
            "",
            "## Per-class metrics",
        ])
        for cls_name, metrics in per_class.items():
            lines.append(
                f"- **{cls_name}**: precision={metrics['precision']:.4f}, "
                f"recall={metrics['recall']:.4f}, f1={metrics['f1']:.4f}, "
                f"support={metrics['support']}"
            )
        lines.extend(
            [
                "",
                "## Confusion matrix",
                json.dumps(cls_report["confusion_matrix"], ensure_ascii=False),
                "",
                "## Charts",
                "![Training Curves](training_curves.png)",
                "![Confusion Matrix](confusion_matrix.png)",
            ]
        )
        if len(class_names) == 2:
            lines.append("![ROC Curve](roc_curve.png)")
        if model is not None:
            lines.append("![Grad-CAM Samples](grad_cam_samples.png)")
        (report_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python 6_train_report.py <image_path> <checkpoint_path> [output_path]")
        sys.exit(1)
    _img_path  = sys.argv[1]
    _ckpt_path = sys.argv[2]
    _out_path  = sys.argv[3] if len(sys.argv) > 3 else "gradcam_output.jpg"
    predict_and_cam(_img_path, _ckpt_path, _out_path)