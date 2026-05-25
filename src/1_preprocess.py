import argparse
import hashlib
import json
import logging
import random
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
QC_TOP_K = 50
RUNS_DIRNAME = "runs"
DEFAULT_KEEP_LAST_RUNS = 5

# Random crop: giữ ít nhất 80% chiều dài mỗi cạnh, offset tối đa 10% mỗi phía
RANDOM_CROP_MIN_RATIO = 0.93
RANDOM_CROP_MAX_OFFSET = 0.05

def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def _ensure_logger(run_dir: Path) -> Tuple[logging.Logger, Path]:
    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "preprocess.log"
    logger = logging.getLogger("preprocess")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger, log_path

def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS

def _collect_images(input_dir: Path) -> List[Path]:
    return [p for p in input_dir.rglob("*") if _is_image(p)]

def _update_latest_run_pointer(output_dir: Path, run_manifest_path: Path, pointer_name: str) -> Path:
    pointer_path = output_dir / RUNS_DIRNAME / pointer_name
    payload = {"updated_at": _timestamp(), "manifest_file": str(run_manifest_path)}
    with pointer_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return pointer_path

def _prune_old_runs(output_dir: Path, run_prefix: str, keep_last_runs: int, logger: logging.Logger) -> int:
    runs_root = output_dir / RUNS_DIRNAME
    if keep_last_runs <= 0 or not runs_root.exists():
        return 0
    run_dirs = [p for p in runs_root.iterdir() if p.is_dir() and p.name.startswith(run_prefix)]
    run_dirs.sort(key=lambda p: p.name, reverse=True)
    removed = 0
    for old_dir in run_dirs[keep_last_runs:]:
        shutil.rmtree(old_dir, ignore_errors=True)
        removed += 1
    if removed > 0:
        logger.info("Pruned %d old %s runs (keep_last_runs=%d)", removed, run_prefix, keep_last_runs)
    return removed

def _file_md5(path: Path) -> str:
    hasher = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def _find_split_tag(path: Path) -> Optional[str]:
    for part in path.parts:
        token = part.lower()
        if token in {"train", "training"}:
            return "train"
        if token in {"test", "testing"}:
            return "test"
    return None

def _remove_intra_split_duplicates(preprocessed_root: Path, logger: logging.Logger) -> Dict[str, object]:
    split_images: Dict[str, List[Path]] = {"train": [], "test": []}
    for image_path in _collect_images(preprocessed_root):
        split_tag = _find_split_tag(image_path.relative_to(preprocessed_root))
        if split_tag in split_images:
            split_images[split_tag].append(image_path)

    removed_count = 0
    removed_samples: List[str] = []

    for split, images in split_images.items():
        seen_hashes: Dict[str, Path] = {}
        for image_path in images:
            try:
                h = _file_md5(image_path)
            except Exception:
                logger.exception("Hash that bai: %s", image_path)
                continue
            if h in seen_hashes:
                try:
                    image_path.unlink()
                    removed_count += 1
                    removed_samples.append(str(image_path.relative_to(preprocessed_root)))
                except Exception:
                    logger.exception("Khong the xoa anh trung: %s", image_path)
            else:
                seen_hashes[h] = image_path

    logger.info("Xoa trung noi bo: %d anh (train-train / test-test)", removed_count)
    return {
        "removed_intra_duplicates": removed_count,
        "removed_intra_samples": removed_samples[:200],
    }

def _remove_train_test_leakage(preprocessed_root: Path, logger: logging.Logger) -> Dict[str, object]:
    hash_to_train: Dict[str, List[Path]] = {}
    test_candidates: List[Tuple[Path, str]] = []
    for image_path in _collect_images(preprocessed_root):
        split_tag = _find_split_tag(image_path.relative_to(preprocessed_root))
        if split_tag not in {"train", "test"}:
            continue
        try:
            image_hash = _file_md5(image_path)
        except Exception:
            logger.exception("Kiem tra ro ri that bai: %s", image_path)
            continue
        if split_tag == "train":
            hash_to_train.setdefault(image_hash, []).append(image_path)
        else:
            test_candidates.append((image_path, image_hash))
    removed_test_images: List[str] = []
    removed_count = 0
    for test_path, image_hash in test_candidates:
        if image_hash not in hash_to_train:
            continue
        try:
            test_path.unlink()
            removed_count += 1
            removed_test_images.append(str(test_path.relative_to(preprocessed_root)))
        except Exception:
            logger.exception("Khong the xoa anh bi ro ri: %s", test_path)
    logger.info("Da xoa ro ri %d anh thu nghiem trung lap", removed_count)
    return {
        "enabled": True,
        "removed_test_images": removed_count,
        "removed_test_samples": removed_test_images[:200],
    }

def _qc_crop_risk_score(
    image_height: int,
    image_width: int,
    bbox: Tuple[int, int, int, int],
    mode: str,
) -> Tuple[float, List[str]]:
    x, y, bw, bh = bbox
    area_ratio = (bw * bh) / float(max(image_height * image_width, 1))
    cx = x + bw / 2.0
    cy = y + bh / 2.0
    dx = (cx - (image_width / 2.0)) / max(image_width / 2.0, 1.0)
    dy = (cy - (image_height / 2.0)) / max(image_height / 2.0, 1.0)
    center_dist = float(np.sqrt(dx * dx + dy * dy))
    aspect = bw / float(max(bh, 1))
    score = 0.0
    flags: List[str] = []
    if area_ratio < 0.15:
        score += 0.45
        flags.append("small_crop_area")
    elif area_ratio < 0.22:
        score += 0.20
        flags.append("medium_crop_area")
    elif area_ratio > 0.92:
        score += 0.25
        flags.append("too_large_crop_area")
    if center_dist > 0.50:
        score += 0.35
        flags.append("off_center")
    elif center_dist > 0.36:
        score += 0.15
        flags.append("slightly_off_center")
    if aspect < 0.55 or aspect > 1.90:
        score += 0.20
        flags.append("odd_aspect_ratio")
    if mode.startswith("fallback"):
        score += 0.30
        flags.append("fallback_mode")
    return min(score, 1.0), flags

def _remove_black_border(image_bgr: np.ndarray, threshold: int = 15) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(thresh)
    if coords is None:
        return image_bgr
    x, y, w, h = cv2.boundingRect(coords)
    orig_h, orig_w = image_bgr.shape[:2]
    if w < orig_w * 0.5 or h < orig_h * 0.5:
        return image_bgr
    return image_bgr[y : y + h, x : x + w]

def _clean_and_crop(
    image_bgr: np.ndarray,
    class_hint: Optional[str] = None,
    is_train: bool = True,
) -> Tuple[np.ndarray, str, Tuple[int, int, int, int], float, List[str]]:

    # Xóa viền đen letterbox nếu có (ảnh bị padding khi chụp lệch)
    image_bgr = _remove_black_border(image_bgr, threshold=15)

    h, w = image_bgr.shape[:2]

    # Kích thước crop: ít nhất 80% cạnh ngắn hơn → thịt luôn nằm trong crop
    crop_size = int(min(h, w) * RANDOM_CROP_MIN_RATIO)

    # Offset ngẫu nhiên quanh tâm ảnh, tối đa 10% mỗi phía
    max_offset_x = int(w * RANDOM_CROP_MAX_OFFSET)
    max_offset_y = int(h * RANDOM_CROP_MAX_OFFSET)

    offset_x = random.randint(-max_offset_x, max_offset_x)
    offset_y = random.randint(-max_offset_y, max_offset_y)

    # Top-left của vùng crop, clamp trong biên ảnh
    x1 = max(0, min(w // 2 + offset_x - crop_size // 2, w - crop_size))
    y1 = max(0, min(h // 2 + offset_y - crop_size // 2, h - crop_size))
    x2 = x1 + crop_size
    y2 = y1 + crop_size

    cropped = image_bgr[y1:y2, x1:x2]
    bbox = (x1, y1, crop_size, crop_size)
    mode = "random_crop"

    qc_score, qc_flags = _qc_crop_risk_score(h, w, bbox, mode)
    return cropped, mode, bbox, qc_score, qc_flags

def preprocess_dataset(
    input_dir: Path,
    output_dir: Path,
    image_size: int,
    keep_structure_depth: int = 3,
    clean_existing: bool = True,
    qc_risk_threshold: float = 0.45,
    leakage_cleanup_enabled: bool = True,
    keep_last_runs: int = DEFAULT_KEEP_LAST_RUNS,
    random_seed: Optional[int] = 42,
) -> Dict[str, object]:
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)

    run_id = f"preprocess_{_timestamp()}"
    run_dir = output_dir / RUNS_DIRNAME / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logger, log_path = _ensure_logger(run_dir)
    logger.info("Start preprocessing")
    logger.info("Input directory: %s", input_dir)
    logger.info("Output directory: %s", output_dir)
    logger.info("Run directory: %s", run_dir)
    logger.info("Target image size: %sx%s", image_size, image_size)
    logger.info(
        "Random crop: min_ratio=%.2f  max_offset=%.2f  seed=%s",
        RANDOM_CROP_MIN_RATIO, RANDOM_CROP_MAX_OFFSET, random_seed,
    )

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    preprocessed_root = output_dir / "preprocessed"
    if clean_existing and preprocessed_root.exists():
        logger.info("Removing existing folder: %s", preprocessed_root)
        shutil.rmtree(preprocessed_root)
    preprocessed_root.mkdir(parents=True, exist_ok=True)
    qc_root = run_dir / "qc_review"
    qc_root.mkdir(parents=True, exist_ok=True)

    images = _collect_images(input_dir)
    logger.info("Total images found: %d", len(images))

    risky_count   = 0
    success_count = 0
    error_count   = 0
    risky_candidates: List[Dict[str, object]] = []

    input_dir_parts = len(input_dir.parts)

    for idx, image_path in enumerate(images, start=1):
        relative_path    = image_path.parts[input_dir_parts:]
        relative_subpath = Path(*relative_path[-keep_structure_depth:])
        output_path      = preprocessed_root / relative_subpath
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError("cv2.imread returned None")

            class_hint = relative_subpath.parts[-2].lower() if len(relative_subpath.parts) >= 2 else None
            cropped, mode, bbox, qc_score, qc_flags = _clean_and_crop(image, class_hint=class_hint)
            resized = cv2.resize(cropped, (image_size, image_size), interpolation=cv2.INTER_AREA)
            ok = cv2.imwrite(str(output_path.with_suffix(".jpg")), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if not ok:
                raise ValueError("cv2.imwrite failed")

            if qc_score >= qc_risk_threshold:
                risky_count += 1
                risky_candidates.append(
                    {
                        "qc_score": qc_score,
                        "qc_flags": qc_flags,
                        "relative_input": str(Path(*relative_path)),
                        "relative_output": str(relative_subpath.with_suffix(".jpg")),
                        "class_hint": class_hint,
                        "mode": mode,
                        "bbox": bbox,
                        "source_path": str(image_path),
                        "processed_path": str(output_path.with_suffix(".jpg")),
                    }
                )
            success_count += 1
        except Exception:
            error_count += 1
            logger.exception("Failed image: %s", image_path)

        if idx % 200 == 0:
            logger.info("Processed %d/%d images", idx, len(images))

    if leakage_cleanup_enabled:
        # Xóa trùng trong cùng 1 tập (train-train, test-test)
        intra_dedup = _remove_intra_split_duplicates(preprocessed_root, logger)
        # Xóa ảnh test trùng với train (data leakage)
        leakage_cleanup = _remove_train_test_leakage(preprocessed_root, logger)
        leakage_cleanup["intra_split_dedup"] = intra_dedup
    else:
        logger.info("Leakage cleanup is disabled by CLI option")
        leakage_cleanup = {
            "enabled": False,
            "removed_test_images": 0,
            "removed_test_samples": [],
            "intra_split_dedup": {"removed_intra_duplicates": 0, "removed_intra_samples": []},
        }

    summary = {
        "run_id": run_id,
        "input_dir": str(input_dir),
        "output_dir": str(preprocessed_root),
        "run_dir": str(run_dir),
        "total_images": len(images),
        "success_images": success_count,
        "error_images": error_count,
        "qc_risky_images": risky_count,
        "qc_risk_threshold": qc_risk_threshold,
        "qc_top_k": QC_TOP_K,
        "keep_last_runs": keep_last_runs,
        "random_crop_min_ratio": RANDOM_CROP_MIN_RATIO,
        "random_crop_max_offset": RANDOM_CROP_MAX_OFFSET,
        "random_seed": random_seed,
        "leakage_cleanup": leakage_cleanup,
        "target_size": [image_size, image_size],
        "log_file": str(log_path),
    }

    qc_run_dir    = qc_root
    qc_run_images = qc_run_dir / "images"
    qc_run_images.mkdir(parents=True, exist_ok=True)
    top_risky    = sorted(risky_candidates, key=lambda item: float(item["qc_score"]), reverse=True)[:QC_TOP_K]
    qc_manifest: List[Dict[str, object]] = []
    for rank, item in enumerate(top_risky, start=1):
        dst_processed = Path(str(item["processed_path"]))
        class_hint    = str(item.get("class_hint") or "unknown")
        out_name      = f"{rank:03d}_{class_hint}_{dst_processed.name}"
        exported_path = qc_run_images / out_name
        if not dst_processed.exists():
            continue
        shutil.copy2(dst_processed, exported_path)
        qc_manifest.append(
            {
                "rank": rank,
                "file_name": out_name,
                "qc_score": round(float(item["qc_score"]), 4),
                "qc_flags": item["qc_flags"],
                "mode": item["mode"],
                "class_hint": class_hint,
                "bbox": item["bbox"],
                "relative_input": item["relative_input"],
                "relative_output": item["relative_output"],
            }
        )
    qc_manifest_path = qc_run_dir / "qc_manifest.json"
    with qc_manifest_path.open("w", encoding="utf-8") as f:
        json.dump(qc_manifest, f, ensure_ascii=False, indent=2)
    summary["qc_output_dir"]      = str(qc_run_dir)
    summary["qc_exported_images"] = len(qc_manifest)
    summary["qc_manifest_file"]   = str(qc_manifest_path)

    report_path       = run_dir / "preprocess_summary.json"
    run_manifest_path = run_dir / "manifest.json"
    run_manifest = {
        "run_id": run_id,
        "type": "preprocess",
        "artifacts": {
            "log_file":         str(log_path),
            "summary_file":     str(report_path),
            "preprocessed_dir": str(preprocessed_root),
            "qc_manifest_file": str(qc_manifest_path),
            "qc_images_dir":    str(qc_run_images),
        },
    }
    with run_manifest_path.open("w", encoding="utf-8") as f:
        json.dump(run_manifest, f, ensure_ascii=False, indent=2)

    latest_pointer_path = _update_latest_run_pointer(output_dir, run_manifest_path, "latest_preprocess.json")
    pruned_runs         = _prune_old_runs(output_dir, "preprocess_", keep_last_runs, logger)
    summary["latest_pointer_file"] = str(latest_pointer_path)
    summary["pruned_old_runs"]     = pruned_runs

    with report_path.open("w", encoding="utf-8") as f:
        json.dump({"summary": summary, "qc_review": qc_manifest}, f, ensure_ascii=False, indent=2)

    logger.info("Completed preprocessing")
    logger.info(
        "Success: %d | Error: %d | QC risky: %d",
        success_count, error_count, risky_count,
    )
    logger.info("QC exported %d images to: %s", len(qc_manifest), qc_run_dir)
    logger.info("Summary saved to: %s", report_path)
    logger.info("Run manifest saved to: %s", run_manifest_path)
    logger.info("Latest pointer saved to: %s", latest_pointer_path)
    return summary

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess meat freshness dataset")
    parser.add_argument("--input",  type=Path, default=Path("Data_Raw"), help="Input dataset directory")
    parser.add_argument("--output", type=Path, default=Path("output"),   help="Output root directory")
    parser.add_argument("--size",   type=int,  default=224,              help="Output square image size")
    parser.add_argument("--qc-threshold", type=float, default=0.45,     help="Risk score threshold for QC candidate")
    parser.add_argument(
        "--keep-last-runs", type=int, default=DEFAULT_KEEP_LAST_RUNS,
        help="Number of latest preprocess runs to keep under output/runs",
    )
    parser.add_argument(
        "--disable-leakage-cleanup", action="store_true",
        help="Disable removing duplicated images between train and test splits",
    )
    parser.add_argument(
        "--no-clean", action="store_true",
        help="Do not remove existing output/preprocessed before running",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed cho random crop (default: 42, dung -1 de tat)",
    )
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    preprocess_dataset(
        input_dir=args.input,
        output_dir=args.output,
        image_size=args.size,
        clean_existing=not args.no_clean,
        qc_risk_threshold=args.qc_threshold,
        leakage_cleanup_enabled=not args.disable_leakage_cleanup,
        keep_last_runs=args.keep_last_runs,
        random_seed=args.seed if args.seed >= 0 else None,
    )

if __name__ == "__main__":
    main()