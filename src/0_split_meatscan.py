import argparse
import json
import logging
import random
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
RUNS_DIRNAME = "runs"
DEFAULT_KEEP_LAST_RUNS = 5

def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS

def _setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("split_meatscan")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger

def _collect_per_class(input_dir: Path) -> Dict[str, List[Path]]:
    per_class: Dict[str, List[Path]] = {}
    for class_dir in sorted(input_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        images = [p for p in class_dir.rglob("*") if _is_image(p)]
        if images:
            per_class[class_dir.name] = sorted(images)
    return per_class

def _prune_old_runs(runs_root: Path, prefix: str, keep: int, logger: logging.Logger) -> int:
    if keep <= 0 or not runs_root.exists():
        return 0
    dirs = sorted(
        [p for p in runs_root.iterdir() if p.is_dir() and p.name.startswith(prefix)],
        key=lambda p: p.name,
        reverse=True,
    )
    removed = 0
    for old in dirs[keep:]:
        shutil.rmtree(old, ignore_errors=True)
        removed += 1
    if removed:
        logger.info("Đã xóa %d lần chạy cũ (keep_last_runs=%d)", removed, keep)
    return removed

def split_meatscan(
    input_dir: Path,
    output_dir: Path,
    test_ratio: float = 0.20,
    seed: int = 42,
    clean_existing: bool = True,
    keep_last_runs: int = DEFAULT_KEEP_LAST_RUNS,
) -> Dict[str, object]:
    
    run_id = f"split_{_timestamp()}"
    run_dir = output_dir / RUNS_DIRNAME / run_id
    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "split.log"

    logger = _setup_logger(log_path)
    logger.info("=== BẮT ĐẦU CHIA DỮ LIỆU MEATSCAN ===")
    logger.info("Input : %s", input_dir)
    logger.info("Output: %s", output_dir)
    logger.info("Tỉ lệ test: %.0f%%  |  seed=%d", test_ratio * 100, seed)

    if not input_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục input: {input_dir}")

    # Thu thập ảnh theo class
    per_class = _collect_per_class(input_dir)
    if not per_class:
        raise ValueError(f"Không tìm thấy ảnh nào trong {input_dir}")

    logger.info("Các class tìm thấy: %s", list(per_class.keys()))
    total_images = sum(len(v) for v in per_class.values())
    logger.info("Tổng số ảnh: %d", total_images)

    # Xóa thư mục đích nếu cần
    for split in ("train", "test"):
        split_dir = output_dir / split
        if clean_existing and split_dir.exists():
            logger.info("Đang xóa thư mục cũ: %s", split_dir)
            shutil.rmtree(split_dir)

    # Chia và sao chép
    rng = random.Random(seed)
    split_stats: Dict[str, Dict[str, int]] = {}
    all_split_records: List[Dict[str, str]] = []

    for class_name, images in per_class.items():
        shuffled = images[:]
        rng.shuffle(shuffled)
        n_test = max(1, int(len(shuffled) * test_ratio))
        n_train = len(shuffled) - n_test

        test_imgs = shuffled[:n_test]
        train_imgs = shuffled[n_test:]

        split_stats[class_name] = {
            "total": len(shuffled),
            "train": n_train,
            "test": n_test,
        }

        for split_name, img_list in (("train", train_imgs), ("test", test_imgs)):
            dest_class_dir = output_dir / split_name / class_name
            dest_class_dir.mkdir(parents=True, exist_ok=True)
            for src_path in img_list:
                dest_path = dest_class_dir / src_path.name
                # Tránh xung đột tên file
                if dest_path.exists():
                    stem = src_path.stem
                    suffix = src_path.suffix
                    counter = 1
                    while dest_path.exists():
                        dest_path = dest_class_dir / f"{stem}_{counter}{suffix}"
                        counter += 1
                shutil.copy2(src_path, dest_path)
                all_split_records.append({
                    "split": split_name,
                    "class": class_name,
                    "src": str(src_path),
                    "dst": str(dest_path),
                })

        logger.info(
            "Class %-10s | total=%4d | train=%4d | test=%4d",
            class_name,
            len(shuffled),
            n_train,
            n_test,
        )

    # Tổng hợp
    total_train = sum(v["train"] for v in split_stats.values())
    total_test = sum(v["test"] for v in split_stats.values())
    logger.info("─" * 55)
    logger.info("Tổng train : %d ảnh (%.1f%%)", total_train, 100 * total_train / total_images)
    logger.info("Tổng test  : %d ảnh (%.1f%%)", total_test,  100 * total_test  / total_images)
    logger.info("Output thư mục train: %s", output_dir / "train")
    logger.info("Output thư mục test : %s", output_dir / "test")

    # Lưu manifest JSON
    summary = {
        "run_id": run_id,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "test_ratio": test_ratio,
        "seed": seed,
        "total_images": total_images,
        "total_train": total_train,
        "total_test": total_test,
        "per_class": split_stats,
        "log_file": str(log_path),
    }
    manifest = {
        "run_id": run_id,
        "type": "split",
        "summary": summary,
        "records": all_split_records,
    }
    manifest_path = run_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # Pointer latest
    pointer_path = output_dir / RUNS_DIRNAME / "latest_split.json"
    pointer_path.parent.mkdir(parents=True, exist_ok=True)
    with pointer_path.open("w", encoding="utf-8") as f:
        json.dump({"updated_at": _timestamp(), "manifest_file": str(manifest_path)}, f, indent=2)

    # Prune old runs
    _prune_old_runs(output_dir / RUNS_DIRNAME, "split_", keep_last_runs, logger)

    logger.info("Manifest lưu tại: %s", manifest_path)
    logger.info("=== HOÀN THÀNH CHIA DỮ LIỆU ===")
    return summary

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chia MeatScan_Dataset thành train/test")
    parser.add_argument(
        "--input", type=Path,
        default=Path("MeatScan_Dataset"),
        help="Thư mục gốc MeatScan_Dataset",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("MeatScan_Dataset_Split"),
        help="Thư mục đích để lưu train/ và test/",
    )
    parser.add_argument(
        "--test-ratio", type=float, default=0.20,
        help="Tỉ lệ ảnh dành cho test (mặc định: 0.20)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (mặc định: 42)",
    )
    parser.add_argument(
        "--no-clean", action="store_true",
        help="Không xóa thư mục train/test cũ trước khi chạy",
    )
    parser.add_argument(
        "--keep-last-runs", type=int, default=DEFAULT_KEEP_LAST_RUNS,
        help="Số lần chạy cần giữ lại trong runs/",
    )
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    summary = split_meatscan(
        input_dir=args.input,
        output_dir=args.output,
        test_ratio=args.test_ratio,
        seed=args.seed,
        clean_existing=not args.no_clean,
        keep_last_runs=args.keep_last_runs,
    )
    import json as _json
    print(_json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
