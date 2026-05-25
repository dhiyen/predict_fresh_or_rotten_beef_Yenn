# Nhận diện độ tươi thịt (Fresh / Rotten)

Dự án phân loại ảnh thịt **tươi** và **hỏng** bằng mạng học sâu (Transfer Learning). Pipeline gồm tiền xử lý ảnh (làm sạch, crop vùng thịt, QC rò rỉ dữ liệu), huấn luyện mô hình (EfficientNet-B0 / ResNet50 / MobileNet-V2), xuất báo cáo kèm biểu đồ

## Cấu trúc dữ liệu gốc

Dữ liệu đặt trong `Data_Raw`:

- `Data_Raw/train/fresh` — ảnh thịt tươi (train)
- `Data_Raw/train/rotten` — ảnh thịt hỏng (train)
- `Data_Raw/test/fresh` — ảnh thịt tươi (test)
- `Data_Raw/test/rotten` — ảnh thịt hỏng (test)

Sau tiền xử lý, cấu trúc tương tự được tạo trong `output/preprocessed/`.

## Cấu trúc mã nguồn (`src`)

Các file được đánh số thứ tự theo pipeline:

| File | Nội dung |
|------|----------|
| `0_split_meatscan.py` | Chia ngẫu nhiên MeatScan_Dataset thành train 80% / test 20% |
| `1_preprocess.py` | Tiền xử lý, QC ảnh, log |
| `2_train_config.py` | Cấu hình huấn luyện (`TrainConfig`) |
| `3_train_models.py` | Kiến trúc: `efficientnet_b0`, `resnet50`, `mobilenet_v2` |
| `4_train_data.py` | Dataset, DataLoader, tách validation |
| `5_train_engine.py` | Một epoch train / đánh giá |
| `6_train_report.py` | Metrics, `report.json`, `report.md`, biểu đồ PNG |
| `7_train_pipeline.py` | Ghép toàn bộ train → checkpoint → report |
| `8_test_meatscan.py` | Test model trên toàn bộ MeatScan_Dataset |
| `9_freshness_estimator.py` | Ứng dụng Streamlit để inference trực tiếp |

Điểm vào CLI chính: `main.py` (Data_Raw pipeline) và `main_meatscan_pipeline.py` (MeatScan pipeline).

## Chạy từ đầu
### Bước 1 — Tiền xử lý

Tạo `output/preprocessed`, log trong `output/log`, và (tùy chọn) ảnh QC trong `output/qc_review`.

```bash
python main.py preprocess --input Data_Raw --output output_LOCBEEF --size 224
python main.py preprocess --input MeatScan_Dataset_Split --output output_meatscan --size 224
```

Tham số hữu ích:

- `--qc-top-k` — số ảnh rủi ro cao xuất ra để xem tay (mặc định 150)
- `--qc-threshold` — ngưỡng điểm rủi ro QC (mặc định 0.45)
- `--no-clean` — không xóa `output/preprocessed` trước khi chạy

### Bước 2 — Huấn luyện

```bash
python main.py train --model efficientnet_b0 --data output/preprocessed --output output
python main.py train --model efficientnet_b0 --data output_LOCBEEF/preprocessed --output output_LOCBEEF
python main.py train --model efficientnet_b0 --data output_meatscan/preprocessed --output output_meatscan
python main.py train --model efficientnet_b0 --data output_meatscan/preprocessed output_LOCBEEF/preprocessed --output output_mix


python main.py train --model resnet50 --data output/preprocessed --output output
python main.py train --model resnet50 --data output_LOCBEEF/preprocessed --output output_LOCBEEF
python main.py train --model resnet50 --data output_meatscan/preprocessed --output output_meatscan
python main.py train --model resnet50 --data output_meatscan/preprocessed output_LOCBEEF/preprocessed --output output_mix

python main.py train --model mobilenet_v2 --data output/preprocessed --output output
python main.py train --model mobilenet_v2 --data output_LOCBEEF/preprocessed --output output_LOCBEEF
python main.py train --model mobilenet_v2 --data output_meatscan/preprocessed --output output_meatscan
python main.py train --model mobilenet_v2 --data output_meatscan/preprocessed output_LOCBEEF/preprocessed --output output_mix
```

Có thể chỉnh: `--epochs`, `--batch-size`, `--lr`, `--val-ratio`, `--num-workers`.

### Kết quả sau train

Mỗi lần chạy tạo một thư mục dạng:

`output/efficientnet_b0_<timestamp>/`

Trong đó:

- `checkpoints/best.pt` — trọng số tốt nhất theo độ chính xác validation
- `checkpoints/last.pt` — trọng số sau khi đánh giá test
- `report/report.json` — metrics, lịch sử epoch, ma trận nhầm lẫn
- `report/report.md` — bản tóm tắt đọc nhanh
- `report/training_curves.png` — đường cong loss / accuracy
- `report/confusion_matrix.png` — biểu đồ confusion matrix

### Bước 3 — Test chéo MeatScan

```bash
python src/8_test_meatscan.py
```

### Bước 4 — Chạy Web App

```bash
streamlit run app/app.py
```

### Bước 5 — Test chéo với output_mix

```bash
python src/8_test_dataset.py --test-dir output_meatscan/preprocessed/test --runs-dir output_LOCBEEF/runs --dataset-name LOCBEEF_test

python src/8_test_dataset.py --test-dir output_LOCBEEF/preprocessed/test --runs-dir output_meatscan/runs --dataset-name meatscan_test
```

### Bước 6 — đánh giá toàn bộ với 9_freshness_estimator

```bash
python src/9_freshness_estimator.py --model output_mix/runs/train_mobilenet_v2_20260521_203414/checkpoints/best.pt --inputs output_LOCBEEF/preprocessed/test output_meatscan/preprocessed/test --output output/result_estimator
```