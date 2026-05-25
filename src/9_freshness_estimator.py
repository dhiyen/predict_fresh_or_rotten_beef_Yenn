import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import cv2

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v2

ckpt_path = "output_mix/runs/train_mobilenet_v2_20260521_203414/checkpoints/best.pt"

ckpt = torch.load(
    ckpt_path,
    map_location="cpu",
    weights_only=False
)

class_names = ckpt["class_names"]

model = mobilenet_v2()
model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    len(class_names)
)

model.load_state_dict(ckpt["model_state_dict"])
model.eval()

fresh_idx  = class_names.index("fresh")
rotten_idx = class_names.index("rotten")

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer

        self.gradients = None
        self.activations = None

        self.target_layer.register_forward_hook(
            self.forward_hook
        )

        self.target_layer.register_full_backward_hook(
            self.backward_hook
        )

    def forward_hook(self, module, input, output):
        self.activations = output

    def backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor, class_idx):

        input_tensor = (
            input_tensor
            .clone()
            .detach()
            .requires_grad_(True)
        )

        output = self.model(input_tensor)

        self.model.zero_grad()

        loss = output[0, class_idx]
        loss.backward()

        grads = self.gradients[0].detach().numpy()
        acts  = self.activations[0].detach().numpy()

        weights = np.mean(grads, axis=(1, 2))

        cam = np.zeros(acts.shape[1:], dtype=np.float32)

        for i, w in enumerate(weights):
            cam += w * acts[i]

        cam = np.maximum(cam, 0)

        cam = cv2.resize(cam, (224, 224))

        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam

def segment_meat(image):

    img = (image * 255).astype(np.uint8)

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

    rgb = img.copy()

    r, g, b = (
        rgb[:, :, 0],
        rgb[:, :, 1],
        rgb[:, :, 2]
    )

    # WHITE / GRAY
    white_mask = (
        (r > 180) &
        (g > 180) &
        (b > 180) &
        (np.abs(r.astype(int) - g.astype(int)) < 25) &
        (np.abs(r.astype(int) - b.astype(int)) < 25)
    ).astype(np.uint8) * 255

    # BLUE BACKGROUND
    lower_blue_bg = np.array([90, 20, 80])
    upper_blue_bg = np.array([145, 180, 255])

    blue_bg_mask = cv2.inRange(
        hsv,
        lower_blue_bg,
        upper_blue_bg
    )

    # RED MEAT
    lower_red1 = np.array([0, 50, 40])
    upper_red1 = np.array([20, 255, 255])

    lower_red2 = np.array([155, 50, 40])
    upper_red2 = np.array([180, 255, 255])

    mask_red = (
        cv2.inRange(hsv, lower_red1, upper_red1) +
        cv2.inRange(hsv, lower_red2, upper_red2)
    )

    # DARK MEAT
    lower_dark = np.array([0, 20, 20])
    upper_dark = np.array([30, 255, 120])

    mask_dark = cv2.inRange(
        hsv,
        lower_dark,
        upper_dark
    )

    lower_dark2 = np.array([0, 60, 40])
    upper_dark2 = np.array([25, 255, 180])

    mask_dark2 = cv2.inRange(
        hsv,
        lower_dark2,
        upper_dark2
    )

    # COMBINE
    mask = cv2.add(
        mask_red,
        cv2.add(mask_dark, mask_dark2)
    )

    mask[white_mask == 255] = 0
    mask[blue_bg_mask == 255] = 0

    # CLEAN
    kernel_close = np.ones((9, 9), np.uint8)
    kernel_open  = np.ones((3, 3), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel_close
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel_open
    )

    mask = cv2.medianBlur(mask, 5)

    return mask

def keep_meat_contours(mask):

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return mask

    new_mask = np.zeros_like(mask)

    for c in contours:

        area = cv2.contourArea(c)

        # bỏ nhiễu nhỏ
        if area < 300:
            continue

        x, y, w, h = cv2.boundingRect(c)

        aspect_ratio = w / (h + 1e-8)

        # bỏ contour quá dài kiểu viền đĩa
        if aspect_ratio > 4 or aspect_ratio < 0.25:
            continue

        cv2.drawContours(
            new_mask,
            [c],
            -1,
            255,
            -1
        )

    return new_mask

def cam_quality_check(cam, mask):

    mask_binary = (mask > 0).astype(np.float32)

    total_energy = cam.sum() + 1e-8

    inside_energy = (
        cam * mask_binary
    ).sum()

    return float(
        inside_energy / total_energy
    )

def extract_features(image, cam, mask):

    roi = image.copy()
    roi[mask == 0] = 0

    img_uint8 = (roi * 255).astype(np.uint8)

    hsv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV)

    # chỉ lấy pixel thuộc thịt
    meat_mask = mask > 0

    H = hsv[:, :, 0].astype(np.float32)   # 0-180 (OpenCV)
    S = hsv[:, :, 1].astype(np.float32)   # 0-255
    V = hsv[:, :, 2].astype(np.float32)   # 0-255

    H_m = H[meat_mask]
    S_m = S[meat_mask]
    V_m = V[meat_mask]

    if len(H_m) == 0:
        return 0.0, 0.0, 0.0

    # pixel đỏ tươi: H 0-15 hoặc 165-180, S>80, V>60
    red_hue = (
        ((H_m <= 15) | (H_m >= 165)) &
        (S_m > 80) &
        (V_m > 60)
    )

    # pixel nâu/xám: S thấp hoặc H vùng nâu
    brown_hue = (
        ((H_m >= 10) & (H_m <= 30)) &
        (S_m > 40)
    )

    grey_low = (S_m < 60) & (V_m < 100)

    n = len(H_m)
    ratio_red   = np.sum(red_hue)   / n   # tỉ lệ pixel đỏ tươi
    ratio_brown = np.sum(brown_hue) / n   # tỉ lệ pixel nâu
    ratio_grey  = np.sum(grey_low)  / n   # tỉ lệ pixel xám/tối

    # color_score thô: đỏ tươi +, nâu trung tính, xám -
    raw = ratio_red - 0.5 * ratio_brown - 0.8 * ratio_grey

    ROTTEN_ANCHOR = 0.15
    FRESH_ANCHOR  = 0.40
    TARGET_ROTTEN = 0.15
    TARGET_FRESH  = 0.75

    color_score = (
        (raw - ROTTEN_ANCHOR) /
        (FRESH_ANCHOR - ROTTEN_ANCHOR + 1e-8) *
        (TARGET_FRESH - TARGET_ROTTEN) +
        TARGET_ROTTEN
    )

    color_score = float(np.clip(color_score, 0, 1))

    gray_full = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
    gray = gray_full[meat_mask]

    if len(gray) == 0:
        return color_score, 0.0, 0.0

    brightness = float(np.mean(gray)) / 255.0

    texture_var = float(np.var(gray))
    texture_score = float(np.clip(np.exp(-texture_var / 800.0), 0, 1))

    return color_score, brightness, texture_score

target_layer = model.features[-1]

gradcam = GradCAM(
    model,
    target_layer
)

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    ),
])

test_dirs = [
    "output_LOCBEEF/preprocessed/test",
    "output_meatscan/preprocessed/test",
]

all_loaders = []

for test_dir in test_dirs:

    test_ds = datasets.ImageFolder(
        test_dir,
        transform=tf
    )

    loader = DataLoader(
        test_ds,
        batch_size=32,
        shuffle=False
    )

    all_loaders.append(
        (test_dir, test_ds, loader)
    )

save_dir = Path("output/gradcam")
csv_dir  = Path("output/csv")

save_dir.mkdir(
    parents=True,
    exist_ok=True
)

csv_dir.mkdir(
    parents=True,
    exist_ok=True
)

TEMPERATURE = 1.5          # tăng temperature để làm mềm phân phối xác suất

CAM_QUALITY_THRESHOLD = 0.35

results = []

print("[INFO] Running inference + GradCAM...")

for test_dir, test_ds, loader in all_loaders:
    print(f"\n[INFO] Processing dataset: {test_dir}")

    idx = 0

    for images, labels in loader:

        with torch.no_grad():

            outputs = model(images)

            outputs = outputs / TEMPERATURE

            probs = torch.softmax(
                outputs,
                dim=1
            )

        for i in range(len(images)):

            path, label = test_ds.samples[idx]

            true_label = class_names[label]

            prob_fresh = probs[i][fresh_idx].item()

            prob_fresh_raw = probs[i][fresh_idx].item()

            # dùng điểm cân bằng: 0 = chắc rotten, 1 = chắc fresh
            # tránh bị kéo về 2 đầu
            prob_fresh = (prob_fresh_raw - probs[i][rotten_idx].item() + 1) / 2.0
            prob_fresh = float(np.clip(prob_fresh, 0, 1))

            prob_rotten = probs[i][rotten_idx].item()

            pred_class = class_names[
                torch.argmax(probs[i]).item()
            ]

            # UNNORMALIZE
            img = (
                images[i]
                .permute(1, 2, 0)
                .numpy()
            )

            img = (
                img *
                np.array([0.229, 0.224, 0.225]) +
                np.array([0.485, 0.456, 0.406])
            )

            img = np.clip(img, 0, 1)

            # SEGMENT
            mask = segment_meat(img)

            mask = keep_meat_contours(mask)

            if mask.sum() == 0:
                mask = (
                    np.ones((224, 224), dtype=np.uint8)
                    * 255
                )

            img_segmented = img.copy()

            img_segmented[mask == 0] = 0

            # RE-NORMALIZE
            img_tensor = torch.tensor(
                img_segmented.transpose(2, 0, 1)
            ).float()

            img_tensor = (
                img_tensor -
                torch.tensor([0.485, 0.456, 0.406])
                .view(3, 1, 1)
            ) / torch.tensor(
                [0.229, 0.224, 0.225]
            ).view(3, 1, 1)

            input_tensor = img_tensor.unsqueeze(0)

            pred_idx = (
                rotten_idx
                if pred_class == "rotten"
                else fresh_idx
            )

            cam = gradcam.generate(
                input_tensor,
                pred_idx
            )

            # CAM QUALITY
            cam_quality = cam_quality_check(
                cam,
                mask
            )

            cam_reliable = (
                cam_quality >=
                CAM_QUALITY_THRESHOLD
            )

            # FEATURES
            color_score, brightness, texture_score = (
                extract_features(
                    img,
                    cam,
                    mask
                )
            )

            # FINAL SCORE
            if cam_reliable:
                score = (
                    0.35 * prob_fresh +
                    0.50 * color_score +
                    0.08 * brightness +
                    0.07 * texture_score
                )

            else:
                score = (
                    0.45 * prob_fresh +
                    0.42 * color_score +
                    0.07 * brightness +
                    0.06 * texture_score
                )

            score = float(np.clip(score, 0, 1))

            freshness = score * 100

            # HEATMAP
            heatmap = cv2.applyColorMap(
                np.uint8(255 * cam),
                cv2.COLORMAP_JET
            )

            heatmap = (
                cv2.cvtColor(
                    heatmap,
                    cv2.COLOR_BGR2RGB
                ) / 255.0
            )

            overlay = (
                0.6 * img +
                0.4 * heatmap
            )

            contours_vis, _ = cv2.findContours(
                mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            overlay_vis = (
                overlay * 255
            ).astype(np.uint8)

            cv2.drawContours(
                overlay_vis,
                contours_vis,
                -1,
                (0, 255, 0),
                2
            )

            img_name = Path(path).stem

            dataset_name = Path(test_dir).name

            save_path = (
                save_dir /
                f"{dataset_name}_{img_name}_cam.jpg"
            )

            cv2.imwrite(
                str(save_path),
                cv2.cvtColor(
                    overlay_vis,
                    cv2.COLOR_RGB2BGR
                )
            )

            # SAVE RESULT
            results.append({
                "dataset": dataset_name,
                "image": img_name,
                "true_label": true_label,
                "pred": pred_class,
                "prob_fresh": round(prob_fresh, 4),
                "prob_rotten": round(prob_rotten, 4),
                "cam_quality": round(cam_quality, 4),
                "cam_reliable": cam_reliable,
                "color_score": round(color_score, 4),
                "brightness": round(brightness, 4),
                "texture": round(texture_score, 4),
                "freshness_score": round(freshness, 2),
            })

            idx += 1

df = pd.DataFrame(results)

def freshness_level(score):
    if score >= 70:
        return "Fresh"
    elif score >= 45:
        return "Acceptable"
    elif score >= 30:
        return "Near Spoilage"
    else:
        return "Rotten"
                
df["freshness_level"] = (
    df["freshness_score"]
    .apply(freshness_level)
)

csv_path = (
    csv_dir /
    "freshness_final_multi_dataset.csv"
)

df.to_csv(
    csv_path,
    index=False
)

print(f"\n[INFO] Saved CSV: {csv_path}")

n_unreliable = (
    ~df["cam_reliable"]
).sum()

print(
    f"\n[CAM Quality] "
    f"Unreliable CAMs: "
    f"{n_unreliable}/{len(df)} "
    f"({100*n_unreliable/len(df):.1f}%)"
)

print("\nDistribution:")

print(
    df["freshness_level"]
    .value_counts()
)

fresh_df  = df[df["true_label"] == "fresh"]
rotten_df = df[df["true_label"] == "rotten"]
print("\n--- Color Score theo true_label ---")
print(f"Fresh  - color_score mean: {fresh_df['color_score'].mean():.4f}")
print(f"Rotten - color_score mean: {rotten_df['color_score'].mean():.4f}")
print("\nHistogram freshness_score:")
print(pd.cut(df["freshness_score"], bins=range(0, 101, 10)).value_counts().sort_index())