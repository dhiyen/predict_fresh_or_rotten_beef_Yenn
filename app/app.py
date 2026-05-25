"""
Beef Freshness Detector – Streamlit App
Chỉ dùng các hàm tiện ích thuần (GradCAM, segment_meat, …) được sao chép trực tiếp
từ 9_freshness_estimator.py để tránh chạy code top-level của file đó
(tạo thư mục, vẽ GradCAM batch, xuất CSV, v.v.).
"""

import importlib.util
import streamlit as st
import torch
import torch.nn as nn
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from torchvision import transforms
import json, base64, io
from datetime import datetime

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Beef Freshness Detector", layout="centered")
st.markdown("""
<style>
.main-title  { font-size:32px; font-weight:700; text-align:center; margin-bottom:10px; }
.subtitle    { text-align:center; color:gray; margin-bottom:30px; }
.card        { padding:20px; border-radius:16px; background-color:#f9f9f9;
               box-shadow:0 4px 12px rgba(0,0,0,0.05); margin-bottom:20px; }
.result-good { color:#16a34a; font-weight:600; }
.result-bad  { color:#dc2626; font-weight:600; }
button[kind="primary"] { width:100%; height:50px; border-radius:12px; font-size:16px; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🥩 Beef Freshness Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI giúp bạn kiểm tra độ tươi của thịt bò</div>', unsafe_allow_html=True)

# ── PATHS ─────────────────────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE if (_HERE / "src").exists() else (
    _HERE.parent if (_HERE.parent / "src").exists() else _HERE
)
SRC_DIR = PROJECT_ROOT / "src"

# ── HẰNG SỐ (lấy từ 9_freshness_estimator) ───────────────────────────────────
TEMPERATURE           = 1.5
CAM_QUALITY_THRESHOLD = 0.35

# ── UTILITY FUNCTIONS (thuần túy, không side-effect) ─────────────────────────
# Các hàm dưới đây được sao chép nguyên từ 9_freshness_estimator.py.
# Không import file đó để tránh chạy code batch top-level của nó.

class GradCAM:
    def __init__(self, model, target_layer):
        self.model        = model
        self.target_layer = target_layer
        self.gradients    = None
        self.activations  = None
        self.target_layer.register_forward_hook(self._forward_hook)
        self.target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor, class_idx):
        inp    = input_tensor.clone().detach().requires_grad_(True)
        output = self.model(inp)
        self.model.zero_grad()
        output[0, class_idx].backward()

        grads   = self.gradients[0].detach().numpy()
        acts    = self.activations[0].detach().numpy()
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
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]

    white_mask = (
        (r > 180) & (g > 180) & (b > 180) &
        (np.abs(r.astype(int) - g.astype(int)) < 25) &
        (np.abs(r.astype(int) - b.astype(int)) < 25)
    ).astype(np.uint8) * 255

    blue_bg_mask = cv2.inRange(hsv, np.array([90, 20, 80]),  np.array([145, 180, 255]))
    mask_red     = (cv2.inRange(hsv, np.array([0, 50, 40]),  np.array([20, 255, 255])) +
                    cv2.inRange(hsv, np.array([155, 50, 40]), np.array([180, 255, 255])))
    mask_dark    = cv2.inRange(hsv, np.array([0, 20, 20]),   np.array([30, 255, 120]))
    mask_dark2   = cv2.inRange(hsv, np.array([0, 60, 40]),   np.array([25, 255, 180]))

    mask = cv2.add(mask_red, cv2.add(mask_dark, mask_dark2))
    mask[white_mask == 255]   = 0
    mask[blue_bg_mask == 255] = 0

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  np.ones((3, 3), np.uint8))
    mask = cv2.medianBlur(mask, 5)
    return mask


def keep_meat_contours(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return mask
    new_mask = np.zeros_like(mask)
    for c in contours:
        area = cv2.contourArea(c)
        if area < 300:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w / (h + 1e-8) > 4 or w / (h + 1e-8) < 0.25:
            continue
        cv2.drawContours(new_mask, [c], -1, 255, -1)
    return new_mask


def cam_quality_check(cam, mask):
    mask_binary  = (mask > 0).astype(np.float32)
    total_energy = cam.sum() + 1e-8
    return float((cam * mask_binary).sum() / total_energy)


def extract_features(image, cam, mask):
    roi      = image.copy()
    roi[mask == 0] = 0
    img_uint8 = (roi * 255).astype(np.uint8)
    hsv       = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV)
    meat_mask = mask > 0

    H_m = hsv[:, :, 0].astype(np.float32)[meat_mask]
    S_m = hsv[:, :, 1].astype(np.float32)[meat_mask]
    V_m = hsv[:, :, 2].astype(np.float32)[meat_mask]

    if len(H_m) == 0:
        return 0.0, 0.0, 0.0

    red_hue   = ((H_m <= 15) | (H_m >= 165)) & (S_m > 80) & (V_m > 60)
    brown_hue = ((H_m >= 10) & (H_m <= 30)) & (S_m > 40)
    grey_low  = (S_m < 60) & (V_m < 100)

    n           = len(H_m)
    ratio_red   = np.sum(red_hue)   / n
    ratio_brown = np.sum(brown_hue) / n
    ratio_grey  = np.sum(grey_low)  / n

    raw         = ratio_red - 0.5 * ratio_brown - 0.8 * ratio_grey
    color_score = float(np.clip(
        (raw - 0.15) / (0.40 - 0.15 + 1e-8) * (0.75 - 0.15) + 0.15,
        0, 1
    ))

    gray_full  = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
    gray       = gray_full[meat_mask]
    if len(gray) == 0:
        return color_score, 0.0, 0.0

    brightness    = float(np.mean(gray)) / 255.0
    texture_score = float(np.clip(np.exp(-float(np.var(gray)) / 800.0), 0, 1))

    return color_score, brightness, texture_score


def freshness_level(score: float) -> str:
    if score >= 70:
        return "Fresh"
    elif score >= 45:
        return "Acceptable"
    elif score >= 30:
        return "Near Spoilage"
    else:
        return "Rotten"


# ── MODEL ─────────────────────────────────────────────────────────────────────
def _get_model_path():
    fixed = PROJECT_ROOT / "output" / "runs" \
            / "train_mobilenet_v2_20260506_105252" / "checkpoints" / "best.pt"
    if fixed.exists():
        return fixed
    runs = PROJECT_ROOT / "output" / "runs"
    if not runs.exists():
        return None
    candidates = sorted(
        [d for d in runs.iterdir() if d.is_dir() and "train_mobilenet_v2" in d.name],
        key=lambda x: x.stat().st_mtime, reverse=True
    )
    for d in candidates:
        p = d / "checkpoints" / "best.pt"
        if p.exists():
            return p
    return None

MODEL_PATH = _get_model_path()
if MODEL_PATH is None:
    st.error(f"Không tìm thấy model trong: {PROJECT_ROOT / 'output' / 'runs'}")
    st.stop()

@st.cache_resource
def load_model():
    ckpt        = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    class_names = ckpt.get("class_names", ["fresh", "rotten"]) if isinstance(ckpt, dict) else ["fresh", "rotten"]
    model_name  = (ckpt.get("config", {}) or {}).get("model_name", "mobilenet_v2") if isinstance(ckpt, dict) else "mobilenet_v2"

    spec = importlib.util.spec_from_file_location("train_mod", SRC_DIR / "3_train_models.py")
    if spec and spec.loader:
        mod   = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        model = mod.build_model(model_name, num_classes=len(class_names))
    else:
        from torchvision import models as _m
        model = _m.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))

    key = "model_state_dict" if isinstance(ckpt, dict) and "model_state_dict" in ckpt else "state_dict"
    model.load_state_dict(ckpt[key] if isinstance(ckpt, dict) and key in ckpt else ckpt)
    model.eval()
    return model, class_names, model_name

model, class_names, MODEL_NAME = load_model()
_fresh_idx  = class_names.index("fresh")
_rotten_idx = class_names.index("rotten")

_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ── INFERENCE ─────────────────────────────────────────────────────────────────
def preprocess(image_pil):
    return _tf(image_pil).unsqueeze(0)

def predict(image_pil):
    input_tensor = preprocess(image_pil)
    with torch.no_grad():
        logits = model(input_tensor) / TEMPERATURE
        probs  = torch.softmax(logits, dim=1)[0]

    pred_idx       = torch.argmax(probs).item()
    pred_class     = class_names[pred_idx]
    confidence     = probs[pred_idx].item()
    prob_fresh_raw = probs[_fresh_idx].item()
    prob_fresh     = float(np.clip(
        (prob_fresh_raw - probs[_rotten_idx].item() + 1) / 2.0, 0, 1
    ))
    return pred_class, confidence, prob_fresh, input_tensor  # confidence được trả về

def get_freshness_and_heatmap(image_pil, pred_class, confidence, prob_fresh, input_tensor):
    img_np = np.array(image_pil.resize((224, 224))) / 255.0

    mask = keep_meat_contours(segment_meat(img_np))
    if mask.sum() == 0:
        mask = np.ones((224, 224), dtype=np.uint8) * 255

    cam = GradCAM(model, model.features[-1]).generate(
        input_tensor, class_names.index(pred_class)
    )

    cam_reliable               = cam_quality_check(cam, mask) >= CAM_QUALITY_THRESHOLD
    color_score, brightness, texture_score = extract_features(img_np, cam, mask)

    if pred_class == "rotten":
        # Khi model dự đoán ROTTEN:
        # - Dùng prob_fresh_score = (1 - confidence) * 0.5
        #   → 0 khi chắc chắn rotten (confidence=1), 0.5 khi không chắc (confidence=0.5)
        # - Tăng trọng số model, giảm trọng số color để
        #   color_score không kéo score lên cao dù thịt còn nhiều pixel đỏ
        pf = (1.0 - confidence) * 0.5
        if cam_reliable:
            score = 0.65 * pf + 0.25 * color_score + 0.05 * brightness + 0.05 * texture_score
        else:
            score = 0.70 * pf + 0.20 * color_score + 0.05 * brightness + 0.05 * texture_score
    else:
        # Khi model dự đoán FRESH: giữ công thức gốc, color_score đóng vai trò chính
        if cam_reliable:
            score = 0.35 * prob_fresh + 0.50 * color_score + 0.08 * brightness + 0.07 * texture_score
        else:
            score = 0.45 * prob_fresh + 0.42 * color_score + 0.07 * brightness + 0.06 * texture_score

    freshness   = float(np.clip(score, 0, 1)) * 100
    level       = freshness_level(freshness)

    heatmap     = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB) / 255.0
    overlay     = (0.6 * img_np + 0.4 * heatmap)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    overlay     = (overlay * 255).astype(np.uint8)
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)

    return freshness, level, overlay

# ── UI HELPERS ────────────────────────────────────────────────────────────────
FRESHNESS_LEVELS = {
    "Fresh":         {"color": "🟢", "desc": "Thịt tươi ngon, màu đỏ tươi đặc trưng. An toàn sử dụng ngay."},
    "Acceptable":    {"color": "🟡", "desc": "Thịt ở mức chấp nhận được. Nên chế biến ngay trong ngày."},
    "Near Spoilage": {"color": "🟠", "desc": "Thịt gần hỏng. Màu sắc thay đổi rõ rệt. Cần kiểm tra kỹ trước khi dùng."},
    "Rotten":        {"color": "🔴", "desc": "Thịt đã hỏng. Không an toàn để sử dụng."},
}

# ── HISTORY ───────────────────────────────────────────────────────────────────
HISTORY_FILE = PROJECT_ROOT / "output" / "history.json"
# Không tự tạo thư mục ở đây; chỉ tạo khi thực sự cần lưu.

def _img_to_b64(img) -> str:
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    return base64.b64encode(buf.getvalue()).decode()

def _b64_to_img(b64str: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64str)))

def load_history() -> list:
    if not HISTORY_FILE.exists():
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for entry in raw:
            entry["thumbnail"] = _b64_to_img(entry["thumbnail_b64"])
            entry["heatmap"]   = np.array(_b64_to_img(entry["heatmap_b64"]))
        return raw
    except Exception:
        return []

def save_history(history: list) -> None:
    try:
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)  # tạo thư mục chỉ khi lưu
        serializable = []
        for entry in history[:20]:
            row = {k: v for k, v in entry.items() if k not in ("thumbnail", "heatmap")}
            row["thumbnail_b64"] = entry.get("thumbnail_b64") or _img_to_b64(entry["thumbnail"])
            row["heatmap_b64"]   = entry.get("heatmap_b64")   or _img_to_b64(entry["heatmap"])
            serializable.append(row)
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(serializable, f, ensure_ascii=False, indent=2)
    except Exception as e:
        st.warning(f"Không thể lưu lịch sử: {e}")

# ── SESSION STATE ─────────────────────────────────────────────────────────────
for _key in ("upload_result", "camera_result"):
    if _key not in st.session_state:
        st.session_state[_key] = None

if "history" not in st.session_state:
    st.session_state["history"] = load_history()

# ── SHOW RESULTS ──────────────────────────────────────────────────────────────
def show_results(image: Image.Image, key_prefix: str = "default") -> None:
    result_key = f"{key_prefix}_result"
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.image(image, caption="Ảnh đầu vào", use_container_width=True)

    if st.button("🔍 Phân tích ngay", key=f"{key_prefix}_analyze_btn", type="primary"):
        with st.spinner("Đang phân tích bằng AI..."):
            pred_class, confidence, prob_fresh, input_tensor = predict(image)
            freshness, level, heatmap = get_freshness_and_heatmap(
                image, pred_class, confidence, prob_fresh, input_tensor
            )
        entry = {
            "time":       datetime.now().strftime("%H:%M:%S %d/%m/%Y"),
            "source":     "📤 Upload" if key_prefix == "upload" else "📷 Camera",
            "pred_class": pred_class,
            "confidence": confidence,
            "freshness":  freshness,
            "level":      level,
            "heatmap":    heatmap,
            "thumbnail":  image.resize((80, 80)),
        }
        st.session_state[result_key] = entry
        st.session_state["history"].insert(0, entry)
        st.session_state["history"] = st.session_state["history"][:20]
        save_history(st.session_state["history"])

    result = st.session_state.get(result_key)
    if result:
        pred_class = result["pred_class"]
        confidence = result["confidence"]
        freshness  = result["freshness"]
        level      = result["level"]
        heatmap    = result["heatmap"]

        st.success("✔️ Phân tích hoàn tất")
        st.markdown("### 📊 Kết quả")

        col1, col2 = st.columns(2)
        with col1:
            if pred_class == "fresh":
                st.markdown("<div class='result-good'>🥩 FRESH</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div class='result-bad'>⚠️ ROTTEN</div>", unsafe_allow_html=True)
            st.write(f"Độ tin cậy: **{confidence:.2%}**")
        with col2:
            st.metric("Điểm tươi", f"{freshness:.1f}/100")
            lvl = FRESHNESS_LEVELS.get(level, {})
            st.markdown(f"{lvl.get('color', '')} **{level}**")
            st.caption(lvl.get("desc", ""))

        st.markdown("#### 🔋 Mức độ tươi")
        st.progress(int(min(freshness, 100)))

        with st.expander("ℹ️ Bảng phân mức độ tươi"):
            st.markdown("""
| Mức độ | Điểm | Mô tả |
|--------|------|-------|
| 🟢 Fresh | 70–100 | Thịt tươi ngon, màu đỏ tươi đặc trưng |
| 🟡 Acceptable | 45–69 | Chấp nhận được, nên chế biến ngay |
| 🟠 Near Spoilage | 30–44 | Gần hỏng, kiểm tra kỹ trước khi dùng |
| 🔴 Rotten | 0–29 | Đã hỏng, không an toàn sử dụng |
""")

        st.markdown("### 🔬 AI đang nhìn gì?")
        st.image(heatmap, use_container_width=True)
        st.caption("🔥 Vùng đỏ = AI tập trung | 🟢 Viền = vùng thịt được segment")

    st.markdown('</div>', unsafe_allow_html=True)

# ── TABS ──────────────────────────────────────────────────────────────────────
tab_upload, tab_camera, tab_history = st.tabs(["📤 Upload ảnh", "📷 Camera", "🕐 Lịch sử"])

with tab_upload:
    st.markdown("### 📂 Chọn ảnh từ máy")
    uploaded_file = st.file_uploader("", type=[".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"])
    if uploaded_file is not None:
        file_id = uploaded_file.file_id
        if st.session_state.get("upload_file_id") != file_id:
            st.session_state["upload_file_id"] = file_id
            st.session_state["upload_result"]   = None
        show_results(Image.open(uploaded_file).convert("RGB"), key_prefix="upload")

with tab_camera:
    st.markdown("### 📸 Chụp ảnh trực tiếp")
    st.info("Hướng camera vào miếng thịt, đảm bảo ánh sáng đủ và thịt chiếm phần lớn khung hình.")
    camera_photo = st.camera_input("")
    if camera_photo is not None:
        photo_id = camera_photo.file_id
        if st.session_state.get("camera_file_id") != photo_id:
            st.session_state["camera_file_id"] = photo_id
            st.session_state["camera_result"]   = None
        show_results(Image.open(camera_photo).convert("RGB"), key_prefix="camera")

with tab_history:
    st.markdown("### 🕐 Lịch sử phân tích")
    history = st.session_state.get("history", [])
    if not history:
        st.info("Chưa có lịch sử. Hãy phân tích ảnh đầu tiên!")
    else:
        if st.button("🗑️ Xóa toàn bộ lịch sử", type="secondary"):
            st.session_state["history"] = []
            if HISTORY_FILE.exists():
                HISTORY_FILE.unlink()
            st.rerun()
        st.markdown(f"**{len(history)} lần phân tích gần nhất**")
        st.divider()
        for i, entry in enumerate(history):
            lvl = FRESHNESS_LEVELS.get(entry["level"], {})
            with st.container():
                col_thumb, col_info, col_heat = st.columns([1, 2, 2])
                with col_thumb:
                    st.image(entry["thumbnail"], width=80)
                    st.caption(entry["source"])
                with col_info:
                    st.markdown(f"**#{len(history)-i}** — {entry['time']}")
                    if entry["pred_class"] == "fresh":
                        st.markdown("<span class='result-good'>🥩 FRESH</span>", unsafe_allow_html=True)
                    else:
                        st.markdown("<span class='result-bad'>⚠️ ROTTEN</span>", unsafe_allow_html=True)
                    st.write(f"Tin cậy: **{entry['confidence']:.2%}**")
                    st.write(f"Điểm tươi: **{entry['freshness']:.1f}/100**")
                    st.markdown(f"{lvl.get('color','')} **{entry['level']}**")
                with col_heat:
                    st.image(entry["heatmap"], use_container_width=True)
                    st.caption("Grad-CAM heatmap")
            st.divider()

# ── DEBUG ─────────────────────────────────────────────────────────────────────
with st.expander("Debug info"):
    st.write("Project root :", PROJECT_ROOT)
    st.write("Model path   :", MODEL_PATH)
    st.write("Model arch   :", MODEL_NAME)