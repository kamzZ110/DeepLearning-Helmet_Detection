import base64
import hashlib
import json
import time
from io import BytesIO
from pathlib import Path
from threading import Lock

import av
import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps
from streamlit_webrtc import WebRtcMode, webrtc_streamer
from ultralytics import YOLO

# Optimasi CPU container (mencegah thread contention di Streamlit Cloud)
torch.set_num_threads(2)

# shortcut: threshold helmet masih uji webcam, kalibrasi ulang setelah tersedia foto berlabel.
HELMET_CONFIDENCE = 0.75
NOHELMET_CONFIDENCE = 0.35
MAX_BOXES_DRAW = 5
SKIP_FRAMES = 2  # Hitung tiap 2 frame agar kotak tetap sinkron & responsif

# Palet bounding box format BGR (hitam, abu, merah)
CLASS_BOX_STYLES = {
    "helmet": {
        "border": (212, 212, 216),     # Abu terang (#D4D4D8)
        "fill": (161, 161, 170),       # Abu sedang (#A1A1AA)
        "badge_bg": (39, 39, 42),      # Abu gelap (#27272A)
        "badge_text": (250, 250, 250), # Putih (#FAFAFA)
    },
    "nohelmet": {
        "border": (68, 68, 239),       # Merah terang (#EF4444)
        "fill": (68, 68, 239),         # Merah terang (#EF4444)
        "badge_bg": (38, 38, 220),     # Merah tegas (#DC2626)
        "badge_text": (255, 255, 255), # Putih (#FFFFFF)
    },
}


@st.cache_resource
def load_model(path, modified_ns, expected_hash):
    with open(path, "rb") as checkpoint:
        actual_hash = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    if actual_hash != expected_hash:
        raise ValueError("best.pt dan config.json berasal dari paket yang berbeda.")
    return YOLO(path), Lock()


@st.cache_data
def load_image_base64(path_str):
    path = Path(path_str)
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def inject_custom_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --bg-main: #09090B;
            --bg-sidebar: #111113;
            --bg-card: #141417;
            --bg-elevated: #1C1C21;
            --border-subtle: #27272A;
            --border-strong: #3F3F46;
            --text-primary: #FAFAFA;
            --text-secondary: #A1A1AA;
            --text-muted: #71717A;
            --red-primary: #DC2626;
            --red-bright: #EF4444;
            --red-soft: #FCA5A5;
            --red-tint: rgba(127, 29, 29, 0.34);
            --red-border: rgba(239, 68, 68, 0.45);
        }

        html, body, [class*="css"], .stApp {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
            background-color: var(--bg-main) !important;
            color: var(--text-primary) !important;
        }

        /* Sembunyikan chrome bawaan Streamlit agar fokus ke dashboard */
        header[data-testid="stHeader"] {
            background: transparent !important;
            height: 0.5rem !important;
        }
        [data-testid="stToolbar"], #MainMenu, footer {
            visibility: hidden !important;
            height: 0 !important;
        }

        /* Layout kontainer utama */
        .block-container {
            padding-top: 1.4rem !important;
            padding-bottom: 1.5rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 100% !important;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background-color: var(--bg-sidebar) !important;
            border-right: 1px solid var(--border-subtle) !important;
            min-width: 295px !important;
            max-width: 310px !important;
        }
        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 1.5rem !important;
            padding-left: 1.25rem !important;
            padding-right: 1.25rem !important;
        }

        .sidebar-label {
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--text-secondary);
            margin-bottom: 10px;
            margin-top: 4px;
        }
        .sidebar-spacer {
            height: 18px;
        }

        /* Mode Switcher (st.radio horizontal diubah jadi segmented pill) */
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            display: flex !important;
            flex-direction: row !important;
            gap: 4px !important;
            background: #18181B !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 12px !important;
            padding: 4px !important;
            width: 100% !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            flex: 1 1 0% !important;
            margin: 0 !important;
            padding: 9px 10px !important;
            border-radius: 9px !important;
            justify-content: center !important;
            cursor: pointer !important;
            transition: background-color 0.18s ease, color 0.18s ease !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
            display: none !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
            font-size: 13px !important;
            font-weight: 600 !important;
            color: var(--text-secondary) !important;
            margin: 0 !important;
            text-align: center !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background: var(--red-primary) !important;
            box-shadow: 0 2px 10px rgba(220, 38, 38, 0.35) !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
            color: #FFFFFF !important;
        }

        /* Toggle di Sidebar (label kiri, switch kanan) */
        section[data-testid="stSidebar"] [data-testid="stCheckbox"] label {
            display: flex !important;
            flex-direction: row-reverse !important;
            justify-content: space-between !important;
            align-items: center !important;
            width: 100% !important;
            padding: 4px 0 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stCheckbox"] label p {
            font-size: 12.5px !important;
            color: #D4D4D8 !important;
            margin: 0 !important;
        }

        /* Status pill di Sidebar */
        .sidebar-status-pill {
            display: flex;
            align-items: center;
            gap: 9px;
            background: #18181B;
            border: 1px solid var(--border-strong);
            border-radius: 10px;
            padding: 10px 12px;
            margin-top: 12px;
            font-size: 12px;
            font-weight: 600;
            color: #E4E4E7;
        }
        .pulse-dot-red {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: var(--red-bright);
            box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.7);
            animation: pulse-red 2s infinite;
            flex-shrink: 0;
        }
        @keyframes pulse-red {
            0% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.65); }
            70% { box-shadow: 0 0 0 6px rgba(239, 68, 68, 0); }
            100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
        }

        /* Top Header Bar */
        .top-header-bar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 16px;
            margin-bottom: 20px;
            flex-wrap: wrap;
        }
        .header-left {
            display: flex;
            flex-direction: column;
            gap: 8px;
        }
        .realtime-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            width: fit-content;
            padding: 5px 12px;
            border-radius: 999px;
            background: var(--red-tint);
            border: 1px solid var(--red-border);
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.06em;
            color: var(--red-soft);
        }
        .app-main-title {
            font-size: 28px;
            font-weight: 700;
            line-height: 1.2;
            color: var(--text-primary);
            margin: 0;
            letter-spacing: -0.02em;
        }

        /* Container Logo Pojok Kanan Atas */
        .logos-pill {
            display: inline-flex;
            align-items: center;
            gap: 14px;
            background: #FFFFFF;
            border: 1px solid #E4E4E7;
            border-radius: 14px;
            padding: 8px 16px;
            height: 64px;
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.35);
        }
        .logos-pill img.logo-umn {
            height: 46px;
            width: auto;
            object-fit: contain;
        }
        .logos-pill img.logo-is {
            height: 52px;
            width: auto;
            object-fit: contain;
        }
        .logos-divider {
            width: 1px;
            height: 32px;
            background: #D4D4D8;
        }

        /* Card Stage Kamera & Upload */
        .stage-card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            flex-wrap: wrap;
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-bottom: none;
            border-radius: 16px 16px 0 0;
            padding: 14px 18px 12px 18px;
        }
        .stage-header-left {
            display: flex;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
        }
        .live-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 10px;
            border-radius: 999px;
            background: var(--red-tint);
            border: 1px solid var(--red-border);
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.05em;
            color: var(--red-soft);
        }
        .live-badge-neutral {
            background: #27272A;
            border: 1px solid #3F3F46;
            color: #E4E4E7;
        }
        .feed-meta-text {
            font-size: 12px;
            color: var(--text-secondary);
        }
        .model-pill {
            display: inline-flex;
            align-items: center;
            padding: 4px 10px;
            border-radius: 6px;
            background: #1C1C21;
            border: 1px solid var(--border-strong);
            font-size: 11px;
            font-weight: 600;
            color: #E4E4E7;
        }

        /* HUD Bar bawah video */
        .camera-hud-bar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            flex-wrap: wrap;
            background: #141417;
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 10px 14px;
            margin-top: 8px;
            margin-bottom: 12px;
        }
        .hud-left {
            font-size: 11.5px;
            font-weight: 600;
            color: #D4D4D8;
        }
        .hud-right {
            font-size: 11.5px;
            font-weight: 600;
            color: var(--red-soft);
        }

        /* Styling tombol Streamlit agar selaras hitam-abu-merah */
        div.stButton > button, div.stDownloadButton > button {
            background-color: #1C1C21 !important;
            color: #F4F4F5 !important;
            border: 1px solid #3F3F46 !important;
            border-radius: 10px !important;
            font-size: 12.5px !important;
            font-weight: 600 !important;
            padding: 0.5rem 1rem !important;
            transition: all 0.15s ease !important;
        }
        div.stButton > button:hover, div.stDownloadButton > button:hover {
            border-color: var(--red-bright) !important;
            background-color: #27272A !important;
            color: #FFFFFF !important;
        }
        div.stButton > button[kind="primary"] {
            background-color: var(--red-primary) !important;
            border-color: var(--red-bright) !important;
            color: #FFFFFF !important;
        }

        /* File uploader dark styling */
        [data-testid="stFileUploaderDropzone"] {
            background-color: #141417 !important;
            border: 1px dashed #3F3F46 !important;
            border-radius: 14px !important;
        }

        /* Panel Telemetri Kanan */
        .telemetry-alert {
            border-radius: 14px;
            padding: 14px 16px;
            margin-bottom: 14px;
            border: 1px solid var(--border-subtle);
            background: var(--bg-card);
        }
        .telemetry-alert.danger {
            background: var(--red-tint);
            border-color: var(--red-border);
        }
        .telemetry-alert.safe {
            background: #18181B;
            border-color: #3F3F46;
        }
        .alert-header-row {
            display: flex;
            align-items: center;
            gap: 8px;
            margin-bottom: 6px;
        }
        .alert-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            flex-shrink: 0;
        }
        .alert-dot.red { background: #EF4444; }
        .alert-dot.light { background: #E4E4E7; }
        .alert-dot.muted { background: #71717A; }
        .alert-title {
            font-size: 13px;
            font-weight: 700;
            letter-spacing: 0.02em;
            color: #FAFAFA;
        }
        .telemetry-alert.danger .alert-title { color: #FCA5A5; }
        .alert-subtext {
            font-size: 12px;
            color: var(--text-secondary);
            line-height: 1.45;
        }
        .telemetry-alert.danger .alert-subtext { color: #FECACA; }

        /* KPI Grid */
        .kpi-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 12px;
            margin-bottom: 14px;
        }
        .kpi-card {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 14px;
        }
        .kpi-label {
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.04em;
            color: var(--text-secondary);
            margin-bottom: 6px;
        }
        .kpi-value {
            font-size: 26px;
            font-weight: 700;
            line-height: 1.15;
            color: var(--text-primary);
            margin-bottom: 6px;
        }
        .kpi-value.warn { color: #EF4444; }
        .kpi-sub {
            font-size: 11px;
            color: var(--text-muted);
        }

        /* Live Detections Card */
        .detections-card {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 16px;
        }
        .detections-title {
            font-size: 13px;
            font-weight: 600;
            color: #F4F4F5;
            margin-bottom: 12px;
        }
        .detection-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: rgba(39, 39, 42, 0.55);
            border: 1px solid rgba(63, 63, 70, 0.45);
            border-radius: 10px;
            padding: 10px 12px;
            margin-bottom: 8px;
        }
        .detection-item:last-child {
            margin-bottom: 0;
        }
        .det-left {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .det-tag {
            display: inline-flex;
            align-items: center;
            padding: 3px 9px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 700;
        }
        .det-tag.nohelmet {
            background: rgba(153, 27, 27, 0.65);
            color: #FECACA;
        }
        .det-tag.helmet {
            background: #27272A;
            color: #E4E4E7;
            border: 1px solid #3F3F46;
        }
        .det-sub {
            font-size: 11px;
            color: var(--text-secondary);
        }
        .det-score {
            font-size: 14px;
            font-weight: 700;
        }
        .det-score.nohelmet { color: #F87171; }
        .det-score.helmet { color: #F4F4F5; }
        .det-empty {
            font-size: 12px;
            color: var(--text-muted);
            padding: 10px 4px 2px 4px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(
    page_title="Helmet Detection for Motorcycle",
    page_icon="🏍️",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()

folder = Path(__file__).resolve().parent
try:
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    weights = folder / "best.pt"
    if config["model"] != "YOLO26m" or config["weights"] != weights.name:
        raise ValueError("Gunakan pasangan best.pt dan config.json dari YOLO26m/deploy.")
    size = int(config["imgsz"])
    if size != 640:
        raise ValueError("Gunakan paket YOLO26m dengan ukuran inferensi 640.")
    options = {key: config[key] for key in ("rect", "augment", "max_det")}
    model, prediction_lock = load_model(
        str(weights), weights.stat().st_mtime_ns, config["sha256"]
    )
    names = model.names
    if set(names.values()) != {"helmet", "nohelmet"}:
        raise ValueError("Bobot harus memiliki kelas helmet dan nohelmet.")
    helmet_class = next(index for index, name in names.items() if name == "helmet")
except (FileNotFoundError, KeyError, ValueError, TypeError) as error:
    st.error(f"Siapkan best.pt dan config.json di folder yang sama dengan app.py. {error}")
    st.stop()


def detect_boxes(image):
    t0 = time.perf_counter()
    with prediction_lock:
        result = model.predict(
            image, conf=NOHELMET_CONFIDENCE, imgsz=size, verbose=False, **options
        )[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0
    scores = result.boxes.conf
    keep = (scores >= NOHELMET_CONFIDENCE) & (
        (result.boxes.cls != helmet_class) | (scores >= HELMET_CONFIDENCE)
    )
    filtered = result[keep]
    boxes_data = []
    for box in filtered.boxes[:MAX_BOXES_DRAW]:
        cls_id = int(box.cls[0])
        score = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        boxes_data.append((names[cls_id], score, x1, y1, x2, y2))
    return boxes_data, latency_ms


def draw_boxes(image_bgr, boxes_data):
    if not boxes_data:
        return image_bgr
    annotated = image_bgr.copy()
    h, w = annotated.shape[:2]
    for label_name, score, x1, y1, x2, y2 in boxes_data:
        style = CLASS_BOX_STYLES.get(
            label_name,
            {
                "border": (255, 255, 255),
                "fill": (200, 200, 200),
                "badge_bg": (39, 39, 42),
                "badge_text": (255, 255, 255),
            },
        )
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(w, x2), min(h, y2)

        # Fill semi-transparan tipis di dalam kotak agar sesuai gaya desain
        if cx2 > cx1 and cy2 > cy1:
            roi = annotated[cy1:cy2, cx1:cx2]
            tint = np.full_like(roi, style["fill"], dtype=np.uint8)
            cv2.addWeighted(tint, 0.12, roi, 0.88, 0, dst=roi)

        cv2.rectangle(annotated, (cx1, cy1), (cx2, cy2), style["border"], 2)

        label_text = f"{label_name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        pad_x, pad_y = 8, 5
        text_y1 = max(cy1 - th - pad_y * 2, 0)
        text_x2 = min(cx1 + tw + pad_x * 2, w)
        cv2.rectangle(
            annotated,
            (cx1, text_y1),
            (text_x2, text_y1 + th + pad_y * 2),
            style["badge_bg"],
            -1,
        )
        cv2.putText(
            annotated,
            label_text,
            (cx1 + pad_x, text_y1 + th + pad_y - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            style["badge_text"],
            1,
            cv2.LINE_AA,
        )
    return annotated


def render_telemetry_html(boxes_data, latency_ms, is_active):
    total = len(boxes_data)
    helmet_count = sum(1 for item in boxes_data if item[0] == "helmet")
    nohelmet_count = sum(1 for item in boxes_data if item[0] == "nohelmet")

    if nohelmet_count > 0:
        alert_cls = "danger"
        dot_cls = "red"
        alert_title = "PERINGATAN: TANPA HELM"
        alert_sub = f"{nohelmet_count} pengendara terdeteksi tanpa helm."
    elif helmet_count > 0:
        alert_cls = "safe"
        dot_cls = "light"
        alert_title = "STATUS AMAN: PAKAI HELM"
        alert_sub = f"{helmet_count} pengendara terdeteksi memakai helm."
    else:
        alert_cls = ""
        dot_cls = "muted"
        alert_title = "MENUNGGU DETEKSI"
        alert_sub = (
            "Kamera aktif. Belum ada pengendara terdeteksi pada frame saat ini."
            if is_active
            else "Mulai kamera atau unggah foto untuk melihat hasil deteksi."
        )

    if total > 0:
        compliance_pct = round((helmet_count / total) * 100)
        compliance_text = f"{compliance_pct}%"
        compliance_cls = "warn" if compliance_pct < 100 else ""
    else:
        compliance_text = "—"
        compliance_cls = ""

    latency_text = (
        f"Latensi ~{latency_ms:.0f} ms/frame"
        if latency_ms and latency_ms > 0
        else "Siap memindai"
    )

    items_html = []
    for idx, (label_name, score, *_coords) in enumerate(boxes_data, start=1):
        tag_cls = "nohelmet" if label_name == "nohelmet" else "helmet"
        items_html.append(
            f"""
            <div class="detection-item">
                <div class="det-left">
                    <span class="det-tag {tag_cls}">{label_name}</span>
                    <span class="det-sub">Objek #{idx}</span>
                </div>
                <span class="det-score {tag_cls}">{score:.2f}</span>
            </div>
            """
        )

    if not items_html:
        items_block = '<div class="det-empty">Belum ada objek terdeteksi.</div>'
    else:
        items_block = "".join(items_html)

    return f"""
    <div class="telemetry-alert {alert_cls}">
        <div class="alert-header-row">
            <span class="alert-dot {dot_cls}"></span>
            <span class="alert-title">{alert_title}</span>
        </div>
        <div class="alert-subtext">{alert_sub}</div>
    </div>

    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">OBJEK TERDETEKSI</div>
            <div class="kpi-value">{total}</div>
            <div class="kpi-sub">{helmet_count} helm · {nohelmet_count} nohelmet</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">KEPATUHAN HELM</div>
            <div class="kpi-value {compliance_cls}">{compliance_text}</div>
            <div class="kpi-sub">{latency_text}</div>
        </div>
    </div>

    <div class="detections-card">
        <div class="detections-title">Deteksi Frame Saat Ini</div>
        {items_block}
    </div>
    """


def bgr_to_png_bytes(image_bgr):
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return buffer.getvalue()


# Shared thread-safe telemetry untuk sesi WebRTC saat ini
if "live_telemetry" not in st.session_state:
    st.session_state["live_telemetry"] = {
        "lock": Lock(),
        "boxes": [],
        "latency_ms": 0.0,
        "fps": 0.0,
        "last_ts": 0.0,
        "last_frame_bgr": None,
        "mirror": True,
    }
live_telemetry = st.session_state["live_telemetry"]

# --- SIDEBAR ---
with st.sidebar:
    st.markdown('<div class="sidebar-label">SUMBER GAMBAR</div>', unsafe_allow_html=True)
    mode = st.radio(
        "Sumber gambar",
        ["Webcam Live", "Unggah Foto"],
        horizontal=True,
        label_visibility="collapsed",
    )

    st.markdown('<div class="sidebar-spacer"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-label">OPTIMASI KAMERA</div>', unsafe_allow_html=True)
    adaptive_res = st.toggle(
        "Resolusi Adaptif Kamera",
        value=False,
        help="Aktifkan untuk resolusi ideal 640×480; matikan untuk 480×360 yang lebih ringan di CPU.",
    )
    mirror_preview = st.toggle(
        "Mirror Preview",
        value=True,
        help="Membalik preview kamera secara horizontal seperti cermin.",
    )

    st.markdown(
        """
        <div class="sidebar-status-pill">
            <span class="pulse-dot-red"></span>
            <span>WebRTC · Kamera &amp; Model Siap</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- TOP HEADER BAR ---
logo_umn_b64 = load_image_base64(str(folder / "assets" / "logo-umn.png"))
logo_is_b64 = load_image_base64(str(folder / "assets" / "logo-is-umn.png"))
logos_html = ""
if logo_umn_b64 and logo_is_b64:
    logos_html = f"""
    <div class="logos-pill">
        <img class="logo-umn" src="data:image/png;base64,{logo_umn_b64}" alt="Logo UMN" />
        <div class="logos-divider"></div>
        <img class="logo-is" src="data:image/png;base64,{logo_is_b64}" alt="Logo IS UMN" />
    </div>
    """

st.markdown(
    f"""
    <div class="top-header-bar">
        <div class="header-left">
            <div class="realtime-pill">
                <span class="pulse-dot-red"></span>
                <span>SISTEM PEMANTAUAN REAL-TIME</span>
            </div>
            <h1 class="app-main-title">Helmet Detection for Motorcycle</h1>
        </div>
        {logos_html}
    </div>
    """,
    unsafe_allow_html=True,
)

# --- MAIN 2-COLUMN WORKSPACE ---
col_stage, col_telemetry = st.columns([2.05, 1], gap="large")

if mode == "Webcam Live":
    cam_w, cam_h = (640, 480) if adaptive_res else (480, 360)
    cam_fps = 15 if adaptive_res else 12
    res_label = f"{cam_w}×{cam_h} Adaptif" if adaptive_res else f"{cam_w}×{cam_h} Ringan"
    mirror_label = "Mirror" if mirror_preview else "Normal"

    with col_stage:
        st.markdown(
            f"""
            <div class="stage-card-header">
                <div class="stage-header-left">
                    <span class="live-badge">
                        <span class="pulse-dot-red"></span>
                        LIVE WEBCAM
                    </span>
                    <span class="feed-meta-text">{res_label} · {mirror_label} · {cam_fps} FPS</span>
                </div>
                <span class="model-pill">YOLO26m · imgsz {size}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        ice_servers = [{"urls": ["stun:stun.l.google.com:19302"]}]
        try:
            turn = st.secrets.get("webrtc_turn")
        except FileNotFoundError:
            turn = None
        if turn:
            required = ("urls", "username", "credential")
            if not all(turn.get(key) for key in required):
                st.error("Pengaturan TURN perlu urls, username, dan credential.")
                st.stop()
            ice_servers.append({key: turn[key] for key in required})

        frame_state = {"idx": 0, "boxes": [], "latency_ms": 0.0, "prev_time": 0.0}
        with live_telemetry["lock"]:
            live_telemetry["mirror"] = mirror_preview

        def annotate_frame(frame):
            img = frame.to_ndarray(format="bgr24")
            with live_telemetry["lock"]:
                do_mirror = live_telemetry["mirror"]
            if do_mirror:
                img = img[:, ::-1].copy()

            now = time.perf_counter()
            fps_val = 0.0
            if frame_state["prev_time"] > 0:
                dt = now - frame_state["prev_time"]
                if dt > 0:
                    fps_val = 1.0 / dt
            frame_state["prev_time"] = now

            frame_state["idx"] += 1
            if frame_state["idx"] % SKIP_FRAMES == 1:
                boxes, lat_ms = detect_boxes(img)
                frame_state["boxes"] = boxes
                frame_state["latency_ms"] = lat_ms

            annotated = draw_boxes(img, frame_state["boxes"])

            with live_telemetry["lock"]:
                live_telemetry["boxes"] = list(frame_state["boxes"])
                live_telemetry["latency_ms"] = frame_state["latency_ms"]
                live_telemetry["fps"] = fps_val
                live_telemetry["last_ts"] = time.time()
                live_telemetry["last_frame_bgr"] = annotated

            output = av.VideoFrame.from_ndarray(annotated, format="bgr24")
            if frame.time_base is not None:
                output.pts, output.time_base = frame.pts, frame.time_base
            return output

        webrtc_streamer(
            key=f"helmet-live-{'hd' if adaptive_res else 'lite'}",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration={"iceServers": ice_servers},
            media_stream_constraints={
                "audio": False,
                "video": {
                    "width": {"ideal": cam_w},
                    "height": {"ideal": cam_h},
                    "frameRate": {"ideal": cam_fps, "max": 15},
                },
            },
            video_frame_callback=annotate_frame,
            async_processing=True,
        )

        # HUD live di bawah video
        def _render_hud_bar():
            with live_telemetry["lock"]:
                is_streaming = (time.time() - live_telemetry["last_ts"]) < 2.5
                cur_fps = live_telemetry["fps"] if is_streaming else 0.0
            hud_right_text = (
                f"{cur_fps:.0f} FPS · WebRTC Active"
                if is_streaming
                else "Klik START untuk mengaktifkan kamera"
            )
            st.markdown(
                f"""
                <div class="camera-hud-bar">
                    <span class="hud-left">Preview Kamera Langsung · {res_label}</span>
                    <span class="hud-right">{hud_right_text}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if hasattr(st, "fragment"):
            @st.fragment(run_every=1.0)
            def render_live_hud():
                _render_hud_bar()

            render_live_hud()
        else:
            _render_hud_bar()

        snap_col1, snap_col2 = st.columns([1, 2])
        with snap_col1:
            if st.button("Ambil Snapshot", use_container_width=True):
                with live_telemetry["lock"]:
                    snap_bgr = (
                        live_telemetry["last_frame_bgr"].copy()
                        if live_telemetry["last_frame_bgr"] is not None
                        else None
                    )
                if snap_bgr is not None:
                    st.session_state["snapshot_png"] = bgr_to_png_bytes(snap_bgr)
                else:
                    st.toast("Aktifkan kamera terlebih dahulu sebelum mengambil snapshot.")

        if st.session_state.get("snapshot_png"):
            with snap_col2:
                st.download_button(
                    "Unduh Snapshot (PNG)",
                    data=st.session_state["snapshot_png"],
                    file_name="snapshot_deteksi_helm.png",
                    mime="image/png",
                    use_container_width=True,
                )
            with st.expander("Preview Snapshot Terakhir", expanded=False):
                st.image(st.session_state["snapshot_png"], caption="Snapshot deteksi helm")

    with col_telemetry:
        if hasattr(st, "fragment"):
            @st.fragment(run_every=0.8)
            def render_live_telemetry():
                with live_telemetry["lock"]:
                    active = (time.time() - live_telemetry["last_ts"]) < 2.5
                    boxes_snapshot = list(live_telemetry["boxes"]) if active else []
                    lat_snapshot = live_telemetry["latency_ms"] if active else 0.0
                st.markdown(
                    render_telemetry_html(boxes_snapshot, lat_snapshot, is_active=active),
                    unsafe_allow_html=True,
                )

            render_live_telemetry()
        else:
            with live_telemetry["lock"]:
                active = (time.time() - live_telemetry["last_ts"]) < 2.5
                boxes_snapshot = list(live_telemetry["boxes"]) if active else []
                lat_snapshot = live_telemetry["latency_ms"] if active else 0.0
            st.markdown(
                render_telemetry_html(boxes_snapshot, lat_snapshot, is_active=active),
                unsafe_allow_html=True,
            )

else:
    upload_boxes = []
    upload_latency = 0.0
    annotated_bgr = None

    with col_stage:
        st.markdown(
            f"""
            <div class="stage-card-header">
                <div class="stage-header-left">
                    <span class="live-badge live-badge-neutral">UNGGAH FOTO</span>
                    <span class="feed-meta-text">JPG / JPEG / PNG · Inferensi Tunggal</span>
                </div>
                <span class="model-pill">YOLO26m · imgsz {size}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        image_file = st.file_uploader(
            "Pilih gambar JPG atau PNG",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )
        if image_file is not None:
            try:
                with Image.open(image_file) as original:
                    image = ImageOps.exif_transpose(original).convert("RGB")
            except (OSError, Image.DecompressionBombError):
                st.error("Gambar tidak bisa dibuka. Coba foto JPG atau PNG lain.")
                st.stop()

            with st.spinner("Mendeteksi helm..."):
                upload_boxes, upload_latency = detect_boxes(image)
                image_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                annotated_bgr = draw_boxes(image_bgr, upload_boxes)

            st.image(annotated_bgr, channels="BGR", use_container_width=True)
            st.download_button(
                "Unduh Hasil Deteksi (PNG)",
                data=bgr_to_png_bytes(annotated_bgr),
                file_name="hasil_deteksi_helm.png",
                mime="image/png",
            )
            if not upload_boxes:
                st.info("Belum ada pengendara yang terdeteksi pada foto ini.")
        else:
            st.markdown(
                """
                <div class="camera-hud-bar">
                    <span class="hud-left">Unggah foto pengendara motor (JPG/PNG) untuk dianalisis.</span>
                    <span class="hud-right">Siap</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_telemetry:
        st.markdown(
            render_telemetry_html(
                upload_boxes,
                upload_latency,
                is_active=(image_file is not None),
            ),
            unsafe_allow_html=True,
        )
