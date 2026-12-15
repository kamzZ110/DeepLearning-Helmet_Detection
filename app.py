import hashlib
import json
import threading
import time
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from streamlit_webrtc import WebRtcMode, webrtc_streamer
from ultralytics import YOLO

# shortcut: threshold helmet masih uji webcam, kalibrasi ulang setelah tersedia foto berlabel.
HELMET_CONFIDENCE = 0.75
NOHELMET_CONFIDENCE = 0.35
MAX_BOXES_DRAW = 5

# Warna format BGR: hijau untuk helmet, merah untuk nohelmet
CLASS_COLORS = {
    "helmet": (0, 200, 0),
    "nohelmet": (0, 0, 255),
}


@st.cache_resource
def load_model(path, modified_ns, expected_hash):
    with open(path, "rb") as checkpoint:
        actual_hash = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    if actual_hash != expected_hash:
        raise ValueError("best.pt dan config.json berasal dari paket yang berbeda.")
    return YOLO(path), threading.Lock()


st.set_page_config(page_title="Deteksi Helm", page_icon="🏍️")
st.title("Deteksi Helm")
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

st.caption(
    f"YOLO26m · {size} px · helmet ≥ {HELMET_CONFIDENCE:.2f} · "
    f"nohelmet ≥ {NOHELMET_CONFIDENCE:.2f}"
)


def detect_boxes(image):
    with prediction_lock:
        result = model.predict(
            image, conf=NOHELMET_CONFIDENCE, imgsz=size, verbose=False, **options
        )[0]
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
    return boxes_data


def draw_boxes(image_bgr, boxes_data):
    if not boxes_data:
        return image_bgr
    annotated = image_bgr.copy()
    for label_name, score, x1, y1, x2, y2 in boxes_data:
        color = CLASS_COLORS.get(label_name, (255, 255, 255))
        label_text = f"{label_name} {score:.2f}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        text_y1 = max(y1 - th - 6, 0)
        cv2.rectangle(annotated, (x1, text_y1), (x1 + tw + 6, text_y1 + th + 6), color, -1)
        cv2.putText(
            annotated,
            label_text,
            (x1 + 3, text_y1 + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return annotated


class AsyncDetector:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_boxes = []
        self.running = True
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()

    def _loop(self):
        while self.running:
            frame_to_process = None
            with self.lock:
                if self.latest_frame is not None:
                    frame_to_process = self.latest_frame
                    self.latest_frame = None

            if frame_to_process is not None:
                boxes = detect_boxes(frame_to_process)
                with self.lock:
                    self.latest_boxes = boxes
            else:
                time.sleep(0.01)

    def submit_and_get_boxes(self, frame_bgr):
        with self.lock:
            self.latest_frame = frame_bgr
            return list(self.latest_boxes)


mode = st.radio("Sumber gambar", ["Webcam live", "Unggah foto"], horizontal=True)
if mode == "Webcam live":
    st.write("Klik **Start** dan izinkan akses kamera.")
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

    detector = AsyncDetector()

    def annotate_frame(frame):
        mirrored = frame.to_ndarray(format="bgr24")[:, ::-1].copy()
        boxes = detector.submit_and_get_boxes(mirrored)
        annotated = draw_boxes(mirrored, boxes)
        output = av.VideoFrame.from_ndarray(annotated, format="bgr24")
        if frame.time_base is not None:
            output.pts, output.time_base = frame.pts, frame.time_base
        return output

    webrtc_streamer(
        key="helmet-live",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={"iceServers": ice_servers},
        media_stream_constraints={
            "audio": False,
            "video": {
                "width": {"ideal": 640},
                "height": {"ideal": 480},
                "frameRate": {"ideal": 20, "max": 30},
            },
        },
        video_frame_callback=annotate_frame,
        async_processing=True,
    )
else:
    image_file = st.file_uploader("Pilih gambar JPG atau PNG", type=["jpg", "jpeg", "png"])
    if image_file is None:
        st.stop()
    try:
        with Image.open(image_file) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
    except (OSError, Image.DecompressionBombError):
        st.error("Gambar tidak bisa dibuka. Coba foto JPG atau PNG lain.")
        st.stop()

    with st.spinner("Mendeteksi helm..."):
        boxes_data = detect_boxes(image)
        image_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        annotated_bgr = draw_boxes(image_bgr, boxes_data)
    st.image(annotated_bgr, channels="BGR", caption="Hasil deteksi")
    if not boxes_data:
        st.info("Belum ada deteksi yang melewati threshold kelasnya.")
