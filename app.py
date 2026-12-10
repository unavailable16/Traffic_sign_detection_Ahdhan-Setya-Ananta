import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
import tempfile
import cv2

st.set_page_config(page_title="Traffic Sign Detection", page_icon="🚦", layout="wide")
st.title("🚦 Traffic Sign Detection menggunakan YOLO")
st.write("Unggah gambar jalan/rambu untuk mendeteksi rambu lalu lintas.")

MODEL_PATH = Path("runs/traffic_sign/yolo11n_traffic_sign/weights/best.pt")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return YOLO(str(MODEL_PATH))

model = load_model()
if model is None:
    st.error("Model belum tersedia. Jalankan download_dataset.py dan train.py terlebih dahulu.")
    st.stop()

uploaded = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png", "bmp"])
conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        image.save(tmp.name)
        temp_path = tmp.name

    result = model.predict(source=temp_path, conf=conf, imgsz=640)[0]
    annotated = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)

    left, right = st.columns(2)
    left.subheader("Gambar input")
    left.image(image, use_container_width=True)
    right.subheader("Hasil deteksi")
    right.image(annotated, use_container_width=True)

    rows = []
    for box in result.boxes:
        class_id = int(box.cls.item())
        rows.append({
            "Nama rambu": model.names[class_id],
            "Confidence": f"{float(box.conf.item()) * 100:.2f}%"
        })
    st.subheader("Detail deteksi")
    if rows:
        st.dataframe(rows, use_container_width=True)
    else:
        st.info("Tidak ada rambu terdeteksi pada ambang confidence tersebut.")
