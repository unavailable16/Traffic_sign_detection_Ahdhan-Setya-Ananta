from ultralytics import YOLO
import torch

# Ganti dengan path data.yaml yang dicetak oleh download_dataset.py.
DATA_YAML = "Traffic-Sign-Detection-8/data.yaml"

# Transfer learning: mulai dari bobot YOLO11n pretrained COCO.
model = YOLO("yolo11n.pt")

model.train(
    data=DATA_YAML,
    epochs=50,
    imgsz=640,
    batch=8,       # Turunkan ke 4 jika GPU kehabisan memori.
    patience=15,
    workers=2,
    device=0 if torch.cuda.is_available() else "cpu",
    project="runs/traffic_sign",
    name="yolo11n_traffic_sign",
    plots=True,
    save=True
)

print("Model terbaik: runs/traffic_sign/yolo11n_traffic_sign/weights/best.pt")
