from ultralytics import YOLO

MODEL_PATH = "runs/traffic_sign/yolo11n_traffic_sign/weights/best.pt"
DATA_YAML = "Traffic-Sign-Detection-8/data.yaml"

model = YOLO(MODEL_PATH)
metrics = model.val(data=DATA_YAML, split="test", imgsz=640)

print(f"mAP50:     {metrics.box.map50:.4f}")
print(f"mAP50-95:  {metrics.box.map:.4f}")
print(f"Precision: {metrics.box.mp:.4f}")
print(f"Recall:    {metrics.box.mr:.4f}")
