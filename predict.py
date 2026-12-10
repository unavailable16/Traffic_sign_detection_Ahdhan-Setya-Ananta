from ultralytics import YOLO

MODEL_PATH = "runs/traffic_sign/yolo11n_traffic_sign/weights/best.pt"
IMAGE_PATH = "contoh_rambu.jpg"  # Ganti dengan gambar milikmu.

model = YOLO(MODEL_PATH)
results = model.predict(
    source=IMAGE_PATH,
    conf=0.25,
    imgsz=640,
    save=True,
    project="runs/predict",
    name="traffic_sign_result"
)

for result in results:
    for box in result.boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())
        print(f"{model.names[class_id]}: {confidence:.1%}")

print("Hasil gambar ada di runs/predict/traffic_sign_result/")
