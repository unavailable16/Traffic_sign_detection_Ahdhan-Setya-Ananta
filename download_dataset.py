from getpass import getpass
from roboflow import Roboflow

# Public Roboflow Universe dataset; download requires a free Roboflow API key.
api_key = getpass("Roboflow API Key: ").strip()
if not api_key:
    raise ValueError("API key tidak boleh kosong.")

rf = Roboflow(api_key=api_key)
project = rf.workspace("university-km5u7").project("traffic-sign-detection-yolov8-awuus")
version = project.version(8)
dataset = version.download("yolov8")

print("Dataset tersimpan di:", dataset.location)
print("Gunakan file data.yaml dari folder tersebut untuk training.")
