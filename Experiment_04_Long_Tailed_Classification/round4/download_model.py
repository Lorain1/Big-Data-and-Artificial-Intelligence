import requests, hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
url="https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mobilenet/model/mobilenetv2-7.onnx"
p=R/"mobilenetv2-7.onnx"
if not p.exists():
    response=requests.get(url,timeout=90); response.raise_for_status(); p.write_bytes(response.content)
# Official repository LFS pointer, verified 2026-11-17 via raw.githubusercontent.com/onnx/models.
assert hashlib.sha256(p.read_bytes()).hexdigest()=="c1c513582d56afceff8516c73804e484c81c6a830712ab6d682253f4a3cd042f"
assert p.stat().st_size==14246826
print("Official LFS checksum verified")
