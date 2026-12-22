"""Xuat YOLOE-26 voi danh sach vat can duong pho.  pip install -U ultralytics onnx
Chay tu thu muc goc du an:  python tools/export_street_model.py [s|m]
"""
import shutil
import sys

import onnx
from onnx import helper, numpy_helper
import numpy as np
from ultralytics import YOLOE

NAMES = ["person", "motorcycle", "car", "bus", "truck", "bicycle", "stairs", "curb",
         "pothole", "open manhole", "pole", "tree", "traffic cone", "barrier", "fence",
         "chair", "table", "trash can", "street vendor cart", "dog", "door"]

size = sys.argv[1] if len(sys.argv) > 1 else "s"
model = YOLOE(f"yoloe-26{size}-seg.pt")
model.set_classes(NAMES)
m = onnx.load(model.export(format="onnx", imgsz=640))
g = m.graph

# Ban "seg" co them he so mask sau cac class; app C++ chi can 4 + so class nen cat bo
raw = g.output[0].name
for name, value in (("s", 0), ("e", 4 + len(NAMES)), ("a", 1)):
    g.initializer.append(numpy_helper.from_array(np.array([value], np.int64), "cut_" + name))
g.node.append(helper.make_node("Slice", [raw, "cut_s", "cut_e", "cut_a"], ["boxes"]))
anchors = g.output[0].type.tensor_type.shape.dim[2].dim_value
del g.output[:]
g.output.append(helper.make_tensor_value_info(
    "boxes", onnx.TensorProto.FLOAT, [1, 4 + len(NAMES), anchors]))
onnx.checker.check_model(m)
onnx.save(m, "models/street.onnx")
with open("models/street.names", "w", encoding="utf-8") as f:
    f.write("\n".join(NAMES) + "\n")
print("Xong: models/street.onnx")
