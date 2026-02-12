import cv2
import os
from src.inference.opencv_dnn_detector import OpenCVDNNDetector
from src.utils.labels import load_coco_labels
from src.utils.config import load_config
from src.utils.visualization import draw_detections

# Load config
config_data = load_config()
model_cfg = config_data["model"]
allowed_classes = set(model_cfg.get("allowed_classes", []))

# Load model
detector = OpenCVDNNDetector(
    input_size=model_cfg["input_size"],
    conf_threshold=model_cfg["confidence_threshold"],
    nms_threshold=model_cfg["nms_threshold"],
)

class_names = load_coco_labels()

image_folder = "/home/cvkpi/Desktop/testimages"

for filename in os.listdir(image_folder):
    if not filename.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    path = os.path.join(image_folder, filename)
    print(f"\nTesting {filename}")

    frame = cv2.imread(path)

    boxes, confs, ids = detector.infer(frame)

    # Apply allowed class filtering
    filtered_boxes = []
    filtered_confs = []
    filtered_ids = []

    for box, conf, cls_id in zip(boxes, confs, ids):
        label = class_names[cls_id]
        if label not in allowed_classes:
            continue

        filtered_boxes.append(box)
        filtered_confs.append(conf)
        filtered_ids.append(cls_id)

        print(f"Detected: {label} | Confidence: {conf:.3f}")

    frame = draw_detections(
        frame,
        filtered_boxes,
        filtered_confs,
        filtered_ids,
        class_names,
    )

    cv2.imshow("Test", frame)
    cv2.waitKey(0)

cv2.destroyAllWindows()
