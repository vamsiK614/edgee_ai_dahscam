import cv2
import numpy as np
from pathlib import Path
from src.utils.preprocessing import letterbox

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "yolov5" / "yolov5n.onnx"
ALLOWED_CLASS_NAMES = {
    "person",
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
}

class OpenCVDNNDetector:
    def __init__(self, input_size=640, conf_threshold=0.5, nms_threshold=0.45):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

        print(f"?? Loading YOLOv5 ONNX via OpenCV DNN:\n   {MODEL_PATH}")

        self.net = cv2.dnn.readNetFromONNX(str(MODEL_PATH))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        print("? OpenCV DNN network initialized")

    def infer(self, frame):
        orig_h, orig_w = frame.shape[:2]

        # -------------------------------------------------
        # 1. LETTERBOX (matches YOUR implementation)
        # -------------------------------------------------
        img, scale, left, top = letterbox(
            frame,
            new_shape=self.input_size
        )

        # -------------------------------------------------
        # 2. Create blob
        # -------------------------------------------------
        blob = cv2.dnn.blobFromImage(
            img,
            scalefactor=1 / 255.0,
            size=(self.input_size, self.input_size),
            swapRB=True,
            crop=False,
        )

        self.net.setInput(blob)

        # -------------------------------------------------
        # 3. Forward pass
        # -------------------------------------------------
        outputs = self.net.forward()
        outputs = outputs.reshape(-1, outputs.shape[-1])

        boxes = []
        confidences = []
        class_ids = []

        # -------------------------------------------------
        # 4. Decode YOLOv5 outputs
        # -------------------------------------------------
        for det in outputs:
            class_scores = det[5:]
            class_id = int(np.argmax(class_scores))
            confidence = float(class_scores[class_id])

            if confidence < self.conf_threshold:
                continue

            # YOLO outputs are normalized to input_size
            cx, cy, bw, bh = det[:4]

            # Convert center -> top-left (input space)
            x = cx - bw / 2
            y = cy - bh / 2

            # Undo letterbox
            x = (x - left) / scale
            y = (y - top) / scale
            bw /= scale
            bh /= scale

            # Clip to image bounds
            x = max(0, min(orig_w - 1, x))
            y = max(0, min(orig_h - 1, y))
            bw = max(0, min(orig_w - x, bw))
            bh = max(0, min(orig_h - y, bh))

            boxes.append([int(x), int(y), int(bw), int(bh)])
            confidences.append(confidence)
            class_ids.append(class_id)

        # -------------------------------------------------
        # 5. Non-Maximum Suppression
        # -------------------------------------------------
        indices = cv2.dnn.NMSBoxes(
            boxes,
            confidences,
            self.conf_threshold,
            self.nms_threshold,
        )

        final_boxes, final_confs, final_ids = [], [], []
        for i in indices:
            i = int(i)
            final_boxes.append(boxes[i])
            final_confs.append(confidences[i])
            final_ids.append(class_ids[i])

        return final_boxes, final_confs, final_ids
