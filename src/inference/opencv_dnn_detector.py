import cv2
import numpy as np
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "yolov5" / "yolov5n.onnx"


class OpenCVDNNDetector:
    def __init__(self, input_size=640, conf_threshold=0.5, nms_threshold=0.45):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

        print(f"?? Loading YOLOv5 ONNX via OpenCV DNN:\n   {MODEL_PATH}")

        self.net = cv2.dnn.readNetFromONNX(str(MODEL_PATH))

        # Force CPU (NEON optimized)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        print("? OpenCV DNN network initialized")

    def infer(self, frame):
        """
        Run YOLOv5 inference + decoding + NMS using OpenCV DNN.

        Args:
            frame (np.ndarray): BGR OpenCV frame

        Returns:
            boxes, confidences, class_ids
        """

        h, w = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(
            frame,
            scalefactor=1 / 255.0,
            size=(self.input_size, self.input_size),
            swapRB=True,
            crop=False,
        )

        self.net.setInput(blob)
        outputs = self.net.forward()[0]  # shape: (25200, 85)

        boxes = []
        confidences = []
        class_ids = []

        for det in outputs:
            scores = det[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id] * det[4]

            if confidence < self.conf_threshold:
                continue

            cx, cy, bw, bh = det[0:4]

            # YOLOv5 outputs are relative to input_size
            scale_x = w / self.input_size
            scale_y = h / self.input_size

            x = int((cx - bw / 2) * self.input_size * scale_x)
            y = int((cy - bh / 2) * self.input_size * scale_y)
            bw = int(bw * self.input_size * scale_x)
            bh = int(bh * self.input_size * scale_y)


            boxes.append([x, y, bw, bh])
            confidences.append(float(confidence))
            class_ids.append(class_id)

        indices = cv2.dnn.NMSBoxes(
            boxes, confidences, self.conf_threshold, self.nms_threshold
        )

        final_boxes = []
        final_confidences = []
        final_class_ids = []

        for i in indices:
            i = int(i)
            final_boxes.append(boxes[i])
            final_confidences.append(confidences[i])
            final_class_ids.append(class_ids[i])

        return final_boxes, final_confidences, final_class_ids
