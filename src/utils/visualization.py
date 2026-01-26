import cv2
import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def postprocess_yolov5(
    output,
    frame,
    class_names,
    conf_threshold=0.5,
    nms_threshold=0.45,
):
    h, w, _ = frame.shape
    detections = output[0]  # (25200, 85)

    boxes = []
    confidences = []
    class_ids = []

    for det in detections:
        objectness = sigmoid(det[4])
        if objectness < conf_threshold:
            continue

        class_scores = sigmoid(det[5:])
        class_id = np.argmax(class_scores)
        class_conf = class_scores[class_id]

        confidence = objectness * class_conf
        if confidence < conf_threshold:
            continue

        cx = sigmoid(det[0])
        cy = sigmoid(det[1])
        bw = sigmoid(det[2])
        bh = sigmoid(det[3])

        x = int((cx - bw / 2) * w)
        y = int((cy - bh / 2) * h)
        bw = int(bw * w)
        bh = int(bh * h)

        boxes.append([x, y, bw, bh])
        confidences.append(float(confidence))
        class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(
        boxes,
        confidences,
        conf_threshold,
        nms_threshold,
    )

    for i in indices:
        i = int(i)
        x, y, bw, bh = boxes[i]
        label = f"{class_names[class_ids[i]]}: {confidences[i]:.2f}"

        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        cv2.putText(
            frame,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

    return frame
