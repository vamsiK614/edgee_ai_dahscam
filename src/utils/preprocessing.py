import cv2
import numpy as np


def preprocess_yolov5(frame, input_size=640):
    """
    Preprocess an OpenCV BGR frame for YOLOv5 ONNX inference.

    Args:
        frame (np.ndarray): BGR image from OpenCV (H, W, 3)
        input_size (int): Model input size (default: 640)

    Returns:
        np.ndarray: Preprocessed tensor (1, 3, input_size, input_size), float32
    """

    # 1. Resize
    resized = cv2.resize(frame, (input_size, input_size))

    # 2. BGR ? RGB
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    # 3. Normalize to [0, 1]
    normalized = rgb.astype(np.float32) / 255.0

    # 4. HWC ? CHW
    chw = np.transpose(normalized, (2, 0, 1))

    # 5. Add batch dimension (NCHW)
    tensor = np.expand_dims(chw, axis=0)

    return tensor

def letterbox(img, new_shape=640, color=(114, 114, 114)):
    h, w = img.shape[:2]
    scale = min(new_shape / h, new_shape / w)

    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

    top = (new_shape - nh) // 2
    bottom = new_shape - nh - top
    left = (new_shape - nw) // 2
    right = new_shape - nw - left

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=color
    )

    return padded, scale, left, top