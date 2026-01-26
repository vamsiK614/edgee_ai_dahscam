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
