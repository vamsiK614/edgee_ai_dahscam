import onnxruntime as ort
import numpy as np
from pathlib import Path


# Resolve project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# YOLOv5n ONNX model path
MODEL_PATH = PROJECT_ROOT / "models" / "yolov5" / "yolov5n.onnx"


class ONNXDetector:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"? Model not found: {MODEL_PATH}")

        print(f"?? Loading ONNX model from:\n   {MODEL_PATH}")

        self.session = ort.InferenceSession(
            str(MODEL_PATH),
            providers=["CPUExecutionProvider"]
        )

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        print("? ONNX Runtime session created")
        print(f"?? Input name : {self.input_name}")
        print(f"?? Output name: {self.output_name}")

    def infer(self, input_tensor: np.ndarray):
        """
        Run raw ONNX inference.

        Args:
            input_tensor (np.ndarray): (1, 3, 640, 640), float32

        Returns:
            np.ndarray: Raw YOLO output tensor
        """

        # Cast to float16 if model expects float16
        if input_tensor.dtype != np.float16:
            input_tensor = input_tensor.astype(np.float16)

        outputs = self.session.run(
            [self.output_name],
            {self.input_name: input_tensor}
        )

        return outputs[0]

