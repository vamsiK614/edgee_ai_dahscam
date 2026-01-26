import cv2
import time
from picamera2 import Picamera2

from src.inference.opencv_dnn_detector import OpenCVDNNDetector
from src.utils.labels import load_coco_labels
from src.utils.visualization import draw_detections
from src.utils.config import load_config


def main():
    # -----------------------------
    # Load config
    # -----------------------------
    config_data = load_config()
    model_cfg = config_data["model"]
    camera_cfg = config_data["camera"]

    # -----------------------------
    # Initialize camera
    # -----------------------------
    picam2 = Picamera2()
    cam_config = picam2.create_preview_configuration(
        main={
            "format": "RGB888",
            "size": (camera_cfg["width"], camera_cfg["height"]),
        }
    )
    picam2.configure(cam_config)
    picam2.start()

    # -----------------------------
    # Load model and labels (ONCE)
    # -----------------------------
    detector = OpenCVDNNDetector(
        input_size=model_cfg["input_size"],
        conf_threshold=model_cfg["confidence_threshold"],
        nms_threshold=model_cfg["nms_threshold"],
    )

    class_names = load_coco_labels()

    print("? Camera + model + labels initialized")
    print("Press 'q' to quit")

    prev_time = time.time()

    try:
        while True:
            # -----------------------------
            # Capture frame
            # -----------------------------
            frame = picam2.capture_array()
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            # -----------------------------
            # Inference (OpenCV DNN)
            # -----------------------------
            boxes, confidences, class_ids = detector.infer(frame)

            # -----------------------------
            # Draw detections
            # -----------------------------
            frame = draw_detections(
                frame,
                boxes,
                confidences,
                class_ids,
                class_names,
            )

            # -----------------------------
            # FPS calculation
            # -----------------------------
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time)
            prev_time = curr_time

            cv2.putText(
                frame,
                f"FPS: {fps:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

            # -----------------------------
            # Display
            # -----------------------------
            cv2.imshow("Edge AI Dashcam", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        picam2.stop()
        cv2.destroyAllWindows()
        print("?? Clean exit")


if __name__ == "__main__":
    main()
