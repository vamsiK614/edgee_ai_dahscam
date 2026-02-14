import os
from datetime import datetime
import cv2
import time
import sys
import select
from picamera2 import Picamera2

from src.inference.opencv_dnn_detector import OpenCVDNNDetector
from src.utils.labels import load_coco_labels
from src.utils.visualization import draw_detections
from src.utils.config import load_config
from src.utils.logger import log_detection, LOG_FILE


def headless_quit_requested():
    """Check if 'q' was pressed in terminal (non-blocking)."""
    if select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.read(1).lower() == "q"
    return False


def main():
    # -----------------------------
    # Load config
    # -----------------------------
    config_data = load_config()
    model_cfg = config_data["model"]
    allowed_classes = set(model_cfg.get("allowed_classes", []))
    camera_cfg = config_data["camera"]
    runtime_cfg = config_data["runtime"]

    show_window = runtime_cfg.get("show_window", True)
    infer_every_n = runtime_cfg.get("infer_every_n_frames", 1)
    save_detection_images = runtime_cfg.get("save_detection_images", False)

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
    # Load model and labels
    # -----------------------------
    detector = OpenCVDNNDetector(
        input_size=model_cfg["input_size"],
        conf_threshold=model_cfg["confidence_threshold"],
        nms_threshold=model_cfg["nms_threshold"],
    )

    class_names = load_coco_labels()

    print("? Camera + model + labels initialized")
    print("Press 'q' to quit")

    # -----------------------------
    # Write log header (ONCE)
    # -----------------------------
    with open(LOG_FILE, "a") as f:
        f.write("# Edge AI Dashcam Detection Log\n")
        f.write("# Model: yolov5n.onnx\n")
        f.write(f"# Started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    image_save_dir = None
    if save_detection_images and not show_window:
        session_name = os.path.splitext(os.path.basename(LOG_FILE))[0]
        image_save_dir = os.path.join("runs",session_name)
        os.makedirs(image_save_dir,exist_ok=True)
    # -----------------------------
    # Runtime counters
    # -----------------------------
    frame_count = 0
    last_boxes, last_confs, last_ids = [], [], []
    filtered_boxes, filtered_confs, filtered_ids = [], [], []

    infer_count = 0
    infer_start_time = time.time()
    inference_fps = 0.0

    try:
        while True:
            frame = picam2.capture_array()
            #frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            frame_count += 1

            # -----------------------------
            # Inference + filtering + logging
            # -----------------------------
            if frame_count % infer_every_n == 0:
                last_boxes, last_confs, last_ids = detector.infer(frame)

                # FILTER ONCE (policy layer)
                filtered_boxes = []
                filtered_confs = []
                filtered_ids = []

                for box, conf, cls_id in zip(last_boxes, last_confs, last_ids):
                    label = class_names[cls_id]

                    if label not in allowed_classes:
                        continue

                    filtered_boxes.append(box)
                    filtered_confs.append(conf)
                    filtered_ids.append(cls_id)

                # LOG FILTERED DETECTIONS
                for conf, cls_id in zip(filtered_confs, filtered_ids):
                    label = class_names[cls_id]
                    log_detection(label, conf, frame_count)
                if save_detection_images and not show_window and filtered_boxes:
                    timestamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    image_path=os.path.join(image_save_dir, f"{timestamp}.jpg")
                    annotated=draw_detections(frame.copy(),filtered_boxes,filtered_confs,filtered_ids,class_names)
                    cv2.imwrite(image_path, annotated)
  
                infer_count += 1
                elapsed = time.time() - infer_start_time
                if elapsed >= 1.0:
                    inference_fps = infer_count / elapsed
                    infer_count = 0
                    infer_start_time = time.time()

                    if not show_window:
                        print(f"Inference FPS: {inference_fps:.2f}")

            # -----------------------------
            # Visualization (filtered only)
            # -----------------------------
            frame = draw_detections(
                frame,
                filtered_boxes,
                filtered_confs,
                filtered_ids,
                class_names,
            )

            if show_window:
                cv2.putText(
                    frame,
                    f"Inference FPS: {inference_fps:.2f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Edge AI Dashcam", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                if headless_quit_requested():
                    print("Quit requested")
                    break

    finally:
        picam2.stop()
        cv2.destroyAllWindows()
        print("? Clean exit")


if __name__ == "__main__":
    main()