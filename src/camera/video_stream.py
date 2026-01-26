from picamera2 import Picamera2
import cv2


def main():
    picam2 = Picamera2()

    config = picam2.create_preview_configuration(
        main={"format": "RGB888", "size": (640, 480)}
    )

    picam2.configure(config)
    picam2.start()

    print("? Pi Camera started")
    print("Press 'q' to quit")

    try:
        while True:
            frame = picam2.capture_array()

            # Convert RGB ? BGR for OpenCV
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            cv2.imshow("Pi Camera (libcamera)", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        picam2.stop()
        cv2.destroyAllWindows()
        print("?? Camera stopped cleanly")


if __name__ == "__main__":
    main()
