from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "runs"
RUNS_DIR.mkdir(exist_ok=True)

LOG_FILE = RUNS_DIR / f"detections_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"


def log_detection(label, confidence, frame_id=None):
    """
    Append a detection event to the session log file.
    """
    timestamp = datetime.now().isoformat(timespec="seconds")

    line = f"{timestamp}, {label}, {confidence:.2f}"
    if frame_id is not None:
        line += f", frame={frame_id}"
    line += "\n"

    with open(LOG_FILE, "a") as f:
        f.write(line)
