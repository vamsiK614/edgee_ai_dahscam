from pathlib import Path
import yaml


# Resolve project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Path to COCO labels file
COCO_YAML_PATH = PROJECT_ROOT / "models" / "yolov5" / "coco.yaml"


def load_coco_labels():
    """
    Load COCO class labels from YOLO coco.yaml.

    Returns:
        list[str]: List of class names indexed by class_id
    """

    if not COCO_YAML_PATH.exists():
        raise FileNotFoundError(f"? COCO labels file not found: {COCO_YAML_PATH}")

    with open(COCO_YAML_PATH, "r") as f:
        data = yaml.safe_load(f)

    names = data.get("names")

    if isinstance(names, dict):
        # Convert {id: name} dict to ordered list
        class_names = [names[i] for i in range(len(names))]
    elif isinstance(names, list):
        class_names = names
    else:
        raise ValueError("? Unsupported COCO labels format")

    return class_names
