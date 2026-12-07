from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
SAMPLES_DIR = ASSETS_DIR / "samples"
METRICS_PATH = ASSETS_DIR / "metrics.json"

ML_PARAMS_PATH = MODELS_DIR / "lr_params.npz"
CNN_MODEL_PATH = MODELS_DIR / "traffic_sign_simple_cnn.keras"

# Must match the notebook's CNN_IMAGE_SIZE
CNN_IMAGE_SIZE = (128, 128)

# Labels 0-9 match the notebook's compact labels (sorted original GTSRB ClassIds)
CLASSES = [
    {"label": 0, "class_id": 1, "name": "Speed limit 30", "category": "Prohibitory",
     "description": "Circular sign with a red border. Vehicles must not exceed 30 km/h."},
    {"label": 1, "class_id": 12, "name": "Priority road", "category": "Priority",
     "description": "Diamond-shaped sign. You are on a road that has priority at junctions."},
    {"label": 2, "class_id": 13, "name": "Yield", "category": "Priority",
     "description": "Inverted triangle. Give way to traffic on the main road."},
    {"label": 3, "class_id": 14, "name": "Stop", "category": "Regulatory",
     "description": "Red octagon. Come to a complete stop before the line."},
    {"label": 4, "class_id": 17, "name": "No entry", "category": "Prohibitory",
     "description": "Red circle with a white horizontal bar. Vehicles may not enter this road."},
    {"label": 5, "class_id": 25, "name": "Road work", "category": "Warning",
     "description": "Triangular warning sign. Road works ahead, so expect workers and changes to the road."},
    {"label": 6, "class_id": 26, "name": "Traffic signals", "category": "Warning",
     "description": "Triangular warning sign. Traffic lights are ahead."},
    {"label": 7, "class_id": 28, "name": "Children crossing", "category": "Warning",
     "description": "Triangular warning sign. Children may be crossing the road ahead."},
    {"label": 8, "class_id": 33, "name": "Turn right ahead", "category": "Mandatory",
     "description": "Blue circle. Vehicles must turn right."},
    {"label": 9, "class_id": 34, "name": "Turn left ahead", "category": "Mandatory",
     "description": "Blue circle. Vehicles must turn left."},
]

CLASS_NAMES = [c["name"] for c in CLASSES]
CATEGORIES = list(dict.fromkeys(c["category"] for c in CLASSES))
