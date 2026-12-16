from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MODEL = MODELS / "marking_v1.pt"
WEIGHTS = MODELS / "marking_v2.pt"

HOST = "127.0.0.1"
PORT = 5000
TORCH_THREADS = 4
OPENCV_THREADS = 1

IMAGE_SIZE = 1280
CANDIDATES = 6
CRAFT_CANVAS = 512

DOT_SCALES = (0.7, 0.8)
DOT_MIN_SCORE = {"ural": 0.0}

MIN_MATCH = {"mmk": 0.42, "ural": 0.33}
MIN_SCORE = {"mmk": 0.32, "ural": 0.30}
CTC_MIN_MATCH = {"mmk": 0.44, "ural": 0.34}
HEAT_BONUS = 8
SHEET_CONFIDENCE = 0.65
DIGITS = "0123456789"

MMK_PATTERN = ["1", "9", "0123", DIGITS, "0", "0123", "0", "0", "012"]
HEAT_PATTERN = ["VZ", "23"] + [DIGITS] * 4


DATA = ROOT / "data"
DATASET = ROOT / "dataset"
SPLITS = DATA / "splits"
REPORT = ROOT / "reports" / "quality.csv"
CSV_SEPARATOR = ";"
CNN_THREADS = 5

MMK = "ММК"
URAL = "Уральская Сталь"
SEED = 42
TEST_PERCENT = 30
VALIDATION_PERCENT = 15
BATCH_SIZE = 48
CTC_EPOCHS = 5
DIGIT_EPOCHS = 32
CTC_LR = 0.0008
DIGIT_LR = 0.003
