from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"

DATASET_PATH = SRC_DIR / "dataset" / "dataset_clean.csv"

MODEL_DIR = SRC_DIR / "models"
OUTPUT_DIR = SRC_DIR / "outputs" / "v2"
PLOT_DIR = OUTPUT_DIR / "plots"

MODEL_PATH = MODEL_DIR / "random_forest_laptop_v2.joblib"
SPLIT_PATH = OUTPUT_DIR / "data_split.csv"
METADATA_PATH = OUTPUT_DIR / "model_metadata.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
N_ITER_SEARCH = 25

FEATURES = [
    "brand",
    "cpu_tier",
    "cpu_gen",
    "ram_gb",
    "storage_type",
    "storage_gb",
    "gpu_tier",
]

TARGET = "price"
ID_COLUMN = "ad_id"

CATEGORICAL_FEATURES = [
    "brand",
    "cpu_tier",
    "storage_type",
    "gpu_tier",
]

NUMERICAL_FEATURES = [
    "cpu_gen",
    "ram_gb",
    "storage_gb",
]

CPU_GEN_MISSING_VALUE = -1
