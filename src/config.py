from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SPLIT_PATH = ROOT / "splits" / "val_query_ids.json"
RUN_DIR = ROOT / "outputs" / "runs"
SUBMISSION_DIR = ROOT / "outputs" / "submissions"
MODEL_DIR = ROOT / "models"
RESULTS_PATH = ROOT / "results" / "val_results.csv"

SEED = 42
VAL_SIZE = 2000
TOP_K = 10
RUN_DEPTH = 200
