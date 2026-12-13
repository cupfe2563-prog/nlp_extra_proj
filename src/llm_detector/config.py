import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_config(name: str) -> dict:
    return json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))


DATA_CONFIG = load_config("data.json")
TRAINING_CONFIG = load_config("training.json")
ROBUSTNESS_CONFIG = load_config("robustness.json")
CC_CONFIG = load_config("cc.json")
METHODS = ["tfidf", "features", "embeddings", "hybrid", "llm_judge"]
OFFLINE_METHODS = METHODS[:-1]
ROBUSTNESS_DATA = ROOT / "data/robustness"
ROBUSTNESS_REPORTS = ROOT / "reports/robustness"
CC_DATA = ROOT / "data/cc"
CC_REPORTS = ROOT / "reports/prevalence"
