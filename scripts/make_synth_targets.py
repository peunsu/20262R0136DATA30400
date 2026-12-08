import random

from src.config import SEED
from src.data import load_catalog, load_split
from src.llm import LLM_DIR
from src.utils import save_json

if __name__ == "__main__":
    train, val = load_split()
    seen = {x["item_id"] for x in train} | {x["item_id"] for x in val}
    val_items = [x["item_id"] for x in val]
    unseen = sorted(it["item_id"] for it in load_catalog() if it["item_id"] not in seen)
    random.Random(SEED).shuffle(val_items)
    random.Random(SEED).shuffle(unseen)
    save_json({"val": val_items, "unseen": unseen}, LLM_DIR / "targets.json")
    print(f"targets: val {len(val_items)}, unseen {len(unseen)}")
