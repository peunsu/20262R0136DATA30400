import json

from sklearn.model_selection import train_test_split

from .config import DATA_DIR, ROOT, RUN_DIR, SEED, SPLIT_PATH, VAL_SIZE
from .utils import load_json, save_json

PRODUCT_FIELDS = ("title", "store", "features", "description")


def load_catalog():
    return load_json(DATA_DIR / "catalog.json")


def load_train_gold():
    return load_json(DATA_DIR / "train_gold.json")


def load_test():
    return load_json(DATA_DIR / "test_queries.json")


def product_text(item):
    return "\n".join(item[f] for f in PRODUCT_FIELDS if item[f])


def review_texts(instance):
    return [r["text"] for r in instance["reviews"]]


def make_split():
    gold = load_train_gold()
    query_ids = [x["query_id"] for x in gold]
    categories = [x["category_path"] for x in gold]
    _, val_ids = train_test_split(
        query_ids, test_size=VAL_SIZE, random_state=SEED, stratify=categories
    )
    save_json(sorted(val_ids), SPLIT_PATH)


def load_split():
    gold = load_train_gold()
    val_ids = set(load_json(SPLIT_PATH))
    train = [x for x in gold if x["query_id"] not in val_ids]
    val = [x for x in gold if x["query_id"] in val_ids]
    return train, val


def load_pseudo(name):
    labels = load_json(RUN_DIR.parent / "pseudo" / f"{name}.json")
    extra = [{**x, "item_id": labels[x["query_id"]]["item_id"]} for x in load_test() if x["query_id"] in labels]
    return extra, {q: v["negatives"] for q, v in labels.items()}


def load_synth(name):
    with open(ROOT / "llm" / f"{name}.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return [{"query_id": f"SY{x['item_id']}", "item_id": x["item_id"], "reviews": [{"text": t} for t in x["reviews"]]}
            for x in rows]
