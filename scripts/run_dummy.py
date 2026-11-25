import random

from src.config import SEED, TOP_K
from src.data import load_catalog, load_split, load_test
from src.runs import finish
from src.utils import set_seed

if __name__ == "__main__":
    set_seed()
    catalog_ids = [it["item_id"] for it in load_catalog()]
    _, val = load_split()
    test = load_test()

    rng = random.Random(SEED)
    val_run = {x["query_id"]: rng.sample(catalog_ids, TOP_K) for x in val}
    test_run = {x["query_id"]: rng.sample(catalog_ids, TOP_K) for x in test}
    finish("dummy", val_run, test_run, val, test, set(catalog_ids))
