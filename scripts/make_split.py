from src.config import SPLIT_PATH
from src.data import load_split, make_split

if __name__ == "__main__":
    make_split()
    train, val = load_split()
    print(f"train={len(train)} val={len(val)} -> {SPLIT_PATH}")
