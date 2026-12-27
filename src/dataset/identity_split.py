
from pathlib import Path
import json
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
SPLIT_FILE = ROOT / "data" / "processed" / "identity_splits.json"


def create_identity_splits(labels, seed=42):
    identities = np.unique(labels)

    train_ids, remaining_ids = train_test_split(
        identities,
        test_size=0.30,
        random_state=seed
    )

    val_ids, test_ids = train_test_split(
        remaining_ids,
        test_size=0.50,
        random_state=seed
    )

    splits = {
        "seed": seed,
        "train": train_ids.tolist(),
        "validation": val_ids.tolist(),
        "test": test_ids.tolist()
    }

    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(SPLIT_FILE, "w") as f:
        json.dump(splits, f, indent=4)

    return splits


if __name__ == "__main__":
    from src.dataset.lfw_loader import load_lfw_dataset

    _, labels, _ = load_lfw_dataset()
    splits = create_identity_splits(labels)

    for name in ["train", "validation", "test"]:
        print(f"{name}: {len(splits[name])} identities")
