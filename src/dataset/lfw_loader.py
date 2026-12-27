
from pathlib import Path
import numpy as np
from sklearn.datasets import fetch_lfw_people

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"


def load_lfw_dataset(min_faces=10, resize=0.5):
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    dataset = fetch_lfw_people(
        data_home=str(DATA_DIR),
        min_faces_per_person=min_faces,
        resize=resize,
        color=False,
        download_if_missing=True
    )

    images = dataset.images.astype(np.float32)
    labels = dataset.target.astype(np.int64)

    if images.max() > 1:
        images /= 255.0

    return images, labels, dataset.target_names


if __name__ == "__main__":
    images, labels, names = load_lfw_dataset()

    print("\nLFW DATASET LOADED")
    print("Images:", images.shape)
    print("Identities:", len(names))
    print("Unique identities:", len(np.unique(labels)))
    print("Image dimensions:", images.shape[1:])
    print("Pixel range:", images.min(), images.max())
