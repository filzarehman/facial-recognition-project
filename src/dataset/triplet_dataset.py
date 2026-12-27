
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler, DataLoader


ROOT = Path(__file__).resolve().parents[2]


class LFWDataset(Dataset):
    def __init__(self, images, labels, allowed_identities):
        self.images = images
        self.labels = labels

        self.indices = np.where(
            np.isin(labels, allowed_identities)
        )[0]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        real_index = self.indices[index]

        image = torch.from_numpy(
            self.images[real_index]
        ).float().unsqueeze(0)

        return image, int(self.labels[real_index])


class IdentityBatchSampler(Sampler):
    def __init__(
        self,
        dataset,
        identities_per_batch=8,
        images_per_identity=4,
        batches_per_epoch=100
    ):
        self.p = identities_per_batch
        self.k = images_per_identity
        self.batches_per_epoch = batches_per_epoch

        # These indices are LOCAL to the dataset.
        self.identity_indices = {
            identity: np.where(
                dataset.labels[dataset.indices] == identity
            )[0]
            for identity in np.unique(
                dataset.labels[dataset.indices]
            )
        }

        self.identity_indices = {
            identity: indices
            for identity, indices in self.identity_indices.items()
            if len(indices) >= 2
        }

        if len(self.identity_indices) < self.p:
            raise ValueError("Not enough identities for a batch.")

    def __iter__(self):
        identities = list(self.identity_indices)

        for _ in range(self.batches_per_epoch):
            selected = np.random.choice(
                identities, self.p, replace=False
            )

            batch = []

            for identity in selected:
                available = self.identity_indices[identity]

                chosen = np.random.choice(
                    available,
                    self.k,
                    replace=len(available) < self.k
                )

                batch.extend(chosen.tolist())

            np.random.shuffle(batch)
            yield batch

    def __len__(self):
        return self.batches_per_epoch


def load_training_data():
    from src.dataset.lfw_loader import load_lfw_dataset

    images, labels, names = load_lfw_dataset()

    with open(ROOT / "data/processed/identity_splits.json") as f:
        splits = json.load(f)

    dataset = LFWDataset(
        images,
        labels,
        splits["train"]
    )

    sampler = IdentityBatchSampler(dataset)

    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=0
    )

    return loader, names


if __name__ == "__main__":
    loader, names = load_training_data()

    images, labels = next(iter(loader))

    print("Batch images:", images.shape)
    print("Batch labels:", labels.shape)
    print("Identities:", torch.unique(labels).numel())
    print("Images per identity:", 4)
