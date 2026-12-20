
import torch
import random
from torch.utils.data import Dataset


class TripletDataset(Dataset):

    def __init__(
        self,
        images,
        labels,
        return_labels=False,
        num_negatives=8,
        seed=None
    ):
        self.images = images
        self.labels = labels
        self.return_labels = return_labels
        self.num_negatives = num_negatives

        # Use a separate random generator for this dataset
        self.seed = seed
        self.rng = random.Random(seed) if seed is not None else random

        # Group image indices by identity
        self.groups = {}

        for i in range(len(labels)):
            label = int(labels[i])

            if label not in self.groups:
                self.groups[label] = []

            self.groups[label].append(i)

        # Keep identities with at least two images
        self.valid_indices = [
            i for i in range(len(images))
            if len(self.groups[int(labels[i])]) >= 2
        ]

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, index):

        # Select anchor
        anchor_index = self.valid_indices[index]
        anchor_label = int(self.labels[anchor_index])

        # Select positive from the same identity
        positive_indices = self.groups[anchor_label].copy()
        positive_indices.remove(anchor_index)

        positive_index = self.rng.choice(positive_indices)

        # Select negative candidates from different identities
        negative_labels = [
            label for label in self.groups
            if label != anchor_label
        ]

        candidate_indices = []

        for _ in range(self.num_negatives):
            negative_label = self.rng.choice(negative_labels)
            negative_index = self.rng.choice(
                self.groups[negative_label]
            )
            candidate_indices.append(negative_index)

        # Convert images into PyTorch tensors
        anchor = torch.tensor(
            self.images[anchor_index],
            dtype=torch.float32
        ).unsqueeze(0)

        positive = torch.tensor(
            self.images[positive_index],
            dtype=torch.float32
        ).unsqueeze(0)

        negatives = torch.tensor(
            self.images[candidate_indices],
            dtype=torch.float32
        ).unsqueeze(1)

        if self.return_labels:
            negative_identity_labels = [
                int(self.labels[i]) for i in candidate_indices
            ]

            return (
                anchor,
                positive,
                negatives,
                anchor_label,
                int(self.labels[positive_index]),
                negative_identity_labels
            )

        return anchor, positive, negatives

    def mine_negative(
        self,
        anchor_embedding,
        positive_embedding,
        negative_embeddings,
        negative_indices,
        margin=1.0,
        strategy="random"
    ):

        valid_strategies = [
            "random", "easy", "hard", "semi-hard"
        ]

        if strategy not in valid_strategies:
            raise ValueError("Invalid mining strategy")

        # Calculate anchor-positive distance
        ap_distance = torch.norm(
            anchor_embedding - positive_embedding
        ).item()

        candidates = []

        # Evaluate negative candidates
        for i, negative_embedding in enumerate(negative_embeddings):

            an_distance = torch.norm(
                anchor_embedding - negative_embedding
            ).item()

            if strategy == "random":
                candidates.append(i)

            elif strategy == "easy":
                if an_distance >= ap_distance + margin:
                    candidates.append(i)

            elif strategy == "hard":
                if an_distance < ap_distance:
                    candidates.append(i)

            elif strategy == "semi-hard":
                if ap_distance < an_distance < ap_distance + margin:
                    candidates.append(i)

        if not candidates:
            return None

        selected = self.rng.choice(candidates)

        return negative_indices[selected]
