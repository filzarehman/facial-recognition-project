
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from src.dataset.lfw_loader import load_lfw_dataset
from src.dataset.triplet_dataset import (
    LFWDataset,
    IdentityBatchSampler
)

from src.training.mining import mine_negative
from src.models.siamese_network import SiameseNetwork
from src.models.loss import TripletLoss


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

SPLIT_FILE = ROOT / "data" / "processed" / "identity_splits.json"
MODEL_DIR = ROOT / "saved_models"
RESULTS_DIR = ROOT / "results"

CHECKPOINT_PATH = MODEL_DIR / "best_model.pth"
CURVE_PATH = RESULTS_DIR / "training_curve.png"

RANDOM_SEED = 42

EPOCHS = 15
PATIENCE = 4

LEARNING_RATE = 0.0005
WEIGHT_DECAY = 1e-5

MARGIN = 0.2
MINING_STRATEGY = "semi-hard"

IDENTITIES_PER_BATCH = 8
IMAGES_PER_IDENTITY = 4

TRAIN_BATCHES_PER_EPOCH = 100
VAL_BATCHES_PER_EPOCH = 20


# =========================================================
# REPRODUCIBILITY
# =========================================================

def set_random_seed(seed=RANDOM_SEED):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================================================
# DATA PREPARATION
# =========================================================

def load_identity_splits():

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(
            f"Identity split file not found: {SPLIT_FILE}"
        )

    with open(SPLIT_FILE, "r") as file:
        splits = json.load(file)

    train_ids = set(splits["train"])
    val_ids = set(splits["validation"])
    test_ids = set(splits["test"])

    if train_ids & val_ids:
        raise ValueError("Training and validation identities overlap.")

    if train_ids & test_ids:
        raise ValueError("Training and testing identities overlap.")

    if val_ids & test_ids:
        raise ValueError("Validation and testing identities overlap.")

    print("\nIDENTITY SPLITS")
    print("Training identities:", len(train_ids))
    print("Validation identities:", len(val_ids))
    print("Testing identities:", len(test_ids))

    return splits


def prepare_training_data():

    images, labels, names = load_lfw_dataset()

    splits = load_identity_splits()

    train_dataset = LFWDataset(
        images,
        labels,
        splits["train"]
    )

    val_dataset = LFWDataset(
        images,
        labels,
        splits["validation"]
    )

    train_sampler = IdentityBatchSampler(
        train_dataset,
        identities_per_batch=IDENTITIES_PER_BATCH,
        images_per_identity=IMAGES_PER_IDENTITY,
        batches_per_epoch=TRAIN_BATCHES_PER_EPOCH
    )

    val_sampler = IdentityBatchSampler(
        val_dataset,
        identities_per_batch=IDENTITIES_PER_BATCH,
        images_per_identity=IMAGES_PER_IDENTITY,
        batches_per_epoch=VAL_BATCHES_PER_EPOCH
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        num_workers=0
    )

    return train_loader, val_loader, names


# =========================================================
# MODEL INITIALIZATION
# =========================================================

def initialize_training():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = SiameseNetwork(
        embedding_dim=128
    ).to(device)

    loss_function = TripletLoss(
        margin=MARGIN
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    return (
        model,
        loss_function,
        optimizer,
        scheduler,
        device
    )


# =========================================================
# ONLINE NEGATIVE MINING
# =========================================================

def select_negatives(
    model,
    images,
    labels,
    device,
    rng
):

    batch_size = images.shape[0]

    with torch.no_grad():

        embeddings = model(images)

        distance_matrix = torch.cdist(
            embeddings,
            embeddings,
            p=2
        )

    selected_indices = []

    for i in range(batch_size):

        anchor_label = labels[i].item()

        positive_candidates = torch.where(
            labels == anchor_label
        )[0]

        positive_candidates = positive_candidates[
            positive_candidates != i
        ]

        negative_candidates = torch.where(
            labels != anchor_label
        )[0]

        if len(positive_candidates) == 0:
            raise ValueError(
                "No positive image found for an anchor."
            )

        if len(negative_candidates) == 0:
            raise ValueError(
                "No negative image found for an anchor."
            )

        positive_index = rng.choice(
            positive_candidates.tolist()
        )

        positive_distance = distance_matrix[
            i, positive_index
        ].item()

        negative_distances = distance_matrix[
            i, negative_candidates
        ]

        # Select the negative according to the chosen strategy.
        if MINING_STRATEGY == "random":

            selected_position = rng.randrange(
                len(negative_candidates)
            )

        elif MINING_STRATEGY == "hard":

            selected_position = torch.argmin(
                negative_distances
            ).item()

        elif MINING_STRATEGY == "semi-hard":

            valid = torch.where(
                (negative_distances > positive_distance) &
                (negative_distances < positive_distance + MARGIN)
            )[0]

            if len(valid) > 0:

                selected_position = rng.choice(
                    valid.tolist()
                )

            else:

                # Fallback: select the closest available negative.
                selected_position = torch.argmin(
                    negative_distances
                ).item()

        elif MINING_STRATEGY == "easy":

            valid = torch.where(
                negative_distances >= positive_distance + MARGIN
            )[0]

            if len(valid) > 0:

                selected_position = rng.choice(
                    valid.tolist()
                )

            else:

                selected_position = torch.argmax(
                    negative_distances
                ).item()

        else:

            raise ValueError(
                f"Unknown mining strategy: {MINING_STRATEGY}"
            )

        selected_negative = negative_candidates[
            selected_position
        ]

        selected_indices.append(
            (positive_index, selected_negative.item())
        )

    return selected_indices


# =========================================================
# TRAINING
# =========================================================

def train_one_epoch(
    model,
    loader,
    loss_function,
    optimizer,
    device,
    rng
):

    model.train()

    total_loss = 0.0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        selections = select_negatives(
            model,
            images,
            labels,
            device,
            rng
        )

        positive_images = torch.stack([
            images[p] for p, n in selections
        ])

        negative_images = torch.stack([
            images[n] for p, n in selections
        ])

        anchor_embeddings = model(images)
        positive_embeddings = model(positive_images)
        negative_embeddings = model(negative_images)

        loss = loss_function(
            anchor_embeddings,
            positive_embeddings,
            negative_embeddings
        )

        optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


# =========================================================
# VALIDATION
# =========================================================

def validate_one_epoch(
    model,
    loader,
    loss_function,
    device,
    rng
):

    model.eval()

    total_loss = 0.0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            selections = select_negatives(
                model,
                images,
                labels,
                device,
                rng
            )

            positive_images = torch.stack([
                images[p] for p, n in selections
            ])

            negative_images = torch.stack([
                images[n] for p, n in selections
            ])

            anchor_embeddings = model(images)
            positive_embeddings = model(positive_images)
            negative_embeddings = model(negative_images)

            loss = loss_function(
                anchor_embeddings,
                positive_embeddings,
                negative_embeddings
            )

            total_loss += loss.item()

    return total_loss / len(loader)


# =========================================================
# TRAINING CURVE
# =========================================================

def save_training_curve(history):

    epochs = range(
        1,
        len(history["train_loss"]) + 1
    )

    plt.figure(figsize=(9, 6))

    plt.plot(
        epochs,
        history["train_loss"],
        marker="o",
        label="Training Loss"
    )

    plt.plot(
        epochs,
        history["val_loss"],
        marker="s",
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Triplet Loss")

    plt.title(
        "LFW Training - Semi-Hard Negative Mining"
    )

    plt.xticks(list(epochs))

    plt.legend()
    plt.grid(True, alpha=0.4)

    plt.tight_layout()

    plt.savefig(
        CURVE_PATH,
        dpi=300
    )

    plt.close()


# =========================================================
# CHECKPOINT
# =========================================================

def save_checkpoint(
    model,
    optimizer,
    epoch,
    val_loss
):

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "validation_loss": val_loss,
            "embedding_dimension": 128,
            "margin": MARGIN,
            "mining_strategy": MINING_STRATEGY,
            "random_seed": RANDOM_SEED,
            "learning_rate": LEARNING_RATE,
            "architecture": "Compact Siamese CNN"
        },
        CHECKPOINT_PATH
    )


# =========================================================
# MAIN TRAINING FUNCTION
# =========================================================

def train_model():

    set_random_seed()

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train_loader, val_loader, names = prepare_training_data()

    (
        model,
        loss_function,
        optimizer,
        scheduler,
        device
    ) = initialize_training()

    train_rng = random.Random(
        RANDOM_SEED + 1
    )

    val_rng = random.Random(
        RANDOM_SEED + 2
    )

    best_loss = float("inf")
    patience_counter = 0

    history = {
        "train_loss": [],
        "val_loss": []
    }

    print("\nTRAINING CONFIGURATION")
    print("----------------------")
    print("Device:", device)
    print("Epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)
    print("Margin:", MARGIN)
    print("Mining strategy:", MINING_STRATEGY)
    print("Batch size:", IDENTITIES_PER_BATCH * IMAGES_PER_IDENTITY)

    for epoch in range(EPOCHS):

        train_loss = train_one_epoch(
            model,
            train_loader,
            loss_function,
            optimizer,
            device,
            train_rng
        )

        val_loss = validate_one_epoch(
            model,
            val_loader,
            loss_function,
            device,
            val_rng
        )

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Validation Loss: {val_loss:.4f} "
            f"Learning Rate: {current_lr:.6f}"
        )

        if val_loss < best_loss:

            best_loss = val_loss
            patience_counter = 0

            save_checkpoint(
                model,
                optimizer,
                epoch + 1,
                val_loss
            )

            print("Best model checkpoint saved.")

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print(
                "Early stopping: validation loss did not improve."
            )

            break

    save_training_curve(history)

    print("\nTRAINING COMPLETED")
    print("------------------")
    print("Best validation loss:", round(best_loss, 4))
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Training curve:", CURVE_PATH)


if __name__ == "__main__":

    train_model()
