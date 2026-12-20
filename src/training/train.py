
import torch
from torch.utils.data import DataLoader
import torch.optim as optim
import time
import csv
import random
import os
import matplotlib.pyplot as plt

EPOCHS = 5
RANDOM_SEED = 42
MINING_STRATEGIES = ["easy", "hard", "semi-hard"]

from src.training.mining import mine_negative
from src.dataset.lfw_loader import load_lfw_dataset
from src.dataset.identity_split import train_val_test_split_lfw
from src.dataset.triplet_dataset import TripletDataset
from src.models.siamese_network import SiameseNetwork
from src.models.loss import TripletLoss


def prepare_training_data():
    lfw = load_lfw_dataset()

    X_train, X_val, X_test, y_train, y_val, y_test = (
        train_val_test_split_lfw(lfw)
    )

    train_dataset = TripletDataset(X_train, y_train)

    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True
    )

    val_dataset = TripletDataset(
        X_val,
        y_val,
        seed=42
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=16,
        shuffle=False
    )

    return train_loader, val_loader, X_test, y_test, lfw


def initialize_training():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = SiameseNetwork().to(device)
    loss_function = TripletLoss(margin=1.0)

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001
    )

    return model, loss_function, optimizer, device


def select_negatives(
    model,
    anchor,
    positive,
    negatives,
    strategy="semi-hard",
    margin=1.0
):
    batch_size, candidate_count = negatives.shape[:2]

    with torch.no_grad():
        anchor_embeddings = model(anchor)
        positive_embeddings = model(positive)

        negative_images = negatives.reshape(
            batch_size * candidate_count,
            *negatives.shape[2:]
        )

        negative_embeddings = model(negative_images).reshape(
            batch_size,
            candidate_count,
            -1
        )

    selected_negatives = []

    for i in range(batch_size):
        selected_index = mine_negative(
            anchor_embeddings[i].unsqueeze(0),
            positive_embeddings[i].unsqueeze(0),
            negative_embeddings[i],
            margin=margin,
            strategy=strategy
        )

        selected_negatives.append(
            negatives[i, selected_index]
        )

    return torch.stack(selected_negatives)


def train_one_epoch(
    model,
    data_loader,
    loss_function,
    optimizer,
    device,
    mining_strategy="semi-hard",
    margin=1.0
):
    model.train()
    total_loss = 0.0

    for batch in data_loader:
        anchor, positive, negatives = batch

        anchor = anchor.to(device)
        positive = positive.to(device)
        negatives = negatives.to(device)

        selected_negatives = select_negatives(
            model,
            anchor,
            positive,
            negatives,
            strategy=mining_strategy,
            margin=margin
        )

        optimizer.zero_grad()

        anchor_embeddings = model(anchor)
        positive_embeddings = model(positive)
        negative_embeddings = model(selected_negatives)

        loss = loss_function(
            anchor_embeddings,
            positive_embeddings,
            negative_embeddings
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(data_loader)


def validate_one_epoch(
    model,
    data_loader,
    loss_function,
    device,
    mining_strategy="semi-hard",
    margin=1.0
):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for batch in data_loader:
            anchor, positive, negatives = batch

            anchor = anchor.to(device)
            positive = positive.to(device)
            negatives = negatives.to(device)

            selected_negatives = select_negatives(
                model,
                anchor,
                positive,
                negatives,
                strategy=mining_strategy,
                margin=margin
            )

            anchor_embeddings = model(anchor)
            positive_embeddings = model(positive)
            negative_embeddings = model(selected_negatives)

            loss = loss_function(
                anchor_embeddings,
                positive_embeddings,
                negative_embeddings
            )

            total_loss += loss.item()

    return total_loss / len(data_loader)


def train_model(epochs=5):
    train_loader, val_loader, X_test, y_test, lfw = (
        prepare_training_data()
    )

    model, loss_function, optimizer, device = initialize_training()

    os.makedirs("saved_models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    best_val_loss = float("inf")

    history = {
        "train_loss": [],
        "val_loss": []
    }

    for epoch in range(epochs):
        train_loss = train_one_epoch(
            model,
            train_loader,
            loss_function,
            optimizer,
            device,
            mining_strategy="semi-hard"
        )

        val_loss = validate_one_epoch(
            model,
            val_loader,
            loss_function,
            device,
            mining_strategy="semi-hard"
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Training Loss: {train_loss:.4f} "
            f"Validation Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_loss": val_loss,
                    "embedding_dimension": 128,
                    "margin": 1.0
                },
                "saved_models/best_model.pth"
            )

            print("Best model saved.")

    plt.figure(figsize=(8, 5))
    plt.plot(
        range(1, epochs + 1),
        history["train_loss"],
        label="Training Loss"
    )
    plt.plot(
        range(1, epochs + 1),
        history["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Triplet Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig("results/training_curve.png")
    plt.close()

    print("\nTraining completed.")
    print("Best validation loss:", best_val_loss)

    return model, history


def compare_mining_strategies(epochs=EPOCHS):
    train_loader, val_loader, X_test, y_test, lfw = (
        prepare_training_data()
    )

    os.makedirs("saved_models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    results = []
    all_histories = {}

    for strategy in MINING_STRATEGIES:
        print(f"\nStarting {strategy} mining experiment")

        random.seed(RANDOM_SEED)
        torch.manual_seed(RANDOM_SEED)

        model, loss_function, optimizer, device = (
            initialize_training()
        )

        start_time = time.time()
        best_val_loss = float("inf")

        history = {
            "train_loss": [],
            "val_loss": []
        }

        for epoch in range(epochs):
            train_loss = train_one_epoch(
                model,
                train_loader,
                loss_function,
                optimizer,
                device,
                mining_strategy=strategy
            )

            val_loss = validate_one_epoch(
                model,
                val_loader,
                loss_function,
                device,
                mining_strategy=strategy
            )

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss

                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "validation_loss": val_loss,
                        "strategy": strategy,
                        "embedding_dimension": 128,
                        "margin": 1.0
                    },
                    f"saved_models/{strategy}_model.pth"
                )

            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Train: {train_loss:.4f} | "
                f"Validation: {val_loss:.4f}"
            )

        elapsed_time = time.time() - start_time

        all_histories[strategy] = history

        results.append({
            "strategy": strategy,
            "best_validation_loss": best_val_loss,
            "training_time": round(elapsed_time, 2)
        })

        print(
            f"{strategy} completed. "
            f"Best validation loss: {best_val_loss:.4f}"
        )

    # Save CSV comparison
    with open(
        "results/mining_comparison.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "strategy",
                "best_validation_loss",
                "training_time"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    # Save comparison graph
    plt.figure(figsize=(10, 6))

    for strategy, history in all_histories.items():
        plt.plot(
            range(1, epochs + 1),
            history["val_loss"],
            marker="o",
            label=strategy
        )

    plt.xlabel("Epoch")
    plt.ylabel("Validation Triplet Loss")
    plt.title("Mining Strategies Comparison")
    plt.legend()
    plt.grid(True)

    plt.savefig("results/mining_comparison.png")
    plt.close()

    print("\nAll experiments completed.")
    print("CSV saved: results/mining_comparison.csv")
    print("Graph saved: results/mining_comparison.png")


if __name__ == "__main__":
    compare_mining_strategies(epochs=5)
