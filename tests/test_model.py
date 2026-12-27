
import json
import random
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

from src.dataset.lfw_loader import load_lfw_dataset
from src.models.siamese_network import SiameseNetwork


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

SPLIT_PATH = ROOT / "data" / "processed" / "identity_splits.json"
CHECKPOINT_PATH = ROOT / "saved_models" / "best_model.pth"

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
PAIRS_PER_CLASS = 1000
BATCH_SIZE = 128

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# LOAD IDENTITY SPLITS
# --------------------------------------------------

def load_splits():

    with open(SPLIT_PATH, "r") as file:
        splits = json.load(file)

    train_ids = set(splits["train"])
    val_ids = set(splits["validation"])
    test_ids = set(splits["test"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    print("\nIDENTITY SPLIT VERIFICATION")
    print("---------------------------")
    print("Training identities:", len(train_ids))
    print("Validation identities:", len(val_ids))
    print("Testing identities:", len(test_ids))

    return val_ids, test_ids


# --------------------------------------------------
# LOAD BEST MODEL
# --------------------------------------------------

def load_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    try:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE
        )

    model = SiameseNetwork(embedding_dim=128)

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(DEVICE)
    model.eval()

    print("\nMODEL LOADED")
    print("------------")
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Device:", DEVICE)
    print("Embedding dimension: 128")

    if "epoch" in checkpoint:
        print("Best checkpoint epoch:", checkpoint["epoch"])

    if "validation_loss" in checkpoint:
        print(
            "Saved validation loss:",
            checkpoint["validation_loss"]
        )

    return model


# --------------------------------------------------
# GENERATE EMBEDDINGS
# --------------------------------------------------

def generate_embeddings(model, images, labels, allowed_ids):

    selected_indices = np.where(
        np.isin(labels, list(allowed_ids))
    )[0]

    selected_images = images[selected_indices]

    image_tensor = torch.from_numpy(
        selected_images
    ).float().unsqueeze(1)

    embeddings = []

    with torch.no_grad():

        for start in range(0, len(image_tensor), BATCH_SIZE):

            batch = image_tensor[
                start:start + BATCH_SIZE
            ].to(DEVICE)

            batch_embeddings = model(batch)

            embeddings.append(
                batch_embeddings.cpu().numpy()
            )

    embeddings = np.concatenate(embeddings, axis=0)

    selected_labels = labels[selected_indices]

    print("\nEMBEDDINGS GENERATED")
    print("--------------------")
    print("Images:", len(selected_images))
    print("Embedding shape:", embeddings.shape)
    print("Identities:", len(np.unique(selected_labels)))

    return embeddings, selected_labels


# --------------------------------------------------
# GENERATE GENUINE AND IMPOSTOR PAIRS
# --------------------------------------------------

def generate_pairs(embeddings, labels, seed):

    rng = random.Random(seed)

    identity_to_indices = {}

    for index, identity in enumerate(labels):

        identity_to_indices.setdefault(
            int(identity), []
        ).append(index)

    valid_ids = [
        identity
        for identity, indices in identity_to_indices.items()
        if len(indices) >= 2
    ]

    if len(valid_ids) < 2:
        raise ValueError(
            "At least two identities with two images each are required."
        )

    genuine_distances = []
    impostor_distances = []

    for _ in range(PAIRS_PER_CLASS):

        # Genuine pair: same identity, different images
        identity = rng.choice(valid_ids)

        first, second = rng.sample(
            identity_to_indices[identity], 2
        )

        genuine_distance = np.linalg.norm(
            embeddings[first] - embeddings[second]
        )

        genuine_distances.append(
            float(genuine_distance)
        )

        # Impostor pair: two different identities
        identity_a, identity_b = rng.sample(
            valid_ids, 2
        )

        index_a = rng.choice(
            identity_to_indices[identity_a]
        )

        index_b = rng.choice(
            identity_to_indices[identity_b]
        )

        impostor_distance = np.linalg.norm(
            embeddings[index_a] - embeddings[index_b]
        )

        impostor_distances.append(
            float(impostor_distance)
        )

    distances = np.array(
        genuine_distances + impostor_distances
    )

    targets = np.array(
        [1] * PAIRS_PER_CLASS +
        [0] * PAIRS_PER_CLASS
    )

    return distances, targets


# --------------------------------------------------
# CALIBRATE THRESHOLD ON VALIDATION IDENTITIES
# --------------------------------------------------

def calibrate_threshold(distances, targets):

    genuine_mask = targets == 1
    impostor_mask = targets == 0

    candidates = np.unique(distances)

    best_threshold = None
    best_score = -1.0

    for threshold in candidates:

        predictions = (
            distances <= threshold
        ).astype(int)

        genuine_acceptance = np.mean(
            predictions[genuine_mask] == 1
        )

        impostor_rejection = np.mean(
            predictions[impostor_mask] == 0
        )

        balanced_accuracy = (
            genuine_acceptance + impostor_rejection
        ) / 2

        if balanced_accuracy > best_score:

            best_score = balanced_accuracy
            best_threshold = float(threshold)

    return best_threshold, best_score


# --------------------------------------------------
# EVALUATE ON HELD-OUT TEST IDENTITIES
# --------------------------------------------------

def evaluate_test_set(distances, targets, threshold):

    predictions = (
        distances <= threshold
    ).astype(int)

    accuracy = accuracy_score(
        targets, predictions
    )

    precision = precision_score(
        targets, predictions, zero_division=0
    )

    recall = recall_score(
        targets, predictions, zero_division=0
    )

    f1 = f1_score(
        targets, predictions, zero_division=0
    )

    auc = roc_auc_score(
        targets, -distances
    )

    tn, fp, fn, tp = confusion_matrix(
        targets, predictions, labels=[0, 1]
    ).ravel()

    far = fp / (fp + tn) if (fp + tn) else 0.0
    frr = fn / (fn + tp) if (fn + tp) else 0.0

    results = {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(auc),
        "false_acceptance_rate": float(far),
        "false_rejection_rate": float(frr),
        "true_positive": int(tp),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn)
    }

    print("\nINDEPENDENT TEST RESULTS")
    print("------------------------")

    for name, value in results.items():

        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    return results


# --------------------------------------------------
# SAVE RESULTS AND ROC CURVE
# --------------------------------------------------

def save_results(results, distances, targets):

    json_path = RESULTS_DIR / "test_metrics.json"

    with open(json_path, "w") as file:
        json.dump(results, file, indent=4)

    fpr, tpr, _ = roc_curve(
        targets, -distances
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"ROC-AUC = {results['roc_auc']:.4f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("LFW Independent Test ROC Curve")
    plt.legend()
    plt.grid(alpha=0.3)

    roc_path = RESULTS_DIR / "roc_curve.png"

    plt.savefig(
        roc_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nRESULT FILES")
    print("------------")
    print("Metrics:", json_path)
    print("ROC curve:", roc_path)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    print("LFW FACIAL RECOGNITION EVALUATION")
    print("=================================")

    val_ids, test_ids = load_splits()

    images, labels, names = load_lfw_dataset()

    model = load_model()

    # Validation identities: threshold calibration only
    val_embeddings, val_labels = generate_embeddings(
        model, images, labels, val_ids
    )

    val_distances, val_targets = generate_pairs(
        val_embeddings,
        val_labels,
        RANDOM_SEED + 1
    )

    threshold, val_score = calibrate_threshold(
        val_distances,
        val_targets
    )

    print("\nTHRESHOLD CALIBRATION")
    print("---------------------")
    print("Validation balanced accuracy:", f"{val_score:.4f}")
    print("Calibrated threshold:", f"{threshold:.6f}")

    # Test identities: final independent evaluation
    test_embeddings, test_labels = generate_embeddings(
        model, images, labels, test_ids
    )

    test_distances, test_targets = generate_pairs(
        test_embeddings,
        test_labels,
        RANDOM_SEED + 2
    )

    results = evaluate_test_set(
        test_distances,
        test_targets,
        threshold
    )

    results["validation_balanced_accuracy"] = float(val_score)
    results["validation_threshold"] = float(threshold)
    results["test_identity_count"] = len(test_ids)
    results["test_pair_count"] = len(test_targets)

    save_results(
        results,
        test_distances,
        test_targets
    )

    print("\nEVALUATION COMPLETED")


if __name__ == "__main__":
    main()
