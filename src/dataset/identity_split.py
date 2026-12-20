import numpy as np
from sklearn.model_selection import train_test_split


def train_test_split_lfw(lfw, test_size=0.2, random_state=42):

    # Get all unique identity labels
    identities = np.unique(lfw.target)

    # Split identities instead of individual images
    train_ids, test_ids = train_test_split(
        identities,
        test_size=test_size,
        random_state=random_state
    )

    # Find images belonging to each identity group
    train_indices = np.where(np.isin(lfw.target, train_ids))[0]
    test_indices = np.where(np.isin(lfw.target, test_ids))[0]

    # Create training and testing datasets
    X_train = lfw.images[train_indices]
    X_test = lfw.images[test_indices]

    y_train = lfw.target[train_indices]
    y_test = lfw.target[test_indices]

    return X_train, X_test, y_train, y_test

def train_val_test_split_lfw(lfw, val_size=0.1, test_size=0.2, random_state=42):

    # Get all unique identity labels
    identities = np.unique(lfw.target)

    # Split identities into train, validation, and test sets
    train_ids, temp_ids = train_test_split(
        identities,
        test_size=val_size + test_size,
        random_state=random_state
    )

    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=test_size / (val_size + test_size),
        random_state=random_state
    )

    # Find images belonging to each identity group
    train_indices = np.where(np.isin(lfw.target, train_ids))[0]
    val_indices = np.where(np.isin(lfw.target, val_ids))[0]
    test_indices = np.where(np.isin(lfw.target, test_ids))[0]

    # Create training, validation, and testing datasets
    X_train = lfw.images[train_indices]
    X_val = lfw.images[val_indices]
    X_test = lfw.images[test_indices]

    y_train = lfw.target[train_indices]
    y_val = lfw.target[val_indices]
    y_test = lfw.target[test_indices]

    return X_train, X_val, X_test, y_train, y_val, y_test

if __name__ == "__main__":
    from src.dataset.lfw_loader import load_lfw_dataset

    lfw = load_lfw_dataset()

    X_train, X_test, y_train, y_test = train_test_split_lfw(lfw)

    train_ids = set(y_train)
    test_ids = set(y_test)

    print("Training images:", len(X_train))
    print("Testing images:", len(X_test))
    print("Training identities:", len(train_ids))
    print("Testing identities:", len(test_ids))
    print("Identity overlap:", train_ids.intersection(test_ids))