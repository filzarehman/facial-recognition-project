
import torch
import random


def mine_negative(
    anchor,
    positive,
    negative,
    margin=0.2,
    strategy="semi-hard",
    rng=None
):
    """
    Select a negative embedding using a mining strategy.

    random: Select a random negative.
    hard: Select the closest negative.
    semi-hard: Prefer negatives farther than the positive
               but still within the margin.
    easy: Select a negative outside the margin.
    """

    if rng is None:
        rng = random

    if negative.ndim != 2 or negative.shape[0] == 0:
        raise ValueError(
            "Negative embeddings must have shape (N, embedding_size)."
        )

    if margin <= 0:
        raise ValueError("Margin must be greater than zero.")

    if anchor.ndim != 2 or positive.ndim != 2:
        raise ValueError(
            "Anchor and positive must have shape (1, embedding_size)."
        )

    if anchor.shape != positive.shape:
        raise ValueError("Anchor and positive shapes must match.")

    if anchor.shape[1] != negative.shape[1]:
        raise ValueError("Embedding dimensions must match.")

    # Calculate distances
    ap_distance = torch.norm(anchor - positive, p=2)

    an_distances = torch.norm(
        anchor - negative,
        p=2,
        dim=1
    )

    # Random mining
    if strategy == "random":

        index = rng.randrange(len(negative))

    # Hard mining
    elif strategy == "hard":

        valid = torch.where(
            an_distances < ap_distance
        )[0]

        if len(valid) > 0:
            index = valid[
                torch.argmin(an_distances[valid])
            ].item()
        else:
            index = torch.argmin(an_distances).item()

    # Semi-hard mining
    elif strategy == "semi-hard":

        valid = torch.where(
            (an_distances > ap_distance) &
            (an_distances < ap_distance + margin)
        )[0]

        if len(valid) > 0:

            index = rng.choice(valid.tolist())

        else:

            # Prefer any negative that still violates the margin
            informative = torch.where(
                an_distances < ap_distance + margin
            )[0]

            if len(informative) > 0:
                index = informative[
                    torch.argmin(an_distances[informative])
                ].item()
            else:
                # No informative negative is available
                index = torch.argmin(an_distances).item()

    # Easy mining
    elif strategy == "easy":

        valid = torch.where(
            an_distances >= ap_distance + margin
        )[0]

        if len(valid) > 0:
            index = rng.choice(valid.tolist())
        else:
            index = torch.argmax(an_distances).item()

    else:
        raise ValueError(
            f"Unknown mining strategy: {strategy}"
        )

    return int(index)


if __name__ == "__main__":

    anchor = torch.tensor([[0.0, 0.0]])
    positive = torch.tensor([[1.0, 0.0]])

    negative = torch.tensor([
        [0.5, 0.0],
        [1.5, 0.0],
        [3.0, 0.0],
        [0.2, 0.0]
    ])

    strategies = [
        "random",
        "hard",
        "semi-hard",
        "easy"
    ]

    rng = random.Random(42)

    for strategy in strategies:

        index = mine_negative(
            anchor,
            positive,
            negative,
            margin=1.0,
            strategy=strategy,
            rng=rng
        )

        print(
            strategy,
            "selected index:",
            index
        )
