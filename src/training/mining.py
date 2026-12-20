import torch
import random


def mine_negative(
    anchor,
    positive,
    negative,
    margin=1.0,
    strategy="random",
    rng=None
):
    if rng is None:
        rng = random

    ap_distance = torch.norm(anchor - positive)
    an_distances = torch.norm(anchor - negative, dim=1)

    if strategy == "random":
        index = rng.randrange(len(negative))

    elif strategy == "hard":
        valid = torch.where(an_distances < ap_distance)[0]

        if len(valid) > 0:
            index = valid[torch.argmin(an_distances[valid])].item()
        else:
            index = torch.argmin(an_distances).item()

    elif strategy == "semi-hard":
        valid = torch.where(
            (an_distances > ap_distance) &
            (an_distances < ap_distance + margin)
        )[0]

        if len(valid) > 0:
            index = rng.choice(valid.tolist())
        else:
            index = rng.randrange(len(negative))

    elif strategy == "easy":
        valid = torch.where(
            an_distances >= ap_distance + margin
        )[0]

        if len(valid) > 0:
            index = rng.choice(valid.tolist())
        else:
            index = rng.randrange(len(negative))

    else:
        raise ValueError("Unknown mining strategy")

    return index

if __name__ == "__main__":

    anchor = torch.tensor([[0.0, 0.0]])
    positive = torch.tensor([[1.0, 0.0]])

    negative = torch.tensor([
        [0.5, 0.0],
        [1.5, 0.0],
        [3.0, 0.0],
        [0.2, 0.0]
    ])

    strategies = ["random", "hard", "semi-hard", "easy"]

    for strategy in strategies:
        index = mine_negative(
            anchor,
            positive,
            negative,
            margin=1.0,
            strategy=strategy
        )

        print(strategy, "selected index:", index)