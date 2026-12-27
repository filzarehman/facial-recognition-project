
import torch
import torch.nn as nn


class TripletLoss(nn.Module):

    def __init__(self, margin=0.2):

        super(TripletLoss, self).__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):

        positive_distance = torch.norm(
            anchor - positive,
            p=2,
            dim=1
        )

        negative_distance = torch.norm(
            anchor - negative,
            p=2,
            dim=1
        )

        loss = torch.relu(
            positive_distance - negative_distance + self.margin
        )

        return loss.mean()
