import torch 
import torch.nn as nn

class TripletLoss(nn.Module):
    def __init__(self,margin=1):
        super(TripletLoss, self).__init__()
        self.margin = margin

    def forward(self,anchor,positive, negative):
        positive_distance=torch.norm(anchor-positive,p=2,dim=1)
        negative_distance=torch.norm(anchor-negative,p=2,dim=1)
        loss= torch.relu(positive_distance-negative_distance+self.margin)
        return loss.mean()

if __name__ == "__main__":
    print("Testing TripletLoss...")
    loss_fn = TripletLoss(margin=1.0)
    loss = loss_fn(
        anchor=torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        positive=torch.tensor([[1.5, 2.5], [3.5, 4.5]]),
        negative=torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    )
    print("Loss:", loss.item())
    