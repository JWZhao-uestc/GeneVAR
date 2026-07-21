import torch
import torch.nn.functional as F
from torch.nn import TripletMarginWithDistanceLoss

def Triple_with_Cosine(anchor, positive, negative, margin):
    # 定义余弦距离：1 - cosine_similarity（因为 Triplet Loss 里是“距离”）
    anchor = anchor.view(anchor.size(0), -1)
    positive = positive.view(positive.size(0), -1)
    negative = negative.view(negative.size(0), -1)
    #print("anchor norm mean:", anchor.norm(dim=1).mean().item())
    if anchor.norm(dim=1).mean().item() != 0:
        assert torch.allclose(anchor.norm(dim=1), torch.ones(anchor.size(0)).to(anchor.device), atol=1e-5)
    assert torch.allclose(positive.norm(dim=1), torch.ones(positive.size(0)).to(anchor.device), atol=1e-5)
    assert torch.allclose(negative.norm(dim=1), torch.ones(negative.size(0)).to(anchor.device), atol=1e-5)
    
    cosine_distance = lambda x, y: 1 - F.cosine_similarity(x, y)

    triplet_loss_fn = TripletMarginWithDistanceLoss(
        distance_function=cosine_distance,
        margin=margin,  # 你可以调
        reduction='mean'
    )

    triplet_loss = triplet_loss_fn(anchor, positive, negative)
    return triplet_loss
