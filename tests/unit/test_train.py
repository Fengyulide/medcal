import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from medcal.train import train_one_epoch


def test_train_one_epoch_returns_finite_mean_loss():
    torch.manual_seed(0)
    inputs = torch.randn(8, 1, 2, 2)
    targets = (inputs.mean(dim=(1, 2, 3)) > 0).long()
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=4)
    model = nn.Sequential(nn.Flatten(), nn.Linear(4, 2))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    loss = train_one_epoch(
        model, loader, F.cross_entropy, optimizer, torch.device("cpu")
    )

    assert torch.isfinite(torch.tensor(loss))
