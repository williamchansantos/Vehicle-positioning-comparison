import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}


class MLP(nn.Module):
    """
    in_dim -> hidden[0] -> ... -> hidden[-1] -> out_dim.
    Hidden layers are Linear + activation; the output layer is Linear with no activation
    (the loss function supplies the sigmoid for classification; regression needs none).
    """

    def __init__(self, in_dim: int, hidden: list[int], out_dim: int, act: str = "relu"):
        super().__init__()
        layers = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), ACTIVATIONS[act]()]
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def train(model: nn.Module, X: torch.Tensor, Y: torch.Tensor, loss_fn, epochs: int,
          lr: float, batch_size: int = 128, weight_decay: float = 0.0, seed: int = 0,
          eval_fn=None, verbose: bool = True):
    """
    Plain mini-batch SGD (no momentum). eval_fn(model) -> dict is called after every epoch,
    e.g. to score the tuning split. Returns a list with one record per epoch.
    """
    torch.manual_seed(seed)
    loader = DataLoader(TensorDataset(X, Y), batch_size=batch_size, shuffle=True)
    opt = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = []
    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
            n += len(xb)
        rec = {"epoch": ep, "train_loss": total / n, "time": time.perf_counter() - t_start}
        if eval_fn is not None:
            model.eval()
            with torch.no_grad():
                rec.update(eval_fn(model))
        history.append(rec)
        if verbose:
            extra = "  ".join(f"{k} {v:.4f}" for k, v in rec.items() if k not in ("epoch", "time", "train_loss"))
            print(f"  epoch {ep:3d}  train loss {rec['train_loss']:.4f}  {extra}  ({rec['time']:.0f} s)")
    return history


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor, batch_size: int = 1024) -> torch.Tensor:
    model.eval()
    out = [model(X[i:i + batch_size]) for i in range(0, len(X), batch_size)]
    return torch.cat(out)
