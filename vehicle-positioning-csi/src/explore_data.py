import matplotlib.pyplot as plt
import numpy as np
import torch

from preprocess import load_split, SEED
from utils import save_fig, FIG_DIR


def describe_split(name: str, H: torch.Tensor, labels: torch.Tensor):
    x, y, c = labels[:, 0], labels[:, 1], labels[:, 2]
    n = H.shape[0]
    n_nlos = int((c == 1).sum())

    print(f"\n=== {name} ===")
    print(f"H       : shape {tuple(H.shape)}, dtype {H.dtype}")
    print(f"labels  : shape {tuple(labels.shape)}, dtype {labels.dtype}")
    print(f"samples : {n}")
    print(f"LoS (0) : {n - n_nlos:6d}  ({100 * (n - n_nlos) / n:5.1f} %)")
    print(f"NLoS (1): {n_nlos:6d}  ({100 * n_nlos / n:5.1f} %)")
    print(f"x range : [{x.min():7.2f}, {x.max():7.2f}] m")
    print(f"y range : [{y.min():7.2f}, {y.max():7.2f}] m")

    positions, counts = torch.unique(labels[:, :2], dim=0, return_counts=True)
    print(f"unique positions: {positions.shape[0]}  "
          f"(samples per position: min {counts.min()}, max {counts.max()}, mean {counts.float().mean():.1f})")

    mod = H.abs()
    print(f"|H| range: [{mod.min():.4g}, {mod.max():.4g}],  mean {mod.mean():.4g},  std {mod.std():.4g}")
    return positions


def check_position_overlap(train_pos: torch.Tensor, valid_pos: torch.Tensor):
    """How many validation positions also occur in training (fingerprinting vs interpolation)."""
    train_set = {tuple(p.tolist()) for p in train_pos}
    valid_set = {tuple(p.tolist()) for p in valid_pos}
    shared = train_set & valid_set
    print("\n=== position overlap ===")
    print(f"train positions: {len(train_set)}, valid positions: {len(valid_set)}, shared: {len(shared)}")
    print(f"valid positions NOT seen in training: {len(valid_set - train_set)}")


def is_los_per_position(labels: torch.Tensor):
    """Count positions that contain both LoS and NLoS samples."""
    positions, inverse = torch.unique(labels[:, :2], dim=0, return_inverse=True)
    c = labels[:, 2]
    mixed = 0
    for k in range(positions.shape[0]):
        cls = c[inverse == k]
        if cls.min() != cls.max():
            mixed += 1
    print(f"positions with BOTH LoS and NLoS samples: {mixed} / {positions.shape[0]}")


def plot_scenario(labels: torch.Tensor):
    x, y, c = labels[:, 0].numpy(), labels[:, 1].numpy(), labels[:, 2].numpy()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(x[c == 0], y[c == 0], s=6, label="LoS (0)")
    ax.scatter(x[c == 1], y[c == 1], s=6, label="NLoS (1)")
    ax.scatter([0], [0], marker="^", s=120, c="k", label="RRU")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Measurement positions (training set)")
    ax.set_aspect("equal")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_fig(fig, "scenario_scatter.png")


def plot_modulus_examples(H: torch.Tensor, labels: torch.Tensor, n_each: int = 3):
    """|H| over the subcarriers for a few LoS and NLoS samples, one line per antenna."""
    c = labels[:, 2]
    los_idx = torch.nonzero(c == 0).flatten()
    nlos_idx = torch.nonzero(c == 1).flatten()
    rng = np.random.default_rng(SEED)
    pick_los = rng.choice(los_idx.numpy(), n_each, replace=False)
    pick_nlos = rng.choice(nlos_idx.numpy(), n_each, replace=False)

    fig, axes = plt.subplots(2, n_each, figsize=(5 * n_each, 6), sharey=True)
    for col, (i_los, i_nlos) in enumerate(zip(pick_los, pick_nlos)):
        for row, (idx, tag) in enumerate([(i_los, "LoS"), (i_nlos, "NLoS")]):
            ax = axes[row, col]
            mod = H[idx, 0].abs().numpy()  # (4, 1632)
            for ant in range(mod.shape[0]):
                ax.plot(mod[ant], lw=0.6, label=f"ant {ant}")
            x, y = labels[idx, 0], labels[idx, 1]
            ax.set_title(f"{tag}  sample {int(idx)}  (x={x:.1f}, y={y:.1f})")
            if row == 1:
                ax.set_xlabel("subcarrier index")
            if col == 0:
                ax.set_ylabel("|H|")
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig, "modulus_examples.png")


def plot_mean_power(H: torch.Tensor, labels: torch.Tensor):
    """Histogram of per-sample mean |H|^2 in dB, LoS vs NLoS."""
    power = (H.abs() ** 2).mean(dim=(1, 2, 3)).numpy()
    power_db = 10 * np.log10(power)
    c = labels[:, 2].numpy()
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(power_db.min(), power_db.max(), 80)
    ax.hist(power_db[c == 0], bins=bins, alpha=0.6, label="LoS (0)")
    ax.hist(power_db[c == 1], bins=bins, alpha=0.6, label="NLoS (1)")
    ax.set_xlabel("mean |H|^2 per sample [dB]")
    ax.set_ylabel("count")
    ax.set_title("Received power by class (training set)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_fig(fig, "mean_power_hist.png")


def main():
    H_tr, lab_tr = load_split("train_dl")
    H_va, lab_va = load_split("valid_dl")

    pos_tr = describe_split("train_dl", H_tr, lab_tr)
    pos_va = describe_split("valid_dl", H_va, lab_va)
    check_position_overlap(pos_tr, pos_va)

    print("\n=== is LoS/NLoS fixed per position? ===")
    is_los_per_position(lab_tr)

    plot_scenario(lab_tr)
    plot_modulus_examples(H_tr, lab_tr)
    plot_mean_power(H_tr, lab_tr)
    print(f"\nFigures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
