import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from utils import save_fig, FIG_DIR

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

SEED = 0
torch.manual_seed(SEED)
np.random.seed(SEED)

COL_X, COL_Y, COL_CLASS = 0, 1, 2


# ---------------------------------------------------------------- loading
def load_split(name: str):
    """Return (H, labels) from data/<name>.pt. The files pickle a DataLoader, hence weights_only=False."""
    path = DATA_DIR / f"{name}.pt"
    if not path.exists():
        sys.exit(f"Missing {path}. Download it from the link in docs/Project1.pdf.")
    loader = torch.load(path, weights_only=False)
    H, labels = loader.dataset.tensors
    return H, labels


def load_train_valid():
    H_tr, y_tr = load_split("train_dl")
    H_va, y_va = load_split("valid_dl")
    return H_tr, y_tr, H_va, y_va


# ---------------------------------------------------------------- complex -> real
def rep_modulus(H: torch.Tensor) -> torch.Tensor:
    """|H|  -> (N, 1, 4, 1632)"""
    return H.abs().float()


def rep_real_imag(H: torch.Tensor) -> torch.Tensor:
    """Real and imaginary parts as two channels  -> (N, 2, 4, 1632)"""
    return torch.cat([H.real, H.imag], dim=1).float()


def rep_mod_phase(H: torch.Tensor) -> torch.Tensor:
    """Modulus and phase angle as two channels  -> (N, 2, 4, 1632)"""
    return torch.cat([H.abs(), torch.angle(H)], dim=1).float()


def rep_delay_profile(H: torch.Tensor, n_taps: int | None = None) -> torch.Tensor:
    """
    Power-delay profile: |IFFT| along the subcarrier axis, optionally truncated to the first
    n_taps delays (the late taps carry almost no energy)  -> (N, 1, 4, n_taps or 1632)
    """
    h = torch.fft.ifft(H, dim=-1).abs().float()
    if n_taps is not None:
        h = h[..., :n_taps]
    return h


def rep_mean_power_db(H: torch.Tensor) -> torch.Tensor:
    """Mean |H|^2 per sample in dB, as (N, 1, 1, 1). Used by the power-threshold baseline."""
    p = (H.abs() ** 2).mean(dim=(1, 2, 3))
    return (10 * torch.log10(p)).float().reshape(-1, 1, 1, 1)


REPRESENTATIONS = {
    "modulus": rep_modulus,
    "real_imag": rep_real_imag,
    "mod_phase": rep_mod_phase,
    "delay": rep_delay_profile,
    "mean_power_db": rep_mean_power_db,
}


def make_features(H: torch.Tensor, rep: str, **kwargs) -> torch.Tensor:
    if rep not in REPRESENTATIONS:
        raise ValueError(f"unknown representation {rep!r}; choose from {list(REPRESENTATIONS)}")
    return REPRESENTATIONS[rep](H, **kwargs)


# ---------------------------------------------------------------- scaling
class Scaler:
    """
    method: "minmax" -> (x - min) / (max - min)      "zscore" -> (x - mean) / std
    mode:   "global" -> one statistic for the whole tensor
            "per_feature" -> one statistic per (channel, antenna, subcarrier) position
    Fit on the training tensor, then transform any split with the same statistics.
    """

    def __init__(self, method: str = "minmax", mode: str = "global"):
        assert method in ("minmax", "zscore")
        assert mode in ("global", "per_feature")
        self.method, self.mode = method, mode
        self.a = None  # offset (min or mean)
        self.b = None  # scale  (max - min or std)

    def fit(self, X: torch.Tensor):
        X = X.float()
        dims = None if self.mode == "global" else 0
        keep = self.mode == "per_feature"
        if self.method == "minmax":
            self.a = X.amin(dim=dims, keepdim=keep)
            self.b = X.amax(dim=dims, keepdim=keep) - self.a
        else:
            self.a = X.mean(dim=dims, keepdim=keep)
            self.b = X.std(dim=dims, keepdim=keep)
        self.b = torch.where(self.b == 0, torch.ones_like(self.b), self.b)  # constant features
        return self

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        return (X.float() - self.a) / self.b

    def fit_transform(self, X: torch.Tensor) -> torch.Tensor:
        return self.fit(X).transform(X)


# ---------------------------------------------------------------- shape helpers
def flatten(X: torch.Tensor) -> torch.Tensor:
    return X.reshape(X.shape[0], -1)


def split_labels(labels: torch.Tensor):
    """labels (N, 3) -> xy (N, 2) float, cls (N,) long"""
    xy = labels[:, [COL_X, COL_Y]].float()
    cls = labels[:, COL_CLASS].long()
    return xy, cls


def prepare(rep: str, method: str = "minmax", mode: str = "global",
            flat: bool = True, **rep_kwargs):
    """load -> representation -> scaler fitted on train -> flatten. Returns a dict of tensors."""
    H_tr, y_tr, H_va, y_va = load_train_valid()
    X_tr = make_features(H_tr, rep, **rep_kwargs)
    X_va = make_features(H_va, rep, **rep_kwargs)
    del H_tr, H_va

    scaler = Scaler(method, mode).fit(X_tr)
    X_tr, X_va = scaler.transform(X_tr), scaler.transform(X_va)
    if flat:
        X_tr, X_va = flatten(X_tr), flatten(X_va)

    xy_tr, c_tr = split_labels(y_tr)
    xy_va, c_va = split_labels(y_va)
    return dict(X_tr=X_tr, X_va=X_va, xy_tr=xy_tr, c_tr=c_tr, xy_va=xy_va, c_va=c_va, scaler=scaler)


# ---------------------------------------------------------------- summary run
def plot_delay_profiles(H: torch.Tensor, labels: torch.Tensor, n_each: int = 3, n_taps: int = 128):
    c = labels[:, COL_CLASS]
    rng = np.random.default_rng(SEED)
    pick_los = rng.choice(torch.nonzero(c == 0).flatten().numpy(), n_each, replace=False)
    pick_nlos = rng.choice(torch.nonzero(c == 1).flatten().numpy(), n_each, replace=False)
    pdp = rep_delay_profile(H, n_taps=n_taps)

    fig, axes = plt.subplots(2, n_each, figsize=(5 * n_each, 6), sharey=True)
    for col, (i_los, i_nlos) in enumerate(zip(pick_los, pick_nlos)):
        for row, (idx, tag) in enumerate([(i_los, "LoS"), (i_nlos, "NLoS")]):
            ax = axes[row, col]
            prof = pdp[idx, 0].numpy()
            for ant in range(prof.shape[0]):
                ax.plot(prof[ant], lw=0.8, label=f"ant {ant}")
            ax.set_title(f"{tag}  sample {int(idx)}  (x={labels[idx, 0]:.1f}, y={labels[idx, 1]:.1f})")
            if row == 1:
                ax.set_xlabel("delay tap")
            if col == 0:
                ax.set_ylabel("|h(tau)|")
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig, "delay_profile_examples.png")


def main():
    t0 = time.perf_counter()
    H_tr, y_tr, H_va, y_va = load_train_valid()
    print(f"loaded both splits in {time.perf_counter() - t0:.1f} s")

    print("\n=== representations (train split) ===")
    print(f"{'name':16s} {'shape (N,C,A,L)':>22s} {'flat dim':>9s} {'MB':>8s} {'time s':>7s}")
    for name in REPRESENTATIONS:
        kw = {"n_taps": 128} if name == "delay" else {}
        t = time.perf_counter()
        X = make_features(H_tr, name, **kw)
        dt = time.perf_counter() - t
        mb = X.numel() * 4 / 1e6
        label = name + ("(128 taps)" if kw else "")
        print(f"{label:16s} {str(tuple(X.shape)):>22s} {flatten(X).shape[1]:9d} {mb:8.1f} {dt:7.2f}")

    # how much delay-profile energy is in the first K taps (justifies truncating to 128)
    full = rep_delay_profile(H_tr) ** 2
    cum = full.sum(dim=(0, 1, 2)).cumsum(0)
    cum = cum / cum[-1]
    print("\n=== delay profile: cumulative energy in first K taps ===")
    for k in (16, 32, 64, 128, 256):
        print(f"  K={k:4d}: {100 * cum[k - 1]:.2f} %")
    del full

    print("\n=== scaling |H| (fit on train, applied to valid) ===")
    X_tr, X_va = rep_modulus(H_tr), rep_modulus(H_va)
    for method, mode in [("minmax", "global"), ("minmax", "per_feature"),
                         ("zscore", "global"), ("zscore", "per_feature")]:
        sc = Scaler(method, mode).fit(X_tr)
        A, B = sc.transform(X_tr), sc.transform(X_va)
        tag = f"{method}/{mode}"
        print(f"  {tag:28s} train [{A.min():7.3f}, {A.max():7.3f}] mean {A.mean():6.3f} | "
              f"valid [{B.min():7.3f}, {B.max():7.3f}] mean {B.mean():6.3f}")

    plot_delay_profiles(H_tr, y_tr)
    print(f"\nFigure saved to {FIG_DIR / 'delay_profile_examples.png'}")


if __name__ == "__main__":
    main()
