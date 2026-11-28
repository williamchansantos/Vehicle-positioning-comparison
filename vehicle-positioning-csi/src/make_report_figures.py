import pickle

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors

from preprocess import prepare
from mlp import MLP, predict
from utils import regression_metrics, print_regression, save_fig, MODEL_DIR

SEED = 0


def main():
    curves = {}

    # all final models use modulus features with z-score per-feature scaling
    d = prepare("modulus", "zscore", "per_feature", flat=True)
    X_va = d["X_va"].numpy()
    P_tr, P_va = d["xy_tr"].numpy(), d["xy_va"].numpy()

    m = regression_metrics(P_va, np.tile(P_tr.mean(axis=0), (len(P_va), 1)))
    print_regression(m, "constant (mean position)")
    curves["constant (mean position)"] = np.sort(m["dist"])

    with open(MODEL_DIR / "task2_ridge_modulus_zscore.pkl", "rb") as f:
        ridge = pickle.load(f)
    m = regression_metrics(P_va, ridge.predict(X_va))
    print_regression(m, f"ridge (alpha={ridge.alpha:g})")
    curves[f"ridge (alpha={ridge.alpha:g})"] = np.sort(m["dist"])

    with open(MODEL_DIR / "task2_knn_modulus_zscore.pkl", "rb") as f:
        knn = pickle.load(f)
    nn = NearestNeighbors(n_neighbors=knn["K"]).fit(knn["X"])
    _, idx = nn.kneighbors(X_va)
    m = regression_metrics(P_va, knn["P"][idx].mean(axis=1))
    print_regression(m, f"KNN (K={knn['K']})")
    curves[f"KNN (K={knn['K']})"] = np.sort(m["dist"])

    # the MLP additionally used standardised targets
    X_va_t, P_tr_t = d["X_va"], d["xy_tr"]
    # same 80/20 carve as task2_ann.py so the target mean / std match the ones used in training
    rng = np.random.default_rng(SEED)
    fit_idx = rng.permutation(len(P_tr_t))[int(0.2 * len(P_tr_t)):]
    t_mean, t_std = P_tr_t[fit_idx].mean(dim=0), P_tr_t[fit_idx].std(dim=0)

    hidden = [256, 64]
    model = MLP(X_va_t.shape[1], hidden, 2, "relu")
    model.load_state_dict(torch.load(MODEL_DIR / "task2_mlp_modulus_256-64_relu.pt"))
    P_hat = (predict(model, X_va_t) * t_std + t_mean).numpy()
    m = regression_metrics(P_va, P_hat)
    print_regression(m, f"MLP {hidden} relu")
    curves[f"MLP {hidden} ReLU"] = np.sort(m["dist"])

    fig, ax = plt.subplots(figsize=(7, 4))
    for label, errs in curves.items():
        ax.plot(errs, np.arange(1, len(errs) + 1) / len(errs), label=label)
    ax.set_xlabel("distance error [m]")
    ax.set_ylabel("fraction of validation samples with error <= d")
    ax.set_title("Task 2: error CDF of all models on the validation set")
    ax.set_xlim(0, 25)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "task2_cdf_all_models.png")

    ax.set_xlim(0, 6)
    ax.set_title("Task 2: error CDF, zoom on 0-6 m")
    ax.legend(loc="lower right")
    save_fig(fig, "task2_cdf_all_models_zoom.png")
    print("figures saved: results/figures/task2_cdf_all_models.png, task2_cdf_all_models_zoom.png")


if __name__ == "__main__":
    main()
