import argparse
import pickle
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors

from preprocess import prepare
from utils import (regression_metrics, print_regression, log_result, save_fig,
                   file_size, MODEL_DIR)

SEED = 0


def carve_tuning_split(n: int, frac: float = 0.2, seed: int = SEED):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_tune = int(frac * n)
    return idx[n_tune:], idx[:n_tune]


def knn_average(neigh_xy: np.ndarray, k: int) -> np.ndarray:
    """Mean position of the first k neighbours. neigh_xy is (N_query, K_max, 2), sorted by distance."""
    return neigh_xy[:, :k, :].mean(axis=1)


def fmt(m: dict) -> str:
    return (f"mean {m['mean_err']:.3f} m / median {m['median_err']:.3f} m / "
            f"p90 {m['p90_err']:.3f} m / R2 {m['r2']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", default="modulus")
    ap.add_argument("--n_taps", type=int, default=128)
    ap.add_argument("--scale", default="minmax")
    ap.add_argument("--mode", default="global")
    ap.add_argument("--K_grid", default="1,3,5,7,11,15,21")
    ap.add_argument("--alpha_grid", default="0.01,0.1,1,10,100")
    ap.add_argument("--skip_knn", action="store_true")
    ap.add_argument("--skip_ridge", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    tag = f"_{args.tag}" if args.tag else ""

    rep_kw = {"n_taps": args.n_taps} if args.rep == "delay" else {}
    prep_tag = f"{args.rep}" + (f"({args.n_taps} taps)" if rep_kw else "") + f", {args.scale}/{args.mode}"

    t0 = time.perf_counter()
    d = prepare(args.rep, args.scale, args.mode, flat=True, **rep_kw)
    X_tr, X_va = d["X_tr"].numpy(), d["X_va"].numpy()
    P_tr, P_va = d["xy_tr"].numpy(), d["xy_va"].numpy()
    print(f"features: {prep_tag} -> X_tr {X_tr.shape}, X_va {X_va.shape} "
          f"(prepared in {time.perf_counter() - t0:.1f} s)")

    fit_idx, tune_idx = carve_tuning_split(len(X_tr))
    X_fit, P_fit = X_tr[fit_idx], P_tr[fit_idx]
    X_tune, P_tune = X_tr[tune_idx], P_tr[tune_idx]
    print(f"tuning protocol: fit on {len(fit_idx)}, tune on {len(tune_idx)}, final test on {len(X_va)}\n")

    cdf_curves = {}
    fig_t, axes = plt.subplots(1, 2, figsize=(11, 4))

    # ---------------------------------------------------------------- constant baseline
    m0 = regression_metrics(P_va, np.tile(P_tr.mean(axis=0), (len(P_va), 1)))
    print_regression(m0, "VALID  constant baseline (mean position)")
    print()
    cdf_curves["constant (mean position)"] = np.sort(m0["dist"])
    log_result("T2", "constant baseline", "-", "predict mean (x, y)", fmt(m0), 0.0, 2, "16 B",
               "reference for R^2")

    # ---------------------------------------------------------------- KNN regression
    if not args.skip_knn:
        print("=== KNN regression: tuning K on the tuning split ===")
        K_grid = [int(k) for k in args.K_grid.split(",")]
        K_max = max(K_grid)
        t = time.perf_counter()
        nn = NearestNeighbors(n_neighbors=K_max).fit(X_fit)
        _, idx = nn.kneighbors(X_tune)
        print(f"  neighbour search for tuning split: {time.perf_counter() - t:.1f} s")
        neigh_xy = P_fit[idx]
        err_tune = []
        for K in K_grid:
            m = regression_metrics(P_tune, knn_average(neigh_xy, K))
            err_tune.append(m["mean_err"])
            print(f"  K={K:<3d} tune mean err {m['mean_err']:.3f} m  median {m['median_err']:.3f} m")
        best_K = K_grid[int(np.argmin(err_tune))]
        print(f"  best K = {best_K}\n")
        axes[0].plot(K_grid, err_tune, "o-")
        axes[0].set_xlabel("K")
        axes[0].set_ylabel("mean distance error on tuning split [m]")
        axes[0].set_title(f"KNN regression, best K = {best_K}")
        axes[0].grid(alpha=0.3)

        t = time.perf_counter()
        nn = NearestNeighbors(n_neighbors=best_K).fit(X_tr)
        train_time = time.perf_counter() - t
        t = time.perf_counter()
        _, idx = nn.kneighbors(X_va)
        pred_time = time.perf_counter() - t
        P_hat = knn_average(P_tr[idx], best_K)
        m = regression_metrics(P_va, P_hat)
        path = MODEL_DIR / f"task2_knn_{args.rep}{tag}.pkl"
        with open(path, "wb") as f:
            pickle.dump({"X": X_tr, "P": P_tr, "K": best_K}, f)
        size = file_size(path)
        print_regression(m, f"VALID  KNN regression, K={best_K}")
        print(f"train time {train_time:.2f} s (stores data) | predict {pred_time:.1f} s | "
              f"stored values {X_tr.size:,} | size {size / 1e6:.1f} MB\n")
        cdf_curves[f"KNN (K={best_K})"] = np.sort(m["dist"])
        log_result("T2", "KNN regression", prep_tag, f"K={best_K}, Euclidean, mean of neighbours",
                   fmt(m), train_time, f"0 (stores {X_tr.size:,})", size, f"predict {pred_time:.1f} s on 5000")

    # ---------------------------------------------------------------- ridge regression
    if not args.skip_ridge:
        print("=== ridge regression: tuning alpha on the tuning split ===")
        alpha_grid = [float(a) for a in args.alpha_grid.split(",")]
        err_tune = []
        for a in alpha_grid:
            t = time.perf_counter()
            reg = Ridge(alpha=a).fit(X_fit, P_fit)
            m = regression_metrics(P_tune, reg.predict(X_tune))
            err_tune.append(m["mean_err"])
            print(f"  alpha={a:<6g} tune mean err {m['mean_err']:.3f} m  median {m['median_err']:.3f} m  "
                  f"R2 {m['r2']:.4f}  ({time.perf_counter() - t:.1f} s)")
        best_a = alpha_grid[int(np.argmin(err_tune))]
        print(f"  best alpha = {best_a:g}\n")
        axes[1].plot(alpha_grid, err_tune, "o-")
        axes[1].set_xscale("log")
        axes[1].set_xlabel("alpha  (L2 penalty)")
        axes[1].set_ylabel("mean distance error on tuning split [m]")
        axes[1].set_title(f"Ridge regression, best alpha = {best_a:g}")
        axes[1].grid(alpha=0.3)

        t = time.perf_counter()
        reg = Ridge(alpha=best_a).fit(X_tr, P_tr)
        train_time = time.perf_counter() - t
        m = regression_metrics(P_va, reg.predict(X_va))
        n_params = reg.coef_.size + reg.intercept_.size
        path = MODEL_DIR / f"task2_ridge_{args.rep}{tag}.pkl"
        with open(path, "wb") as f:
            pickle.dump(reg, f)
        size = file_size(path)
        print_regression(m, f"VALID  ridge regression, alpha={best_a:g}")
        print(f"train time {train_time:.2f} s | params {n_params:,} | size {size / 1024:.1f} KB\n")
        cdf_curves[f"ridge (alpha={best_a:g})"] = np.sort(m["dist"])
        log_result("T2", "ridge regression", prep_tag, f"alpha={best_a:g}", fmt(m),
                   train_time, n_params, size)

    fig_t.tight_layout()
    save_fig(fig_t, f"task2_ml_tuning_{args.rep}{tag}.png")

    # error CDF on the validation file
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, errs in cdf_curves.items():
        ax.plot(errs, np.arange(1, len(errs) + 1) / len(errs), label=name)
    ax.set_xlabel("distance error [m]")
    ax.set_ylabel("fraction of validation samples with error <= d")
    ax.set_title(f"Task 2 error CDF  ({prep_tag})")
    ax.set_xlim(left=0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_fig(fig, f"task2_ml_cdf_{args.rep}{tag}.png")
    print(f"figures saved: results/figures/task2_ml_tuning_{args.rep}{tag}.png, task2_ml_cdf_{args.rep}{tag}.png")


if __name__ == "__main__":
    main()
