import argparse
import pickle
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

from preprocess import prepare
from utils import (classification_metrics, print_classification, log_result, save_fig,
                   file_size, MODEL_DIR)

SEED = 0


def carve_tuning_split(n: int, frac: float = 0.2, seed: int = SEED):
    """Shuffle indices and return (fit indices, tuning indices)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_tune = int(frac * n)
    return idx[n_tune:], idx[:n_tune]


def knn_votes(neigh_labels: np.ndarray, k: int) -> np.ndarray:
    """Majority vote over the first k neighbours (sorted by distance). Ties go to NLoS."""
    return (neigh_labels[:, :k].mean(axis=1) >= 0.5).astype(int)


def best_threshold_f1(prob: np.ndarray, y: np.ndarray):
    """Decision threshold on the predicted probability that maximises F1."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        f1 = classification_metrics(y, (prob >= t).astype(int))["f1"]
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return best_t, best_f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", default="modulus", help="modulus | real_imag | mod_phase | delay")
    ap.add_argument("--n_taps", type=int, default=128, help="only for --rep delay")
    ap.add_argument("--scale", default="minmax", help="minmax | zscore")
    ap.add_argument("--mode", default="global", help="global | per_feature")
    ap.add_argument("--C_grid", default="0.01,0.1,1,10")
    ap.add_argument("--K_grid", default="1,3,5,7,11,15,21")
    ap.add_argument("--skip_logreg", action="store_true")
    ap.add_argument("--skip_knn", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for saved model / figure names")
    args = ap.parse_args()
    tag = f"_{args.tag}" if args.tag else ""

    rep_kw = {"n_taps": args.n_taps} if args.rep == "delay" else {}
    prep_tag = f"{args.rep}" + (f"({args.n_taps} taps)" if rep_kw else "") + f", {args.scale}/{args.mode}"

    t0 = time.perf_counter()
    d = prepare(args.rep, args.scale, args.mode, flat=True, **rep_kw)
    X_tr, X_va = d["X_tr"].numpy(), d["X_va"].numpy()
    y_tr, y_va = d["c_tr"].numpy(), d["c_va"].numpy()
    print(f"features: {prep_tag}  ->  X_tr {X_tr.shape}, X_va {X_va.shape}  "
          f"(prepared in {time.perf_counter() - t0:.1f} s)")

    fit_idx, tune_idx = carve_tuning_split(len(X_tr))
    X_fit, y_fit = X_tr[fit_idx], y_tr[fit_idx]
    X_tune, y_tune = X_tr[tune_idx], y_tr[tune_idx]
    print(f"tuning protocol: fit on {len(fit_idx)}, tune on {len(tune_idx)}, final test on {len(X_va)}\n")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # ---------------------------------------------------------------- logistic regression
    if not args.skip_logreg:
        print("=== logistic regression: tuning C on the tuning split ===")
        C_grid = [float(c) for c in args.C_grid.split(",")]
        f1_tune = []
        for C in C_grid:
            t = time.perf_counter()
            clf = LogisticRegression(C=C, max_iter=2000, random_state=SEED)
            clf.fit(X_fit, y_fit)
            m = classification_metrics(y_tune, clf.predict(X_tune))
            f1_tune.append(m["f1"])
            print(f"  C={C:<6g} tune F1 {m['f1']:.4f}  acc {m['accuracy']:.4f}  "
                  f"iters {clf.n_iter_[0]:4d}  ({time.perf_counter() - t:.1f} s)")
        best_C = C_grid[int(np.argmax(f1_tune))]
        axes[0].plot(C_grid, f1_tune, "o-")
        axes[0].set_xscale("log")
        axes[0].set_xlabel("C  (= 1 / regularisation strength)")
        axes[0].set_ylabel("F1 on tuning split")
        axes[0].set_title(f"Logistic regression, best C = {best_C:g}")
        axes[0].grid(alpha=0.3)

        clf = LogisticRegression(C=best_C, max_iter=2000, random_state=SEED).fit(X_fit, y_fit)
        thr, thr_f1 = best_threshold_f1(clf.predict_proba(X_tune)[:, 1], y_tune)
        print(f"  best C = {best_C:g};  tuned decision threshold = {thr:.2f} (tune F1 {thr_f1:.4f})\n")

        t = time.perf_counter()
        clf = LogisticRegression(C=best_C, max_iter=2000, random_state=SEED).fit(X_tr, y_tr)
        train_time = time.perf_counter() - t
        prob_va = clf.predict_proba(X_va)[:, 1]
        n_params = clf.coef_.size + clf.intercept_.size
        path = MODEL_DIR / f"task1_logreg_{args.rep}{tag}.pkl"
        with open(path, "wb") as f:
            pickle.dump(clf, f)
        size = file_size(path)

        for name, r in [("threshold 0.5", 0.5), (f"threshold {thr:.2f} (tuned)", thr)]:
            m = classification_metrics(y_va, (prob_va >= r).astype(int))
            print_classification(m, f"VALID  logistic regression, C={best_C:g}, {name}")
            print(f"train time {train_time:.2f} s | params {n_params:,} | size {size / 1024:.1f} KB\n")
            log_result("T1", "logistic regression", prep_tag, f"C={best_C:g}, {name}",
                       f"acc {m['accuracy']:.4f} / P {m['precision']:.3f} / R {m['recall']:.3f} / F1 {m['f1']:.3f}",
                       train_time, n_params, size)

    # ---------------------------------------------------------------- KNN
    if not args.skip_knn:
        print("=== KNN: tuning K on the tuning split ===")
        K_grid = [int(k) for k in args.K_grid.split(",")]
        K_max = max(K_grid)
        # find the K_max nearest neighbours once; every smaller K is a prefix of that list
        t = time.perf_counter()
        nn = NearestNeighbors(n_neighbors=K_max).fit(X_fit)
        _, idx = nn.kneighbors(X_tune)
        print(f"  neighbour search for tuning split: {time.perf_counter() - t:.1f} s")
        neigh_lab = y_fit[idx]
        f1_tune = []
        for K in K_grid:
            m = classification_metrics(y_tune, knn_votes(neigh_lab, K))
            f1_tune.append(m["f1"])
            print(f"  K={K:<3d} tune F1 {m['f1']:.4f}  acc {m['accuracy']:.4f}")
        best_K = K_grid[int(np.argmax(f1_tune))]
        print(f"  best K = {best_K}\n")
        axes[1].plot(K_grid, f1_tune, "o-")
        axes[1].set_xlabel("K  (number of neighbours)")
        axes[1].set_ylabel("F1 on tuning split")
        axes[1].set_title(f"KNN, best K = {best_K}")
        axes[1].grid(alpha=0.3)

        t = time.perf_counter()
        nn = NearestNeighbors(n_neighbors=best_K).fit(X_tr)
        train_time = time.perf_counter() - t
        t = time.perf_counter()
        _, idx = nn.kneighbors(X_va)
        pred_time = time.perf_counter() - t
        pred_va = knn_votes(y_tr[idx], best_K)
        m = classification_metrics(y_va, pred_va)
        stored = X_tr.size  # KNN has no learned weights; the model is the stored training set
        path = MODEL_DIR / f"task1_knn_{args.rep}{tag}.pkl"
        with open(path, "wb") as f:
            pickle.dump({"X": X_tr, "y": y_tr, "K": best_K}, f)
        size = file_size(path)
        print_classification(m, f"VALID  KNN, K={best_K}")
        print(f"train time {train_time:.2f} s (just stores data) | predict time {pred_time:.1f} s | "
              f"learned params 0, stored values {stored:,} | size {size / 1e6:.1f} MB\n")
        log_result("T1", "KNN", prep_tag, f"K={best_K}, Euclidean",
                   f"acc {m['accuracy']:.4f} / P {m['precision']:.3f} / R {m['recall']:.3f} / F1 {m['f1']:.3f}",
                   train_time, f"0 (stores {stored:,})", size,
                   f"predict {pred_time:.1f} s on 5000")

    fig.tight_layout()
    save_fig(fig, f"task1_ml_tuning_{args.rep}{tag}.png")
    print(f"figure saved: results/figures/task1_ml_tuning_{args.rep}{tag}.png")


if __name__ == "__main__":
    main()
