import time

import matplotlib.pyplot as plt
import numpy as np

from preprocess import load_train_valid, rep_mean_power_db, split_labels
from utils import classification_metrics, print_classification, log_result, save_fig


def choose_threshold_crossing(p_los: np.ndarray, p_nlos: np.ndarray):
    grid = np.linspace(min(p_los.min(), p_nlos.min()), max(p_los.max(), p_nlos.max()), 2000)
    cdf_los = np.searchsorted(np.sort(p_los), grid, side="right") / len(p_los)          # P(LoS power <= t)
    ccdf_nlos = 1 - np.searchsorted(np.sort(p_nlos), grid, side="right") / len(p_nlos)  # P(NLoS power > t)
    k = int(np.argmin(np.abs(cdf_los - ccdf_nlos)))
    return grid[k], grid, cdf_los, ccdf_nlos


def choose_threshold_accuracy(power: np.ndarray, cls: np.ndarray):
    grid = np.linspace(power.min(), power.max(), 2000)
    best_t, best_acc = grid[0], 0.0
    for t in grid:
        acc = ((power < t).astype(int) == cls).mean()
        if acc > best_acc:
            best_t, best_acc = t, acc
    return best_t, best_acc


def main():
    t0 = time.perf_counter()
    H_tr, y_tr, H_va, y_va = load_train_valid()
    p_tr = rep_mean_power_db(H_tr).flatten().numpy()
    p_va = rep_mean_power_db(H_va).flatten().numpy()
    del H_tr, H_va
    _, c_tr = split_labels(y_tr)
    _, c_va = split_labels(y_va)
    c_tr, c_va = c_tr.numpy(), c_va.numpy()

    t_cross, grid, cdf_los, ccdf_nlos = choose_threshold_crossing(p_tr[c_tr == 0], p_tr[c_tr == 1])
    t_acc, acc_tr = choose_threshold_accuracy(p_tr, c_tr)
    fit_time = time.perf_counter() - t0
    print(f"threshold (CDF/CCDF crossing)   : {t_cross:.2f} dB")
    print(f"threshold (max train accuracy)  : {t_acc:.2f} dB  (train acc {acc_tr:.4f})")
    print(f"'fit' time: {fit_time:.2f} s\n")

    for name, t in [("crossing", t_cross), ("max-acc", t_acc)]:
        pred = (p_va < t).astype(int)
        m = classification_metrics(c_va, pred)
        print_classification(m, f"valid, threshold = {t:.2f} dB ({name})")
        print()
        log_result("T1", "power threshold", "mean |H|^2 (dB)", f"t={t:.2f} dB ({name})",
                   f"acc {m['accuracy']:.4f} / P {m['precision']:.3f} / R {m['recall']:.3f} / F1 {m['f1']:.3f}",
                   fit_time, 1, "8 B", "baseline")

    m0 = classification_metrics(c_va, np.zeros_like(c_va))
    print_classification(m0, "valid, always predict LoS (majority class)")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(grid, cdf_los, label="CDF of LoS power  P(power <= t | LoS)")
    ax.plot(grid, ccdf_nlos, label="CCDF of NLoS power  P(power > t | NLoS)")
    ax.axvline(t_cross, color="k", ls="--", lw=1, label=f"crossing t = {t_cross:.1f} dB")
    ax.axvline(t_acc, color="gray", ls=":", lw=1, label=f"max-acc t = {t_acc:.1f} dB")
    ax.set_xlabel("mean |H|^2 per sample [dB]")
    ax.set_ylabel("probability")
    ax.set_title("Power-threshold baseline (training set)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_fig(fig, "task1_baseline_cdf.png")
    print("\nfigure saved: results/figures/task1_baseline_cdf.png")


if __name__ == "__main__":
    main()
