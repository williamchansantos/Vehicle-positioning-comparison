import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "results" / "figures"
MODEL_DIR = ROOT / "results" / "models"
RESULTS_MD = ROOT / "results" / "results.md"
for d in (FIG_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- metrics
def classification_metrics(y_true, y_pred, positive: int = 1) -> dict:
    """Accuracy, precision, recall, F1 and confusion matrix [[TN, FP], [FN, TP]]. NLoS (1) is positive."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_pred == positive) & (y_true == positive)).sum())
    tn = int(((y_pred != positive) & (y_true != positive)).sum())
    fp = int(((y_pred == positive) & (y_true != positive)).sum())
    fn = int(((y_pred != positive) & (y_true == positive)).sum())
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(accuracy=acc, precision=prec, recall=rec, f1=f1,
                confusion=np.array([[tn, fp], [fn, tp]]))


def print_classification(m: dict, title: str = ""):
    if title:
        print(f"--- {title} ---")
    print(f"accuracy  {m['accuracy']:.4f}")
    print(f"precision {m['precision']:.4f}   (of the samples called NLoS, how many really are)")
    print(f"recall    {m['recall']:.4f}   (of the real NLoS samples, how many we caught)")
    print(f"F1        {m['f1']:.4f}")
    tn, fp = m["confusion"][0]
    fn, tp = m["confusion"][1]
    print("confusion matrix (rows = truth, cols = prediction)")
    print(f"               pred LoS   pred NLoS")
    print(f"  true LoS   {tn:9d} {fp:11d}")
    print(f"  true NLoS  {fn:9d} {tp:11d}")


def regression_metrics(xy_true, xy_pred) -> dict:
    """Distance error (Euclidean, metres): mean / median / 90th percentile, plus MSE and R^2."""
    xy_true = np.asarray(xy_true, dtype=float)
    xy_pred = np.asarray(xy_pred, dtype=float)
    dist = np.linalg.norm(xy_true - xy_pred, axis=1)
    mse = float(((xy_true - xy_pred) ** 2).mean())
    var = float(((xy_true - xy_true.mean(axis=0)) ** 2).mean())
    return dict(mean_err=float(dist.mean()), median_err=float(np.median(dist)),
                p90_err=float(np.percentile(dist, 90)), mse=mse, r2=1 - mse / var, dist=dist)


def print_regression(m: dict, title: str = ""):
    if title:
        print(f"--- {title} ---")
    print(f"mean distance error   {m['mean_err']:.3f} m")
    print(f"median distance error {m['median_err']:.3f} m")
    print(f"90th-percentile error {m['p90_err']:.3f} m")
    print(f"MSE {m['mse']:.4f}   R^2 {m['r2']:.4f}")


# ---------------------------------------------------------------- results table
def log_result(task: str, model: str, preprocessing: str, config: str, metrics: str,
               train_time_s: float, n_params, size_on_disk, notes: str = ""):
    """Append one row to results/results.md."""
    if isinstance(size_on_disk, (int, float)):
        size_on_disk = f"{size_on_disk / 1024:.1f} KB" if size_on_disk < 1e6 else f"{size_on_disk / 1e6:.2f} MB"
    if isinstance(n_params, (int, float)):
        n_params = f"{int(n_params):,}"
    row = (f"| {task} | {model} | {preprocessing} | {config} | {metrics} | "
           f"{train_time_s:.2f} | {n_params} | {size_on_disk} | {notes} |\n")
    with open(RESULTS_MD, "a", encoding="utf-8") as f:
        f.write(row)
    print(f"logged to {RESULTS_MD.name}: {row.strip()}")


# ---------------------------------------------------------------- files
def save_fig(fig, name: str, retries: int = 5):
    """Save to results/figures/<name>. Retries because OneDrive can briefly lock the file while syncing."""
    for attempt in range(retries):
        try:
            fig.savefig(FIG_DIR / name, dpi=150)
            plt.close(fig)
            return
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(1.0)


def file_size(path) -> int:
    return os.path.getsize(path)
