import argparse
import copy
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from preprocess import prepare
from mlp import MLP, train, predict, count_params
from utils import (classification_metrics, print_classification, log_result, save_fig,
                   file_size, MODEL_DIR)

SEED = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", default="modulus")
    ap.add_argument("--n_taps", type=int, default=128)
    ap.add_argument("--scale", default="minmax")
    ap.add_argument("--mode", default="global")
    ap.add_argument("--hidden", default="256,64", help="comma-separated hidden widths")
    ap.add_argument("--act", default="relu", help="relu | tanh | sigmoid")
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=30, help="epoch budget for the tuning run")
    ap.add_argument("--wd", type=float, default=0.0, help="L2 weight decay")
    ap.add_argument("--retrain", action="store_true",
                    help="retrain on all training data for the chosen epochs instead of keeping the best-epoch weights")
    ap.add_argument("--tag", default="", help="suffix for saved model / figure names")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    hidden = [int(h) for h in args.hidden.split(",") if h]
    run_name = f"{args.rep}_{'-'.join(map(str, hidden))}_{args.act}" + (f"_{args.tag}" if args.tag else "")
    rep_kw = {"n_taps": args.n_taps} if args.rep == "delay" else {}
    prep_tag = f"{args.rep}" + (f"({args.n_taps} taps)" if rep_kw else "") + f", {args.scale}/{args.mode}"
    cfg_tag = f"MLP {hidden} {args.act}, lr {args.lr}, batch {args.batch}, wd {args.wd}"

    d = prepare(args.rep, args.scale, args.mode, flat=True, **rep_kw)
    X_tr, X_va = d["X_tr"], d["X_va"]
    y_tr, y_va = d["c_tr"].float().unsqueeze(1), d["c_va"].float().unsqueeze(1)
    in_dim = X_tr.shape[1]
    print(f"features: {prep_tag} -> in_dim {in_dim};  model: {cfg_tag}")

    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(X_tr))
    n_tune = int(0.2 * len(X_tr))
    tune_idx, fit_idx = idx[:n_tune], idx[n_tune:]
    X_fit, y_fit = X_tr[fit_idx], y_tr[fit_idx]
    X_tune, y_tune = X_tr[tune_idx], y_tr[tune_idx]

    loss_fn = nn.BCEWithLogitsLoss()  # sigmoid + binary cross-entropy in one numerically stable step
    best_state = {"f1": -1.0, "weights": None}

    def tune_eval(model):
        logits = predict(model, X_tune)
        loss = loss_fn(logits, y_tune).item()
        pred = (torch.sigmoid(logits) >= 0.5).int().flatten().numpy()
        m = classification_metrics(y_tune.flatten().numpy(), pred)
        if m["f1"] > best_state["f1"]:
            best_state["f1"] = m["f1"]
            best_state["weights"] = copy.deepcopy(model.state_dict())
        return {"tune_loss": loss, "tune_f1": m["f1"], "tune_acc": m["accuracy"]}

    def new_model():
        torch.manual_seed(SEED)  # identical initial weights for every network built here
        return MLP(in_dim, hidden, 1, args.act)

    # tuning run
    print(f"\n=== tuning run: fit on {len(fit_idx)}, monitor {len(tune_idx)} ===")
    model = new_model()
    print(f"parameters: {count_params(model):,}")
    hist = train(model, X_fit, y_fit, loss_fn, args.epochs, args.lr, args.batch, args.wd, SEED, tune_eval)
    best = max(hist, key=lambda r: r["tune_f1"])
    best_epochs = best["epoch"]
    print(f"best epoch by tuning F1: {best_epochs}  (tune F1 {best['tune_f1']:.4f})")

    # final model
    if args.retrain:
        print(f"\n=== final run: retrain on all {len(X_tr)} for {best_epochs} epochs ===")
        model = new_model()
        t0 = time.perf_counter()
        train(model, X_tr, y_tr, loss_fn, best_epochs, args.lr, args.batch, args.wd, SEED, verbose=False)
        train_time = time.perf_counter() - t0
        protocol = "retrain"
    else:
        print(f"\n=== final model: network saved at epoch {best_epochs} of the tuning run ===")
        model = new_model()
        model.load_state_dict(best_state["weights"])
        train_time = hist[best_epochs - 1]["time"]
        protocol = "ckpt"

    # decision threshold chosen on the tuning split
    prob_tune = torch.sigmoid(predict(model, X_tune)).flatten().numpy()
    y_tune_np = y_tune.flatten().numpy()
    thr, thr_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        f1 = classification_metrics(y_tune_np, (prob_tune >= t).astype(int))["f1"]
        if f1 > thr_f1:
            thr, thr_f1 = t, f1
    print(f"tuned decision threshold: {thr:.2f} (tune F1 {thr_f1:.4f})")

    n_params = count_params(model)
    path = MODEL_DIR / f"task1_mlp_{run_name}.pt"
    torch.save(model.state_dict(), path)
    size = file_size(path)

    prob_va = torch.sigmoid(predict(model, X_va)).flatten().numpy()
    y_va_np = y_va.flatten().numpy()
    for name, r in [("threshold 0.5", 0.5), (f"threshold {thr:.2f} (tuned)", thr)]:
        m = classification_metrics(y_va_np, (prob_va >= r).astype(int))
        print_classification(m, f"VALID  {cfg_tag}, {best_epochs} epochs, {name}")
        print(f"train time {train_time:.1f} s | params {n_params:,} | size {size / 1024:.1f} KB\n")
        log_result("T1", "MLP", prep_tag, f"{hidden} {args.act}, lr {args.lr}, b{args.batch}, "
                   f"wd {args.wd}, {best_epochs} ep ({protocol}), {name}",
                   f"acc {m['accuracy']:.4f} / P {m['precision']:.3f} / R {m['recall']:.3f} / F1 {m['f1']:.3f}",
                   train_time, n_params, size)

    # learning curves
    ep = [r["epoch"] for r in hist]
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(ep, [r["train_loss"] for r in hist], label="train loss (fit split)")
    ax1.plot(ep, [r["tune_loss"] for r in hist], label="tuning loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("binary cross-entropy")
    ax1.axvline(best_epochs, color="k", ls="--", lw=1, label=f"chosen epochs = {best_epochs}")
    ax2 = ax1.twinx()
    ax2.plot(ep, [r["tune_f1"] for r in hist], color="tab:green", ls=":", label="tuning F1")
    ax2.set_ylabel("F1")
    lines = ax1.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax1.legend(lines[0] + lines2[0], lines[1] + lines2[1], fontsize=8, loc="center right")
    ax1.set_title(f"Task 1 MLP {hidden} {args.act}, lr {args.lr}")
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fname = f"task1_mlp_curves_{run_name}.png"
    save_fig(fig, fname)
    print(f"figure saved: results/figures/{fname}")


if __name__ == "__main__":
    main()
