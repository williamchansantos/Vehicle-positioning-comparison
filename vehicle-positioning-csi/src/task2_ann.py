import argparse
import copy
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from preprocess import prepare
from mlp import MLP, train, predict, count_params
from utils import (regression_metrics, print_regression, log_result, save_fig,
                   file_size, MODEL_DIR)

SEED = 0


def fmt(m: dict) -> str:
    return (f"mean {m['mean_err']:.3f} m / median {m['median_err']:.3f} m / "
            f"p90 {m['p90_err']:.3f} m / R2 {m['r2']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", default="modulus")
    ap.add_argument("--n_taps", type=int, default=128)
    ap.add_argument("--scale", default="minmax")
    ap.add_argument("--mode", default="global")
    ap.add_argument("--hidden", default="256,64")
    ap.add_argument("--act", default="relu")
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--raw_targets", action="store_true", help="train on metres directly")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for saved model / figure names")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    hidden = [int(h) for h in args.hidden.split(",") if h]
    run_name = f"{args.rep}_{'-'.join(map(str, hidden))}_{args.act}" + (f"_{args.tag}" if args.tag else "")
    rep_kw = {"n_taps": args.n_taps} if args.rep == "delay" else {}
    prep_tag = f"{args.rep}" + (f"({args.n_taps} taps)" if rep_kw else "") + f", {args.scale}/{args.mode}"
    tgt_tag = "raw targets" if args.raw_targets else "std targets"
    cfg_tag = f"MLP {hidden} {args.act}, lr {args.lr}, batch {args.batch}, wd {args.wd}, {tgt_tag}"

    d = prepare(args.rep, args.scale, args.mode, flat=True, **rep_kw)
    X_tr, X_va = d["X_tr"], d["X_va"]
    P_tr, P_va = d["xy_tr"], d["xy_va"]
    in_dim = X_tr.shape[1]
    print(f"features: {prep_tag} -> in_dim {in_dim};  model: {cfg_tag}")

    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(X_tr))
    n_tune = int(0.2 * len(X_tr))
    tune_idx, fit_idx = idx[:n_tune], idx[n_tune:]
    X_fit, P_fit = X_tr[fit_idx], P_tr[fit_idx]
    X_tune, P_tune = X_tr[tune_idx], P_tr[tune_idx]

    # target standardisation (statistics from the fit split only)
    if args.raw_targets:
        t_mean, t_std = torch.zeros(2), torch.ones(2)
    else:
        t_mean, t_std = P_fit.mean(dim=0), P_fit.std(dim=0)
    to_net = lambda P: (P - t_mean) / t_std
    to_m = lambda Y: Y * t_std + t_mean

    loss_fn = nn.MSELoss()
    best_state = {"err": float("inf"), "weights": None}

    def tune_eval(model):
        out = predict(model, X_tune)
        loss = loss_fn(out, to_net(P_tune)).item()
        m = regression_metrics(P_tune.numpy(), to_m(out).numpy())
        if m["mean_err"] < best_state["err"]:
            best_state["err"] = m["mean_err"]
            best_state["weights"] = copy.deepcopy(model.state_dict())
        return {"tune_loss": loss, "tune_err": m["mean_err"], "tune_r2": m["r2"]}

    def new_model():
        torch.manual_seed(SEED)
        return MLP(in_dim, hidden, 2, args.act)

    # tuning run
    print(f"\n=== tuning run: fit on {len(fit_idx)}, monitor {len(tune_idx)} ===")
    model = new_model()
    print(f"parameters: {count_params(model):,}")
    hist = train(model, X_fit, to_net(P_fit), loss_fn, args.epochs, args.lr, args.batch, args.wd,
                 SEED, tune_eval)
    if best_state["weights"] is None:
        # every tuning error was NaN: the loss blew up (learning rate too large for this network)
        print("\nTraining DIVERGED (loss became NaN) - no epoch improved on the tuning split.")
        print("Lower the learning rate with --lr and run again.")
        log_result("T2", "MLP", prep_tag, f"{hidden} {args.act}, lr {args.lr}, b{args.batch}, "
                   f"wd {args.wd}, {tgt_tag}", "diverged (loss NaN)", 0.0, count_params(model), "-",
                   "learning rate too large for this network")
        return
    best = min(hist, key=lambda r: r["tune_err"])
    best_epochs = best["epoch"]
    print(f"best epoch by tuning mean error: {best_epochs}  ({best['tune_err']:.3f} m)")

    # final model
    if args.retrain:
        print(f"\n=== final run: retrain on all {len(X_tr)} for {best_epochs} epochs ===")
        if not args.raw_targets:
            t_mean, t_std = P_tr.mean(dim=0), P_tr.std(dim=0)
        model = new_model()
        t0 = time.perf_counter()
        train(model, X_tr, to_net(P_tr), loss_fn, best_epochs, args.lr, args.batch, args.wd, SEED,
              verbose=False)
        train_time = time.perf_counter() - t0
        protocol = "retrain"
    else:
        print(f"\n=== final model: network saved at epoch {best_epochs} of the tuning run ===")
        model = new_model()
        model.load_state_dict(best_state["weights"])
        train_time = hist[best_epochs - 1]["time"]
        protocol = "ckpt"

    n_params = count_params(model)
    path = MODEL_DIR / f"task2_mlp_{run_name}.pt"
    torch.save(model.state_dict(), path)
    size = file_size(path)

    P_hat = to_m(predict(model, X_va)).numpy()
    m = regression_metrics(P_va.numpy(), P_hat)
    print_regression(m, f"VALID  {cfg_tag}, {best_epochs} epochs ({protocol})")
    print(f"train time {train_time:.1f} s | params {n_params:,} | size {size / 1024:.1f} KB\n")
    log_result("T2", "MLP", prep_tag, f"{hidden} {args.act}, lr {args.lr}, b{args.batch}, wd {args.wd}, "
               f"{tgt_tag}, {best_epochs} ep ({protocol})", fmt(m), train_time, n_params, size)

    # learning curves
    ep = [r["epoch"] for r in hist]
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(ep, [r["train_loss"] for r in hist], label="train loss (fit split)")
    ax1.plot(ep, [r["tune_loss"] for r in hist], label="tuning loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("MSE (standardised targets)" if not args.raw_targets else "MSE [m^2]")
    ax1.set_yscale("log")
    ax1.axvline(best_epochs, color="k", ls="--", lw=1, label=f"chosen epochs = {best_epochs}")
    ax2 = ax1.twinx()
    ax2.plot(ep, [r["tune_err"] for r in hist], color="tab:green", ls=":", label="tuning mean error [m]")
    ax2.set_ylabel("mean distance error [m]")
    l1, l2 = ax1.get_legend_handles_labels(), ax2.get_legend_handles_labels()
    ax1.legend(l1[0] + l2[0], l1[1] + l2[1], fontsize=8, loc="upper right")
    ax1.set_title(f"Task 2 MLP {hidden} {args.act}, lr {args.lr}")
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fname = f"task2_mlp_curves_{run_name}.png"
    save_fig(fig, fname)

    # error CDF on the validation file: MLP vs constant baseline
    const = regression_metrics(P_va.numpy(), np.tile(P_tr.mean(dim=0).numpy(), (len(P_va), 1)))
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, errs in [("constant (mean position)", const["dist"]), (f"MLP {hidden}", m["dist"])]:
        e = np.sort(errs)
        ax.plot(e, np.arange(1, len(e) + 1) / len(e), label=name)
    ax.set_xlabel("distance error [m]")
    ax.set_ylabel("fraction of validation samples with error <= d")
    ax.set_title(f"Task 2 error CDF  ({prep_tag})")
    ax.set_xlim(left=0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fname2 = f"task2_mlp_cdf_{run_name}.png"
    save_fig(fig, fname2)
    print(f"figures saved: results/figures/{fname}, {fname2}")


if __name__ == "__main__":
    main()
