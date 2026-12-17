"""Goodness-of-fit diagnostics on the test set."""

import matplotlib.pyplot as plt
import numpy as np

GOF_LIM = (0, 310)
RES_LIM = (-5, 5)
TIME_LIM = (0, 4100)


def standardized_residuals(obs, pred):
    """Residuals centered on their mean and divided by their SD."""
    res = obs - pred
    return (res - np.mean(res)) / (np.std(res) + 1e-8)


def plot_diagnostics(result_df, model_label="PINN", save_path=None):
    """(a) observed versus predicted, (b) and (c) standardized residuals."""
    d = result_df[result_df["TIME"] > 0]
    obs, pred, times = d["DV_obs"].values, d["DV_pred"].values, d["TIME"].values
    res = standardized_residuals(obs, pred)

    fig, axes = plt.subplots(3, 1, figsize=(7.0, 16.5),
                             gridspec_kw={"height_ratios": [1.45, 1.0, 1.0],
                                          "hspace": 0.28})
    kw = dict(alpha=0.25, s=8, color="steelblue",
              edgecolors="navy", linewidth=0.1)

    ax = axes[0]
    ax.scatter(pred, obs, **kw)
    ax.plot(GOF_LIM, GOF_LIM, color="black", lw=1.0, label="Identity")
    fit = np.polyfit(pred, obs, 1)
    xs = np.linspace(*GOF_LIM, 300)
    ax.plot(xs, np.poly1d(fit)(xs), color="#e6550d", lw=1.8, label="Trend")
    ax.set_xlim(*GOF_LIM); ax.set_ylim(*GOF_LIM)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Predicted concentration (ug/mL)", fontsize=11)
    ax.set_ylabel("Observed concentration (ug/mL)", fontsize=11)
    ax.legend(fontsize=9, loc="upper left"); ax.grid(True, alpha=0.25)

    slopes = {}
    for ax, xv, xlab, xlim, key in zip(
            axes[1:], [pred, times],
            ["Predicted concentration (ug/mL)", "Time (h)"],
            [GOF_LIM, TIME_LIM], ["pred", "time"]):
        ax.scatter(xv, res, **kw)
        ax.axhline(0, color="black", lw=1.0)
        for y, ls, c in [(1, ":", "gray"), (-1, ":", "gray"),
                         (2, "--", "gray"), (-2, "--", "gray"),
                         (3, "--", "red"), (-3, "--", "red")]:
            ax.axhline(y, color=c, lw=0.8, linestyle=ls, alpha=0.7)
        z = np.polyfit(xv, res, 1)
        slopes[key] = z[0]
        xs = np.linspace(*xlim, 300)
        ax.plot(xs, np.poly1d(z)(xs), color="#e6550d", lw=1.8, label="Trend")
        ax.set_xlim(*xlim); ax.set_ylim(*RES_LIM)
        ax.set_xlabel(xlab, fontsize=11)
        ax.set_ylabel("Standardized residual", fontsize=11)
        ax.legend(fontsize=9, loc="upper right"); ax.grid(True, alpha=0.25)

    for ax, lab in zip(axes, ["(a)", "(b)", "(c)"]):
        ax.text(-0.16, 1.02, lab, transform=ax.transAxes,
                fontsize=14, fontweight="bold", va="bottom", ha="left")

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

    outlier = np.abs(res) > 3
    print(f"[{model_label}] n = {len(res):,} records")
    print(f"  observed vs predicted slope : {fit[0]:.4f} (intercept {fit[1]:.3f})")
    print(f"  |standardized residual| > 3 : {outlier.sum():,} ({outlier.mean() * 100:.2f}%)")
    print(f"  residual vs predicted slope : {slopes['pred']:.3e} per ug/mL")
    print(f"  residual vs time slope      : {slopes['time']:.3e} per h")
