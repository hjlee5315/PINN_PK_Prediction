"""Simulation of less frequent dosing regimens.

A grid of 36 subpopulations is formed by nine body weights from 40 to 120 kg
in 10 kg increments, sex, and a BPS of 0 or 1 or higher, with eGFR at the
cohort median and race set to non-Asian. At each grid point every parameter
is the mean of the predictions of the five fold models. Concentrations come
from the closed-form solution of the two-compartment model with zero-order
input.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import OUTPUT_DIR, TINF

N_DOSES = 50      # superposed doses used to reach steady state
N_GRID = 2001     # integration grid for the average concentration

MEC = 2.5         # ug/mL, minimum effective concentration
CAVG_REFERENCE = 86.5   # ug/mL, reported for 10 mg/kg every 2 weeks

REGIMENS = [
    ("3 mg/kg Q2W", "Weight based", 3.0, 336.0, True),
    ("6 mg/kg Q4W", "Weight based", 6.0, 672.0, True),
    ("9 mg/kg Q6W", "Weight based", 9.0, 1008.0, True),
    ("12 mg/kg Q8W", "Weight based", 12.0, 1344.0, True),
    ("240 mg Q2W", "Flat dose", 240.0, 336.0, False),
    ("480 mg Q4W", "Flat dose", 480.0, 672.0, False),
    ("720 mg Q6W", "Flat dose", 720.0, 1008.0, False),
    ("960 mg Q8W", "Flat dose", 960.0, 1344.0, False),
]


def build_grid(models, scaler_continuous, egfr_median, device):
    bw = np.arange(40, 130, 10).astype(float)
    grid = pd.DataFrame([(w, s, b) for w in bw for s in (0.0, 1.0)
                         for b in (0.0, 1.0)], columns=["BW", "SEX", "BPS"])
    grid["EGFR"] = egfr_median
    grid["RAAS"] = 0.0

    cont = scaler_continuous.transform(grid[["BW", "EGFR"]])
    x = np.column_stack([cont, grid[["SEX", "BPS", "RAAS"]].values]).astype(np.float32)
    x = torch.from_numpy(x).to(device)

    stack = []
    for m in models:
        m.eval()
        with torch.no_grad():
            cl, v1, q, v2, *_ = m.predict_pk_params(x)
        stack.append(np.column_stack([cl.cpu().numpy(), v1.cpu().numpy(),
                                      q.cpu().numpy(), v2.cpu().numpy()]))

    grid[["CL", "V1", "Q", "V2"]] = np.mean(np.stack(stack, axis=0), axis=0)
    grid["Vss"] = grid["V1"] + grid["V2"]
    return grid


def concentration(t, dose, cl, v1, q, v2, tinf=TINF):
    """Central-compartment concentration after one infusion. Returns (N, T)."""
    t = np.atleast_1d(np.asarray(t, dtype=float))[None, :]
    cl, v1 = np.asarray(cl, float)[:, None], np.asarray(v1, float)[:, None]
    q, v2 = np.asarray(q, float)[:, None], np.asarray(v2, float)[:, None]
    dose = np.asarray(dose, float)
    dose = dose[:, None] if dose.ndim == 1 else np.full_like(cl, float(dose))

    k10, k12, k21 = cl / v1, q / v1, q / v2
    a1, a0 = k10 + k12 + k21, k10 * k21
    disc = np.sqrt(np.maximum(a1 ** 2 - 4.0 * a0, 0.0))
    alpha, beta = (a1 + disc) / 2.0, (a1 - disc) / 2.0

    rate = dose / tinf
    coef_a = (alpha - k21) / (alpha * (alpha - beta))
    coef_b = (k21 - beta) / (beta * (alpha - beta))

    tt = np.clip(t, 0.0, None)
    dur = np.minimum(tt, tinf)
    post = np.clip(tt - tinf, 0.0, None)
    return (rate / v1) * (
        coef_a * (1.0 - np.exp(-alpha * dur)) * np.exp(-alpha * post)
        + coef_b * (1.0 - np.exp(-beta * dur)) * np.exp(-beta * post))


def ctrough_ss(dose, tau, cl, v1, q, v2, n_doses=N_DOSES):
    lags = np.arange(1, n_doses + 1) * tau
    return concentration(lags, dose, cl, v1, q, v2).sum(axis=1)


def cavg_first(dose, tau, cl, v1, q, v2, n_grid=N_GRID):
    t = np.linspace(0.0, tau, n_grid)
    profile = concentration(t, dose, cl, v1, q, v2)
    try:
        area = np.trapezoid(profile, t, axis=1)
    except AttributeError:
        area = np.trapz(profile, t, axis=1)
    return area / tau


def simulate(grid):
    bw = grid["BW"].values
    cl, v1 = grid["CL"].values, grid["V1"].values
    q, v2 = grid["Q"].values, grid["V2"].values

    frames = []
    for label, kind, amount, tau, per_kg in REGIMENS:
        dose = amount * bw if per_kg else np.full_like(bw, amount)
        frames.append(pd.DataFrame({
            "BW": bw, "SEX": grid["SEX"].values, "BPS": grid["BPS"].values,
            "Regimen": label, "Type": kind, "Dose_mg": dose,
            "Ctrough_ss": ctrough_ss(dose, tau, cl, v1, q, v2),
            "Cavg_first": cavg_first(dose, tau, cl, v1, q, v2),
        }))
    sim = pd.concat(frames, ignore_index=True)
    sim.to_csv(OUTPUT_DIR / "simulated_exposure.csv", index=False)
    return sim


def summarize(sim, column, threshold, direction):
    g = sim.groupby(["Type", "Regimen"], sort=False)[column]
    flagged = (g.apply(lambda s: (s < threshold).sum()) if direction == "below"
               else g.apply(lambda s: (s > threshold).sum()))
    return pd.DataFrame({
        "N": g.size(), "P5": g.quantile(0.05), "Q1": g.quantile(0.25),
        "Median": g.median(), "Q3": g.quantile(0.75), "P95": g.quantile(0.95),
        "Min": g.min(), "Max": g.max(),
        "n flagged / 36": flagged.astype(int),
    }).round(2).reset_index()


def boxplot(sim, column, hline, ylabel, fname=None):
    order = [r[0] for r in REGIMENS]
    data = [sim.loc[sim["Regimen"] == r, column].values for r in order]
    colors = ["#2E86AB"] * 4 + ["#3BB273"] * 4

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bp = ax.boxplot(data, patch_artist=True, whis=(5, 95), showfliers=False,
                    medianprops=dict(color="black", linewidth=1.4), widths=0.6)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.65)
        patch.set_edgecolor("black"); patch.set_linewidth(0.8)

    ax.axhline(hline, color="red", linestyle="--", linewidth=1.2)
    ax.annotate(f"{hline} ug/mL", xy=(0.005, hline),
                xycoords=("axes fraction", "data"),
                ha="left", va="bottom", fontsize=11, color="red")
    ax.axvline(4.5, color="grey", linestyle=":", linewidth=1.0)
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, rotation=30, ha="right", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if fname:
        plt.savefig(OUTPUT_DIR / fname, dpi=300, bbox_inches="tight")
    plt.show()
