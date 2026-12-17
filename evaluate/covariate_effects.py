"""PK parameters and covariate effects at the reference covariates.

Each fold model is evaluated at the reference patient of the NLME model, a
non-Asian male weighing 79.36 kg with a BPS of 0, with eGFR at the cohort
median. Sex and BPS ratios are obtained by changing one covariate at a time.
The body weight exponent is the slope of the log-transformed parameter
against log-transformed body weight over nine weights from 40 to 120 kg.
Every quantity is reported as the mean and the range across the five folds.
"""

import numpy as np
import pandas as pd
import torch

from src.config import (CONFIG, NLME_TYPICAL, OUTPUT_DIR, PK_NAMES,
                        REFERENCE_PATIENT)
from src.model import PINNTwoCompartment

# Covariate effects of the NLME model, for comparison only.
NLME_EFFECTS = {("CL", "SEX"): 0.85, ("CL", "BPS"): 1.33, ("CL", "BW"): 0.524,
                ("V1", "SEX"): 0.809, ("V1", "BW"): 0.567, ("V2", "BW"): 0.506}

BW_GRID = np.arange(40, 130, 10).astype(float)


def load_fold_models(device):
    models = []
    for path in sorted(OUTPUT_DIR.glob("fold_*_model.pt")):
        m = PINNTwoCompartment().to(device)
        m.load_state_dict(torch.load(path, map_location=device))
        m.eval()
        models.append(m)
    print(f"Loaded {len(models)} fold models")
    return models


def _make_input(scaler_continuous, egfr_median, device, **overrides):
    spec = dict(REFERENCE_PATIENT, egfr=egfr_median)
    spec.update(overrides)
    cont = scaler_continuous.transform(
        pd.DataFrame([[spec["bw"], spec["egfr"]]], columns=["BW", "EGFR"]))
    return torch.tensor(
        [[cont[0, 0], cont[0, 1], spec["sex"], spec["bps"], spec["raas"]]],
        dtype=torch.float32, device=device)


@torch.no_grad()
def _typical(model, scaler_continuous, egfr_median, device, **overrides):
    model.eval()
    x = _make_input(scaler_continuous, egfr_median, device, **overrides)
    return np.array([p.item() for p in model.predict_pk_params(x)[:4]])


def reference_values(models, scaler_continuous, egfr_median, device):
    """Table of PK parameters at the reference covariates."""
    per_fold = np.array([_typical(m, scaler_continuous, egfr_median, device)
                         for m in models])
    nlme = np.array([NLME_TYPICAL[p] for p in PK_NAMES])
    spread = (per_fold.max(0) - per_fold.min(0)) / per_fold.mean(0) * 100

    table = pd.DataFrame({
        "NLME": nlme,
        "PINN fold mean": per_fold.mean(0),
        "PINN fold range": [f"{a:.4g}-{b:.4g}"
                            for a, b in zip(per_fold.min(0), per_fold.max(0))],
        "Range as % of mean": spread.round(1),
        "Ratio to NLME": (per_fold.mean(0) / nlme).round(4),
    }, index=PK_NAMES)
    table.to_csv(OUTPUT_DIR / "reference_pk_parameters.csv")
    return table


def covariate_effects(models, scaler_continuous, egfr_median, device):
    """Sex and BPS ratios and body weight exponents, per parameter."""
    rows = []
    for k, name in enumerate(PK_NAMES):
        for cov in ["SEX", "BPS", "BW"]:
            vals = []
            for m in models:
                if cov == "BW":
                    curve = np.array([
                        _typical(m, scaler_continuous, egfr_median, device, bw=b)[k]
                        for b in BW_GRID])
                    vals.append(np.polyfit(
                        np.log(BW_GRID / REFERENCE_PATIENT["bw"]),
                        np.log(curve), 1)[0])
                else:
                    ref = _typical(m, scaler_continuous, egfr_median, device)[k]
                    alt = _typical(m, scaler_continuous, egfr_median, device,
                                   **{cov.lower(): 1.0})[k]
                    vals.append(alt / ref)
            vals = np.array(vals)
            rows.append({
                "Parameter": name,
                "Covariate": cov,
                "Metric": "exponent" if cov == "BW" else "ratio (1 vs 0)",
                "PINN fold mean": round(float(vals.mean()), 3),
                "PINN fold range": f"{vals.min():.3f}-{vals.max():.3f}",
                "NLME": NLME_EFFECTS.get((name, cov), float("nan")),
            })
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_DIR / "covariate_effects.csv", index=False)
    return table


def convergence_record(output_dir=OUTPUT_DIR):
    """Median CL at initialization and at convergence, per fold."""
    traj = pd.read_csv(output_dir / "pk_trajectory_all_folds.csv")
    rows = []
    for fold, g in traj.groupby("fold"):
        g = g.sort_values("epoch")
        start, end = g["CL"].iloc[0], g["CL"].iloc[-1]
        rows.append({"fold": fold, "CL at initialization": start,
                     "CL at convergence": end, "ratio": start / end})
    return pd.DataFrame(rows)
