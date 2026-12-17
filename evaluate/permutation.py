"""Permutation importance of the covariates.

One covariate is shuffled among the patients within each evaluation batch
while time and dose stay unchanged. The reported importance is the increase
in test RMSE, averaged over five permutations.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import COVARIATES, SEED


@torch.no_grad()
def _rmse(model, loader, scaler_dv, device, shuffle_index=None, generator=None):
    dv_std = torch.tensor(scaler_dv.scale_[0], dtype=torch.float32, device=device)
    dv_mean = torch.tensor(scaler_dv.mean_[0], dtype=torch.float32, device=device)
    model.eval()
    sse = n = 0.0

    for batch in loader:
        cov = batch["covariates"].to(device)
        if shuffle_index is not None:
            perm = torch.randperm(cov.shape[0], generator=generator, device=device)
            cov = cov.clone()
            cov[:, shuffle_index] = cov[perm, shuffle_index]

        pred = model(batch["times_norm"].to(device),
                     batch["amts_norm"].to(device), cov)
        pred = pred * dv_std + dv_mean
        obs = batch["dvs_orig"].to(device)
        # Restrict to observation records, matching the reported test RMSE.
        sel = (batch["masks"].to(device) * batch["obs_mask"].to(device)).bool()
        sse += ((pred[sel] - obs[sel]) ** 2).sum().item()
        n += sel.sum().item()

    return float(np.sqrt(sse / max(n, 1)))


def run_permutation(model, loader, scaler_dv, device,
                    n_repeats=5, save_path=None):
    generator = torch.Generator(device=device)
    generator.manual_seed(SEED)

    baseline = _rmse(model, loader, scaler_dv, device)
    print(f"Baseline RMSE: {baseline:.4f} ug/mL")

    importance = {}
    for i, name in enumerate(COVARIATES):
        deltas = [_rmse(model, loader, scaler_dv, device, i, generator) - baseline
                  for _ in range(n_repeats)]
        importance[name] = float(np.mean(deltas))

    df = (pd.DataFrame({"Feature": list(importance),
                        "Importance": list(importance.values())})
          .sort_values("Importance", ascending=False).reset_index(drop=True))
    print(df.to_string(index=False))

    plot_df = df.sort_values("Importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(plot_df["Feature"], plot_df["Importance"],
                   color="steelblue", alpha=0.8)
    for bar, val in zip(bars, plot_df["Importance"]):
        ax.text(bar.get_width() + abs(bar.get_width()) * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}", va="center", fontsize=9)
    ax.axvline(0, color="black", lw=0.8, linestyle="--")
    ax.set_xlabel("Increase in RMSE (ug/mL)", fontsize=11)
    ax.set_ylabel("Covariate", fontsize=11)
    ax.set_xlim(right=plot_df["Importance"].max() * 1.15)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    return df
