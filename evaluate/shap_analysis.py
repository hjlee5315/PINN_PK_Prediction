"""SHAP attribution of the covariates to the predicted concentration.

The covariates of each test patient are applied to the time and dose records
of one reference patient, and the mean predicted concentration over that
profile is explained. The background is 100 randomly selected test patients.
"""

import matplotlib.pyplot as plt
import numpy as np
import shap
import torch

from src.config import COVARIATES, SEED


def _reference_sequence(df_norm, pid, device):
    seq = df_norm[df_norm["ID"] == pid].sort_values("TIME")
    t = torch.FloatTensor(seq["TIME"].values.copy()).unsqueeze(0).unsqueeze(-1).to(device)
    a = torch.FloatTensor(seq["AMT"].values.copy()).unsqueeze(0).unsqueeze(-1).to(device)
    return t, a


def run_shap(model, df_norm, test_ids, scaler_dv, device,
             n_background=100, nsamples=100, save_path=None):
    model.eval()
    ids = sorted(test_ids)
    cov = np.stack([
        df_norm[df_norm["ID"] == pid][COVARIATES].iloc[0].values for pid in ids
    ]).astype(np.float32)

    rng = np.random.default_rng(SEED)
    n_bg = min(n_background, len(cov))
    background = cov[rng.choice(len(cov), size=n_bg, replace=False)]

    t_ref, a_ref = _reference_sequence(df_norm, ids[0], device)
    dv_std = torch.tensor(scaler_dv.scale_[0], dtype=torch.float32, device=device)
    dv_mean = torch.tensor(scaler_dv.mean_[0], dtype=torch.float32, device=device)

    @torch.no_grad()
    def mean_concentration(x):
        n = x.shape[0]
        length = t_ref.shape[1]
        cov_t = torch.tensor(x, dtype=torch.float32, device=device)
        inp = torch.cat([t_ref.expand(n, -1, -1), a_ref.expand(n, -1, -1),
                         cov_t.unsqueeze(1).expand(-1, length, -1)], dim=-1)
        conc = model.concentration_network(inp) * dv_std + dv_mean
        return conc.mean(dim=1).squeeze(-1).cpu().numpy()

    values = shap.KernelExplainer(mean_concentration, background).shap_values(
        cov, nsamples=nsamples)

    fig, ax = plt.subplots(figsize=(8, 5))
    plt.sca(ax)
    shap.summary_plot(values, cov, feature_names=COVARIATES,
                      plot_type="dot", show=False, color_bar=True)
    ax.set_xlabel("SHAP value", fontsize=11)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

    order = np.argsort(-np.abs(values).mean(axis=0))
    print("Covariates ranked by mean absolute SHAP value:")
    for i in order:
        print(f"  {COVARIATES[i]:<6} {np.abs(values[:, i]).mean():.4f}")
    return values
