"""Metrics, early stopping, and prediction helpers."""

import numpy as np
import pandas as pd
import torch


class EarlyStopping:

    def __init__(self, patience=50, min_delta=1e-6):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = None
        self.counter = 0
        self.best_weights = None
        self.early_stop = False

    def __call__(self, val_loss, model):
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_weights = {k: v.cpu().clone()
                                 for k, v in model.state_dict().items()}
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                if self.best_weights:
                    model.load_state_dict(self.best_weights)


def concordance_correlation(y_true, y_pred):
    mu_t, mu_p = np.mean(y_true), np.mean(y_pred)
    var_t, var_p = np.var(y_true), np.var(y_pred)
    cov = np.mean((y_true - mu_t) * (y_pred - mu_p))
    return (2 * cov) / (var_t + var_p + (mu_t - mu_p) ** 2)


def compute_metrics(y_pred, y_true):
    """Metrics on the original concentration scale, observations only.

    r2 is the coefficient of determination, 1 - SSE / SST.
    pearson_r2 is the squared Pearson correlation coefficient. The two
    differ whenever the predictions are biased, and they are reported
    separately so that the quantity used in any table is unambiguous.
    """
    p, t = np.asarray(y_pred).flatten(), np.asarray(y_true).flatten()
    keep = t > 0
    p, t = p[keep], t[keep]

    sse = float(np.sum((p - t) ** 2))
    sst = float(np.sum((t - t.mean()) ** 2))
    corr = float(np.corrcoef(p, t)[0, 1])

    return {
        "MAE": round(float(np.mean(np.abs(p - t))), 4),
        "RMSE": round(float(np.sqrt(sse / len(t))), 4),
        "MAPE": round(float(np.mean(np.abs(p - t) / t) * 100), 2),
        "MPE": round(float(np.mean((p - t) / t) * 100), 2),  # positive = overprediction
        "R2": round(1.0 - sse / sst, 4),
        "pearson_r2": round(corr ** 2, 4),
        "CCC": round(float(concordance_correlation(t, p)), 4),
        "N": int(len(t)),
    }


@torch.no_grad()
def predict(model, loader, scaler_dv, device):
    """Return a frame of observations, predictions, and PK parameters."""
    dv_std = torch.tensor(scaler_dv.scale_[0], dtype=torch.float32, device=device)
    dv_mean = torch.tensor(scaler_dv.mean_[0], dtype=torch.float32, device=device)
    model.eval()
    rows = []

    for batch in loader:
        pred = model(batch["times_norm"].to(device),
                     batch["amts_norm"].to(device),
                     batch["covariates"].to(device))
        conc = (pred * dv_std + dv_mean).cpu().numpy()
        cl, v1, q, v2, *_ = model.predict_pk_params(batch["covariates"].to(device))
        cl, v1 = cl.cpu().numpy(), v1.cpu().numpy()
        q, v2 = q.cpu().numpy(), v2.cpu().numpy()

        mask = batch["masks"].numpy().astype(bool)
        times = batch["times_orig"].numpy()
        obs = batch["dvs_orig"].numpy()

        for i, pid in enumerate(batch["patient_ids"]):
            for t in range(pred.shape[1]):
                if mask[i, t, 0] and obs[i, t, 0] > 0:
                    rows.append({
                        "ID": pid,
                        "TIME": float(times[i, t, 0]),
                        "DV_obs": float(obs[i, t, 0]),
                        "DV_pred": float(conc[i, t, 0]),
                        "CL": float(cl[i]), "V1": float(v1[i]),
                        "Q": float(q[i]), "V2": float(v2[i]),
                    })
    return pd.DataFrame(rows)
