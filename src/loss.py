"""Three-term training loss.

L_total = lambda_data * L_data
        + lambda_physics * L_physics
        + lambda_param * L_param

L_data    mean squared error between predicted and observed concentrations
          on the standardized scale, over observation records only.
L_physics finite-difference residual of the two-compartment system. The
          peripheral amount is set to zero at the first record and
          propagated by explicit Euler integration. Each residual is scaled
          by the predicted concentration, and intervals ending at a dosing
          record are excluded.
L_param   closed-form solution of the two-compartment model under the four
          predicted parameters, compared with the observed concentration on
          the log scale. This term updates the parameter networks.
"""

import torch
import torch.nn as nn

from src.config import TINF


def analytic_two_compartment(t_obs, t_dose, amt, cl, v1, q, v2, tinf=TINF):
    """Superposition of all preceding one-hour infusions. Returns (B, T)."""
    k10, k12, k21 = cl / v1, q / v1, q / v2
    a1, a0 = k10 + k12 + k21, k10 * k21
    disc = torch.sqrt(torch.clamp(a1 ** 2 - 4.0 * a0, min=1e-12))
    alpha = (a1 + disc) / 2.0
    beta = torch.clamp((a1 - disc) / 2.0, min=1e-8)
    gap = torch.clamp(alpha - beta, min=1e-8)

    coef_a = ((alpha - k21) / (alpha * gap)).view(-1, 1, 1)
    coef_b = ((k21 - beta) / (beta * gap)).view(-1, 1, 1)
    al, be = alpha.view(-1, 1, 1), beta.view(-1, 1, 1)
    vol = v1.view(-1, 1, 1)

    dt = t_obs.unsqueeze(2) - t_dose.unsqueeze(1)
    active = ((dt >= 0.0) & (amt.unsqueeze(1) > 1.0)).float()
    dt = torch.clamp(dt, min=0.0)
    dur = torch.clamp(dt, max=tinf)
    post = torch.clamp(dt - tinf, min=0.0)
    rate = (amt / tinf).unsqueeze(1)

    contrib = (rate / vol) * (
        coef_a * (1.0 - torch.exp(-al * dur)) * torch.exp(-al * post)
        + coef_b * (1.0 - torch.exp(-be * dur)) * torch.exp(-be * post))
    return (contrib * active).sum(dim=2)


class PINNLoss(nn.Module):

    def __init__(self, lambda_data, lambda_physics, lambda_param):
        super().__init__()
        self.ld = lambda_data
        self.lp = lambda_physics
        self.lpar = lambda_param
        self.mse = nn.MSELoss()

    def forward(self, pred_norm, target_norm, model, time_orig,
                amt_orig, covariates, scaler_dv, obs_mask):
        device = pred_norm.device
        dv_std = torch.tensor(scaler_dv.scale_[0], dtype=torch.float32, device=device)
        dv_mean = torch.tensor(scaler_dv.mean_[0], dtype=torch.float32, device=device)

        # ── 1. Data loss ─────────────────────────────────────────────────
        loss_data = self.mse(pred_norm, target_norm)

        pred = (pred_norm * dv_std + dv_mean).squeeze(-1)
        cl, v1, q, v2, k10, k12, k21 = model.predict_pk_params(covariates)
        t_seq = time_orig[:, :, 0]
        a_seq = amt_orig.squeeze(-1)

        # ── 2. Physics loss ──────────────────────────────────────────────
        if pred.shape[1] > 1:
            n_pat, n_rec = pred.shape
            dt = (t_seq[:, 1:] - t_seq[:, :-1]).clamp(min=0.01)
            rate_in = (a_seq / TINF).clamp(min=0)
            # Exclude intervals that end at a dosing record.
            interval_mask = 1.0 - (a_seq[:, 1:] > 0).float()

            amount_central = pred * v1.unsqueeze(-1)
            peripheral = [torch.zeros(n_pat, dtype=pred.dtype, device=device)]
            for t in range(1, n_rec):
                step = (amount_central[:, t - 1] * k12
                        - peripheral[-1] * k21) * dt[:, t - 1]
                peripheral.append((peripheral[-1] + step).clamp(min=0))
            amount_peripheral = torch.stack(peripheral, dim=1)

            dcdt = (pred[:, 1:] - pred[:, :-1]) / dt
            rhs = (rate_in[:, :-1]
                   - amount_central[:, :-1] * (k10.unsqueeze(-1) + k12.unsqueeze(-1))
                   + amount_peripheral[:, :-1] * k21.unsqueeze(-1)
                   ) / v1.unsqueeze(-1).clamp(min=1e-8)
            scale = pred[:, :-1].detach().abs().clamp(min=1e-4)
            residual = ((dcdt - rhs) / scale) ** 2
            loss_physics = ((residual * interval_mask).sum()
                            / interval_mask.sum().clamp(min=1))
        else:
            loss_physics = torch.tensor(0.0, device=device)

        # ── 3. Parameter loss ────────────────────────────────────────────
        target = (target_norm * dv_std + dv_mean).squeeze(-1)
        c_analytic = analytic_two_compartment(t_seq, t_seq, a_seq, cl, v1, q, v2)
        valid = obs_mask.squeeze(-1).float()
        log_err = (torch.log(c_analytic.clamp(min=1e-6))
                   - torch.log(target.clamp(min=1e-6))) ** 2
        loss_param = (log_err * valid).sum() / valid.sum().clamp(min=1.0)

        total = (self.ld * loss_data
                 + self.lp * loss_physics
                 + self.lpar * loss_param)
        return total, loss_data, loss_physics, loss_param
