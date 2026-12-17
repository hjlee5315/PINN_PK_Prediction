"""Dual-network PINN for a two-compartment pharmacokinetic model.

The concentration network predicts the plasma concentration at each record.
Four parameter networks return CL, V1, Q, and V2 from the covariates alone.
Every layer keeps the default PyTorch initialization. No value from any
pharmacokinetic model enters the network as a starting value or as a
training target.
"""

import torch
import torch.nn as nn

from src.config import CONFIG


class PINNTwoCompartment(nn.Module):

    def __init__(self,
                 input_dim=CONFIG["input_dim"],
                 hidden_dims=CONFIG["hidden_dims"],
                 pk_hidden=CONFIG["pk_hidden"],
                 dropout=CONFIG["dropout"],
                 n_covariates=5):
        super().__init__()

        # ── Concentration network ────────────────────────────────────────
        layers, prev = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h),
                       nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.concentration_network = nn.Sequential(*layers)

        # ── Parameter networks ───────────────────────────────────────────
        def build():
            lay, prev_ = [], n_covariates
            for h in pk_hidden:
                lay += [nn.Linear(prev_, h), nn.LayerNorm(h), nn.ReLU()]
                prev_ = h
            lay += [nn.Linear(prev_, 1), nn.Softplus()]
            return nn.Sequential(*lay)

        self.pk_cl_net = build()
        self.pk_v1_net = build()
        self.pk_q_net = build()
        self.pk_v2_net = build()

    def predict_pk_params(self, covariates):
        """covariates: (B, 5) scaled [BW, EGFR, SEX, BPS, RAAS]."""
        cl = self.pk_cl_net(covariates).squeeze(-1).clamp(min=1e-6)
        v1 = self.pk_v1_net(covariates).squeeze(-1).clamp(min=1e-4)
        q = self.pk_q_net(covariates).squeeze(-1).clamp(min=1e-6)
        v2 = self.pk_v2_net(covariates).squeeze(-1).clamp(min=1e-4)
        return cl, v1, q, v2, cl / v1, q / v1, q / v2

    def forward(self, time, amt, covariates):
        length = time.shape[1]
        cov = covariates.unsqueeze(1).expand(-1, length, -1)
        return self.concentration_network(torch.cat([time, amt, cov], dim=-1))
