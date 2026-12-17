"""Global configuration for the nivolumab PINN."""

from pathlib import Path

# ── Paths (edit before running) ──────────────────────────────────────────
DATA_PATH = Path("data/final_dataset.csv")
OUTPUT_DIR = Path("outputs")

# ── Pharmacokinetic constants ────────────────────────────────────────────
TINF = 1.0          # h, duration of the constant-rate intravenous infusion

# ── Reference patient of the NLME model (evaluation only) ────────────────
# These values are NEVER used to initialize or to constrain the network.
# They are read only when PINN estimates are compared with NLME estimates
# in evaluate/covariate_effects.py.
REFERENCE_PATIENT = {"bw": 79.36, "sex": 0.0, "bps": 0.0, "raas": 0.0}
NLME_TYPICAL = {"CL": 0.00762, "V1": 4.27, "Q": 0.0171, "V2": 5.44}

SEED = 42

CONFIG = {
    # architecture
    "input_dim":   7,            # time, dose, and the five covariates
    "hidden_dims": [256, 256, 128, 64],
    "pk_hidden":   [64, 32],
    "dropout":     0.1,

    # optimization
    "max_epochs":  500,
    "batch_size":   32,
    "lr":           1e-3,
    "weight_decay": 1e-5,        # applied to the concentration network only
    "grad_clip":    1.0,
    "lr_factor":    0.5,
    "lr_patience":  5,
    "lr_min":       1e-6,
    "es_patience":  50,
    "es_min_delta": 1e-6,

    # loss weights
    # NOTE: lambda_param is the weight of the closed-form parameter loss.
    # The value below is the one used for the published run.
    "lambda_data":    1.0,
    "lambda_physics": 0.1,
    "lambda_param":   0.1,

    # data partitioning
    "n_folds":    5,
    "test_ratio": 0.2,

    "print_every": 10,
}

COVARIATES = ["BW", "EGFR", "SEX", "BPS", "RAAS"]
PK_NAMES = ["CL", "V1", "Q", "V2"]
