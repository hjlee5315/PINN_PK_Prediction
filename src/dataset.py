"""Dataset construction, scaling, and patient-level partitioning."""

from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from src.config import CONFIG, COVARIATES, SEED


def load_and_split(data_path):
    """Read the dataset, scale it, and split it at the patient level.

    The scalers are fitted once on the complete dataset, including the test
    set, and are applied unchanged to every partition.

    Returns a dict with the original and scaled frames, the patient
    identifiers of each partition, the fitted scalers, and the fold indices.
    """
    df = pd.read_csv(data_path)

    scalers = {
        "continuous": StandardScaler(),
        "time": StandardScaler(),
        "amt": StandardScaler(),
        "dv": StandardScaler(),
    }

    df_norm = df.copy()
    df_norm[["BW", "EGFR"]] = scalers["continuous"].fit_transform(df[["BW", "EGFR"]])
    df_norm["TIME"] = scalers["time"].fit_transform(df[["TIME"]])
    df_norm["AMT"] = scalers["amt"].fit_transform(df[["AMT"]])
    df_norm["DV"] = scalers["dv"].fit_transform(df[["DV"]])

    # ── Stratification key ───────────────────────────────────────────────
    first = df.groupby("ID").first()
    pat = first.reset_index()[["ID", "SEX", "BPS", "RAAS"]].copy()
    pat["BW_cat"] = (first["BW"].values >= first["BW"].median()).astype(int)
    pat["EGFR_cat"] = (first["EGFR"].values >= first["EGFR"].median()).astype(int)
    key = (pat["SEX"].astype(str) + "_" + pat["BPS"].astype(str) + "_"
           + pat["RAAS"].astype(str) + "_" + pat["BW_cat"].astype(str) + "_"
           + pat["EGFR_cat"].astype(str)).values

    counts = Counter(key)
    key_safe = np.array([k if counts[k] >= 2 else "other" for k in key])

    train_ids, test_ids = train_test_split(
        pat["ID"].values,
        test_size=CONFIG["test_ratio"],
        random_state=SEED,
        stratify=key_safe,
    )
    train_ids, test_ids = train_ids.tolist(), set(test_ids.tolist())

    # ── GroupKFold inside the training pool ──────────────────────────────
    arr = np.array(train_ids)
    gkf = GroupKFold(n_splits=CONFIG["n_folds"])
    folds = [(arr[tr].tolist(), arr[va].tolist())
             for tr, va in gkf.split(np.zeros(len(arr)), groups=arr)]

    return {
        "df": df,
        "df_norm": df_norm,
        "train_ids": train_ids,
        "test_ids": test_ids,
        "folds": folds,
        "scalers": scalers,
    }


class PKDataset(Dataset):
    """One item per patient, holding the full concentration-time record."""

    def __init__(self, df_norm, df_orig):
        self.data = []
        for pid in df_norm["ID"].unique():
            dn = df_norm[df_norm["ID"] == pid].sort_values("TIME")
            do = df_orig[df_orig["ID"] == pid].sort_values("TIME")
            self.data.append({
                "patient_id": pid,
                "times_norm": torch.FloatTensor(dn["TIME"].values.copy()),
                "amts_norm": torch.FloatTensor(dn["AMT"].values.copy()),
                "dvs_norm": torch.FloatTensor(dn["DV"].values.copy()),
                "times_orig": torch.FloatTensor(do["TIME"].values.copy()),
                "dvs_orig": torch.FloatTensor(do["DV"].values.copy()),
                "covariates": torch.FloatTensor(
                    [dn[c].iloc[0] for c in COVARIATES]),
                # Dosing records carry DV = 0 and are excluded from the
                # data loss, while their AMT stays in the sequence.
                "obs_mask": torch.FloatTensor(
                    (do["DV"].values > 0).astype(float)),
            })

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def collate_fn(batch):
    """Right-pad the per-patient sequences to the longest in the batch."""
    max_len = max(b["times_norm"].shape[0] for b in batch)
    padded = ["times_norm", "amts_norm", "dvs_norm",
              "times_orig", "dvs_orig", "obs_mask"]
    out = {k: [] for k in padded}
    out.update({"covariates": [], "masks": [], "patient_ids": []})

    for b in batch:
        length = b["times_norm"].shape[0]
        pad = max_len - length
        for k in padded:
            out[k].append(torch.cat([b[k], torch.zeros(pad)]))
        out["covariates"].append(b["covariates"])
        out["masks"].append(torch.cat([torch.ones(length), torch.zeros(pad)]))
        out["patient_ids"].append(b["patient_id"])

    stacked = {k: torch.stack(out[k]).unsqueeze(-1) for k in padded}
    stacked["masks"] = torch.stack(out["masks"]).unsqueeze(-1)
    stacked["covariates"] = torch.stack(out["covariates"])
    stacked["patient_ids"] = out["patient_ids"]
    return stacked
