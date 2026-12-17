"""Five-fold cross-validation training loop."""

import time

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from src.config import CONFIG, OUTPUT_DIR, PK_NAMES
from src.dataset import PKDataset, collate_fn
from src.loss import PINNLoss
from src.model import PINNTwoCompartment
from src.utils import EarlyStopping, compute_metrics, predict


def _loaders(df_norm, df_orig, ids, shuffle):
    ds = PKDataset(df_norm[df_norm["ID"].isin(ids)],
                   df_orig[df_orig["ID"].isin(ids)])
    return DataLoader(ds, batch_size=CONFIG["batch_size"], shuffle=shuffle,
                      collate_fn=collate_fn, num_workers=0)


@torch.no_grad()
def median_pk(model, loader, device):
    """Median of the predicted PK parameters across the loader's patients."""
    model.eval()
    vals = []
    for batch in loader:
        cl, v1, q, v2, *_ = model.predict_pk_params(batch["covariates"].to(device))
        vals.append(torch.stack([cl, v1, q, v2], dim=1).cpu())
    return torch.cat(vals).median(dim=0).values.numpy()


def train_one_epoch(model, loader, criterion, optimizer, scalers, device):
    model.train()
    amt_std = torch.tensor(scalers["amt"].scale_[0], dtype=torch.float32, device=device)
    amt_mean = torch.tensor(scalers["amt"].mean_[0], dtype=torch.float32, device=device)
    totals = np.zeros(4)

    for batch in loader:
        tn = batch["times_norm"].to(device)
        an = batch["amts_norm"].to(device)
        dv = batch["dvs_norm"].to(device)
        to = batch["times_orig"].to(device)
        cov = batch["covariates"].to(device)
        mask = batch["masks"].to(device) * batch["obs_mask"].to(device)

        optimizer.zero_grad()
        pred = model(tn, an, cov)
        loss, ld, lp, lpar = criterion(
            pred * mask, dv * mask, model, to,
            an * amt_std + amt_mean, cov, scalers["dv"], mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["grad_clip"])
        optimizer.step()
        totals += np.array([loss.item(), ld.item(), lp.item(), lpar.item()])

    return totals / len(loader)


@torch.no_grad()
def evaluate_epoch(model, loader, scaler_dv, device):
    model.eval()
    dv_std = torch.tensor(scaler_dv.scale_[0], dtype=torch.float32, device=device)
    dv_mean = torch.tensor(scaler_dv.mean_[0], dtype=torch.float32, device=device)
    sse = n = 0.0

    for batch in loader:
        mask = batch["masks"].to(device) * batch["obs_mask"].to(device)
        pred = model(batch["times_norm"].to(device),
                     batch["amts_norm"].to(device),
                     batch["covariates"].to(device)) * mask
        obs = batch["dvs_norm"].to(device) * mask
        sel = mask.bool()
        if sel.sum() == 0:
            continue
        p = (pred * dv_std + dv_mean)[sel]
        o = (obs * dv_std + dv_mean)[sel]
        sse += ((p - o) ** 2).sum().item()
        n += sel.sum().item()

    return sse / max(n, 1)


def run_cross_validation(data, device):
    """Train one model per fold. Returns metrics, predictions, and histories."""
    df, df_norm, folds = data["df"], data["df_norm"], data["folds"]
    scalers = data["scalers"]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_metrics, all_results, all_histories, all_traj = [], [], [], []

    for k, (tr_ids, va_ids) in enumerate(folds, start=1):
        print(f"\n{'=' * 60}\n Fold {k}/{len(folds)}"
              f" | train {len(tr_ids)} / val {len(va_ids)} patients\n{'=' * 60}")

        train_dl = _loaders(df_norm, df, tr_ids, shuffle=True)
        val_dl = _loaders(df_norm, df, va_ids, shuffle=False)

        model = PINNTwoCompartment().to(device)
        criterion = PINNLoss(CONFIG["lambda_data"],
                             CONFIG["lambda_physics"],
                             CONFIG["lambda_param"])

        pk_par = [p for n, p in model.named_parameters() if n.startswith("pk_")]
        net_par = [p for n, p in model.named_parameters() if not n.startswith("pk_")]
        optimizer = optim.AdamW(
            [{"params": net_par, "weight_decay": CONFIG["weight_decay"]},
             {"params": pk_par, "weight_decay": 0.0}], lr=CONFIG["lr"])
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, "min", factor=CONFIG["lr_factor"],
            patience=CONFIG["lr_patience"], min_lr=CONFIG["lr_min"])
        stopper = EarlyStopping(CONFIG["es_patience"], CONFIG["es_min_delta"])

        history = {"train_total": [], "train_data": [], "train_physics": [],
                   "train_param": [], "val_mse": [], "pk_median": []}

        # Parameter values before any update, from the default initialization.
        history["pk_median"].append(median_pk(model, val_dl, device))
        print("  epoch 0 PK median: " + ", ".join(
            f"{n}={v:.4g}" for n, v in zip(PK_NAMES, history["pk_median"][0])))

        start = time.time()
        for epoch in range(1, CONFIG["max_epochs"] + 1):
            tot, ld, lp, lpar = train_one_epoch(
                model, train_dl, criterion, optimizer, scalers, device)
            val_mse = evaluate_epoch(model, val_dl, scalers["dv"], device)
            scheduler.step(val_mse)
            stopper(val_mse, model)

            history["train_total"].append(tot)
            history["train_data"].append(ld)
            history["train_physics"].append(lp)
            history["train_param"].append(lpar)
            history["val_mse"].append(val_mse)
            history["pk_median"].append(median_pk(model, val_dl, device))

            if epoch % CONFIG["print_every"] == 0 or epoch == 1:
                pk = history["pk_median"][-1]
                print(f"  {epoch:>4} | total {tot:9.4f} | val MSE {val_mse:9.4f} "
                      f"| CL {pk[0]:.5f} V1 {pk[1]:.3f} Q {pk[2]:.4f} V2 {pk[3]:.3f} "
                      f"| {time.time() - start:.0f}s")

            if stopper.early_stop:
                print(f"  early stop at epoch {epoch} (best {stopper.best_loss:.6f})")
                break

        traj = pd.DataFrame(np.vstack(history["pk_median"]), columns=PK_NAMES)
        traj.insert(0, "epoch", np.arange(len(traj)))
        traj.insert(0, "fold", k)
        traj.to_csv(OUTPUT_DIR / f"fold_{k}_pk_trajectory.csv", index=False)
        all_traj.append(traj)

        torch.save(model.state_dict(), OUTPUT_DIR / f"fold_{k}_model.pt")

        fold_df = predict(model, val_dl, scalers["dv"], device)
        fold_df = fold_df[fold_df["TIME"] > 0]
        metrics = compute_metrics(fold_df["DV_pred"].values, fold_df["DV_obs"].values)
        print(f"  fold {k} metrics: {metrics}")

        all_metrics.append(metrics)
        all_results.append(fold_df)
        all_histories.append(history)

    pd.concat(all_traj, ignore_index=True).to_csv(
        OUTPUT_DIR / "pk_trajectory_all_folds.csv", index=False)
    return all_metrics, all_results, all_histories


def select_best_fold(all_metrics, device):
    """Load the fold model with the highest validation R-squared."""
    best = int(np.argmax([m["R2"] for m in all_metrics]))
    model = PINNTwoCompartment().to(device)
    model.load_state_dict(torch.load(
        OUTPUT_DIR / f"fold_{best + 1}_model.pt", map_location=device))
    model.eval()
    print(f"Best fold: {best + 1} (validation R2 = {all_metrics[best]['R2']:.4f})")
    return model, best
