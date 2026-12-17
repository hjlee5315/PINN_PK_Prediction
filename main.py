"""Entry point for the PINN pharmacokinetic analysis.

    python main.py --stage all

Stages
    train     five-fold cross-validation and test-set evaluation
    evaluate  goodness-of-fit, parameter distribution, SHAP, permutation
    simulate  exposure under eight dosing regimens
    all       every stage in order
"""

import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from evaluate import covariate_effects as ce
from evaluate import simulation as sim
from evaluate.gof import plot_diagnostics
from evaluate.permutation import run_permutation
from evaluate.pk_distribution import plot_pk_distribution
from evaluate.shap_analysis import run_shap
from src.config import CONFIG, DATA_PATH, OUTPUT_DIR, SEED
from src.dataset import PKDataset, collate_fn, load_and_split
from src.train import run_cross_validation, select_best_fold
from src.utils import compute_metrics, predict


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def test_loader(data):
    ds = PKDataset(data["df_norm"][data["df_norm"]["ID"].isin(data["test_ids"])],
                   data["df"][data["df"]["ID"].isin(data["test_ids"])])
    return DataLoader(ds, batch_size=CONFIG["batch_size"], shuffle=False,
                      collate_fn=collate_fn, num_workers=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all",
                        choices=["train", "evaluate", "simulate", "all"])
    parser.add_argument("--data", default=str(DATA_PATH))
    args = parser.parse_args()

    set_seed()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data = load_and_split(args.data)
    loader = test_loader(data)
    egfr_median = float(data["df"]["EGFR"].median())

    # ── Training ─────────────────────────────────────────────────────────
    if args.stage in ("train", "all"):
        metrics, fold_results, _ = run_cross_validation(data, device)
        cv = pd.DataFrame(metrics)
        cv.index = [f"fold {i}" for i in range(1, len(cv) + 1)]
        cv.loc["mean"] = cv.mean(numeric_only=True)
        cv.to_csv(OUTPUT_DIR / "cv_metrics.csv")
        print("\nCross-validation metrics\n" + cv.round(4).to_string())

        pd.concat(fold_results, ignore_index=True).to_csv(
            OUTPUT_DIR / "cv_predictions.csv", index=False)

        model, _ = select_best_fold(metrics, device)
        test_df = predict(model, loader, data["scalers"]["dv"], device)
        test_df = test_df[test_df["TIME"] > 0]
        test_df.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
        print("Test metrics: "
              f"{compute_metrics(test_df['DV_pred'].values, test_df['DV_obs'].values)}")

    # ── Evaluation ───────────────────────────────────────────────────────
    if args.stage in ("evaluate", "all"):
        if args.stage == "evaluate":
            metrics = pd.read_csv(OUTPUT_DIR / "cv_metrics.csv",
                                  index_col=0).iloc[:-1].to_dict("records")
            model, _ = select_best_fold(metrics, device)
            test_df = pd.read_csv(OUTPUT_DIR / "test_predictions.csv")

        plot_diagnostics(test_df, save_path=OUTPUT_DIR / "diagnostics.png")
        plot_pk_distribution(test_df, save_path=OUTPUT_DIR / "pk_distribution.png")
        run_shap(model, data["df_norm"], data["test_ids"],
                 data["scalers"]["dv"], device,
                 save_path=OUTPUT_DIR / "shap_summary.png")
        run_permutation(model, loader, data["scalers"]["dv"], device,
                        save_path=OUTPUT_DIR / "permutation_importance.png")

        fold_models = ce.load_fold_models(device)
        ref = ce.reference_values(fold_models, data["scalers"]["continuous"],
                                  egfr_median, device)
        print("\nPK parameters at the reference covariates\n" + ref.to_string())
        eff = ce.covariate_effects(fold_models, data["scalers"]["continuous"],
                                   egfr_median, device)
        print("\nCovariate effects\n" + eff.to_string(index=False))
        print("\nConvergence from the default initialization\n"
              + ce.convergence_record().round(5).to_string(index=False))

    # ── Simulation ───────────────────────────────────────────────────────
    if args.stage in ("simulate", "all"):
        fold_models = ce.load_fold_models(device)
        grid = sim.build_grid(fold_models, data["scalers"]["continuous"],
                              egfr_median, device)
        grid.to_csv(OUTPUT_DIR / "simulation_grid.csv", index=False)

        simulated = sim.simulate(grid)
        trough = sim.summarize(simulated, "Ctrough_ss", sim.MEC, "below")
        cavg = sim.summarize(simulated, "Cavg_first", sim.CAVG_REFERENCE, "above")
        trough.to_csv(OUTPUT_DIR / "summary_ctrough_ss.csv", index=False)
        cavg.to_csv(OUTPUT_DIR / "summary_cavg_first.csv", index=False)

        print(f"\nSteady-state trough concentration, "
              f"subpopulations below {sim.MEC} ug/mL\n"
              + trough.to_string(index=False))
        print(f"\nAverage concentration over the first interval, "
              f"subpopulations above {sim.CAVG_REFERENCE} ug/mL\n"
              + cavg.to_string(index=False))

        sim.boxplot(simulated, "Ctrough_ss", sim.MEC,
                    "Steady-state trough concentration (ug/mL)",
                    "ctrough_ss.png")
        sim.boxplot(simulated, "Cavg_first", sim.CAVG_REFERENCE,
                    "Average concentration, first interval (ug/mL)",
                    "cavg_first.png")

    print(f"\nOutputs written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
