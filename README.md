# PINN_PK_Prediction

A physics-informed neural network (PINN) that predicts nivolumab plasma
concentrations and simultaneously returns the four parameters of a
two-compartment pharmacokinetic model from patient covariates.

The network is trained on virtual patient records reconstructed from
published population pharmacokinetic models of nivolumab. Every layer keeps
the default PyTorch initialization. No value from any published
pharmacokinetic model enters the network as a starting value, as a
constraint, or as a training target. The typical values stored in
`src/config.py` are used only after training, when the predicted parameters
are compared with the nonlinear mixed-effects estimates.

## Repository layout

```
PINN_PK_Prediction/
├── README.md
├── main.py                     entry point, four stages
├── requirements.txt
├── src/
│   ├── config.py               paths, loss weights, hyperparameters
│   ├── dataset.py              scaling, stratified split, 5-fold grouping
│   ├── model.py                concentration network and four parameter networks
│   ├── loss.py                 data loss, physics loss, parameter loss
│   ├── train.py                cross-validation loop and fold selection
│   └── utils.py                metrics, early stopping, prediction
└── evaluate/
    ├── gof.py                  observed versus predicted, standardized residuals
    ├── pk_distribution.py      per-patient parameter histograms
    ├── shap_analysis.py        covariate attribution to predicted concentration
    ├── permutation.py          permutation importance in test RMSE
    ├── covariate_effects.py    reference-patient parameters and covariate ratios
    └── simulation.py           exposure under eight dosing regimens
```

## Model

The concentration network takes scaled time, scaled dose amount, and the five
covariates, and returns one concentration per record. Four separate networks
take the covariates alone and return CL, V1, Q, and V2 through a softplus
output, which keeps every parameter positive.

Covariates: body weight (BW), estimated glomerular filtration rate (EGFR),
sex (SEX), baseline performance status (BPS), and race (RAAS). Continuous
covariates are standardized; categorical covariates enter as 0 or 1.

## Loss function

The training objective has three additive components.

| Term | Scale | Records used | Weight |
| --- | --- | --- | --- |
| `L_data` | standardized | observation records | `lambda_data` |
| `L_physics` | predicted concentration | consecutive intervals | `lambda_physics` |
| `L_param` | log | observation records | `lambda_param` |

`L_data` is the mean squared error between the predicted and the observed
concentration.

`L_physics` is the residual of the two-compartment system evaluated by finite
differences. The peripheral amount is set to zero at the first record and
propagated forward by explicit Euler integration. Each residual is divided by
the predicted concentration, and intervals that end at a dosing record are
excluded, because the concentration changes discontinuously across an
infusion start.

`L_param` compares the closed-form two-compartment solution under the four
predicted parameters with the observed concentration on the log scale. This
term is what links the parameter networks to the data. The closed-form
solution superposes every preceding one-hour infusion.

## Data

`src/config.py` points `DATA_PATH` at the input file. The file must contain
one row per record with the columns `ID`, `TIME`, `AMT`, `DV`, `BW`, `EGFR`,
`SEX`, `BPS`, and `RAAS`. Dosing records carry `AMT > 0` and `DV = 0`.
Observation records carry `DV > 0`.

Scalers are fitted on the complete dataset before the split. Patients are
split into a training and a test set in an 80 to 20 ratio, stratified by sex,
baseline performance status, race, and binned body weight and estimated
glomerular filtration rate. Strata holding fewer than two patients are merged
into a single group. The training set is divided into five folds by
`GroupKFold`, which keeps all records of one patient inside one fold.

## Running

```bash
pip install -r requirements.txt

python main.py --stage train      # cross-validation and test evaluation
python main.py --stage evaluate   # diagnostics, SHAP, permutation, covariate effects
python main.py --stage simulate   # exposure under eight dosing regimens
python main.py --stage all
```

Fold weights, per-fold parameter trajectories, metric tables, prediction
files, and figures are written to `OUTPUT_DIR`.

## Evaluation

Predictive accuracy is reported as MAE, RMSE, MAPE, MPE, the coefficient of
determination, the squared Pearson correlation coefficient, and the
concordance correlation coefficient, on the original concentration scale and
over observation records only. A positive MPE indicates overprediction. The
coefficient of determination and the squared Pearson correlation coefficient
are reported separately, because the two differ whenever the predictions
carry a bias.

Parameter recovery is assessed at the reference covariates of the
nonlinear mixed-effects model, a non-Asian male weighing 79.36 kg with a
baseline performance status of 0 and the cohort median estimated glomerular
filtration rate. Sex and performance status ratios are obtained by changing
one covariate at a time. The body weight exponent is the slope of the
log-transformed parameter against log-transformed body weight across nine
weights from 40 to 120 kg. Every quantity is reported as the mean and the
range across the five fold models.

`evaluate/covariate_effects.py` also reports the median clearance at
initialization and at convergence for each fold, which records how far the
default initialization sat from the converged value.

## Simulation

Thirty-six subpopulations are formed from nine body weights between 40 and
120 kg, both sexes, and a baseline performance status of 0 or 1 or higher,
with the estimated glomerular filtration rate at the cohort median and race
set to non-Asian. At each grid point every parameter is the mean of the
predictions of the five fold models. Four weight-based regimens and four
flat-dose regimens are simulated from the closed-form solution. The
steady-state trough concentration is compared with a minimum effective
concentration of 2.5 ug/mL, and the average concentration over the first
dosing interval is compared with 86.5 ug/mL, the value reported for the
well-tolerated 10 mg/kg every two weeks cohort.

## Requirements

Python 3.10 or later. See `requirements.txt`. The analysis runs on CPU and
uses CUDA automatically when it is available.

## Reproducibility

`SEED` in `src/config.py` fixes the NumPy and PyTorch seeds, the split, the
SHAP background selection, and the permutation shuffles.
