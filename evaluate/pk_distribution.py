"""Distribution of the individual PK parameters across test patients."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from src.config import NLME_TYPICAL

UNITS = {"CL": "L/h", "V1": "L", "Q": "L/h", "V2": "L"}
PANELS = {"CL": "(a)", "V1": "(b)", "Q": "(c)", "V2": "(d)"}
LEGEND_LOC = {"CL": "upper left", "V1": "upper right",
              "Q": "upper left", "V2": "upper right"}
NUMFMT = {"CL": ".4f", "V1": ".2f", "Q": ".4f", "V2": ".2f"}


def plot_pk_distribution(result_df, save_path=None):
    """Histogram per parameter with the median and the NLME typical value."""
    per_patient = result_df.groupby("ID")[["CL", "V1", "Q", "V2"]].first()
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))

    for ax, name in zip(axes.flatten(), ["CL", "V1", "Q", "V2"]):
        vals = per_patient[name].values
        med = np.median(vals)
        f = NUMFMT[name]

        ax.hist(vals, bins=60, color="steelblue", alpha=0.7, edgecolor="white")
        ax.axvline(NLME_TYPICAL[name], color="red", lw=2.5, linestyle="--",
                   label=f"NLME estimate\n{NLME_TYPICAL[name]:{f}}")
        ax.axvline(med, color="orange", lw=2.5,
                   label=f"PINN median\n{med:{f}}")
        ax.set_xlabel(f"{name} ({UNITS[name]})", fontsize=14)
        ax.set_ylabel("Count", fontsize=14)
        ax.set_title(f"{PANELS[name]} {name}", fontsize=15,
                     loc="left", fontweight="bold")
        ax.tick_params(axis="both", labelsize=12)
        ax.legend(fontsize=11, loc=LEGEND_LOC[name], frameon=True,
                  framealpha=0.8, facecolor="white", edgecolor="0.8")

        if name in ("CL", "Q"):
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            sci = ScalarFormatter(useMathText=True)
            sci.set_scientific(True)
            sci.set_powerlimits((0, 0))
            ax.xaxis.set_major_formatter(sci)
            ax.xaxis.get_offset_text().set_fontsize(12)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"{'Param':<6}{'PINN median':>14}{'NLME':>12}{'ratio':>9}")
    for name in ["CL", "V1", "Q", "V2"]:
        med = np.median(per_patient[name].values)
        f = NUMFMT[name]
        print(f"{name:<6}{med:>14{f}}{NLME_TYPICAL[name]:>12{f}}"
              f"{med / NLME_TYPICAL[name]:>9.3f}")
