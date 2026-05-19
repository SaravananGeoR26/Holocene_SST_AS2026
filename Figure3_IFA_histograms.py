#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Figure 3: Individual foraminiferal isotope histograms

This script plots histograms and kernel-density curves for individual
foraminiferal δ18O and δ13C measurements of G. ruber and T. sacculifer
from selected sediment-core depth intervals.

Input:
    IFA C and O.csv

Required input columns:
    Species
    Depth
    d18O
    d13C

Output:
    IFA_Histogram_Panels_G_ruber_T_sacculifer_700dpi.pdf

Required packages:
    pandas, numpy, matplotlib, seaborn

Written by:
    Saravanan P., Yunnan University

Repository:
    https://github.com/SaravananGeoR26/Holocene_SST_AS2026.git

Updated:
    May 19, 2026
"""

# ============================================================
# 1. Import required libraries
# ============================================================

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns


# ============================================================
# 2. Global plotting settings
# ============================================================

# Use Arial font for journal-style figure formatting.
mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["font.size"] = 8
mpl.rcParams["axes.labelsize"] = 8
mpl.rcParams["axes.titlesize"] = 8
mpl.rcParams["xtick.labelsize"] = 8
mpl.rcParams["ytick.labelsize"] = 8
mpl.rcParams["legend.fontsize"] = 8

# White background without gridlines.
sns.set_theme(style="white")


# ============================================================
# 3. Input and output paths
# ============================================================

# The script uses paths relative to the repository folder.
# It can be run from the main repository folder using:
# python scripts/Figure3_IFA_histograms.py

BASE_DIR = Path(__file__).resolve().parents[1]

input_file = BASE_DIR / "data" / "IFA C and O.csv"

output_file = (
    BASE_DIR
    / "output"
    / "IFA_Histogram_Panels_G_ruber_T_sacculifer_700dpi.pdf"
)

# Create output folder if it does not already exist.
output_file.parent.mkdir(parents=True, exist_ok=True)


# ============================================================
# 4. Load and check input data
# ============================================================

df = pd.read_csv(input_file)

# Check whether the required columns are present.
required_columns = ["Species", "Depth", "d18O", "d13C"]
missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    raise ValueError(
        f"The input file is missing the following required columns: {missing_columns}"
    )

# Clean string columns to avoid problems caused by extra spaces.
df["Species"] = df["Species"].astype(str).str.strip()
df["Depth"] = df["Depth"].astype(str).str.strip()

# Convert isotope columns to numeric values.
# Any non-numeric values are converted to NaN.
df["d18O"] = pd.to_numeric(df["d18O"], errors="coerce")
df["d13C"] = pd.to_numeric(df["d13C"], errors="coerce")

# Remove rows with missing isotope values.
df = df.dropna(subset=["d18O", "d13C"])


# ============================================================
# 5. Select species and depth intervals
# ============================================================

species_to_plot = ["G. ruber", "T. sacculifer"]

df = df[df["Species"].isin(species_to_plot)].copy()

# Depth intervals used in the original figure.
depths = {
    "0-1 cm": ["G. ruber", "T. sacculifer"],
    "98-99 cm": ["G. ruber", "T. sacculifer"],
}


# ============================================================
# 6. Define colours, ticks and axis limits
# ============================================================

species_palette = {
    "G. ruber": "teal",
    "T. sacculifer": "#aa5dad",
}

# Tick intervals used in the original figure.
oxygen_ticks = np.arange(0.55, -3.0, -0.5)
carbon_ticks = np.arange(-0.27, 3.0, 0.5)


# ============================================================
# 7. Create figure
# ============================================================

# sharey="col" reproduces the original layout more closely.
fig, axs = plt.subplots(
    nrows=2,
    ncols=2,
    figsize=(11, 8),
    sharey="col"
)


# ============================================================
# 8. Plot isotope histograms
# ============================================================

for row, (depth, species_list) in enumerate(depths.items()):

    df_sub = df[
        (df["Depth"] == depth) &
        (df["Species"].isin(species_list))
    ].copy()

    # --------------------------------------------------------
    # δ18O histogram
    # --------------------------------------------------------

    sns.histplot(
        data=df_sub,
        x="d18O",
        hue="Species",
        hue_order=species_to_plot,
        kde=True,
        palette=species_palette,
        bins=10,
        alpha=0.5,
        ax=axs[row, 0],
        legend=True
    )

    axs[row, 0].set_title(
        f"{depth} - " + r"$\delta^{18}$O",
        fontsize=8
    )

    axs[row, 0].set_xlabel(
        r"$\delta^{18}$O (‰, VPDB)",
        fontsize=8
    )

    axs[row, 0].set_ylabel(
        "Frequency",
        fontsize=8
    )

    axs[row, 0].set_ylim(0, 27)
    axs[row, 0].set_xlim(0.55, -2.95)
    axs[row, 0].set_xticks(oxygen_ticks)
    axs[row, 0].grid(False)

    # --------------------------------------------------------
    # δ13C histogram
    # --------------------------------------------------------

    sns.histplot(
        data=df_sub,
        x="d13C",
        hue="Species",
        hue_order=species_to_plot,
        kde=True,
        palette=species_palette,
        bins=10,
        alpha=0.5,
        ax=axs[row, 1],
        legend=True
    )

    axs[row, 1].set_title(
        f"{depth} - " + r"$\delta^{13}$C",
        fontsize=8
    )

    axs[row, 1].set_xlabel(
        r"$\delta^{13}$C (‰, VPDB)",
        fontsize=8
    )

    axs[row, 1].set_ylabel(
        "",
        fontsize=8
    )

    axs[row, 1].set_ylim(0, 27)
    axs[row, 1].set_xlim(-0.27, 2.95)
    axs[row, 1].set_xticks(carbon_ticks)
    axs[row, 1].grid(False)


# ============================================================
# 9. Format legends
# ============================================================

# Keep the legend title as "Species", matching the original figure.
for ax in axs.flatten():
    legend = ax.get_legend()
    if legend is not None:
        legend.set_title("Species")
        legend.get_title().set_fontsize(8)

        for text in legend.get_texts():
            text.set_fontsize(8)


# ============================================================
# 10. Final layout, save and display
# ============================================================

plt.tight_layout()

fig.savefig(
    output_file,
    dpi=700,
    bbox_inches="tight"
)

plt.show()

print(f"Figure saved to: {output_file}")