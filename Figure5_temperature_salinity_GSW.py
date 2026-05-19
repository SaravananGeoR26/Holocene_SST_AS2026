#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Figure 5: Temperature-salinity plot for Holocene, modern and CMIP6 scenarios

This script plots reconstructed Holocene sea-surface temperature and
salinity values, modern observational values, pre-industrial CMIP6 values
and future CMIP6 SSP scenarios for the Arabian Sea.

The plot includes potential density anomaly contours (sigma0) calculated
using the Gibbs SeaWater (GSW) Oceanographic Toolbox.

Input files:
    SK240-496 AS.csv
    Dahl 2006.csv

Output:
    TS_ArabianSea_GSW.pdf

Required packages:
    pandas, numpy, matplotlib, gsw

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
import matplotlib.pyplot as plt
import numpy as np
import gsw
import matplotlib as mpl


# ============================================================
# 2. Global plotting settings
# ============================================================

# Use Arial font and 8 pt size for journal-style plotting.
mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["font.size"] = 8
mpl.rcParams["axes.labelsize"] = 8
mpl.rcParams["axes.titlesize"] = 8
mpl.rcParams["xtick.labelsize"] = 8
mpl.rcParams["ytick.labelsize"] = 8
mpl.rcParams["legend.fontsize"] = 8


# ============================================================
# 3. Input and output paths
# ============================================================

# The script uses paths relative to the repository folder.
# It can be run from the main repository folder using:
# python scripts/Figure5_temperature_salinity_GSW.py

BASE_DIR = Path(__file__).resolve().parents[1]

file_496 = BASE_DIR / "data" / "SK240-496 AS.csv"
file_dahl_2006 = BASE_DIR / "data" / "Dahl 2006.csv"

output_path = BASE_DIR / "output" / "TS_ArabianSea_GSW.pdf"

# Create output folder if it does not already exist.
output_path.parent.mkdir(parents=True, exist_ok=True)


# ============================================================
# 4. Load Holocene SST–SSS data
# ============================================================

df_496 = pd.read_csv(file_496)
df_dahl_2006 = pd.read_csv(file_dahl_2006)

# Clean column names.
df_496.columns = df_496.columns.str.strip()
df_dahl_2006.columns = df_dahl_2006.columns.str.strip()

# Add site labels.
df_496["Site"] = "SK240/496"
df_dahl_2006["Site"] = "Dahl 2006"


# ============================================================
# 5. Rename columns for consistency
# ============================================================

rename_dict = {
    "Age (ka)": "Age",
    "Median T": "SST",
    "±1σ interval": "SST_1σ",
    "Median Salinity": "SSS",
    "±1σ interval.1": "SSS_1σ",
    "Period": "Holocene Period",
}

df_496 = df_496.rename(columns=rename_dict)
df_dahl_2006 = df_dahl_2006.rename(columns=rename_dict)


# ============================================================
# 6. Combine and clean datasets
# ============================================================

df = pd.concat([df_496, df_dahl_2006], ignore_index=True)

# Clean text columns.
df["Holocene Period"] = df["Holocene Period"].astype(str).str.strip()
df["Site"] = df["Site"].astype(str).str.strip()

# Convert numerical columns to numeric format.
numeric_columns = ["Age", "SST", "SST_1σ", "SSS", "SSS_1σ"]

for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove rows missing required plotting values.
df = df.dropna(subset=["SST", "SSS", "SST_1σ", "SSS_1σ"])


# ============================================================
# 7. Plot settings
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

# Colours represent Holocene intervals.
period_colours = {
    "Early Holocene": "blue",
    "Mid Holocene": "green",
    "Late Holocene": "red",
}

# Marker shapes represent datasets/sites.
site_markers = {
    "SK240/496": "o",
    "Dahl 2006": "s",
}


# ============================================================
# 8. Plot individual Holocene values with ±1σ uncertainty
# ============================================================

for period in df["Holocene Period"].dropna().unique():
    for site in df["Site"].dropna().unique():

        sub = df[
            (df["Holocene Period"] == period) &
            (df["Site"] == site)
        ]

        if sub.empty:
            continue

        ax.errorbar(
            sub["SSS"],
            sub["SST"],
            xerr=sub["SSS_1σ"],
            yerr=sub["SST_1σ"],
            fmt=site_markers.get(site, "o"),
            color=period_colours.get(period, "gray"),
            markersize=4,
            capsize=1.2,
            alpha=0.5,
            linestyle="none",
        )


# ============================================================
# 9. Plot representative Holocene median points
# ============================================================

# The first row within each Holocene period and site is used here because
# the input files contain representative median values and their original
# ±1σ uncertainty estimates.
grouped = df.groupby(["Holocene Period", "Site"], as_index=False).first()

for _, row in grouped.iterrows():

    period = row["Holocene Period"]
    site = row["Site"]

    ax.errorbar(
        row["SSS"],
        row["SST"],
        xerr=row["SSS_1σ"],
        yerr=row["SST_1σ"],
        fmt=site_markers.get(site, "o"),
        markerfacecolor="white",
        markeredgecolor=period_colours.get(period, "gray"),
        markeredgewidth=2,
        markersize=12,
        capsize=5,
        linestyle="none",
        label=f"{period}, {site}",
    )


# ============================================================
# 10. Add isopycnals using GSW
# ============================================================

# Salinity and temperature grids for calculating sigma0.
salinity_grid = np.linspace(33.5, 41.0, 300)
temperature_grid = np.linspace(22.5, 30.5, 300)

S, T = np.meshgrid(salinity_grid, temperature_grid)

# Potential density anomaly referenced to the sea surface.
sigma0 = gsw.sigma0(S, T)

cs = ax.contour(
    S,
    T,
    sigma0,
    levels=np.arange(21, 29, 0.5),
    colors="gray",
    linestyles="dashed",
    linewidths=0.6,
)

ax.clabel(
    cs,
    inline=True,
    fontsize=8,
    fmt="%.1f",
)


# ============================================================
# 11. Plot CMIP6 future SSP scenarios
# ============================================================

# SSP scenarios are shown as violet-filled squares with black outlines.
future_cmip6 = [
    {
        "Scenario": "SSP2-4.5",
        "SST": 28.38,
        "SST_1σ": 0.462,
        "SSS": 36.50,
        "SSS_1σ": 0.256,
    },
    {
        "Scenario": "SSP5-8.5",
        "SST": 29.82,
        "SST_1σ": 0.463,
        "SSS": 36.45,
        "SSS_1σ": 0.281,
    },
]

for entry in future_cmip6:

    ax.errorbar(
        entry["SSS"],
        entry["SST"],
        xerr=entry["SSS_1σ"],
        yerr=entry["SST_1σ"],
        fmt="s",
        markersize=11,
        capsize=3,
        markerfacecolor="violet",
        markeredgecolor="black",
        markeredgewidth=1.5,
        ecolor="violet",
        elinewidth=1,
        linestyle="none",
        label=f"{entry['Scenario']} (2080–2100)",
    )


# ============================================================
# 12. Plot modern observational value
# ============================================================

# Modern observations are shown as a blue square.
modern = {
    "SST": 27.14,
    "SST_1σ": 0.378,
    "SSS": 36.47,
    "SSS_1σ": 0.017,
    "Color": "dodgerblue",
}

ax.errorbar(
    modern["SSS"],
    modern["SST"],
    xerr=modern["SSS_1σ"],
    yerr=modern["SST_1σ"],
    fmt="s",
    markersize=16,
    capsize=3,
    markerfacecolor="white",
    markeredgecolor=modern["Color"],
    markeredgewidth=1.8,
    ecolor=modern["Color"],
    elinewidth=1,
    linestyle="none",
    label="Modern observations",
)


# ============================================================
# 13. Plot pre-industrial CMIP6 value
# ============================================================

preindustrial = {
    "SST": 26.46,
    "SST_1σ": 0.50,
    "SSS": 36.28,
    "SSS_1σ": 0.327,
    "Color": "purple",
}

ax.errorbar(
    preindustrial["SSS"],
    preindustrial["SST"],
    xerr=preindustrial["SSS_1σ"],
    yerr=preindustrial["SST_1σ"],
    fmt="D",
    markersize=11,
    capsize=3,
    markerfacecolor="white",
    markeredgecolor=preindustrial["Color"],
    markeredgewidth=1.8,
    ecolor=preindustrial["Color"],
    elinewidth=1,
    linestyle="none",
    label="CMIP6 pre-industrial (1850–1950)",
)


# ============================================================
# 14. Final plot settings
# ============================================================

ax.set_xlabel("Salinity (‰)")
ax.set_ylabel("Temperature (°C)")

ax.set_title(
    "Arabian Sea temperature–salinity structure: Holocene, modern and CMIP6",
    fontsize=8,
)

ax.set_xlim(33.5, 41.0)
ax.set_ylim(22.5, 30.5)

ax.grid(False)

# Keep legend compact.
ax.legend(
    fontsize=8,
    loc="lower left",
    frameon=True,
)


# ============================================================
# 15. Save and display figure
# ============================================================

plt.tight_layout()

plt.savefig(
    output_path,
    format="pdf",
    dpi=500,
    bbox_inches="tight",
)

plt.show()

print(f"Figure saved to: {output_path}")