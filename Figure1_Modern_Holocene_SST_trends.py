#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Figure 1: Modern and early-to-mid Holocene Arabian Sea sea-surface temperature trend maps

This script calculates and plots two Arabian Sea sea-surface temperature (SST)
trend maps:

1. Modern SST trend for 1870–2023 using HadISST.
2. Early-to-mid Holocene SST trend for 10.1–6.1 ka using the LGMR SST
   ensemble reconstruction of Osman et al. (2021).

The trend is calculated at each grid point using linear regression and is
reported as °C per century.

Input files:
    data/HadISST_sst.nc
    data/Arabian Sea ens SST.nc

Output:
    output/Modern_Holocene_SST_trends_2panel.pdf

Required packages:
    xarray, numpy, matplotlib, scipy, cartopy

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

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

import cartopy.crs as ccrs
import cartopy.feature as cfeature

from matplotlib.ticker import MultipleLocator, ScalarFormatter
import matplotlib as mpl


# ============================================================
# 2. Global plotting settings
# ============================================================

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

# This script uses paths relative to the main repository folder.
# It can be run from the main folder using:
#
#     python scripts/Figure1_Modern_Holocene_SST_trends.py
#
# Required files must be placed in:
#
#     data/HadISST_sst.nc
#     data/Arabian Sea ens SST.nc

BASE_DIR = Path(__file__).resolve().parents[1]

file_path_modern = BASE_DIR / "data" / "HadISST_sst.nc"
file_path_holo = BASE_DIR / "data" / "Arabian Sea ens SST.nc"

output_path = BASE_DIR / "output" / "Modern_Holocene_SST_trends_2panel.pdf"

# Create output folder if it does not already exist.
output_path.parent.mkdir(parents=True, exist_ok=True)


# ============================================================
# 4. Site locations
# ============================================================

# Site coordinates are given as:
# "Site name": (latitude, longitude)
# These markers are plotted only on the modern SST trend panel.

sites = {
    "SK240/496": (21 + 16 / 60, 68 + 34 / 60 + 1 / 3600),
    "P178-15P": (11 + 57.3 / 60, 44 + 18 / 60),
    "SO42-74KL": (14 + 19 / 60, 57 + 20 / 60),
    "NIOP905": (10 + 47 / 60, 51 + 56 / 60),
    "SO90_56KA_39": (24 + 50.01 / 60, 65 + 55.01 / 60),
    "MD00-2354": (21 + 2.55 / 60, 61 + 28.51 / 60),
    "SO90-93KL": (23 + 35 / 60, 64 + 13 / 60),
    "723A": (18.0518, 57.6090),
    "SK240/505": (20 + 13.98 / 60, 69 + 2 / 60),
    "SO130-289KL": (23 + 7.34 / 60, 66 + 29.84 / 60),
    "Lonar Lake": (19.9758, 76.5069),
}


# ============================================================
# 5. Function to calculate linear trends
# ============================================================

def calculate_trend(data_array, time_values, multiply_by=100, absolute=False):
    """
    Calculate linear trend at each grid point.

    Parameters
    ----------
    data_array : xarray.DataArray
        SST data with dimensions ordered as time, latitude, longitude.
    time_values : numpy.ndarray
        Time values used for linear regression.
    multiply_by : float
        Multiplier used to convert trend units. For annual data, 100
        converts °C/year to °C/century.
    absolute : bool
        If True, return absolute slope magnitude.

    Returns
    -------
    numpy.ndarray
        Two-dimensional array of SST trends in °C per century.
    """

    nlat = data_array.shape[1]
    nlon = data_array.shape[2]

    slopes = np.full((nlat, nlon), np.nan)

    for i in range(nlat):
        for j in range(nlon):

            y = data_array[:, i, j].values
            valid = np.isfinite(time_values) & np.isfinite(y)

            if valid.sum() >= 3:
                slope, _, _, _, _ = linregress(
                    time_values[valid],
                    y[valid]
                )

                if absolute:
                    slope = abs(slope)

                slopes[i, j] = slope * multiply_by

    return slopes


# ============================================================
# 6. Modern SST trend: 1870–2023
# ============================================================

ds_modern = xr.open_dataset(file_path_modern)
sst_modern = ds_modern["sst"]

# Detect coordinate names.
lat_name = "latitude" if "latitude" in ds_modern.coords else "lat"
lon_name = "longitude" if "longitude" in ds_modern.coords else "lon"

# Select time interval and convert monthly SST to annual means.
sst_modern_subset = sst_modern.sel(
    time=slice("1870-01-01", "2023-12-31")
)

sst_modern_annual = sst_modern_subset.resample(time="YE").mean()

# Select Arabian Sea region.
# HadISST latitude is ordered north to south, so latitude is sliced from 28 to 7.
sst_modern_region = sst_modern_annual.sel(
    {
        lat_name: slice(28, 7),
        lon_name: slice(42, 80),
    }
)

time_modern = np.array(sst_modern_region["time"].dt.year)

slopes_modern = calculate_trend(
    data_array=sst_modern_region,
    time_values=time_modern,
    multiply_by=100,
    absolute=False,
)


# ============================================================
# 7. Holocene SST trend: 10.1–6.1 ka
# ============================================================

ds_holo = xr.open_dataset(file_path_holo)
sst_holo = ds_holo["sst"]

# Ages used for the early-to-mid Holocene trend calculation.
# Values are in years before present.
valid_ages = [
    10100, 9900, 9700, 9500, 9300, 9100, 8900, 8700, 8500, 8300,
    8100, 7900, 7700, 7500, 7300, 7100, 6900, 6700, 6500, 6300, 6100,
]

sst_holo_subset = sst_holo.sel(age=valid_ages)

# Sort from older to younger.
sst_holo_subset = sst_holo_subset.sortby("age", ascending=False)

# Average across ensemble members if the nEns dimension is present.
if "nEns" in sst_holo_subset.dims:
    sst_holo_mean = sst_holo_subset.mean(dim="nEns")
else:
    sst_holo_mean = sst_holo_subset

# Select Arabian Sea region.
sst_holo_region = sst_holo_mean.where(
    (ds_holo["lat"] >= 7.5) &
    (ds_holo["lat"] <= 26.5) &
    (ds_holo["lon"] >= 42) &
    (ds_holo["lon"] <= 80),
    drop=True,
)

time_holo = np.array(sst_holo_region["age"])

# Absolute trend magnitude is used here, following the manuscript figure.
slopes_holo = calculate_trend(
    data_array=sst_holo_region,
    time_values=time_holo,
    multiply_by=100,
    absolute=True,
)


# ============================================================
# 8. Print trend ranges for checking
# ============================================================

print("Modern trend:")
print("Min =", np.nanmin(slopes_modern), "°C/century")
print("Max =", np.nanmax(slopes_modern), "°C/century")
print("Mean =", np.nanmean(slopes_modern), "°C/century")

print("\nHolocene trend:")
print("Min =", np.nanmin(slopes_holo), "°C/century")
print("Max =", np.nanmax(slopes_holo), "°C/century")
print("Mean =", np.nanmean(slopes_holo), "°C/century")


# ============================================================
# 9. Create two-panel figure
# ============================================================

fig, axs = plt.subplots(
    2,
    1,
    figsize=(8, 9),
    dpi=700,
    subplot_kw={"projection": ccrs.PlateCarree()},
)

land_color = "#d9d8c3"


# ============================================================
# 10. Top panel: modern SST trend
# ============================================================

levels_modern = np.linspace(
    np.nanmin(slopes_modern),
    np.nanmax(slopes_modern),
    40,
)

contour1 = axs[0].contourf(
    sst_modern_region[lon_name],
    sst_modern_region[lat_name],
    slopes_modern,
    levels=levels_modern,
    cmap="viridis",
    transform=ccrs.PlateCarree(),
    extend="both",
)

axs[0].add_feature(
    cfeature.LAND,
    facecolor=land_color,
    edgecolor="black",
    linewidth=0.7,
    zorder=3,
)

axs[0].add_feature(
    cfeature.COASTLINE,
    color="black",
    linewidth=0.8,
    zorder=4,
)

axs[0].set_extent([42, 80, 7, 28], crs=ccrs.PlateCarree())

gl1 = axs[0].gridlines(
    draw_labels=True,
    color="#8ea9c6",
    linestyle="--",
    linewidth=0.5,
)

gl1.xlocator = MultipleLocator(5)
gl1.ylocator = MultipleLocator(5)
gl1.right_labels = False
gl1.top_labels = False
gl1.xlabel_style = {"size": 8, "fontfamily": "Arial"}
gl1.ylabel_style = {"size": 8, "fontfamily": "Arial"}

cbar1 = plt.colorbar(
    contour1,
    ax=axs[0],
    orientation="vertical",
    shrink=0.82,
    pad=0.035,
    extend="both",
)

cbar1.set_label("SST trend (°C/century)", fontsize=8)
cbar1.ax.tick_params(labelsize=8)
cbar1.formatter = ScalarFormatter(useMathText=True)
cbar1.formatter.set_powerlimits((0, 0))
cbar1.update_ticks()

axs[0].set_title("Modern SST trend (1870–2023)", fontsize=8)

# Panel label.
axs[0].text(
    -0.02,
    1.02,
    "a",
    transform=axs[0].transAxes,
    fontsize=8,
    fontweight="bold",
)

# Add site markers only to the modern panel.
for site, (lat, lon) in sites.items():

    if site in ["SK240/496", "SK240/505"]:
        axs[0].scatter(
            lon,
            lat,
            marker="*",
            s=150,
            facecolor="yellow",
            edgecolor="black",
            linewidth=0.8,
            transform=ccrs.PlateCarree(),
            zorder=6,
        )

    elif site in ["Lonar Lake", "723A"]:
        axs[0].scatter(
            lon,
            lat,
            marker="s",
            s=45,
            facecolor="lightgray",
            edgecolor="black",
            linewidth=0.8,
            transform=ccrs.PlateCarree(),
            zorder=6,
        )

    else:
        axs[0].scatter(
            lon,
            lat,
            marker="o",
            s=45,
            facecolor="lightgray",
            edgecolor="black",
            linewidth=0.8,
            transform=ccrs.PlateCarree(),
            zorder=6,
        )

    axs[0].text(
        lon + 0.30,
        lat + 0.10,
        site,
        fontsize=6,
        fontfamily="Arial",
        transform=ccrs.PlateCarree(),
        zorder=7,
    )


# ============================================================
# 11. Bottom panel: Holocene SST trend
# ============================================================

levels_holo = np.linspace(
    np.nanmin(slopes_holo),
    np.nanmax(slopes_holo),
    40,
)

contour2 = axs[1].contourf(
    sst_holo_region["lon"],
    sst_holo_region["lat"],
    slopes_holo,
    levels=levels_holo,
    cmap="viridis",
    transform=ccrs.PlateCarree(),
    extend="both",
)

axs[1].add_feature(
    cfeature.LAND,
    facecolor=land_color,
    edgecolor="black",
    linewidth=0.7,
    zorder=3,
)

axs[1].add_feature(
    cfeature.COASTLINE,
    color="black",
    linewidth=0.8,
    zorder=4,
)

axs[1].set_extent([42, 80, 7, 28], crs=ccrs.PlateCarree())

gl2 = axs[1].gridlines(
    draw_labels=True,
    color="#8ea9c6",
    linestyle="--",
    linewidth=0.5,
)

gl2.xlocator = MultipleLocator(5)
gl2.ylocator = MultipleLocator(5)
gl2.right_labels = False
gl2.top_labels = False
gl2.xlabel_style = {"size": 8, "fontfamily": "Arial"}
gl2.ylabel_style = {"size": 8, "fontfamily": "Arial"}

cbar2 = plt.colorbar(
    contour2,
    ax=axs[1],
    orientation="vertical",
    shrink=0.82,
    pad=0.035,
    extend="both",
)

cbar2.set_label("SST trend (°C/century)", fontsize=8)
cbar2.ax.tick_params(labelsize=8)
cbar2.formatter = ScalarFormatter(useMathText=True)
cbar2.formatter.set_powerlimits((0, 0))
cbar2.update_ticks()

axs[1].set_title("Early-to-mid Holocene SST trend (10.1–6.1 ka)", fontsize=8)

# Panel label.
axs[1].text(
    -0.02,
    1.02,
    "b",
    transform=axs[1].transAxes,
    fontsize=8,
    fontweight="bold",
)


# ============================================================
# 12. Save and display
# ============================================================

plt.tight_layout()

plt.savefig(
    output_path,
    format="pdf",
    bbox_inches="tight",
)

plt.show()

print(f"Figure saved to: {output_path}")