#!/usr/bin/env python3
"""Generate publication figures for the CLIP art paper (read-only on results/)."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

COLUMN_WIDTH_IN = 3.3
FULL_WIDTH_IN = 6.7
DPI = 300
BASE_FONT_PT = 9

# Okabe-Ito colourblind-safe palette — fixed movement → colour mapping.
MOVEMENT_COLORS: dict[str, str] = {
    "Abstract Expressionism": "#D55E00",  # vermillion
    "Cubism": "#0072B2",  # blue
    "Impressionism": "#009E73",  # bluish green
    "Surrealism": "#CC79A7",  # reddish purple
}

MOVEMENT_ORDER: list[str] = [
    "Abstract Expressionism",
    "Cubism",
    "Impressionism",
    "Surrealism",
]

SLUG_TO_DISPLAY: dict[str, str] = {
    "abstract-expressionism": "Abstract Expressionism",
    "cubism": "Cubism",
    "impressionism": "Impressionism",
    "surrealism": "Surrealism",
}

# Paper spellings with correct diacritics (results CSVs use ASCII slugs).
ARTIST_DISPLAY: dict[str, str] = {
    "Andre Masson": "André Masson",
    "Fernand Leger": "Fernand Léger",
    "Joan Miro": "Joan Miró",
    "Rene Magritte": "René Magritte",
    "Salvador Dali": "Salvador Dalí",
}

CHANCE_RATE = 0.25


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.size": BASE_FONT_PT,
            "axes.labelsize": BASE_FONT_PT,
            "axes.titlesize": BASE_FONT_PT,
            "xtick.labelsize": BASE_FONT_PT - 1,
            "ytick.labelsize": BASE_FONT_PT - 1,
            "legend.fontsize": BASE_FONT_PT - 1,
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def display_artist(name: str) -> str:
    return ARTIST_DISPLAY.get(name, name)


def format_accuracy(value: float) -> str:
    if np.isclose(value, round(value, 1)):
        return f"{value:.1f}"
    return f"{value:.2f}"


def save_figure(fig: plt.Figure, stem: str) -> tuple[tuple[float, float], tuple[int, int]]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    png_path = FIGURES_DIR / f"{stem}.png"
    fig_in = fig.get_size_inches()
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_path, format="png", bbox_inches="tight", pad_inches=0.02, dpi=DPI)
    plt.close(fig)

    img = mpl.image.imread(png_path)
    px_h, px_w = img.shape[:2]
    return (float(fig_in[0]), float(fig_in[1])), (int(px_w), int(px_h))


def plot_umap() -> tuple[tuple[float, float], tuple[int, int]]:
    df = pd.read_csv(RESULTS_DIR / "e1_umap_coords.csv")
    df["movement_display"] = df["movement"].map(SLUG_TO_DISPLAY)

    plot_h = COLUMN_WIDTH_IN * 0.95
    legend_h = 0.22
    fig = plt.figure(figsize=(COLUMN_WIDTH_IN, plot_h + legend_h))
    gs = fig.add_gridspec(2, 1, height_ratios=[plot_h, legend_h], hspace=0.03)
    ax = fig.add_subplot(gs[0])

    for movement in MOVEMENT_ORDER:
        mask = df["movement_display"] == movement
        ax.scatter(
            df.loc[mask, "umap_x"],
            df.loc[mask, "umap_y"],
            c=MOVEMENT_COLORS[movement],
            label=movement,
            s=6,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.15,
            rasterized=True,
        )

    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=MOVEMENT_COLORS[movement],
            markeredgecolor="white",
            markeredgewidth=0.4,
            markersize=8,
            linestyle="None",
            label=movement,
        )
        for movement in MOVEMENT_ORDER
    ]

    leg_ax = fig.add_subplot(gs[1])
    leg_ax.axis("off")
    leg_ax.legend(
        handles=legend_handles,
        loc="center",
        ncol=4,
        frameon=True,
        framealpha=0.92,
        borderpad=0.15,
        handletextpad=0.35,
        columnspacing=0.9,
    )
    return save_figure(fig, "fig_umap")


def plot_per_artist() -> tuple[tuple[float, float], tuple[int, int]]:
    df = pd.read_csv(RESULTS_DIR / "e2_per_artist.csv")
    df["movement"] = df["movement"].replace({"Analytical Cubism": "Cubism"})
    plot_df = df.sort_values("loao_accuracy", ascending=True).reset_index(drop=True)
    plot_df["artist_display"] = plot_df["artist"].map(display_artist)

    n_artists = len(plot_df)
    fig_h = 5.0
    bar_thickness = 0.48
    fig, ax = plt.subplots(figsize=(FULL_WIDTH_IN, fig_h))

    y_pos = np.arange(n_artists)
    colors = [MOVEMENT_COLORS[m] for m in plot_df["movement"]]
    bars = ax.barh(
        y_pos,
        plot_df["loao_accuracy"],
        height=bar_thickness,
        color=colors,
        edgecolor="none",
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["artist_display"], fontsize=BASE_FONT_PT)
    ax.invert_yaxis()
    ax.set_xlabel("Style accuracy (artist held out)")
    ax.set_xlim(0, 1.08)

    for bar, acc in zip(bars, plot_df["loao_accuracy"], strict=True):
        ax.text(
            acc + 0.015,
            bar.get_y() + bar.get_height() / 2,
            format_accuracy(acc),
            va="center",
            ha="left",
            fontsize=BASE_FONT_PT - 0.5,
            color="#333333",
        )

    ax.axvline(
        CHANCE_RATE,
        color="#666666",
        linewidth=0.9,
        linestyle="--",
        zorder=1,
    )
    ax.set_ylim(n_artists - 0.28, -0.65)
    ax.text(
        CHANCE_RATE,
        -0.55,
        "chance (0.25)",
        va="bottom",
        ha="center",
        fontsize=BASE_FONT_PT - 1,
        color="#222222",
        zorder=10,
        clip_on=False,
    )

    legend_handles = [
        Patch(facecolor=MOVEMENT_COLORS[m], edgecolor="none", label=m)
        for m in MOVEMENT_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=4,
        frameon=True,
        framealpha=0.92,
        borderpad=0.35,
        handlelength=1.2,
        columnspacing=1.0,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.subplots_adjust(bottom=0.14)
    fig.tight_layout(pad=0.25)
    return save_figure(fig, "fig_per_artist")


def plot_chronology() -> tuple[tuple[float, float], tuple[int, int]]:
    df = pd.read_csv(RESULTS_DIR / "e5_yeargap_distributions.csv")
    clip = df["clip_gap"].to_numpy()
    random = df["random_gap"].to_numpy()

    x_max = 50.0
    x_min = 0.0
    xs = np.linspace(x_min, x_max, 400)

    clip_kde = gaussian_kde(clip)
    random_kde = gaussian_kde(random)

    fig_h = COLUMN_WIDTH_IN * 0.72
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, fig_h))

    ax.plot(xs, clip_kde(xs), color="#0072B2", linewidth=1.6, label="CLIP neighbours")
    ax.fill_between(xs, clip_kde(xs), alpha=0.15, color="#0072B2")
    ax.plot(xs, random_kde(xs), color="#666666", linewidth=1.6, label="Random baseline")
    ax.fill_between(xs, random_kde(xs), alpha=0.12, color="#666666")

    ax.set_xlim(x_min, x_max)
    ax.set_xlabel("Mean absolute year gap")
    ax.set_ylabel("Density")
    ax.legend(frameon=True, framealpha=0.92, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.3)
    return save_figure(fig, "fig_chronology")


def library_versions() -> str:
    packages = ["matplotlib", "numpy", "pandas", "scipy"]
    lines = []
    for pkg in packages:
        try:
            lines.append(f"{pkg}=={importlib.metadata.version(pkg)}")
        except importlib.metadata.PackageNotFoundError:
            lines.append(f"{pkg}=(not installed)")
    return ", ".join(lines)


def main() -> None:
    apply_style()

    specs: list[tuple[str, str, object]] = [
        ("fig_umap", "results/e1_umap_coords.csv", plot_umap),
        ("fig_per_artist", "results/e2_per_artist.csv", plot_per_artist),
        ("fig_chronology", "results/e5_yeargap_distributions.csv", plot_chronology),
    ]

    print(f"Library versions: {library_versions()}\n")
    for stem, source, plot_fn in specs:
        fig_in, px = plot_fn()
        print(
            f"{stem}: built from {source}; "
            f"figure size {fig_in[0]:.2f}×{fig_in[1]:.2f} in, "
            f"PNG {px[0]}×{px[1]} px @ {DPI} dpi"
        )


if __name__ == "__main__":
    main()
