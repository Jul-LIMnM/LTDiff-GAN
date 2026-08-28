"""Draw DiMTS and LTDiff-GAN correlation heatmaps from the requested CSVs.

The CSV values are used directly. ``sample_id`` and ``time_step`` are plotting
metadata, so the correlation matrix is calculated from every remaining column
in the order in which it appears in each CSV.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


FIGURE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FIGURE_DIR.parent
BASELINES_ROOT = PROJECT_ROOT.parent / "Baselines Comparison"
SOURCE_DATA_DIR = FIGURE_DIR / "paper_figure" / "source_data"

CSV_SOURCES = (
    (
        "DiMTS",
        BASELINES_ROOT / "6 DiMTS" / "用于变量相关热力图.csv",
        FIGURE_DIR / "DiMTS",
        SOURCE_DATA_DIR / "dimts_correlation_matrix.csv",
    ),
    (
        "LTDiff-GAN",
        PROJECT_ROOT / "用于变量相关热力图.csv",
        FIGURE_DIR / "LTDiff-GAN",
        SOURCE_DATA_DIR / "ltdiff_gan_correlation_matrix.csv",
    ),
)

FEATURE_NAME_TRANSLATIONS = {
    "设定电压": "Set Voltage",
    "工作电压": "Operating Voltage",
    "平均电压": "Average Voltage",
    "基准下料间隔": "Baseline Feed Interval",
    "欠量下料次数": "Underfeed Count",
    "过量下料次数": "Overfeed Count",
    "下料次数": "Feed Count",
    "下料量": "Feed Amount",
    "氟盐添加量": "Fluoride Salt Addition",
    "针振": "Needle Vibration",
    "摆动": "Swing",
    "总功耗": "Total Power Consumption",
    "分子比": "Molecular Ratio",
    "温度": "Temperature",
    "铝水平": "Aluminum Level",
    "电解质水平": "Electrolyte Level",
    "原铝质量": "Primary Aluminum Quality",
    "Fe含量": "Fe Content",
    "Si含量": "Si Content",
    "钙含量": "Ca Content",
    "氧化铝浓度": "Alumina Concentration",
    "出铝量": "Tapped Aluminum Amount",
    "电流": "Current",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def read_requested_csv(path: Path) -> tuple[np.ndarray, list[str]]:
    """Read all variable columns directly, excluding only CSV index columns."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        columns = next(csv.reader(handle))

    variable_indices = [
        index
        for index, name in enumerate(columns)
        if name not in {"sample_id", "time_step"}
    ]
    variable_names = [
        FEATURE_NAME_TRANSLATIONS.get(columns[index], columns[index])
        for index in variable_indices
    ]
    values = np.loadtxt(
        path,
        delimiter=",",
        skiprows=1,
        usecols=variable_indices,
        encoding="utf-8-sig",
        dtype=np.float64,
    )
    return values, variable_names


def write_matrix_csv(path: Path, matrix: np.ndarray, names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["feature"] + names)
        for name, row in zip(names, matrix):
            writer.writerow([name] + [f"{value:.10f}" for value in row])


def draw_heatmap(
    method: str,
    matrix: np.ndarray,
    names: list[str],
    output_stem: Path,
) -> list[Path]:
    """Draw one full-label heatmap on a fixed Pearson scale."""
    figure, axis = plt.subplots(figsize=(13.5, 12.0), constrained_layout=True)
    image = axis.imshow(
        matrix,
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        interpolation="nearest",
        aspect="equal",
    )

    positions = np.arange(len(names))
    axis.set_title(
        f"{method} generated-data variable correlation matrix",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    axis.set_xticks(positions, labels=names)
    axis.set_yticks(positions, labels=names)
    axis.tick_params(axis="x", labelrotation=45, labelsize=8, length=0)
    axis.tick_params(axis="y", labelsize=8, length=0)
    for label in axis.get_xticklabels():
        label.set_horizontalalignment("right")

    axis.set_xticks(np.arange(-0.5, len(names), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(names), 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=0.55)
    axis.tick_params(which="minor", bottom=False, left=False)

    colorbar = figure.colorbar(
        image,
        ax=axis,
        fraction=0.035,
        pad=0.04,
        ticks=np.linspace(-1.0, 1.0, 9),
        label="Pearson correlation",
    )
    colorbar.ax.tick_params(labelsize=8)

    png_path = output_stem.with_suffix(".png")
    pdf_path = output_stem.with_suffix(".pdf")
    figure.savefig(png_path, dpi=300)
    figure.savefig(pdf_path)
    plt.close(figure)
    return [png_path, pdf_path]


def main() -> None:
    for method, csv_path, output_stem, matrix_path in CSV_SOURCES:
        values, names = read_requested_csv(csv_path)
        matrix = np.asarray(np.corrcoef(values, rowvar=False), dtype=np.float64)
        write_matrix_csv(matrix_path, matrix, names)
        outputs = draw_heatmap(method, matrix, names, output_stem)
        print(f"source: {csv_path}")
        print(f"matrix: {matrix_path}")
        for output in outputs:
            print(f"saved: {output}")


if __name__ == "__main__":
    main()
