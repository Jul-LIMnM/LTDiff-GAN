"""Build a publication-ready cross-model correlation-matrix comparison.

Figure contract
---------------
Core conclusion:
    The model with the smallest off-diagonal correlation MAE most faithfully
    preserves the real data's inter-variable dependence structure.
Figure archetype:
    Quantitative heatmap grid with a compact metric-ranking panel.
Target/output:
    Double-column paper figure, 174 mm wide, with editable SVG/PDF text and
    600 dpi TIFF/PNG derivatives.
Backend:
    Python only.
Panel map:
    a-h, real and generated-data Pearson correlation matrices; i, descriptive
    ranking by off-diagonal correlation MAE (lower is better).
Evidence hierarchy:
    The shared-scale heatmaps provide structural evidence; panel i quantifies
    their agreement with the real-data matrix.
Statistics:
    One saved generated batch per model; no inferential uncertainty is implied.
Image integrity:
    Matrices are recomputed from the saved sources. DiM-TS and LTDiff-GAN are
    read directly from the user-specified CSV exports. No selective contrast,
    cropping, or model-specific colour scaling is applied.
Reviewer risk:
    The comparison is descriptive for the available batches and is not a
    multi-seed uncertainty analysis.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# Mandatory publication/export settings. Keep SVG/PDF text editable.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 8
plt.rcParams["axes.linewidth"] = 0.7
plt.rcParams["legend.frameon"] = False


SOURCE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SOURCE_DIR.parent
BASELINES_ROOT = PROJECT_ROOT.parent / "Baselines Comparison"
OUTPUT_DIR = SOURCE_DIR / "paper_figure"
SOURCE_DATA_DIR = OUTPUT_DIR / "source_data"
DERIVED_DATA_DIR = SOURCE_DATA_DIR / "derived_matrices"
OUTPUT_STEM = OUTPUT_DIR / "correlation_matrix_model_comparison"

REAL_DATA_PATH = PROJECT_ROOT / "data" / "data.csv"
SEQUENCE_LENGTH = 8

MODEL_PATHS = [
    ("TimeGAN", SOURCE_DATA_DIR / "timegan.csv"),
    ("TimeVAE", SOURCE_DATA_DIR / "timevae.csv"),
    ("TimeLDM", SOURCE_DATA_DIR / "timeldm.csv"),
    ("TransFusion", SOURCE_DATA_DIR / "transfusion.csv"),
    ("Diffusion-TS", SOURCE_DATA_DIR / "diffusing-ts.csv"),
    # Model attribution follows the latest source-data filenames confirmed by
    # the data owner.
    ("DiM-TS", SOURCE_DATA_DIR / "dimts.csv"),
    ("LTDiff-GAN", SOURCE_DATA_DIR / "ltdiff-gan.csv"),
]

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

BASELINE_FILL = "#B4C0E4"
BASELINE_EDGE = "#7884B4"
REAL_TITLE = "#272727"
GRID_WHITE = "#FFFFFF"
AXIS_COLOR = "#000000"


@dataclass(frozen=True)
class CorrelationResult:
    method: str
    matrix: np.ndarray
    windows: int
    observations: int
    corr_mae: float
    corr_rmse: float
    matrix_r: float


def _read_real_data(path: Path) -> tuple[np.ndarray, list[str]]:
    """Load the real CSV and construct the same overlapping length-8 windows."""
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        source_names = next(csv.reader(handle))

    missing = [name for name in source_names if name not in FEATURE_NAME_TRANSLATIONS]
    if missing:
        raise KeyError(f"Missing English translations for: {missing}")
    feature_names = [FEATURE_NAME_TRANSLATIONS[name] for name in source_names]

    values = np.loadtxt(
        path,
        delimiter=",",
        skiprows=1,
        encoding="utf-8-sig",
        dtype=np.float64,
    )
    if values.ndim != 2 or values.shape[1] != len(feature_names):
        raise ValueError(f"Unexpected real-data shape: {values.shape}")
    if values.shape[0] < SEQUENCE_LENGTH:
        raise ValueError("Real data is shorter than the requested sequence length.")
    if not np.isfinite(values).all():
        raise ValueError("Real data contains NaN or infinite values.")

    windows = np.stack(
        [
            values[start : start + SEQUENCE_LENGTH]
            for start in range(values.shape[0] - SEQUENCE_LENGTH + 1)
        ]
    )
    return windows, feature_names


def _load_generated_data(path: Path, feature_count: int) -> np.ndarray:
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            columns = next(csv.reader(handle))
        variable_indices = [
            index
            for index, name in enumerate(columns)
            if name not in {"sample_id", "time_step"}
        ]
        return np.loadtxt(
            path,
            delimiter=",",
            skiprows=1,
            usecols=variable_indices,
            encoding="utf-8-sig",
            dtype=np.float64,
        )

    if not path.exists():
        raise FileNotFoundError(path)
    data = np.asarray(np.load(path), dtype=np.float64)
    if data.ndim != 3:
        raise ValueError(f"{path} has shape {data.shape}; expected 3 dimensions.")
    if data.shape[1] != SEQUENCE_LENGTH or data.shape[2] != feature_count:
        raise ValueError(
            f"{path} has shape {data.shape}; expected [n, {SEQUENCE_LENGTH}, "
            f"{feature_count}]."
        )
    if not np.isfinite(data).all():
        raise ValueError(f"{path} contains NaN or infinite values.")
    return data


def _correlation_matrix(data: np.ndarray) -> np.ndarray:
    flattened = np.asarray(data, dtype=np.float64).reshape(-1, data.shape[-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        matrix = np.asarray(np.corrcoef(flattened, rowvar=False), dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("Correlation calculation produced NaN or infinite values.")
    matrix = np.clip(matrix, -1.0, 1.0)
    np.fill_diagonal(matrix, 1.0)
    return matrix


def _comparison_metrics(real: np.ndarray, generated: np.ndarray) -> tuple[float, float, float]:
    upper = np.triu_indices(real.shape[0], k=1)
    real_pairs = real[upper]
    generated_pairs = generated[upper]
    delta = generated_pairs - real_pairs
    mae = float(np.mean(np.abs(delta)))
    rmse = float(np.sqrt(np.mean(delta**2)))
    matrix_r = float(np.corrcoef(real_pairs, generated_pairs)[0, 1])
    return mae, rmse, matrix_r


def load_results() -> tuple[np.ndarray, list[str], list[CorrelationResult]]:
    real_path = SOURCE_DATA_DIR / "real_correlation_matrix.csv"
    with real_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    feature_names = rows[0][1:]
    real_matrix = np.asarray(
        [[float(value) for value in row[1:]] for row in rows[1:]],
        dtype=np.float64,
    )
    if real_matrix.shape != (len(feature_names), len(feature_names)):
        raise ValueError(f"Unexpected real correlation shape: {real_matrix.shape}")
    if not np.isfinite(real_matrix).all():
        raise ValueError("Real correlation matrix contains NaN or infinite values.")

    results: list[CorrelationResult] = []
    for method, path in MODEL_PATHS:
        data = _load_generated_data(path, len(feature_names))
        matrix = _correlation_matrix(data)
        mae, rmse, matrix_r = _comparison_metrics(real_matrix, matrix)
        if data.ndim == 2:
            observations = int(data.shape[0])
            windows = max(1, observations // SEQUENCE_LENGTH)
        else:
            windows = int(data.shape[0])
            observations = int(data.shape[0] * data.shape[1])
        results.append(
            CorrelationResult(
                method=method,
                matrix=matrix,
                windows=windows,
                observations=observations,
                corr_mae=mae,
                corr_rmse=rmse,
                matrix_r=matrix_r,
            )
        )
    return real_matrix, feature_names, results


def _write_matrix_csv(path: Path, matrix: np.ndarray, feature_names: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["feature"] + feature_names)
        for name, row in zip(feature_names, matrix):
            writer.writerow([name] + [f"{value:.10f}" for value in row])


def write_source_data(
    real_matrix: np.ndarray,
    feature_names: list[str],
    results: list[CorrelationResult],
) -> list[Path]:
    DERIVED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    feature_key_path = DERIVED_DATA_DIR / "feature_key.csv"
    with feature_key_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["feature_index", "full_english_name"])
        for index, name in enumerate(feature_names, start=1):
            writer.writerow([index, name])
    written.append(feature_key_path)

    real_path = DERIVED_DATA_DIR / "real_correlation_matrix.csv"
    _write_matrix_csv(real_path, real_matrix, feature_names)
    written.append(real_path)

    for result in results:
        # Keep the established source-data filename while updating the public
        # model spelling to DiM-TS.
        matrix_stem = (
            "dimts"
            if result.method == "DiM-TS"
            else result.method.lower().replace("-", "_").replace(" ", "_")
        )
        matrix_path = DERIVED_DATA_DIR / f"{matrix_stem}_correlation_matrix.csv"
        _write_matrix_csv(matrix_path, result.matrix, feature_names)
        written.append(matrix_path)

    metrics_path = DERIVED_DATA_DIR / "correlation_preservation_metrics.csv"
    ranked = sorted(results, key=lambda item: item.corr_mae)
    rank_by_method = {item.method: rank for rank, item in enumerate(ranked, start=1)}
    with metrics_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "method",
                "rank_by_corr_mae",
                "corr_mae",
                "corr_rmse",
                "matrix_r",
                "generated_windows",
                "sequence_length",
                "flattened_observations",
                "metric_scope",
            ]
        )
        for result in results:
            writer.writerow(
                [
                    result.method,
                    rank_by_method[result.method],
                    f"{result.corr_mae:.10f}",
                    f"{result.corr_rmse:.10f}",
                    f"{result.matrix_r:.10f}",
                    result.windows,
                    SEQUENCE_LENGTH,
                    result.observations,
                    "off-diagonal Pearson correlations; one saved generated batch",
                ]
            )
    written.append(metrics_path)
    return written


def _style_heatmap_axis(
    ax: plt.Axes,
    labels: list[str],
    label_parity: int | None,
) -> None:
    feature_count = len(labels)
    positions = np.arange(feature_count)
    ax.set_xticks([])
    ax.set_yticks(positions)
    if label_parity is None:
        displayed_labels = [""] * feature_count
    else:
        # At the fixed 94 mm figure height, 23 full names cannot be repeated at
        # 7 pt on both heatmap rows without overlap. Alternate them between the
        # two left axes while keeping every name aligned to its matrix row.
        displayed_labels = [
            name if index % 2 == label_parity else ""
            for index, name in enumerate(labels)
        ]
    ax.set_yticklabels(displayed_labels)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.tick_params(axis="y", labelsize=7.0, length=0, pad=1.2)
    ax.set_xticks(np.arange(-0.5, feature_count, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, feature_count, 1), minor=True)
    ax.grid(which="minor", color=GRID_WHITE, linewidth=0.22, alpha=0.75)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal")


def _add_panel_heading(ax: plt.Axes, label: str, title: str) -> tuple[plt.Text, plt.Text]:
    title_text = ax.text(
        0.5,
        1.02,
        title,
        transform=ax.transAxes,
        fontsize=9.0,
        fontweight="normal",
        color=REAL_TITLE,
        ha="center",
        va="bottom",
    )
    label_text = ax.text(
        0.0,
        1.02,
        label,
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="normal",
        ha="right",
        va="bottom",
        color="#272727",
    )
    return label_text, title_text


def build_figure(
    real_matrix: np.ndarray,
    feature_names: list[str],
    results: list[CorrelationResult],
) -> plt.Figure:
    """Create the shared-scale matrix grid and the descriptive ranking panel."""
    display_names = list(feature_names)
    matrices = [("Real data", real_matrix)] + [
        (result.method, result.matrix) for result in results
    ]

    width_in = 174.0 / 25.4
    height_in = 90.0 / 25.4
    fig = plt.figure(figsize=(width_in, height_in), facecolor="white")
    grid = fig.add_gridspec(
        3,
        5,
        left=0.180,
        right=0.992,
        bottom=0.0416,
        top=0.8566,
        width_ratios=(1.0, 1.0, 1.0, 1.0, 1.0),
        height_ratios=(0.08, 1.0, 1.0),
        wspace=0.008,
        hspace=0.20,
    )

    heatmap_axes: list[plt.Axes] = []
    panel_headings: list[tuple[plt.Axes, plt.Text, plt.Text]] = []
    image = None
    for index, (title, matrix) in enumerate(matrices):
        row = 1 + index // 4
        column = index % 4
        ax = fig.add_subplot(grid[row, column])
        heatmap_axes.append(ax)
        image = ax.imshow(
            matrix,
            cmap="coolwarm",
            vmin=-1.0,
            vmax=1.0,
            interpolation="nearest",
            aspect="equal",
        )
        _style_heatmap_axis(
            ax,
            display_names,
            label_parity=(row - 1) if column == 0 else None,
        )
        panel_headings.append(
            (ax, *_add_panel_heading(ax, f"({chr(ord('a') + index)})", title))
        )

    if image is None:
        raise RuntimeError("No heatmaps were created.")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, label_text, title_text in panel_headings:
        title_bbox = title_text.get_window_extent(renderer=renderer)
        title_left = ax.transAxes.inverted().transform((title_bbox.x0, title_bbox.y0))[0]
        label_text.set_position((title_left - 0.025, 1.02))

    colorbar_axis = fig.add_subplot(grid[0, :4])
    colorbar = fig.colorbar(image, cax=colorbar_axis, orientation="horizontal")
    colorbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    colorbar.ax.tick_params(labelsize=8.5, length=2.5, pad=1.2)
    colorbar_axis.xaxis.set_ticks_position("top")
    colorbar_axis.set_title("Pearson correlation", fontsize=8.5, pad=5.0)
    colorbar.outline.set_linewidth(0.55)

    metric_ax = fig.add_subplot(grid[1:, 4])
    # Align the metric panel precisely with the top and bottom heatmap edges.
    metric_position = metric_ax.get_position()
    heatmap_bottom = min(ax.get_position().y0 for ax in heatmap_axes)
    heatmap_top = max(ax.get_position().y1 for ax in heatmap_axes)
    metric_gap = 0.012
    metric_ax.set_position(
        [
            metric_position.x0 + metric_gap,
            heatmap_bottom,
            metric_position.width - metric_gap,
            heatmap_top - heatmap_bottom,
        ]
    )
    ranked = sorted(results, key=lambda item: item.corr_mae)
    y_positions = np.arange(len(ranked), dtype=float)
    values = np.array([item.corr_mae for item in ranked])
    colors = [BASELINE_FILL] * len(ranked)
    edges = [BASELINE_EDGE] * len(ranked)
    # Highlight LTDiff-GAN with darker color
    for i, result in enumerate(ranked):
        if result.method == "LTDiff-GAN":
            colors[i] = "#8FA3D1"
            edges[i] = "#6B7FA1"
    bars = metric_ax.barh(
        y_positions + 0.13,
        values,
        height=0.34,
        color=colors,
        edgecolor=edges,
        linewidth=0.65,
    )
    metric_ax.set_yticks([])
    metric_ax.set_ylim(len(ranked) - 0.42, -0.55)
    metric_ax.set_xlabel("Correlation MAE\n(lower is better)", fontsize=8.0, labelpad=1.0)
    metric_ax.tick_params(axis="x", labelsize=8.0, length=2.5, width=0.6)
    metric_ax.tick_params(axis="y", length=0, pad=2.0)
    metric_ax.spines["top"].set_visible(False)
    metric_ax.spines["right"].set_visible(False)
    metric_ax.spines["left"].set_visible(True)
    metric_ax.spines["left"].set_color(AXIS_COLOR)
    metric_ax.spines["left"].set_linewidth(0.65)
    metric_ax.spines["bottom"].set_color(AXIS_COLOR)
    metric_ax.spines["bottom"].set_linewidth(0.65)
    metric_ax.grid(axis="x", color="#D8D8D8", linewidth=0.45, alpha=0.75)
    metric_ax.set_axisbelow(True)

    maximum = float(values.max())
    metric_ax.set_xlim(0.0, maximum * 1.35)
    metric_ax.set_xticks([0.0, 0.1, 0.2])
    # Avoid drawing the x=0 gridline on top of the left spine, which would
    # make the vertical axis look thicker than the horizontal axis.
    for tick_value, gridline in zip(metric_ax.get_xticks(), metric_ax.get_xgridlines()):
        if np.isclose(tick_value, 0.0):
            gridline.set_visible(False)
    for bar, result in zip(bars, ranked):
        label_y = bar.get_y() - 0.08
        metric_ax.text(
            maximum * 0.01,
            label_y,
            result.method,
            ha="left",
            va="bottom",
            fontsize=8.0,
            fontweight="normal",
            color="#272727",
        )
        metric_ax.text(
            maximum * 1.32,
            label_y,
            f"{result.corr_mae:.3f}",
            ha="right",
            va="bottom",
            fontsize=8.0,
            fontweight="normal",
            color="#4D4D4D",
        )

    metric_ax.text(
        0.5,
        1.03,
        "Agreement with\nreal data",
        transform=metric_ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        color=REAL_TITLE,
        ha="center",
        va="bottom",
        linespacing=0.95,
    )

    # Raise the plotting area so the bottom of the two-line x-axis label
    # aligns with the bottom edge of the lower heatmaps.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    xlabel_bbox = metric_ax.xaxis.label.get_window_extent(renderer=renderer)
    xlabel_bottom = fig.transFigure.inverted().transform((0.0, xlabel_bbox.y0))[1]
    label_alignment_shift = heatmap_bottom - xlabel_bottom
    if label_alignment_shift > 0:
        metric_position = metric_ax.get_position()
        metric_ax.set_position(
            [
                metric_position.x0,
                metric_position.y0 + label_alignment_shift,
                metric_position.width,
                metric_position.height - label_alignment_shift,
            ]
        )

    return fig


def export_figure(fig: plt.Figure) -> list[Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        OUTPUT_STEM.with_suffix(".svg"),
        OUTPUT_STEM.with_suffix(".pdf"),
        OUTPUT_STEM.with_suffix(".tiff"),
        OUTPUT_STEM.with_suffix(".png"),
    ]
    common = {
        "dpi": 600,
        "facecolor": "white",
        "edgecolor": "none",
        "transparent": False,
    }
    fig.savefig(outputs[0], format="svg", **common)
    fig.savefig(outputs[1], format="pdf", **common)
    fig.savefig(
        outputs[2],
        format="tiff",
        pil_kwargs={"compression": "tiff_lzw"},
        **common,
    )
    fig.savefig(outputs[3], format="png", **common)
    return outputs


def main() -> None:
    real_matrix, feature_names, results = load_results()
    source_paths = write_source_data(real_matrix, feature_names, results)
    fig = build_figure(real_matrix, feature_names, results)
    outputs = export_figure(fig)
    plt.close(fig)

    ranked = sorted(results, key=lambda item: item.corr_mae)
    for rank, result in enumerate(ranked, start=1):
        print(
            f"{rank}. {result.method:12s} "
            f"MAE={result.corr_mae:.6f} "
            f"RMSE={result.corr_rmse:.6f} "
            f"MatrixR={result.matrix_r:.6f} "
            f"windows={result.windows}"
        )
    for path in source_paths:
        print(f"source: {path}")
    for path in outputs:
        print(f"saved: {path}")


if __name__ == "__main__":
    main()
