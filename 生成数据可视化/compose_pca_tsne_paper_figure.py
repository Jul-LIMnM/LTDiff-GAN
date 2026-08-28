"""Compose the existing PCA/t-SNE panels into one publication figure.

Figure contract
---------------
Core conclusion:
    The generated samples can be compared with the original samples through
    their overlap and distributional structure in PCA and t-SNE spaces.
Figure archetype:
    Quantitative image grid (seven methods by two embedding views).
Target/output:
    Double-column paper figure, 174 mm wide, with SVG as the editable primary
    output plus PDF, TIFF, and PNG derivatives.
Backend:
    Python only.
Image integrity:
    Source scatter regions are cropped without contrast or colour adjustment.
    Repeated raster legends are blanked and replaced by one shared vector
    legend; no visible scatter point is selectively edited.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image


# Mandatory publication/export settings. Keep SVG/PDF text editable.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["font.size"] = 7
plt.rcParams["legend.frameon"] = False


SOURCE_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = SOURCE_ROOT / "paper_figure"
OUTPUT_STEM = OUTPUT_DIR / "pca_tsne_original_vs_generated_comparison"

METHODS = [
    ("1 TimeGAN", "TimeGAN"),
    ("2 TimeVAE", "TimeVAE"),
    ("3 TimeLDM", "TimeLDM"),
    ("4 TransFusion", "TransFusion"),
    ("5 Diffusion-TS", "Diffusion-TS"),
    ("6 DiMTS", "DiM-TS"),
    ("LTDiff-GAN", "LTDiff-GAN"),
]

EMBEDDINGS = [
    ("PCA", "PCA.png"),
    ("t-SNE", "t-SNE.png"),
]

ORIGINAL_FACE = "#FFCCCC"
ORIGINAL_EDGE = "#FF9999"
SYNTHETIC_FACE = "#CCCCFF"
SYNTHETIC_EDGE = "#9999FF"

FINAL_WIDTH_MM = 174.0
# Preserve the established panel geometry while changing the requested width
# from 183 mm to 174 mm.
FINAL_HEIGHT_MM = 59.69 * FINAL_WIDTH_MM / 183.0
MODEL_TITLE_PT = 9.0
ROW_LABEL_PT = 9.5
PANEL_LABEL_PT = 9.5
LEGEND_PT = 9.0


@dataclass(frozen=True)
class PreparedPanel:
    image: np.ndarray
    axes_bbox: tuple[int, int, int, int]
    legend_bbox: tuple[int, int, int, int]
    original_pixel_count: int
    synthetic_pixel_count: int


def _load_rgb(path: Path) -> np.ndarray:
    """Load an image and composite any transparency over white."""
    rgba = np.asarray(Image.open(path).convert("RGBA"), dtype=np.uint8)
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    rgb = rgba[..., :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
    return np.rint(rgb).astype(np.uint8)


def _detect_axes_bbox(rgb: np.ndarray) -> tuple[int, int, int, int]:
    """Find the long black axes spines and return an inclusive crop box."""
    height, width = rgb.shape[:2]
    dark = np.all(rgb < 80, axis=2)
    candidate_rows = np.flatnonzero(dark.sum(axis=1) > 0.65 * width)
    candidate_cols = np.flatnonzero(dark.sum(axis=0) > 0.65 * height)

    if candidate_rows.size < 2 or candidate_cols.size < 2:
        raise ValueError("Could not detect the rectangular plotting area.")

    left = int(candidate_cols.min())
    right = int(candidate_cols.max())
    top = int(candidate_rows.min())
    bottom = int(candidate_rows.max())

    if right - left < 0.60 * width or bottom - top < 0.60 * height:
        raise ValueError("Detected plotting area is unexpectedly small.")
    return left, top, right, bottom


def _detect_legend_bbox(panel: np.ndarray) -> tuple[int, int, int, int]:
    """Detect the neutral-grey rounded legend frame inside an axes crop."""
    height, width = panel.shape[:2]
    channel_spread = np.ptp(panel.astype(np.int16), axis=2)
    neutral = (
        (channel_spread <= 2)
        & (panel[..., 0] >= 185)
        & (panel[..., 0] <= 235)
    )

    candidate_rows = np.flatnonzero(neutral.sum(axis=1) > 0.10 * width)
    candidate_cols = np.flatnonzero(neutral.sum(axis=0) > 0.04 * height)
    if candidate_rows.size < 2 or candidate_cols.size < 2:
        raise ValueError("Could not detect the repeated in-panel legend.")

    left = int(candidate_cols.min())
    right = int(candidate_cols.max())
    top = int(candidate_rows.min())
    bottom = int(candidate_rows.max())

    width_ratio = (right - left + 1) / width
    height_ratio = (bottom - top + 1) / height
    if not (0.18 <= width_ratio <= 0.32 and 0.08 <= height_ratio <= 0.20):
        raise ValueError(
            "Detected legend has unexpected dimensions: "
            f"width={width_ratio:.3f}, height={height_ratio:.3f}."
        )
    return left, top, right, bottom


def _count_class_pixels(panel: np.ndarray) -> tuple[int, int]:
    """Confirm that both red/original and blue/synthetic marks remain."""
    values = panel.astype(np.int16)
    red = (
        (values[..., 0] - values[..., 1] > 18)
        & (values[..., 0] - values[..., 2] > 18)
    )
    blue = (
        (values[..., 2] - values[..., 0] > 18)
        & (values[..., 2] - values[..., 1] > 18)
    )
    return int(red.sum()), int(blue.sum())


def prepare_panel(path: Path) -> PreparedPanel:
    """Crop one scatter panel and remove only its redundant legend box."""
    rgb = _load_rgb(path)
    left, top, right, bottom = _detect_axes_bbox(rgb)
    panel = rgb[top : bottom + 1, left : right + 1].copy()

    legend_left, legend_top, legend_right, legend_bottom = _detect_legend_bbox(panel)
    pad_x = max(2, int(round(panel.shape[1] * 0.006)))
    pad_y = max(2, int(round(panel.shape[0] * 0.008)))
    x0 = max(1, legend_left - pad_x)
    x1 = min(panel.shape[1] - 2, legend_right + pad_x)
    y0 = max(1, legend_top - pad_y)
    y1 = min(panel.shape[0] - 2, legend_bottom + pad_y)
    panel[y0 : y1 + 1, x0 : x1 + 1] = 255

    original_count, synthetic_count = _count_class_pixels(panel)
    if original_count < 100 or synthetic_count < 100:
        raise ValueError(f"Both sample classes were not retained in {path}.")

    return PreparedPanel(
        image=panel,
        axes_bbox=(left, top, right, bottom),
        legend_bbox=(legend_left, legend_top, legend_right, legend_bottom),
        original_pixel_count=original_count,
        synthetic_pixel_count=synthetic_count,
    )


def build_figure() -> tuple[plt.Figure, list[dict[str, object]]]:
    """Build the seven-column, two-row comparison figure."""
    width_in = FINAL_WIDTH_MM / 25.4
    height_in = FINAL_HEIGHT_MM / 25.4
    fig = plt.figure(figsize=(width_in, height_in), facecolor="white")
    grid = fig.add_gridspec(
        2,
        len(METHODS),
        left=0.058,
        right=0.995,
        bottom=0.055,
        top=0.785,
        wspace=0.055,
        hspace=0.12,
    )

    axes: list[list[plt.Axes]] = [[], []]
    audit: list[dict[str, object]] = []

    for row, (embedding_label, filename) in enumerate(EMBEDDINGS):
        for col, (directory_name, display_name) in enumerate(METHODS):
            source_path = SOURCE_ROOT / directory_name / filename
            if not source_path.exists():
                raise FileNotFoundError(source_path)

            prepared = prepare_panel(source_path)
            ax = fig.add_subplot(grid[row, col])
            axes[row].append(ax)
            ax.imshow(
                prepared.image,
                interpolation="lanczos",
                aspect="equal",
                resample=True,
            )
            ax.set_axis_off()
            ax.set_anchor("C")

            if row == 0:
                ax.set_title(
                    display_name,
                    fontsize=MODEL_TITLE_PT,
                    fontweight="normal",
                    color="#272727",
                    pad=3.0,
                )

            # Draw a complete vector frame over every raster panel.  Relying on
            # the outermost source-image pixels can leave one edge visually
            # incomplete after downsampling at the final journal size.
            ax.add_patch(
                Rectangle(
                    (0.0, 0.0),
                    1.0,
                    1.0,
                    transform=ax.transAxes,
                    fill=False,
                    edgecolor="#202020",
                    linewidth=0.6,
                    joinstyle="miter",
                    antialiased=True,
                    clip_on=False,
                    zorder=10,
                )
            )

            audit.append(
                {
                    "method": display_name,
                    "embedding": embedding_label,
                    "source": source_path,
                    "axes_bbox": prepared.axes_bbox,
                    "legend_bbox": prepared.legend_bbox,
                    "original_pixels": prepared.original_pixel_count,
                    "synthetic_pixels": prepared.synthetic_pixel_count,
                }
            )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=ORIGINAL_FACE,
            markeredgecolor=ORIGINAL_EDGE,
            markeredgewidth=0.8,
            markersize=5.2,
            label="Original",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=SYNTHETIC_FACE,
            markeredgecolor=SYNTHETIC_EDGE,
            markeredgewidth=0.8,
            markersize=5.2,
            label="Generated",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.526, 0.935),
        ncol=2,
        fontsize=LEGEND_PT,
        handletextpad=0.45,
        columnspacing=1.25,
        borderaxespad=0,
    )

    fig.canvas.draw()
    for row, (panel_letter, metric_name) in enumerate((("a", "PCA"), ("b", "t-SNE"))):
        position = axes[row][0].get_position()
        fig.text(
            0.008,
            position.y1,
            panel_letter,
            fontsize=PANEL_LABEL_PT,
            fontweight="bold",
            ha="left",
            va="top",
            color="#272727",
        )
        fig.text(
            0.033,
            (position.y0 + position.y1) / 2,
            metric_name,
            fontsize=ROW_LABEL_PT,
            fontweight="bold",
            rotation=90,
            ha="center",
            va="center",
            color="#272727",
        )

    return fig, audit


def export_figure(fig: plt.Figure) -> list[Path]:
    """Export the publication bundle from the same Python figure object."""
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
    fig, audit = build_figure()
    outputs = export_figure(fig)
    plt.close(fig)

    for item in audit:
        print(
            f"{item['method']:12s} {item['embedding']:6s} "
            f"axes={item['axes_bbox']} legend={item['legend_bbox']} "
            f"red={item['original_pixels']} blue={item['synthetic_pixels']}"
        )
    for path in outputs:
        print(f"saved: {path}")


if __name__ == "__main__":
    main()
