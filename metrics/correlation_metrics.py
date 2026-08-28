import csv
import os

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np


# Keep all text editable in the primary SVG export.
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['axes.unicode_minus'] = False


_FEATURE_NAME_TRANSLATIONS = {
    '设定电压': 'Set Voltage',
    '工作电压': 'Operating Voltage',
    '平均电压': 'Average Voltage',
    '基准下料间隔': 'Baseline Feed Interval',
    '欠量下料次数': 'Underfeed Count',
    '过量下料次数': 'Overfeed Count',
    '下料次数': 'Feed Count',
    '下料量': 'Feed Amount',
    '氟盐添加量': 'Fluoride Salt Addition',
    '针振': 'Needle Vibration',
    '摆动': 'Swing',
    '总功耗': 'Total Power Consumption',
    '分子比': 'Molecular Ratio',
    '温度': 'Temperature',
    '铝水平': 'Aluminum Level',
    '电解质水平': 'Electrolyte Level',
    '原铝质量': 'Primary Aluminum Quality',
    'Fe含量': 'Fe Content',
    'Si含量': 'Si Content',
    '钙含量': 'Ca Content',
    '氧化铝浓度': 'Alumina Concentration',
    '出铝量': 'Tapped Aluminum Amount',
    '电流': 'Current',
}


def _as_feature_tensor(data, label):
    """Validate and return [samples, time, features] data as float64."""
    array = np.asarray(data, dtype=np.float64)
    if array.ndim != 3:
        raise ValueError(
            f"{label} data must have shape [samples, seq_len, features], "
            f"got {array.shape}."
        )
    if 0 in array.shape:
        raise ValueError(f"{label} data contains an empty dimension: {array.shape}.")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} data contains NaN or infinite values.")
    return array


def feature_correlation_matrix(data, eps=1e-8):
    """Compute the Pearson feature matrix used by LTGAN.correlation_loss.

    Sample and time axes are flattened into observations so this calculation
    follows the training objective exactly.
    """
    array = _as_feature_tensor(data, 'Input')
    flattened = array.reshape(-1, array.shape[-1])
    centered = flattened - flattened.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / max(flattened.shape[0] - 1, 1)
    standard_deviation = np.sqrt(np.clip(np.diag(covariance), eps, None))
    denominator = np.outer(standard_deviation, standard_deviation) + eps
    correlation = covariance / denominator
    return np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0)


def correlation_preservation_metrics(real_data, generated_data):
    """Summarize agreement between real and generated off-diagonal entries."""
    real = _as_feature_tensor(real_data, 'Real')
    generated = _as_feature_tensor(generated_data, 'Synthetic')
    if real.shape[-1] != generated.shape[-1]:
        raise ValueError(
            "Real and synthetic data must have the same feature dimension: "
            f"real={real.shape[-1]}, synthetic={generated.shape[-1]}."
        )

    real_corr = feature_correlation_matrix(real)
    generated_corr = feature_correlation_matrix(generated)
    upper = np.triu_indices(real_corr.shape[0], k=1)
    real_pairs = real_corr[upper]
    generated_pairs = generated_corr[upper]

    if real_pairs.size == 0:
        matrix_r = np.nan
        mae = 0.0
        rmse = 0.0
    else:
        difference = generated_pairs - real_pairs
        mae = float(np.mean(np.abs(difference)))
        rmse = float(np.sqrt(np.mean(difference ** 2)))
        if np.std(real_pairs) <= 1e-12 or np.std(generated_pairs) <= 1e-12:
            matrix_r = np.nan
        else:
            matrix_r = float(np.corrcoef(real_pairs, generated_pairs)[0, 1])

    return {
        'Corr_MAE': mae,
        'Corr_RMSE': rmse,
        'Corr_Matrix_R': matrix_r,
    }


def _resolve_feature_names(feature_names, feature_count):
    if feature_names is None or len(feature_names) != feature_count:
        return [f'Feature {index + 1:02d}' for index in range(feature_count)]
    return [str(name) for name in feature_names]


def _configure_figure_fonts():
    candidates = [
        'Microsoft YaHei',
        'Noto Sans CJK SC',
        'Source Han Sans SC',
        'SimHei',
        'Arial',
        'DejaVu Sans',
    ]
    available = {font.name for font in fm.fontManager.ttflist}
    selected = [font for font in candidates if font in available]
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = selected or ['DejaVu Sans', 'sans-serif']
    plt.rcParams['svg.fonttype'] = 'none'
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['axes.unicode_minus'] = False


def _write_matrix_csv(
        file_path,
        matrix,
        feature_names,
        index_label='feature',
        value_format='.10f',
):
    with open(file_path, 'w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow([index_label] + feature_names)
        for name, row in zip(feature_names, matrix):
            if value_format is None:
                values = [float(value) for value in row]
            else:
                values = [format(value, value_format) for value in row]
            writer.writerow([name] + values)


def _save_source_data(
        output_dir,
        feature_names,
        real_corr,
        generated_corr,
        metrics,
        real_observations,
        generated_observations,
):
    source_dir = os.path.join(output_dir, 'correlation_source_data')
    os.makedirs(source_dir, exist_ok=True)
    absolute_error = np.abs(generated_corr - real_corr)

    _write_matrix_csv(
        os.path.join(source_dir, 'real_feature_correlation.csv'),
        real_corr,
        feature_names,
    )
    _write_matrix_csv(
        os.path.join(source_dir, 'ltdiff_gan_feature_correlation.csv'),
        generated_corr,
        feature_names,
    )
    _write_matrix_csv(
        os.path.join(source_dir, 'absolute_correlation_error.csv'),
        absolute_error,
        feature_names,
    )

    with open(
            os.path.join(source_dir, 'correlation_summary.csv'),
            'w',
            newline='',
            encoding='utf-8-sig',
    ) as file:
        writer = csv.writer(file)
        writer.writerow(['metric', 'value'])
        for key in ('Corr_MAE', 'Corr_RMSE', 'Corr_Matrix_R'):
            writer.writerow([key, f"{metrics[key]:.10f}"])
        writer.writerow(['Variables', len(feature_names)])
        writer.writerow(['Real_observations', real_observations])
        writer.writerow(['Synthetic_observations', generated_observations])
        writer.writerow([
            'Definition',
            'Pearson correlation after flattening sample and time axes',
        ])


def _style_heatmap_axis(ax, feature_names, tick_size):
    feature_count = len(feature_names)
    ticks = np.arange(feature_count)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(feature_names, rotation=90, ha='center', va='top')
    ax.set_yticklabels(feature_names)
    ax.tick_params(axis='both', which='major', labelsize=tick_size, length=0, pad=1.5)
    ax.set_xticks(np.arange(-0.5, feature_count, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, feature_count, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=0.25, alpha=0.38)
    ax.tick_params(which='minor', bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect('equal')


def _annotate_matrix(ax, matrix, threshold, value_format, font_size):
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            color = 'white' if abs(value) >= threshold else '#272727'
            ax.text(
                column_index,
                row_index,
                value_format.format(value),
                ha='center',
                va='center',
                color=color,
                fontsize=font_size,
            )


def _add_panel_label(ax, label):
    ax.text(
        -0.11,
        1.04,
        label,
        transform=ax.transAxes,
        fontsize=8,
        fontweight='bold',
        ha='left',
        va='bottom',
    )


def plot_generated_correlation_heatmap(
        generated_data,
        output_dir,
        feature_names=None,
        filename_stem='correlation_heatmap',
        matrix_filename='synthetic_correlation_matrix.csv',
        title='LTDiff-GAN generated-data variable correlation matrix',
):
    """Save a generated-only heatmap in the Baselines Comparison format.

    The sample and time axes are flattened into observations and Pearson
    correlation is computed exactly as in the baseline heatmap workflow. No
    real-data matrix is included in this figure.
    """
    generated = _as_feature_tensor(generated_data, 'Synthetic')
    feature_names = _resolve_feature_names(feature_names, generated.shape[-1])
    feature_names = [
        _FEATURE_NAME_TRANSLATIONS.get(name, name)
        for name in feature_names
    ]
    flattened = generated.reshape(-1, generated.shape[-1])
    finite_rows = np.all(np.isfinite(flattened), axis=1)
    flattened = flattened[finite_rows]
    if flattened.shape[0] < 2:
        raise ValueError("At least two finite observations are required for correlation.")
    if generated.shape[-1] == 1:
        generated_corr = np.ones((1, 1), dtype=np.float64)
    else:
        with np.errstate(divide='ignore', invalid='ignore'):
            generated_corr = np.asarray(
                np.corrcoef(flattened, rowvar=False),
                dtype=np.float64,
            )
        np.fill_diagonal(generated_corr, 1.0)
        generated_corr = np.clip(generated_corr, -1.0, 1.0)

    os.makedirs(output_dir, exist_ok=True)
    matrix_path = os.path.join(output_dir, matrix_filename)
    _write_matrix_csv(
        matrix_path,
        generated_corr,
        feature_names,
        index_label='',
        value_format=None,
    )

    feature_count = len(feature_names)
    panel_size = min(12.0, max(4.5, 0.58 * feature_count))
    rc_params = {
        'font.family': 'sans-serif',
        'font.sans-serif': [
            'Microsoft YaHei',
            'SimHei',
            'Noto Sans CJK SC',
            'Arial Unicode MS',
            'DejaVu Sans',
        ],
        'axes.unicode_minus': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    }

    with plt.rc_context(rc_params):
        figure, axis = plt.subplots(
            figsize=(panel_size + 1.5, panel_size),
            constrained_layout=True,
        )
        color_map = plt.get_cmap('coolwarm').copy()
        color_map.set_bad(color='#d9d9d9')

        image = axis.imshow(
            np.ma.masked_invalid(generated_corr),
            cmap=color_map,
            vmin=-1.0,
            vmax=1.0,
            aspect='equal',
        )
        axis.set_title(
            title,
            fontsize=13,
            fontweight='bold',
            pad=10,
        )
        axis.set_xticks(np.arange(feature_count), labels=feature_names)
        axis.set_yticks(np.arange(feature_count), labels=feature_names)
        axis.tick_params(axis='x', labelrotation=45, labelsize=8, length=0)
        axis.tick_params(axis='y', labelsize=8, length=0)
        for label in axis.get_xticklabels():
            label.set_horizontalalignment('right')

        axis.set_xticks(np.arange(-0.5, feature_count, 1), minor=True)
        axis.set_yticks(np.arange(-0.5, feature_count, 1), minor=True)
        axis.grid(which='minor', color='white', linestyle='-', linewidth=0.55)
        axis.tick_params(which='minor', bottom=False, left=False)

        if feature_count <= 15:
            annotation_size = max(5, min(8, 90 / feature_count))
            for row in range(feature_count):
                for column in range(feature_count):
                    value = generated_corr[row, column]
                    text = 'N/A' if not np.isfinite(value) else f'{value:.2f}'
                    text_color = (
                        'white'
                        if np.isfinite(value) and abs(value) >= 0.55
                        else 'black'
                    )
                    axis.text(
                        column,
                        row,
                        text,
                        ha='center',
                        va='center',
                        color=text_color,
                        fontsize=annotation_size,
                    )

        color_bar = figure.colorbar(
            image,
            ax=axis,
            fraction=0.035,
            pad=0.04,
            ticks=np.linspace(-1.0, 1.0, 9),
            label='Pearson correlation',
        )
        color_bar.ax.tick_params(labelsize=8)

        base_path = os.path.join(output_dir, filename_stem)
        png_path = f'{base_path}.png'
        pdf_path = f'{base_path}.pdf'
        figure.savefig(png_path, dpi=300, facecolor='white')
        figure.savefig(pdf_path, facecolor='white')
        plt.close(figure)

    print(
        f"Saved variable-correlation matrix to {matrix_path} and heatmap "
        f"to {base_path} (.png, .pdf)"
    )
    return generated_corr


def plot_original_correlation_heatmap(
        original_data,
        output_dir,
        feature_names=None,
        filename_stem='correlation_heatmap',
):
    """Save an original-data heatmap with the identical baseline styling."""
    return plot_generated_correlation_heatmap(
        original_data,
        output_dir,
        feature_names,
        filename_stem=filename_stem,
        matrix_filename='original_correlation_matrix.csv',
        title='Original-data variable correlation matrix',
    )


def plot_correlation_comparison(
        real_data,
        generated_data,
        output_dir,
        feature_names=None,
        filename_stem='feature_correlation_comparison',
):
    """Create a publication-ready correlation comparison and source-data bundle.

    Panels show the real and LTDiff-GAN Pearson matrices on one fixed scale,
    their absolute error, and off-diagonal matrix agreement.
    """
    real = _as_feature_tensor(real_data, 'Real')
    generated = _as_feature_tensor(generated_data, 'Synthetic')
    if real.shape[-1] != generated.shape[-1]:
        raise ValueError(
            "Real and synthetic data must have the same feature dimension: "
            f"real={real.shape[-1]}, synthetic={generated.shape[-1]}."
        )

    feature_names = _resolve_feature_names(feature_names, real.shape[-1])
    real_corr = feature_correlation_matrix(real)
    generated_corr = feature_correlation_matrix(generated)
    absolute_error = np.abs(generated_corr - real_corr)
    metrics = correlation_preservation_metrics(real, generated)

    os.makedirs(output_dir, exist_ok=True)
    _save_source_data(
        output_dir,
        feature_names,
        real_corr,
        generated_corr,
        metrics,
        real.shape[0] * real.shape[1],
        generated.shape[0] * generated.shape[1],
    )

    _configure_figure_fonts()
    feature_count = len(feature_names)
    tick_size = 6.0 if feature_count <= 10 else 4.8
    figure_height_mm = 132 if feature_count <= 10 else 158
    fig = plt.figure(
        figsize=(183 / 25.4, figure_height_mm / 25.4),
        constrained_layout=True,
    )
    grid = fig.add_gridspec(2, 2, width_ratios=(1.0, 1.0), height_ratios=(1.0, 1.0))
    ax_real = fig.add_subplot(grid[0, 0])
    ax_generated = fig.add_subplot(grid[0, 1])
    ax_error = fig.add_subplot(grid[1, 0])
    ax_agreement = fig.add_subplot(grid[1, 1])

    correlation_cmap = plt.get_cmap('RdBu_r')
    error_cmap = plt.get_cmap('magma_r')
    error_vmax = max(0.05, float(np.max(absolute_error)))

    image_real = ax_real.imshow(
        real_corr,
        cmap=correlation_cmap,
        vmin=-1.0,
        vmax=1.0,
        interpolation='nearest',
    )
    ax_generated.imshow(
        generated_corr,
        cmap=correlation_cmap,
        vmin=-1.0,
        vmax=1.0,
        interpolation='nearest',
    )
    image_error = ax_error.imshow(
        absolute_error,
        cmap=error_cmap,
        vmin=0.0,
        vmax=error_vmax,
        interpolation='nearest',
    )

    for axis in (ax_real, ax_generated, ax_error):
        _style_heatmap_axis(axis, feature_names, tick_size)
    if feature_count <= 8:
        _annotate_matrix(ax_real, real_corr, 0.55, '{:.2f}', 4.8)
        _annotate_matrix(ax_generated, generated_corr, 0.55, '{:.2f}', 4.8)
        _annotate_matrix(
            ax_error,
            absolute_error,
            0.55 * error_vmax,
            '{:.2f}',
            4.8,
        )

    ax_real.set_title('Real data', fontsize=7.2, fontweight='bold', pad=5)
    ax_generated.set_title('LTDiff-GAN', fontsize=7.2, fontweight='bold', pad=5)
    ax_error.set_title('Absolute correlation error', fontsize=7.2, fontweight='bold', pad=5)

    corr_colorbar = fig.colorbar(
        image_real,
        ax=(ax_real, ax_generated),
        fraction=0.035,
        pad=0.025,
        shrink=0.82,
    )
    corr_colorbar.set_label('Pearson r', fontsize=6.2)
    corr_colorbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    corr_colorbar.ax.tick_params(labelsize=5.5, length=2)

    error_colorbar = fig.colorbar(
        image_error,
        ax=ax_error,
        fraction=0.046,
        pad=0.025,
        shrink=0.82,
    )
    error_colorbar.set_label('|Δr|', fontsize=6.2)
    error_colorbar.ax.tick_params(labelsize=5.5, length=2)

    upper = np.triu_indices(feature_count, k=1)
    real_pairs = real_corr[upper]
    generated_pairs = generated_corr[upper]
    ax_agreement.axline(
        (-1.0, -1.0),
        (1.0, 1.0),
        color='#767676',
        linestyle='--',
        linewidth=0.8,
        zorder=1,
    )
    ax_agreement.scatter(
        real_pairs,
        generated_pairs,
        s=10 if feature_count <= 10 else 7,
        color='#3775BA',
        edgecolors='white',
        linewidths=0.25,
        alpha=0.72,
        zorder=2,
    )
    ax_agreement.set_xlim(-1.03, 1.03)
    ax_agreement.set_ylim(-1.03, 1.03)
    ax_agreement.set_aspect('equal', adjustable='box')
    ax_agreement.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_agreement.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_agreement.tick_params(labelsize=5.5, width=0.6, length=2.5)
    ax_agreement.set_xlabel('Real-data correlation', fontsize=6.2)
    ax_agreement.set_ylabel('LTDiff-GAN correlation', fontsize=6.2)
    ax_agreement.set_title('Off-diagonal agreement', fontsize=7.2, fontweight='bold', pad=5)
    ax_agreement.grid(color='#D8D8D8', linewidth=0.45, alpha=0.6)
    ax_agreement.spines['top'].set_visible(False)
    ax_agreement.spines['right'].set_visible(False)
    ax_agreement.spines['left'].set_linewidth(0.7)
    ax_agreement.spines['bottom'].set_linewidth(0.7)

    matrix_r = metrics['Corr_Matrix_R']
    matrix_r_text = 'NA' if not np.isfinite(matrix_r) else f'{matrix_r:.3f}'
    ax_agreement.text(
        0.04,
        0.96,
        f"Matrix r = {matrix_r_text}\nMAE = {metrics['Corr_MAE']:.3f}\nRMSE = {metrics['Corr_RMSE']:.3f}",
        transform=ax_agreement.transAxes,
        ha='left',
        va='top',
        fontsize=5.8,
        linespacing=1.35,
        bbox={
            'boxstyle': 'round,pad=0.28',
            'facecolor': 'white',
            'edgecolor': '#B0B0B0',
            'linewidth': 0.5,
            'alpha': 0.92,
        },
    )

    for axis, label in zip(
            (ax_real, ax_generated, ax_error, ax_agreement),
            ('a', 'b', 'c', 'd'),
    ):
        _add_panel_label(axis, label)

    base_path = os.path.join(output_dir, filename_stem)
    fig.savefig(f'{base_path}.svg', bbox_inches='tight', pad_inches=0.03)
    fig.savefig(f'{base_path}.pdf', bbox_inches='tight', pad_inches=0.03)
    fig.savefig(f'{base_path}.tiff', dpi=600, bbox_inches='tight', pad_inches=0.03)
    fig.savefig(f'{base_path}.png', dpi=300, bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)

    print(
        f"Saved feature-correlation comparison to {base_path} "
        "(.svg, .pdf, .tiff, .png)"
    )
    return metrics
