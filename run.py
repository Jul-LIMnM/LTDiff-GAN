import numpy as np
import os
import csv
import torch
import ltgan
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from data_loading import load_data_minmax
from metrics.discriminative_metrics import discriminative_score_metrics
from metrics.predictive_metrics import predictive_score_metrics
from metrics.visualization_metrics import visualization
from metrics.statistical_metrics import compute_fid, compute_mmd, compute_wasserstein, compute_acf_difference
from metrics.correlation_metrics import (
    plot_correlation_comparison,
    plot_generated_correlation_heatmap,
)


def configure_matplotlib_fonts():
    """Use a local CJK font when plotting Chinese feature names."""
    cjk_font_candidates = [
        'Microsoft YaHei',
        'SimHei',
        'SimSun',
        'Noto Sans CJK SC',
        'Source Han Sans SC',
        'Arial Unicode MS',
    ]
    available_fonts = {font.name for font in fm.fontManager.ttflist}
    for font_name in cjk_font_candidates:
        if font_name in available_fonts:
            plt.rcParams['font.sans-serif'] = [font_name, 'DejaVu Sans']
            break
    plt.rcParams['axes.unicode_minus'] = False


configure_matplotlib_fonts()


def load_feature_names(opt, dim):
    """Read feature names from the source CSV header when available."""
    filename = 'stock_data.csv' if opt.data_name == 'stock' else 'data.csv'
    file_path = os.path.join(opt.data_dir, filename)
    fallback = [f'feature_{i + 1:02d}' for i in range(dim)]
    encodings = ['utf-8-sig', 'gb18030', 'gbk', 'latin1']

    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                header = f.readline().strip()
            names = [name.strip() for name in header.split(',')]
            if len(names) == dim and all(names):
                return names
            return fallback
        except UnicodeDecodeError:
            continue
        except OSError:
            return fallback

    return fallback


def safe_plot_filename(name, index):
    safe_name = ''.join(
        char if char.isalnum() or char in ('-', '_') else '_'
        for char in str(name)
    ).strip('_')
    if not safe_name:
        safe_name = f'feature_{index + 1:02d}'
    return f'feature_curve_{index + 1:02d}_{safe_name}.png'


def resolve_sample_index(sample_idx, sample_count, label):
    if sample_count <= 0:
        raise ValueError(f"{label} has no samples to plot.")
    resolved_idx = sample_idx + sample_count if sample_idx < 0 else sample_idx
    if resolved_idx < 0 or resolved_idx >= sample_count:
        raise ValueError(
            f"{label} sample index {sample_idx} is out of range for "
            f"{sample_count} samples."
        )
    return resolved_idx


def _write_generated_data_csv(file_path, generated_data, feature_names):
    """Write a 3D synthetic batch as sample/time-indexed tabular rows."""
    with open(file_path, 'w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(['sample_id', 'time_step'] + list(feature_names))
        for sample_id, sample in enumerate(generated_data):
            for time_step, values in enumerate(sample):
                writer.writerow(
                    [sample_id, time_step]
                    + [f'{float(value):.10g}' for value in values]
                )


def save_generated_data(
        generated_data,
        output_dir,
        feature_names=None,
        data_min=None,
        data_max=None,
):
    """Save generated sequences in NPY and sample/time-indexed CSV formats.

    The normalized arrays are the model's direct outputs. When source-data
    extrema are supplied, an additional pair of files is inverse-transformed
    to the source variable scales without clipping model outputs.
    """
    generated = np.asarray(generated_data, dtype=np.float32)
    if generated.ndim != 3 or 0 in generated.shape:
        raise ValueError(
            "Generated data must have non-empty shape "
            f"[samples, seq_len, features], got {generated.shape}."
        )
    if not np.isfinite(generated).all():
        raise ValueError("Generated data contains NaN or infinite values.")

    feature_count = generated.shape[-1]
    if feature_names is None or len(feature_names) != feature_count:
        feature_names = [f'feature_{index + 1:02d}' for index in range(feature_count)]
    else:
        feature_names = [str(name) for name in feature_names]

    os.makedirs(output_dir, exist_ok=True)
    normalized_npy = os.path.join(output_dir, 'generated_data_normalized.npy')
    normalized_csv = os.path.join(output_dir, 'generated_data_normalized.csv')
    np.save(normalized_npy, generated)
    _write_generated_data_csv(normalized_csv, generated, feature_names)

    saved_paths = [normalized_npy, normalized_csv]
    if data_min is not None and data_max is not None:
        data_min = np.asarray(data_min, dtype=np.float64)
        data_max = np.asarray(data_max, dtype=np.float64)
        if data_min.shape != (feature_count,) or data_max.shape != (feature_count,):
            raise ValueError(
                "Source min/max feature dimensions do not match generated data: "
                f"min={data_min.shape}, max={data_max.shape}, "
                f"generated_features={feature_count}."
            )
        generated_original_scale = (
            generated.astype(np.float64)
            * (data_max - data_min + 1e-7)
            + data_min
        )
        original_npy = os.path.join(
            output_dir,
            'generated_data_original_scale.npy',
        )
        original_csv = os.path.join(
            output_dir,
            'generated_data_original_scale.csv',
        )
        np.save(original_npy, generated_original_scale)
        _write_generated_data_csv(
            original_csv,
            generated_original_scale,
            feature_names,
        )
        saved_paths.extend([original_npy, original_csv])

    print(
        f"Saved generated data with shape {generated.shape} to "
        + ', '.join(saved_paths)
    )
    return saved_paths


def plot_feature_comparison_curves(
        ori_data,
        generated_data,
        output_dir,
        feature_names=None,
        sample_idx=0
):
    """Plot one original-vs-synthetic curve per feature.

    The plotted curves use one real window and one generated window. The two
    windows are not a paired sample; they are drawn at the same sample index.
    """
    real_data = np.asarray(ori_data, dtype=float)
    fake_data = np.asarray(generated_data, dtype=float)
    if real_data.ndim != 3 or fake_data.ndim != 3:
        raise ValueError(
            "Feature comparison curves expect 3D arrays shaped "
            "[samples, seq_len, features]."
        )
    if real_data.shape[1:] != fake_data.shape[1:]:
        raise ValueError(
            "Real and synthetic data must share [seq_len, features] shape: "
            f"real={real_data.shape}, synthetic={fake_data.shape}."
        )

    curve_dir = os.path.join(output_dir, 'feature_curves')
    os.makedirs(curve_dir, exist_ok=True)

    seq_len, dim = real_data.shape[1], real_data.shape[2]
    if feature_names is None or len(feature_names) != dim:
        feature_names = [f'feature_{i + 1:02d}' for i in range(dim)]

    real_idx = resolve_sample_index(sample_idx, real_data.shape[0], 'Real data')
    fake_idx = resolve_sample_index(sample_idx, fake_data.shape[0], 'Synthetic data')
    real_window = real_data[real_idx]
    fake_window = fake_data[fake_idx]
    x_axis = np.arange(seq_len)

    for dim_idx, feature_name in enumerate(feature_names):
        plt.figure(figsize=(8, 3))
        plt.plot(
            x_axis,
            real_window[:, dim_idx],
            label='Original',
            color='#4DB6AC',
            linewidth=1.6,
        )
        plt.plot(
            x_axis,
            fake_window[:, dim_idx],
            label='Synthetic',
            color='#B57BD2',
            linestyle='--',
            linewidth=1.4,
        )
        plt.title(f"{feature_name} (sample {sample_idx})")
        plt.xlabel('Time step')
        plt.ylabel('Normalized value')
        plt.grid(alpha=0.25, linewidth=0.5)
        plt.legend(loc='best', frameon=True, fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(curve_dir, safe_plot_filename(feature_name, dim_idx)), dpi=300)
        plt.close()

    print(
        f"Saved feature comparison curves to {curve_dir} "
        f"(real sample {real_idx}, synthetic sample {fake_idx})"
    )


def train(opt, ori_data):
    # Model Setting
    model = ltgan.LTGAN(opt, ori_data)
    per_print_num = max(1, int(opt.embedder_iterations / max(1, opt.print_times)))
    # 1. Embedding network training
    print('Start Embedding Network Training')
    for i in range(opt.embedder_iterations):
        model.gen_real_batch()
        model.batch_forward()
        model.train_embedder()
        if i % per_print_num == 0:
            print('step: ' + str(i) + '/' + str(opt.embedder_iterations) +
                  ', e_loss: ' + str(np.round(float(np.sqrt(model.E_loss_T0.item())), 4)))
    print('Finish Embedding Network Training')
    model.update_latent_stats()
    model.freeze_embedder_recovery()

    joint_iterations = opt.joint_iterations

    # 2. Joint Training
    print('Start Joint Training')
    per_print_num = max(1, int(joint_iterations / max(1, opt.print_times)))
    for i in range(joint_iterations):
        # Generator training (twice more than discriminator training)
        for kk in range(opt.multiplier):
            model.gen_batch()
            # train_generator recomputes the synthetic path from H_t and keeps
            # Embedder/Recovery frozen while still backpropagating to Generator.
            model.train_generator()
        # Discriminator training
        model.gen_batch()
        model.train_discriminator()
        # Print multiple checkpoints
        if i % per_print_num == 0:
            print('step: ' + str(i) + '/' + str(joint_iterations) +
                  ', d_loss: ' + str(np.round(model.D_loss.item(), 4)) +
                  ', g_loss: ' + str(np.round(model.G_loss.item(), 4)) +
                  ', g_diff: ' + str(np.round(model.G_loss_diff.item(), 4)) +
                  ', g_adv: ' + str(np.round(model.G_loss_adv.item(), 4)) +
                  ', g_latent: ' + str(np.round(model.G_loss_latent.item(), 4)) +
                  ', g_temporal: ' + str(np.round(model.G_loss_temporal.item(), 4)) +
                  ', g_corr: ' + str(np.round(model.G_loss_corr.item(), 4)))
    print('Finish Joint Training')

    # Save trained networks
    model.save_trained_networks()
    plot_losses(model.losses, opt.output_dir)

def plot_losses(losses, output_dir):
    """绘制并保存所有损失曲线"""
    # 创建输出目录（如果不存在）
    os.makedirs(output_dir, exist_ok=True)

    # 1. 嵌入网络训练阶段损失
    plt.figure(figsize=(10, 4))
    plt.plot(losses['embedding'], label='Embedding Loss (Reconstruction)')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title('Embedding Network Training Loss')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'embedding_loss.png'))
    plt.close()

    # 2. 生成器损失（联合训练阶段）
    plt.figure(figsize=(10, 4))
    plt.plot(losses['generator'], label='Generator Loss')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title('Generator Loss (Joint Training)')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'generator_loss.png'))
    plt.close()

    # 3. 判别器损失
    plt.figure(figsize=(10, 4))
    plt.plot(losses['discriminator'], label='Discriminator Loss')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title('Discriminator Loss (Joint Training)')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'discriminator_loss.png'))
    plt.close()

    generator_component_plots = [
        ('generator_diff', 'Generator Diffusion Loss', 'Generator Diffusion Loss (Joint Training)', 'generator_diff_loss.png'),
        ('generator_adv', 'Generator Adversarial Loss', 'Generator Adversarial Loss (Joint Training)', 'generator_adv_loss.png'),
        ('generator_latent', 'Generator Latent Loss', 'Generator Latent Loss (Joint Training)', 'generator_latent_loss.png'),
        ('generator_temporal', 'Generator Temporal Loss', 'Generator Temporal Loss (Joint Training)', 'generator_temporal_loss.png'),
        ('generator_corr', 'Generator Correlation Loss', 'Generator Correlation Loss (Joint Training)', 'generator_corr_loss.png'),
    ]

    for key, label, title, filename in generator_component_plots:
        if not losses.get(key):
            continue
        plt.figure(figsize=(10, 4))
        plt.plot(losses[key], label=label)
        plt.xlabel('Iteration')
        plt.ylabel('Loss')
        plt.title(title)
        plt.legend()
        plt.savefig(os.path.join(output_dir, filename))
        plt.close()

def write_metrics_to_file(output_dir, metric_results):
    """Write metric results to a text file in output_dir."""
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, 'metric_results.txt')
    summary_metrics = [
        'discriminative',
        'predictive',
        'FID',
        'MMD',
        'Wasserstein',
        'ACF_Diff',
    ]
    embedding_metrics = ['FID_embedding', 'MMD_embedding']
    correlation_metrics = ['Corr_MAE', 'Corr_RMSE', 'Corr_Matrix_R']

    def format_value(value):
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        if isinstance(value, (float, np.floating)):
            return f"{value:.4f}"
        return str(value)

    with open(file_path, 'w', encoding='utf-8') as f:
        f.write("Metric Summary\n")
        f.write(f"{'Metric':<16} {'Mean':>12} {'Min':>12} {'Max':>12} {'Std':>12}\n")
        f.write(f"{'-' * 16} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 12}\n")
        for metric in summary_metrics:
            values = [
                format_value(metric_results.get(f'{metric}_{stat}', ''))
                for stat in ('mean', 'min', 'max', 'std')
            ]
            f.write(f"{metric:<16} {values[0]:>12} {values[1]:>12} {values[2]:>12} {values[3]:>12}\n")

        f.write("\nEmbedding Metrics\n")
        f.write(f"{'Metric':<16} {'Value':>12}\n")
        f.write(f"{'-' * 16} {'-' * 12}\n")
        for metric in embedding_metrics:
            if metric in metric_results:
                f.write(f"{metric:<16} {format_value(metric_results[metric]):>12}\n")

        if any(metric in metric_results for metric in correlation_metrics):
            f.write("\nCorrelation Preservation\n")
            f.write(f"{'Metric':<16} {'Value':>12}\n")
            f.write(f"{'-' * 16} {'-' * 12}\n")
            for metric in correlation_metrics:
                if metric in metric_results:
                    f.write(f"{metric:<16} {format_value(metric_results[metric]):>12}\n")

        if 'visualization_iteration' in metric_results:
            f.write("\nVisualization Selection\n")
            f.write(f"{'Metric':<28} {'Value':>12}\n")
            f.write(f"{'-' * 28} {'-' * 12}\n")
            f.write(
                f"{'selected_iteration':<28} "
                f"{format_value(metric_results['visualization_iteration']):>12}\n"
            )
            f.write(
                f"{'selected_discriminative':<28} "
                f"{format_value(metric_results['visualization_discriminative']):>12}\n"
            )


def assert_finite_generated_data(generated_data, metric_iteration):
    """Fail fast when generation diverges instead of masking invalid samples."""
    finite_mask = np.isfinite(generated_data)
    if finite_mask.all():
        return

    nonfinite_count = int(generated_data.size - finite_mask.sum())
    nan_count = int(np.isnan(generated_data).sum())
    posinf_count = int(np.isposinf(generated_data).sum())
    neginf_count = int(np.isneginf(generated_data).sum())
    raise ValueError(
        "Generated data contains non-finite values at metric iteration "
        f"{metric_iteration}: total={nonfinite_count}, nan={nan_count}, "
        f"+inf={posinf_count}, -inf={neginf_count}, shape={generated_data.shape}. "
        "Abort metrics instead of replacing values; diffusion sampling likely diverged."
    )


def generate_synthetic_array(model, synth_size, seq_len, generation_index=0):
    """Generate and validate one synthetic batch as a dense 3D NumPy array."""
    generated_data = model.gen_synth_data(synth_size)
    generated_data = generated_data.cpu().detach().numpy()
    assert_finite_generated_data(generated_data, generation_index)
    if generated_data.ndim != 3 or generated_data.shape[0] != synth_size:
        raise ValueError(
            "Model generation must return shape [samples, seq_len, features], "
            f"got {generated_data.shape}."
        )
    if generated_data.shape[1] < seq_len:
        raise ValueError(
            f"Generated sequence length {generated_data.shape[1]} is shorter "
            f"than requested seq_len={seq_len}."
        )
    return np.asarray(generated_data[:, :seq_len, :], dtype=np.float32)


def export_generated_artifacts(opt, generated_data, feature_names):
    """Save one generated batch and its generated-only correlation heatmap."""
    data_min, data_max = load_data_minmax(opt.data_dir, opt.data_name)
    saved_paths = save_generated_data(
        generated_data,
        opt.output_dir,
        feature_names,
        data_min=data_min,
        data_max=data_max,
    )
    generated_corr = plot_generated_correlation_heatmap(
        generated_data,
        opt.output_dir,
        feature_names,
    )
    return saved_paths, generated_corr


def generate(opt, ori_data):
    """Load a trained checkpoint, generate one batch, and export artifacts."""
    print('Start Generated-Data Export')
    model = ltgan.LTGAN(opt, ori_data)
    if not opt.load_checkpoint:
        model.load_trained_networks()

    synth_size = opt.synth_size if opt.synth_size != 0 else len(ori_data)
    generated_data = generate_synthetic_array(
        model,
        synth_size,
        opt.seq_len,
        generation_index=0,
    )
    feature_names = load_feature_names(opt, generated_data.shape[2])
    export_generated_artifacts(opt, generated_data, feature_names)
    print('Finish Generated-Data Export')
    return generated_data


def test(opt, ori_data):

    print('Start Testing')
    # Model Setting
    model = ltgan.LTGAN(opt, ori_data)
    model.load_trained_networks()
    metric_iterations = max(1, opt.metric_iteration)

    # Synthetic data generation
    if opt.synth_size != 0:
        synth_size = opt.synth_size
    else:
        synth_size = len(ori_data)

    def generate_synthetic_list(metric_iteration):
        generated_data = generate_synthetic_array(
            model,
            synth_size,
            opt.seq_len,
            generation_index=metric_iteration,
        )
        return list(generated_data)

    # Performance metrics
    metric_results = dict()

    def add_metric_summary(prefix, values):
        values = np.asarray(values, dtype=float)
        metric_results[f'{prefix}_mean'] = float(np.nanmean(values))
        metric_results[f'{prefix}_min'] = float(np.nanmin(values))
        metric_results[f'{prefix}_max'] = float(np.nanmax(values))
        metric_results[f'{prefix}_std'] = float(np.nanstd(values))

    def print_metric_summary(label, prefix):
        print(
            f"{label} mean/min/max/std:",
            metric_results[f'{prefix}_mean'],
            metric_results[f'{prefix}_min'],
            metric_results[f'{prefix}_max'],
            metric_results[f'{prefix}_std'],
        )

    real_data = np.array(ori_data)
    gen_data = None
    visualization_gen_data = None
    best_discriminative_score = None
    best_discriminative_iteration = None
    discriminative_scores = []
    predictive_scores = []
    fid_scores = []
    mmd_scores = []
    wasserstein_scores = []
    acf_scores = []

    print(f"Start Metric Computation with {metric_iterations} synthetic batches")
    for i in range(metric_iterations):
        print('metric generation iteration: ', i)
        iter_gen_data = generate_synthetic_list(i)
        if gen_data is None:
            gen_data = iter_gen_data
            visualization_gen_data = iter_gen_data

        fake_data = np.array(iter_gen_data)
        discriminative_score = discriminative_score_metrics(ori_data, iter_gen_data)
        discriminative_scores.append(discriminative_score)
        if best_discriminative_score is None or discriminative_score < best_discriminative_score:
            best_discriminative_score = discriminative_score
            best_discriminative_iteration = i
            visualization_gen_data = iter_gen_data
        if not opt.only_visualize_metric:
            predictive_scores.append(predictive_score_metrics(ori_data, iter_gen_data))
        fid_scores.append(compute_fid(real_data, fake_data))
        mmd_scores.append(compute_mmd(real_data, fake_data))
        wasserstein_scores.append(compute_wasserstein(real_data, fake_data))
        acf_scores.append(compute_acf_difference(real_data, fake_data))
    print('Finish Synthetic Data Generation')
    if discriminative_scores:
        add_metric_summary('discriminative', discriminative_scores)
        print_metric_summary("Discriminative", 'discriminative')
    if best_discriminative_iteration is not None:
        metric_results['visualization_iteration'] = best_discriminative_iteration
        metric_results['visualization_discriminative'] = float(best_discriminative_score)
    if predictive_scores:
        add_metric_summary('predictive', predictive_scores)
        print_metric_summary("Predictive", 'predictive')

    add_metric_summary('FID', fid_scores)
    add_metric_summary('MMD', mmd_scores)
    add_metric_summary('Wasserstein', wasserstein_scores)
    add_metric_summary('ACF_Diff', acf_scores)
    print_metric_summary("FID", 'FID')
    print_metric_summary("MMD", 'MMD')
    print_metric_summary("Wasserstein", 'Wasserstein')
    print_metric_summary("ACF Difference", 'ACF_Diff')
    fake_data = np.array(gen_data)
    with torch.no_grad():
        real_tensor = torch.tensor(real_data).float().to(model.device)
        fake_tensor = torch.tensor(fake_data).float().to(model.device)
        H_real = model.embedder(real_tensor).cpu().numpy()
        H_fake = model.embedder(fake_tensor).cpu().numpy()
    fid_score = compute_fid(H_real, H_fake)
    mmd_score = compute_mmd(H_real, H_fake)
    metric_results['FID_embedding'] = fid_score
    metric_results['MMD_embedding'] = mmd_score
    print("FID_embedding:", fid_score)
    print("MMD_embedding:", mmd_score)

    # 4. Visualization (PCA and tSNE)
    if best_discriminative_iteration is not None:
        print(
            "Visualization uses metric generation iteration "
            f"{best_discriminative_iteration} with lowest discriminative_score: "
            f"{best_discriminative_score}"
        )
    else:
        print("Visualization uses the first generated batch because discriminative_score was not computed.")
    feature_names = load_feature_names(opt, real_data.shape[2])
    print(
        "Generated-data export and heatmap use metric generation iteration 0 "
        "to avoid best-batch selection bias."
    )
    export_generated_artifacts(opt, gen_data, feature_names)
    print(
        "Correlation comparison uses metric generation iteration 0 "
        "to avoid best-batch selection bias."
    )
    correlation_metrics = plot_correlation_comparison(
        ori_data,
        gen_data,
        opt.output_dir,
        feature_names,
    )
    metric_results.update(correlation_metrics)
    print(
        "Correlation preservation (off-diagonal) "
        f"MAE/RMSE/matrix-r: {correlation_metrics['Corr_MAE']:.6f}/"
        f"{correlation_metrics['Corr_RMSE']:.6f}/"
        f"{correlation_metrics['Corr_Matrix_R']:.6f}"
    )
    plot_feature_comparison_curves(
        ori_data,
        visualization_gen_data,
        opt.output_dir,
        feature_names,
        sample_idx=getattr(opt, 'feature_curve_sample_idx', 0)
    )
    visualization(ori_data, visualization_gen_data, 'pca', opt.output_dir)
    visualization(ori_data, visualization_gen_data, 'tsne', opt.output_dir)
    # Print discriminative and predictive scores
    print(metric_results)
    write_metrics_to_file(opt.output_dir, metric_results)
