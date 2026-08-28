import argparse
import random
import time
import numpy as np
import torch
# 1. Training model
from run import generate, train, test
# 2. Data loading
from data_loading import real_data_loading


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ('yes', 'true', 't', '1', 'y'):
        return True
    if value in ('no', 'false', 'f', '0', 'n'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def set_seed(seed):
    if seed is None or seed < 0:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def main(opt):
    # Data loading
    ori_data = real_data_loading(opt.data_dir, opt.data_name, opt.seq_len)
    print(opt.data_name + ' dataset is ready.')

    # Training or Testing
    if opt.generate_only:
        generate(opt, ori_data)
    elif opt.is_test:
        test(opt, ori_data)
    else:
        train(opt, ori_data)
        test(opt, ori_data)

if __name__ == '__main__':
    """Main function for LTDiff-GAN experiments.
    Args:
      - data_name: data or stock
      - seq_len: sequence length
      - model parameters for the LTGAN and DTS latent generator modules
      - training parameters for the three training stages
      - metric_iteration: number of iterations for metric computation
    """
    # Args for the main function
    parser = argparse.ArgumentParser()
    # Data parameters
    parser.add_argument('--data_name', type=str, default='data', choices=['data','stock'])
    parser.add_argument('--seq_len', type=int, default=8, help='sequence length')

    # Network parameters
    parser.add_argument('--hidden_dim', type=int, default=32, help='hidden state dimensions')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout applied to layers')

    # Model training and testing parameters
    #parser.add_argument('--gamma', type=float, default=1.0, help='gamma weight for G_loss and D_loss')
    parser.add_argument('--er_lr', type=float, default=0.0001, help='learning rate for Embedder and Recovery optimizers')
    parser.add_argument('--g_lr', type=float, default=0.00005, help='learning rate for Generator optimizer')
    parser.add_argument('--d_lr', type=float, default=0.00001, help='learning rate for Discriminator optimizer')
    parser.add_argument('--g_lr_warmup_steps', type=int, default=-1, help='generator LR warmup steps; -1 uses 5 percent of generator updates')
    parser.add_argument('--g_min_lr_ratio', type=float, default=0.05, help='minimum generator LR as a ratio of --g_lr after cosine decay')
    parser.add_argument('--embedder_iterations', type=int, default=4000, help='embedder pretraining iterations')
    parser.add_argument('--joint_iterations', type=int, default=8000, help='joint adversarial training iterations')
    parser.add_argument('--multiplier', type=int, default=2, help='Generator training multiplier')
    parser.add_argument('--print_times', type=int, default=10, help='Print times when Training(default: 10)')
    parser.add_argument('--batch_size', type=int, default=32, help='the number of samples in mini-batch(default: 64)')
    parser.add_argument('--grad_clip', type=float, default=1.0, help='max norm for gradient clipping')
    parser.add_argument('--synth_size', type=int, default=0, help='the number of samples in synthetic data, '
                                                                  '0--len(ori_data)')
    parser.add_argument('--metric_iteration', type=int, default=10, help='number of synthetic batches used for metric summaries(default: 10)')

    # Embedder and Recovery parameters
    parser.add_argument('--nhid', type=int, default=32, help='number of hidden units per TCN layer')
    parser.add_argument('--levels_ER', type=int, default=2, help='number of Embedder/Recovery TCN levels')
    parser.add_argument('--kernel_size', type=int, default=3, help='kernel size (default: 3)')
    parser.add_argument('--er_attn_heads', type=int, default=4, help='attention heads in Embedder/Recovery')
    parser.add_argument('--er_ffn_multiplier', type=int, default=2, help='FFN hidden multiplier in Embedder/Recovery')

    # Diffusion Generator parameters
    parser.add_argument('--g_num_layer', type=int, default=2, help='DTS decoder layers in the latent generator')
    parser.add_argument('--g_hidden_dim', type=int, default=64, help='DTS latent diffusion model dimension')
    parser.add_argument('--nhead', type=int, default=4, help='attention heads in the DTS latent generator')
    parser.add_argument('--diffusion_steps', type=int, default=300, help='number of DTS diffusion steps')
    parser.add_argument('--sampling_steps', type=int, default=80, help='DTS sampling steps')
    parser.add_argument('--adv_sampling_steps', type=int, default=3, help='differentiable reverse steps for adversarial latent sampling')
    parser.add_argument('--latent_norm_eps', type=float, default=1e-6, help='epsilon for latent normalization')
    parser.add_argument('--clip_latent_sampling', action=argparse.BooleanOptionalAction, default=False, help='clip denoised latent samples during metric/test generation')
    parser.add_argument('--g_diff_weight', type=float, default=1.0, help='generator diffusion loss weight')
    parser.add_argument('--g_adv_weight', type=float, default=0.03, help='generator adversarial loss weight')
    parser.add_argument('--g_latent_weight', type=float, default=0.25,help='generator latent loss weight')
    parser.add_argument('--g_temporal_weight', type=float, default=0.03,help='generator temporal loss weight')
    parser.add_argument('--g_corr_weight', type=float, default=0.01, help='generator feature correlation loss weight')

    # Discriminator parameters
    parser.add_argument('--n_heads', type=int, default=4, help='num of heads')
    parser.add_argument('--d_layers', type=int, default=1, help='num of encoder layers')
    parser.add_argument('--d_ff', type=int, default=64, help='dimension of fcn')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--d_update_threshold', type=float, default=0.8, help='only update discriminator above this loss')
    parser.add_argument('--d_real_label', type=float, default=0.85, help='smoothed real label for discriminator')
    parser.add_argument('--d_fake_label', type=float, default=0.0, help='fake label for discriminator')
    parser.add_argument('--g_target_label', type=float, default=0.85, help='target label used by generator adversarial loss')
    parser.add_argument('--use_spectral_norm', action=argparse.BooleanOptionalAction, default=True, help='apply spectral norm to discriminator classifier')

    # Save and Load
    parser.add_argument('--data_dir', type=str, default="./data", help='folder containing data.csv or stock_data.csv')
    parser.add_argument('--networks_dir', type=str, default="./trained_networks", help='path to checkpoint')
    parser.add_argument('--output_dir', type=str, default="./output", help='folder to output metrics and images')
    parser.add_argument('--feature_curve_sample_idx', type=int, default=0, help='sample index used for per-feature original-vs-synthetic curve plots')

    # Model running parameters
    parser.add_argument('--is_test', type=str2bool, nargs='?', const=True, default=False, help='run testing only')
    parser.add_argument('--generate_only', action=argparse.BooleanOptionalAction, default=False, help='load trained networks, generate one synthetic batch, save it, and plot its variable-correlation heatmap without computing evaluation metrics')
    parser.add_argument('--only_visualize_metric', type=str2bool, nargs='?', const=True, default=False, help='skip predictive metric while still selecting visualization by discriminative score')
    parser.add_argument('--load_checkpoint', type=str2bool, nargs='?', const=True, default=False, help='load pretrain networks')
    parser.add_argument('--seed', type=int, default=42, help='random seed; set to -1 to disable explicit seeding')
    parser.add_argument('--detect_anomaly', action='store_true', help='enable torch autograd anomaly detection for debugging')

    # Call main function
    start_time = time.time()
    opt = parser.parse_args()
    if opt.g_hidden_dim % opt.nhead != 0:
        raise ValueError('--g_hidden_dim must be divisible by --nhead for diffusion attention.')
    if opt.hidden_dim % opt.n_heads != 0:
        raise ValueError('--hidden_dim must be divisible by --n_heads for discriminator attention.')
    if opt.er_attn_heads < 1:
        raise ValueError('--er_attn_heads must be positive.')
    if opt.nhid % opt.er_attn_heads != 0:
        raise ValueError('--nhid must be divisible by --er_attn_heads for Embedder/Recovery attention. Set --er_attn_heads 1 if needed.')
    if opt.er_ffn_multiplier < 1:
        raise ValueError('--er_ffn_multiplier must be positive.')
    if opt.sampling_steps > opt.diffusion_steps:
        raise ValueError('--sampling_steps must be <= --diffusion_steps.')
    if opt.adv_sampling_steps < 1 or opt.adv_sampling_steps > opt.diffusion_steps:
        raise ValueError('--adv_sampling_steps must be between 1 and --diffusion_steps.')
    if opt.er_lr <= 0:
        raise ValueError('--er_lr must be positive.')
    if opt.g_lr <= 0:
        raise ValueError('--g_lr must be positive.')
    if opt.d_lr <= 0:
        raise ValueError('--d_lr must be positive.')
    if opt.g_lr_warmup_steps < -1:
        raise ValueError('--g_lr_warmup_steps must be -1 or a non-negative integer.')
    if not 0.0 <= opt.g_min_lr_ratio <= 1.0:
        raise ValueError('--g_min_lr_ratio must be between 0 and 1.')
    set_seed(opt.seed)
    print(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
    print("=== 模型参数 ===")
    print(f"seq_len: {opt.seq_len}")
    print(f"hidden_dim: {opt.hidden_dim}")
    print(f"dropout: {opt.dropout}")
    print(f"er_lr: {opt.er_lr}")
    print(f"g_lr: {opt.g_lr}")
    print(f"d_lr: {opt.d_lr}")
    print(f"g_lr_warmup_steps: {opt.g_lr_warmup_steps}")
    print(f"g_min_lr_ratio: {opt.g_min_lr_ratio}")
    print(f"embedder_iterations: {opt.embedder_iterations}")
    print(f"joint_iterations: {opt.joint_iterations}")
    print(f"multiplier: {opt.multiplier}")
    print(f"batch_size: {opt.batch_size}")
    print(f"grad_clip: {opt.grad_clip}")
    print(f"seed: {opt.seed}")

    print(f"nhid: {opt.nhid}")
    print(f"levels_ER: {opt.levels_ER}")
    print(f"kernel_size: {opt.kernel_size}")
    print(f"er_attn_heads: {opt.er_attn_heads}")
    print(f"er_ffn_multiplier: {opt.er_ffn_multiplier}")

    print(f"g_num_layer: {opt.g_num_layer}")
    print(f"g_hidden_dim: {opt.g_hidden_dim}")
    print(f"nhead: {opt.nhead}")
    print(f"diffusion_steps: {opt.diffusion_steps}")
    print(f"sampling_steps: {opt.sampling_steps}")
    print(f"adv_sampling_steps: {opt.adv_sampling_steps}")
    print(f"latent_norm_eps: {opt.latent_norm_eps}")
    print(f"clip_latent_sampling: {opt.clip_latent_sampling}")
    print(f"g_diff_weight: {opt.g_diff_weight}")
    print(f"g_latent_weight: {opt.g_latent_weight}")
    print(f"g_adv_weight: {opt.g_adv_weight}")
    print(f"g_temporal_weight: {opt.g_temporal_weight}")
    print(f"g_corr_weight: {opt.g_corr_weight}")

    print(f"n_heads: {opt.n_heads}")
    print(f"d_layers: {opt.d_layers}")
    print(f"d_ff: {opt.d_ff}")
    print(f"d_update_threshold: {opt.d_update_threshold}")
    print(f"d_real_label: {opt.d_real_label}")
    print(f"d_fake_label: {opt.d_fake_label}")
    print(f"g_target_label: {opt.g_target_label}")
    print(f"use_spectral_norm: {opt.use_spectral_norm}")
    print(f"factor: {opt.factor}")
    print(f"feature_curve_sample_idx: {opt.feature_curve_sample_idx}")
    print(f"generate_only: {opt.generate_only}")
    main(opt)
    end_time = time.time()
    run_time = end_time - start_time
    print(f"代码运行时间：{run_time / 60:.2f} 分钟")
