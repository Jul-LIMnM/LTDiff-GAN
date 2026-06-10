import os
import math
import torch
import numpy as np
from networks import Embedder, Recovery, DiffusionGenerator, Discriminator
from utils import batch_generator, extract_time

class LTGAN:
    def __init__(self, opt, ori_data):

        self.opt = opt
        self.ori_data = np.asarray(ori_data, dtype=np.float32)
        self.ori_time, self.max_seq_len = extract_time(self.ori_data)
        self.no, self.seq_len, self.z_dim = np.asarray(ori_data).shape
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        torch.autograd.set_detect_anomaly(self.opt.detect_anomaly)

        self.latent_norm_eps = self.opt.latent_norm_eps
        self.latent_mean = torch.zeros(1, 1, self.opt.hidden_dim, device=self.device)
        self.latent_std = torch.ones(1, 1, self.opt.hidden_dim, device=self.device)

        # Create and initialize networks.
        self.para = dict()
        self.para['input_dim'] = self.z_dim
        self.para['hidden_dim'] = self.opt.hidden_dim
        self.para['dropout'] = self.opt.dropout
        self.para['nhid'] = self.opt.nhid
        self.para['levels_ER'] = self.opt.levels_ER
        self.para['kernel_size'] = self.opt.kernel_size
        self.para['er_attn_heads'] = self.opt.er_attn_heads
        self.para['er_ffn_multiplier'] = self.opt.er_ffn_multiplier
        self.para['g_num_layer'] = self.opt.g_num_layer
        self.para['g_hidden_dim'] = self.opt.g_hidden_dim
        self.para['nhead'] = self.opt.nhead
        self.para['seq_len'] = self.opt.seq_len
        self.para['diffusion_steps'] = self.opt.diffusion_steps
        self.para['sampling_steps'] = self.opt.sampling_steps
        self.para['clip_latent_sampling'] = getattr(self.opt, 'clip_latent_sampling', False)
        self.para['d_model'] = self.opt.hidden_dim
        self.para['n_heads'] = self.opt.n_heads
        self.para['d_ff'] = self.opt.d_ff
        self.para['d_layers'] = self.opt.d_layers
        self.para['activation'] = self.opt.activation
        self.para['factor'] = self.opt.factor
        self.para['use_spectral_norm'] = self.opt.use_spectral_norm

        self.embedder = Embedder(self.para).to(self.device)
        self.recovery = Recovery(self.para).to(self.device)
        self.generator = DiffusionGenerator(self.para).to(self.device)
        self.diffusion_steps = self.generator.num_timesteps
        self.adv_sampling_steps = max(
            1,
            min(self.opt.adv_sampling_steps, self.diffusion_steps)
        )
        self.discriminator = Discriminator(self.para).to(self.device)

        # Create and initialize optimizer.
        self.er_lr = self.opt.er_lr
        self.g_lr = self.opt.g_lr
        self.d_lr = self.opt.d_lr
        self.optim_embedder = torch.optim.Adam(self.embedder.parameters(), lr=self.er_lr)
        self.optim_recovery = torch.optim.Adam(self.recovery.parameters(), lr=self.er_lr)
        self.optim_generator = torch.optim.Adam(self.generator.parameters(), lr=self.g_lr)
        self.optim_discriminator = torch.optim.Adam(self.discriminator.parameters(), lr=self.d_lr)
        self.scheduler_generator = torch.optim.lr_scheduler.LambdaLR(
            self.optim_generator,
            lr_lambda=self.generator_lr_lambda
        )
        #self.scheduler_discriminator = StepLR(self.optim_discriminator, step_size=500, gamma=0.1)

        # Set loss functions.
        self.MSELoss = torch.nn.MSELoss()
        self.BCEWithLogitsLoss = torch.nn.BCEWithLogitsLoss()

        # Track losses for plotting and monitoring.
        self.losses = {
            'embedding': [],
            'generator': [],
            'generator_diff': [],
            'generator_adv': [],
            'generator_latent': [],
            'generator_temporal': [],
            'generator_corr': [],
            'discriminator': []
        }

        if self.opt.load_checkpoint:
            self.load_trained_networks()

    def generator_lr_lambda(self, step):
        total_steps = max(1, int(self.opt.joint_iterations * self.opt.multiplier))
        warmup_steps = self.opt.g_lr_warmup_steps
        if warmup_steps < 0:
            warmup_steps = max(1, int(0.05 * total_steps))
        warmup_steps = min(warmup_steps, total_steps)

        min_ratio = self.opt.g_min_lr_ratio
        if warmup_steps > 0 and step < warmup_steps:
            return max(min_ratio, float(step + 1) / float(warmup_steps))

        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    def normalize_latent(self, h):
        return (h - self.latent_mean) / self.latent_std

    def denormalize_latent(self, h):
        return h * self.latent_std + self.latent_mean

    def update_latent_stats(self, batch_size=None):
        batch_size = batch_size or self.opt.batch_size
        was_training = self.embedder.training
        self.embedder.eval()

        total_sum = torch.zeros(self.para['hidden_dim'], device=self.device)
        total_sq_sum = torch.zeros(self.para['hidden_dim'], device=self.device)
        total_count = 0

        with torch.no_grad():
            for start in range(0, len(self.ori_data), batch_size):
                batch = self.ori_data[start:start + batch_size]
                x = torch.tensor(np.array(batch), dtype=torch.float32, device=self.device)
                h = self.embedder(x).reshape(-1, self.para['hidden_dim'])
                total_sum += h.sum(dim=0)
                total_sq_sum += (h ** 2).sum(dim=0)
                total_count += h.size(0)

        if total_count > 0:
            mean = total_sum / total_count
            var = (total_sq_sum / total_count - mean ** 2).clamp_min(self.latent_norm_eps)
            self.latent_mean = mean.view(1, 1, -1)
            self.latent_std = torch.sqrt(var).view(1, 1, -1).clamp_min(self.latent_norm_eps)

        if was_training:
            self.embedder.train()

    def gen_real_batch(self):
        self.X, self.T = batch_generator(self.ori_data,self.ori_time,self.opt.batch_size)
        self.X = torch.tensor(np.array(self.X),dtype=torch.float32).to(self.device)

    def gen_batch(self):
        self.gen_real_batch()
        current_batch_size = self.X.size(0)
        # Latent targets stay fixed while DTS diffuses and reconstructs them.
        with torch.no_grad():
            self.H = self.embedder(self.X)
            self.H_norm = self.normalize_latent(self.H)
        self.t = torch.randint(0, self.diffusion_steps, (current_batch_size,), device=self.device).long()
        self.noise = torch.randn_like(self.H_norm)
        self.H_t = self.generator.q_sample(self.H_norm, self.t, self.noise).detach()

    def batch_forward(self):
        self.H = self.embedder(self.X)
        self.X_tilde = self.recovery(self.H)

    def gen_synth_data(self, batch_size):
        self.generator.eval()
        self.recovery.eval()
        with torch.no_grad():
            E_hat_norm = self.generator.sample(batch_size)
            E_hat = self.denormalize_latent(E_hat_norm)
            H_hat = E_hat
            X_hat = self.recovery(H_hat)
            return X_hat

    def gen_adversarial_latent(self, batch_size):
        E_fake_norm = self.generator.sample_adversarial(batch_size, self.adv_sampling_steps)
        return self.denormalize_latent(E_fake_norm)

    def train_embedder(self):
        self.embedder.train()
        self.recovery.train()
        self.optim_embedder.zero_grad()
        self.optim_recovery.zero_grad()
        recon_loss = self.MSELoss(self.X, self.X_tilde)
        self.E_loss_T0 = recon_loss
        self.E_loss0 = 10 * torch.sqrt(self.E_loss_T0)
        self.E_loss0.backward()
        self.losses['embedding'].append(np.sqrt(self.E_loss_T0.item()))
        torch.nn.utils.clip_grad_norm_(self.embedder.parameters(), max_norm=self.opt.grad_clip)
        torch.nn.utils.clip_grad_norm_(self.recovery.parameters(), max_norm=self.opt.grad_clip)
        self.optim_embedder.step()
        self.optim_recovery.step()

    def correlation_matrix(self, x, eps=1e-8):
        x = x.reshape(-1, x.size(-1))
        x = x - x.mean(dim=0, keepdim=True)
        cov = x.transpose(0, 1).matmul(x) / max(x.size(0) - 1, 1)
        std = torch.sqrt(torch.diag(cov).clamp_min(eps))
        corr = cov / (std[:, None] * std[None, :] + eps)
        return torch.nan_to_num(corr)

    def correlation_loss(self, real, fake):
        real_corr = self.correlation_matrix(real)
        fake_corr = self.correlation_matrix(fake)
        return self.MSELoss(fake_corr, real_corr)

    def set_requires_grad(self, network, requires_grad):
        for param in network.parameters():
            param.requires_grad_(requires_grad)

    def get_requires_grad_state(self, network):
        return [param.requires_grad for param in network.parameters()]

    def restore_requires_grad_state(self, network, state):
        for param, requires_grad in zip(network.parameters(), state):
            param.requires_grad_(requires_grad)

    def freeze_embedder_recovery(self):
        self.embedder.eval()
        self.recovery.eval()
        self.set_requires_grad(self.embedder, False)
        self.set_requires_grad(self.recovery, False)

    def train_generator(self):
        self.generator.train()
        self.optim_generator.zero_grad()

        self.G_loss_diff = self.generator.training_loss(self.H_norm)
        self.E_hat_norm = self.generator(self.H_t, self.t)
        self.E_hat = self.denormalize_latent(self.E_hat_norm)

        embedder_was_training = self.embedder.training
        recovery_was_training = self.recovery.training
        embedder_requires_grad = self.get_requires_grad_state(self.embedder)
        recovery_requires_grad = self.get_requires_grad_state(self.recovery)
        self.embedder.eval()
        self.recovery.eval()
        self.set_requires_grad(self.embedder, False)
        self.set_requires_grad(self.recovery, False)

        self.H_hat = self.E_hat
        self.X_hat = self.recovery(self.H_hat)
        self.H_rec = self.embedder(self.X_hat)

        self.restore_requires_grad_state(self.embedder, embedder_requires_grad)
        self.restore_requires_grad_state(self.recovery, recovery_requires_grad)
        if embedder_was_training:
            self.embedder.train()
        if recovery_was_training:
            self.recovery.train()
        if self.opt.g_adv_weight > 0:
            discriminator_was_training = self.discriminator.training
            self.discriminator.eval()
            self.set_requires_grad(self.discriminator, False)
            self.H_fake_adv = self.gen_adversarial_latent(self.X.size(0))
            self.Y_fake_for_g = self.discriminator(self.H_fake_adv)
            self.g_target = torch.full_like(
                self.Y_fake_for_g,
                self.opt.g_target_label
            )
            self.G_loss_adv = self.BCEWithLogitsLoss(self.Y_fake_for_g, self.g_target)
            self.set_requires_grad(self.discriminator, True)
            if discriminator_was_training:
                self.discriminator.train()
        else:
            self.G_loss_adv = torch.zeros((), device=self.device)

        self.G_loss_latent = self.MSELoss(self.H_rec, self.H_hat)
        self.diff_real = self.H[:, 1:, :] - self.H[:, :-1, :]
        self.diff_fake = self.H_hat[:, 1:, :] - self.H_hat[:, :-1, :]
        self.mean_loss = self.MSELoss(
            self.diff_fake.mean(dim=(0, 1)),
            self.diff_real.mean(dim=(0, 1))
        )
        self.std_loss = self.MSELoss(
            self.diff_fake.std(dim=(0, 1), unbiased=False),
            self.diff_real.std(dim=(0, 1), unbiased=False)
        )

        self.G_loss_temporal = self.mean_loss + self.std_loss
        self.G_loss_corr = self.correlation_loss(self.X, self.X_hat)

        self.G_loss = (
                self.opt.g_diff_weight * self.G_loss_diff
                + self.opt.g_adv_weight * self.G_loss_adv
                + self.opt.g_latent_weight * self.G_loss_latent
                + self.opt.g_temporal_weight * self.G_loss_temporal
                + self.opt.g_corr_weight * self.G_loss_corr
        )
        self.G_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.generator.parameters(),
            max_norm=self.opt.grad_clip
        )
        self.optim_generator.step()
        self.scheduler_generator.step()
        self.losses['generator'].append(self.G_loss.item())
        self.losses['generator_diff'].append(self.G_loss_diff.item())
        self.losses['generator_adv'].append(self.G_loss_adv.item())
        self.losses['generator_latent'].append(self.G_loss_latent.item())
        self.losses['generator_temporal'].append(self.G_loss_temporal.item())
        self.losses['generator_corr'].append(self.G_loss_corr.item())

    def train_discriminator(self):
        # D_solver
        self.discriminator.train()
        self.optim_discriminator.zero_grad()
        self.Y_real = self.discriminator(self.H.detach())
        with torch.no_grad():
            self.H_fake_adv = self.gen_adversarial_latent(self.X.size(0))
        self.Y_fake = self.discriminator(self.H_fake_adv.detach())
        real_target = torch.full_like(
            self.Y_real,
            self.opt.d_real_label
        )
        fake_target = torch.full_like(
            self.Y_fake,
            self.opt.d_fake_label
        )
        self.D_loss_real = self.BCEWithLogitsLoss(self.Y_real, real_target)
        self.D_loss_fake = self.BCEWithLogitsLoss(self.Y_fake, fake_target)
        self.D_loss = self.D_loss_real + self.D_loss_fake
        # Train discriminator (only when the discriminator does not work well)
        if self.D_loss.item() > self.opt.d_update_threshold:
            self.D_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), max_norm=self.opt.grad_clip)
            self.optim_discriminator.step()
            #self.scheduler_discriminator.step()
        self.losses['discriminator'].append(self.D_loss.item())

    def load_trained_networks(self):
        print("Loading trained networks")
        self.embedder.load_state_dict(torch.load(os.path.join(self.opt.networks_dir, 'embedder.pth'), map_location=self.device))
        self.recovery.load_state_dict(torch.load(os.path.join(self.opt.networks_dir, 'recovery.pth'), map_location=self.device))
        diffusion_path = os.path.join(self.opt.networks_dir, 'diffusion_generator.pth')
        legacy_path = os.path.join(self.opt.networks_dir, 'generator.pth')
        if os.path.exists(diffusion_path):
            self.generator.load_state_dict(torch.load(diffusion_path, map_location=self.device))
        else:
            self.generator.load_state_dict(torch.load(legacy_path, map_location=self.device))
        self.discriminator.load_state_dict(torch.load(os.path.join(self.opt.networks_dir, 'discriminator.pth'), map_location=self.device))
        latent_stats_path = os.path.join(self.opt.networks_dir, 'latent_stats.pth')
        if os.path.exists(latent_stats_path):
            latent_stats = torch.load(latent_stats_path, map_location=self.device)
            self.latent_mean = latent_stats['mean'].to(self.device)
            self.latent_std = latent_stats['std'].to(self.device).clamp_min(self.latent_norm_eps)
        else:
            self.update_latent_stats()
        print("Done.")

    def save_trained_networks(self):
        print("Saving trained networks")
        os.makedirs(self.opt.networks_dir, exist_ok=True)
        torch.save(self.embedder.state_dict(), os.path.join(self.opt.networks_dir, 'embedder.pth'))
        torch.save(self.recovery.state_dict(), os.path.join(self.opt.networks_dir, 'recovery.pth'))
        torch.save(self.generator.state_dict(), os.path.join(self.opt.networks_dir, 'diffusion_generator.pth'))
        torch.save(self.discriminator.state_dict(), os.path.join(self.opt.networks_dir, 'discriminator.pth'))
        torch.save(
            {
                'mean': self.latent_mean.detach().cpu(),
                'std': self.latent_std.detach().cpu()
            },
            os.path.join(self.opt.networks_dir, 'latent_stats.pth')
        )
        print("Done.")
