import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
from tcn import TemporalConvNet
from itransformer import Encoder, EncoderLayer, FullAttention, AttentionLayer
from DTS.Models.gaussian_diffusion import Diffusion_TS as LatentDiffusionGenerator


def weights_init(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

    elif isinstance(m, nn.Conv1d):
        nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)

    elif isinstance(m, nn.GRU) or isinstance(m, nn.LSTM):
        for name, param in m.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                nn.init.zeros_(param.data)

    elif isinstance(m, nn.LayerNorm):
        if m.weight is not None:
            nn.init.ones_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class TcnAttentionFfnBlock(nn.Module):
    def __init__(self, input_dim, tcn_dim, levels, kernel_size, dropout, attn_heads, ffn_multiplier):
        super(TcnAttentionFfnBlock, self).__init__()
        if tcn_dim % attn_heads != 0:
            raise ValueError('--nhid must be divisible by --er_attn_heads for Embedder/Recovery attention.')

        self.tcn = TemporalConvNet(
            num_inputs=input_dim,
            num_channels=[tcn_dim] * levels,
            kernel_size=kernel_size,
            dropout=dropout
        )
        self.layer_norm = nn.LayerNorm(tcn_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=tcn_dim,
            num_heads=attn_heads,
            dropout=dropout,
            batch_first=True
        )
        ffn_dim = ffn_multiplier * tcn_dim
        self.ffn = nn.Sequential(
            nn.Linear(tcn_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, tcn_dim)
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.tcn(x)
        x = x.transpose(1, 2)
        x = self.layer_norm(x)
        attn_out, _ = self.attention(x, x, x, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(x)
        return x


class Embedder(nn.Module):
    def __init__(self, para):
        super(Embedder, self).__init__()
        feature_dim = para['input_dim']
        hidden_dim = para['hidden_dim']
        tcn_dim = para['nhid']
        self.encoder = TcnAttentionFfnBlock(
            input_dim=feature_dim,
            tcn_dim=tcn_dim,
            levels=para['levels_ER'],
            kernel_size=para['kernel_size'],
            dropout=para['dropout'],
            attn_heads=para['er_attn_heads'],
            ffn_multiplier=para['er_ffn_multiplier']
        )
        self.linear = nn.Linear(tcn_dim, hidden_dim)
        self.apply(weights_init)

    def forward(self, X):
        x = self.encoder(X)
        H = self.linear(x)
        return H


class Recovery(nn.Module):
    def __init__(self, para):
        super(Recovery, self).__init__()
        hidden_dim = para['hidden_dim']
        feature_dim = para['input_dim']
        tcn_dim = para['nhid']
        self.decoder = TcnAttentionFfnBlock(
            input_dim=hidden_dim,
            tcn_dim=tcn_dim,
            levels=para['levels_ER'],
            kernel_size=para['kernel_size'],
            dropout=para['dropout'],
            attn_heads=para['er_attn_heads'],
            ffn_multiplier=para['er_ffn_multiplier']
        )
        self.out_linear = nn.Linear(tcn_dim, feature_dim)
        self.sigmoid = nn.Sigmoid()
        self.apply(weights_init)

    def forward(self, H):
        x = self.decoder(H)
        X_tilde = self.sigmoid(self.out_linear(x))
        return X_tilde


class DiffusionGenerator(nn.Module):
    """DTS diffusion model adapted to LTGAN's latent generator interface."""
    def __init__(self, para):
        super(DiffusionGenerator, self).__init__()
        sampling_timesteps = min(para['sampling_steps'], para['diffusion_steps'])

        self.diffusion = LatentDiffusionGenerator(
            seq_length=para['seq_len'],
            feature_size=para['hidden_dim'],
            n_layer_enc=2,
            n_layer_dec=para['g_num_layer'],
            d_model=para['g_hidden_dim'],
            timesteps=para['diffusion_steps'],
            sampling_timesteps=sampling_timesteps,
            loss_type='l1',
            beta_schedule='cosine',
            n_heads=para['nhead'],
            mlp_hidden_times=2,
            eta=0.0,
            attn_pd=para['dropout'],
            resid_pd=para['dropout'],
            use_ff=True,
            reg_weight=None
        )
        self.clip_latent_sampling = bool(para.get('clip_latent_sampling', False))
        self.apply(weights_init)

    @property
    def num_timesteps(self):
        return self.diffusion.num_timesteps

    def forward(self, Z, t):
        return self.diffusion.output(Z, t.long())

    def q_sample(self, x_start, t, noise=None):
        return self.diffusion.q_sample(x_start=x_start, t=t.long(), noise=noise)

    def training_loss(self, x_start):
        return self.diffusion(x_start, target=x_start)

    def sample_adversarial(self, batch_size, sampling_steps):
        diffusion = self.diffusion
        device = diffusion.betas.device
        sampling_steps = max(1, min(int(sampling_steps), self.num_timesteps))
        shape = (batch_size, diffusion.seq_length, diffusion.feature_size)
        img = torch.randn(shape, device=device)

        times = torch.linspace(-1, self.num_timesteps - 1, steps=sampling_steps + 1, device=device)
        times = list(reversed(times.long().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))

        for time, time_next in time_pairs:
            time_cond = torch.full((batch_size,), time, device=device, dtype=torch.long)
            pred_noise, x_start = diffusion.model_predictions(
                img,
                time_cond,
                clip_x_start=False
            )

            if time_next < 0:
                img = x_start
                continue

            alpha_next = diffusion.alphas_cumprod[time_next]
            img = x_start * alpha_next.sqrt() + (1 - alpha_next).sqrt() * pred_noise

        return img

    def sample(self, batch_size):
        return self.diffusion.generate_mts(
            batch_size=batch_size,
            clip_denoised=self.clip_latent_sampling
        )


class Discriminator(nn.Module):
    def __init__(self, para):
        super(Discriminator, self).__init__()

        hidden_dim = para['d_model']
        n_heads = para['n_heads']
        d_ff = para['d_ff']
        e_layers = para['d_layers']
        dropout = para['dropout']
        factor = para['factor']
        activation = para['activation']
        use_spectral_norm = para['use_spectral_norm']

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False,
                            factor,
                            attention_dropout=dropout,
                            output_attention=False
                        ),
                        hidden_dim,
                        n_heads
                    ),
                    hidden_dim,
                    d_ff,
                    dropout=dropout,
                    activation=activation
                ) for _ in range(e_layers)
            ],
            norm_layer=nn.LayerNorm(hidden_dim)
        )

        self.attn_pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

        classifier_hidden = max(hidden_dim // 2, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, classifier_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden, 1)
        )

        self.apply(weights_init)

        if use_spectral_norm:
            self.classifier[0] = spectral_norm(self.classifier[0])
            self.classifier[3] = spectral_norm(self.classifier[3])

    def forward(self, H):
        H_enc, _ = self.encoder(H)

        attn_score = self.attn_pool(H_enc)
        attn_weight = torch.softmax(attn_score, dim=1)

        H_global = torch.sum(attn_weight * H_enc, dim=1)

        Y = self.classifier(H_global)
        return Y
