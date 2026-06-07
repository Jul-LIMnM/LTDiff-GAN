import numpy as np
import torch
from scipy.stats import wasserstein_distance
from scipy.linalg import sqrtm
from statsmodels.tsa.stattools import acf


# =========================
# FID
# =========================
def compute_fid(X_real, X_fake):
    X_real = X_real.reshape(X_real.shape[0], -1)
    X_fake = X_fake.reshape(X_fake.shape[0], -1)

    mu_real = np.mean(X_real, axis=0)
    mu_fake = np.mean(X_fake, axis=0)

    cov_real = np.cov(X_real, rowvar=False)
    cov_fake = np.cov(X_fake, rowvar=False)

    diff = mu_real - mu_fake
    covmean = sqrtm(cov_real.dot(cov_fake))

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff.dot(diff) + np.trace(cov_real + cov_fake - 2 * covmean)
    return float(fid)


# =========================
# MMD (RBF Kernel)
# =========================
def compute_mmd(X_real, X_fake, sigma=1.0):
    X_real = torch.tensor(X_real.reshape(X_real.shape[0], -1)).float()
    X_fake = torch.tensor(X_fake.reshape(X_fake.shape[0], -1)).float()

    XX = torch.cdist(X_real, X_real) ** 2
    YY = torch.cdist(X_fake, X_fake) ** 2
    XY = torch.cdist(X_real, X_fake) ** 2

    K_xx = torch.exp(-XX / (2 * sigma ** 2))
    K_yy = torch.exp(-YY / (2 * sigma ** 2))
    K_xy = torch.exp(-XY / (2 * sigma ** 2))

    mmd = K_xx.mean() + K_yy.mean() - 2 * K_xy.mean()
    return float(mmd.item())


# =========================
# Wasserstein
# =========================
def compute_wasserstein(X_real, X_fake):
    X_real = X_real.reshape(X_real.shape[0], -1)
    X_fake = X_fake.reshape(X_fake.shape[0], -1)

    dist = []
    for i in range(X_real.shape[1]):
        d = wasserstein_distance(X_real[:, i], X_fake[:, i])
        dist.append(d)

    return float(np.mean(dist))


# =========================
# ACF Difference
# =========================
def compute_acf_difference(X_real, X_fake, lag=20, eps=1e-8):
    """
    计算平均自相关函数差异
    """
    def flat_acf(nlags):
        acf_val = np.zeros(nlags + 1, dtype=float)
        acf_val[0] = 1.0
        return acf_val

    def safe_acf(series, nlags):
        series = np.asarray(series, dtype=float)
        if not np.all(np.isfinite(series)):
            return None
        if np.var(series) < eps:
            return flat_acf(nlags)
        with np.errstate(invalid='ignore', divide='ignore'):
            acf_val = acf(series, nlags=nlags, fft=True)
        if not np.all(np.isfinite(acf_val)):
            return flat_acf(nlags)
        return np.nan_to_num(acf_val, nan=0.0, posinf=0.0, neginf=0.0)

    def get_acf_mean(X):
        acf_values = []
        for sample in X:
            nlags = min(lag, max(sample.shape[0] - 1, 1))
            for dim in range(sample.shape[1]):
                acf_val = safe_acf(sample[:, dim], nlags)
                if acf_val is None:
                    continue
                if nlags < lag:
                    acf_val = np.pad(acf_val, (0, lag - nlags), mode='constant')
                acf_values.append(acf_val)
        if not acf_values:
            return None
        return np.mean(acf_values, axis=0)

    acf_real = get_acf_mean(X_real)
    acf_fake = get_acf_mean(X_fake)
    if acf_real is None or acf_fake is None:
        return float('nan')

    return float(np.linalg.norm(acf_real - acf_fake))
