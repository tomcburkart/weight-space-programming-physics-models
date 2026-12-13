"""Error metrics shared by all approaches.

nRMSE follows the PDEBench definition (Takamoto et al. 2022, metrics.py,
re-implemented here, not copied): for each sample and each time step,
    nRMSE(t) = ||pred(t) - target(t)||_2 / ||target(t)||_2
over all spatial points and channels; the reported value is the mean over
samples and over the predicted time steps (initial context steps excluded).
"""

from __future__ import annotations

import numpy as np

STABLE_HORIZON_THRESHOLD = 0.1  # nRMSE(t) above this ends the stable horizon


def nrmse_per_time(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """pred, target: (n_samples, n_t, *space). Returns (n_samples, n_t)."""
    axes = tuple(range(2, pred.ndim))
    err = np.sqrt(np.mean((pred - target) ** 2, axis=axes))
    nrm = np.sqrt(np.mean(target ** 2, axis=axes))
    return err / nrm


def rmse_per_time(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    axes = tuple(range(2, pred.ndim))
    return np.sqrt(np.mean((pred - target) ** 2, axis=axes))


def nrmse(pred: np.ndarray, target: np.ndarray) -> float:
    """Mean over samples and time steps of nrmse_per_time."""
    return float(np.mean(nrmse_per_time(pred, target)))


def nrmse_pdebench_batched(per_time: np.ndarray, batch_size: int = 50) -> float:
    """PDEBench's published aggregation, reproduced for the gate check.

    PDEBench averages per batch, sums the batch means and then divides by the
    last enumerate index (n_batches - 1) instead of n_batches (metrics.py,
    lines 460-465 at commit 4ff3e3a). This inflates the reported value by
    n_batches / (n_batches - 1). Used only to compare with published numbers.
    """
    n = per_time.shape[0]
    means = [per_time[i:i + batch_size].mean() for i in range(0, n, batch_size)]
    return float(np.sum(means) / (len(means) - 1))


VRMSE_EPS = 1e-7  # The Well's epsilon


def vrmse_per_time(pred: np.ndarray, target: np.ndarray, eps: float = VRMSE_EPS) -> np.ndarray:
    """The Well's VRMSE. pred, target: (n_samples, n_t, n_channels, *space). For each sample, time and channel
    sqrt(mean_space((pred - target)^2) / (var_space(target) + eps)), then the mean over channels.
    Returns (n_samples, n_t)."""
    axes = tuple(range(3, pred.ndim))
    mse = np.mean((pred - target) ** 2, axis=axes)
    var = np.var(target, axis=axes)
    return np.sqrt(mse / (var + eps)).mean(-1)


def stable_horizon(per_time_mean: np.ndarray, threshold: float = STABLE_HORIZON_THRESHOLD) -> int:
    """Number of predicted steps before the sample-mean nRMSE first exceeds threshold."""
    over = np.nonzero(per_time_mean > threshold)[0]
    return int(over[0]) if over.size else int(per_time_mean.size)
