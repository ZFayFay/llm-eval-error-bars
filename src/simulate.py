"""Simulated evals: draw clusters (passages, or single questions) at random from the full set and compute every
standard error for every model in one pass.

Work is done on per-cluster sums, so a draw of 100 passages for 46 models is a few array operations.
tests/test_errorbars.py checks these sums against the plain per-question functions in errorbars.py.
"""
import numpy as np

from errorbars import Z95


def cluster_sums(scores, clusters):
    """scores: (questions, models). Returns cluster sizes (G,), sums (G, models) and sums of squares (G, models)."""
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    g = inv.max() + 1
    n_c = np.bincount(inv, minlength=g).astype(float)
    s = np.zeros((g, scores.shape[1]))
    q = np.zeros((g, scores.shape[1]))
    np.add.at(s, inv, scores)
    np.add.at(q, inv, scores**2)
    return n_c, s, q


def draw(rng, n_clusters, size, n_sims, replace=True):
    """Indices of the clusters in each simulated eval, shape (n_sims, size)."""
    if replace:
        return rng.integers(0, n_clusters, (n_sims, size))
    return np.argsort(rng.random((n_sims, n_clusters)), axis=1)[:, :size]


def _evaluate(idx, n_c, s, q, small_sample=False):
    """For each simulated eval and each model: mean, naive SE and clustered SE (the paper's Equations 1 and 4).

    A cluster drawn twice counts as two clusters.
    """
    nd = n_c[idx]                                   # (sims, size)
    n = nd.sum(axis=1)[:, None]                     # (sims, 1)
    sd, qd = s[idx], q[idx]                         # (sims, size, models)
    mean = sd.sum(axis=1) / n
    var_naive = (qd.sum(axis=1) - n * mean**2) / (n - 1) / n
    m = mean[:, None, :]
    sum_e = sd - nd[:, :, None] * m
    sum_e2 = qd - 2 * m * sd + nd[:, :, None] * m**2
    var_cl = var_naive + (sum_e**2 - sum_e2).sum(axis=1) / n**2
    if small_sample:
        var_cl = var_cl * idx.shape[1] / (idx.shape[1] - 1)
    return mean, np.sqrt(np.maximum(var_naive, 0)), np.sqrt(np.maximum(var_cl, 0)), n[:, 0]


def evaluate(idx, n_c, s, q, small_sample=False, chunk=200):
    """Same as _evaluate, run in chunks of simulated evals to keep memory low."""
    parts = [_evaluate(idx[i:i + chunk], n_c, s, q, small_sample) for i in range(0, len(idx), chunk)]
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(4))


def coverage(mean, se, truth, crit=Z95):
    """Share of simulated evals whose interval (mean plus or minus crit standard errors) contains the truth, per model."""
    return (np.abs(mean - truth) <= crit * se).mean(axis=0)
