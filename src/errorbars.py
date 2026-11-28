"""Standard errors from Miller (2024), "Adding Error Bars to Evals", written for per-question score arrays.

Every function takes scores as a 1-D array (one value per question) and, where needed, a cluster label per question.
"""
import numpy as np
from scipy.stats import norm

Z95 = 1.959963984540054


def naive_se(scores):
    """Equation 1: sample standard deviation (n - 1) over the square root of n."""
    s = np.asarray(scores, float)
    return float(s.std(ddof=1) / np.sqrt(len(s)))


def clustered_se(scores, clusters, small_sample=False):
    """Equation 4: naive variance plus the within-cluster cross products of centered scores, over n squared.

    Algebra used: for one cluster, the sum over i != j of e_i * e_j equals (sum e)^2 - sum e^2.
    small_sample=True multiplies the variance by G / (G - 1), a common correction the paper does not use.
    """
    s = np.asarray(scores, float)
    n = len(s)
    e = s - s.mean()
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    sum_e = np.bincount(inv, weights=e)
    sum_e2 = np.bincount(inv, weights=e * e)
    var = s.var(ddof=1) / n + float((sum_e**2 - sum_e2).sum()) / n**2
    if small_sample:
        g = len(sum_e)
        var *= g / (g - 1)
    return float(np.sqrt(max(var, 0.0)))


def paired_se(a, b, clusters=None):
    """Equation 7 on the per-question differences a - b; with cluster labels, the clustered version (Equation 4 applied to the differences)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return naive_se(d) if clusters is None else clustered_se(d, clusters)


def unpaired_se(se_a, se_b):
    """Standard error of a difference when the two scores are treated as independent."""
    return float(np.hypot(se_a, se_b))


def power_two_sided(delta, se, alpha=0.05):
    """Probability that a two-sided z-test at level alpha rejects when the true difference is delta (normal approximation)."""
    z = norm.ppf(1 - alpha / 2)
    return float(norm.cdf(abs(delta) / se - z) + norm.cdf(-abs(delta) / se - z))


def wilson(k, n, conf=0.95):
    """Wilson score interval for a proportion k / n. k may be a number or an array; returns (low, high)."""
    z = norm.ppf(1 - (1 - conf) / 2)
    p = np.asarray(k, float) / n
    den = 1 + z**2 / n
    mid = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return mid - half, mid + half
