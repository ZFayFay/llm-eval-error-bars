import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import errorbars as eb
import simulate as sim


def test_naive_se_known_value():
    assert abs(eb.naive_se([0, 1, 0, 1]) - np.sqrt((1 / 3) / 4)) < 1e-12


def test_clustered_equals_naive_when_every_question_is_its_own_cluster():
    rng = np.random.default_rng(1)
    s = rng.random(200)
    assert abs(eb.clustered_se(s, np.arange(200)) - eb.naive_se(s)) < 1e-12


def test_clustered_matches_brute_force_double_sum():
    rng = np.random.default_rng(2)
    s, c = rng.random(60), rng.integers(0, 7, 60)
    e = s - s.mean()
    cross = sum(e[i] * e[j] for i in range(60) for j in range(60) if i != j and c[i] == c[j])
    brute = np.sqrt(s.var(ddof=1) / 60 + cross / 60**2)
    assert abs(eb.clustered_se(s, c) - brute) < 1e-12


def test_clustered_se_of_identical_questions_within_cluster():
    # 10 clusters of 5 copies: the information is 10 values, so the clustered SE is close to sd(values) / sqrt(10)
    v = np.random.default_rng(3).random(10)
    s, c = np.repeat(v, 5), np.repeat(np.arange(10), 5)
    assert abs(eb.clustered_se(s, c) - np.sqrt(((v - v.mean()) ** 2).sum()) / 10) < 0.01
    assert eb.clustered_se(s, c) > 2 * eb.naive_se(s)


def test_fast_simulation_matches_per_question_functions():
    rng = np.random.default_rng(4)
    scores, clusters = rng.random((300, 3)), rng.integers(0, 20, 300)
    n_c, s, q = sim.cluster_sums(scores, clusters)
    idx = sim.draw(np.random.default_rng(5), 20, 8, 4)
    mean, se_n, se_c, n = sim.evaluate(idx, n_c, s, q)
    labels = np.unique(clusters)
    for r in range(4):
        rows, lab = [], []
        for k, c in enumerate(idx[r]):                      # a cluster drawn twice is two clusters
            take = np.where(clusters == labels[c])[0]
            rows.append(take)
            lab.append(np.full(len(take), k))
        rows, lab = np.concatenate(rows), np.concatenate(lab)
        for m in range(3):
            assert abs(mean[r, m] - scores[rows, m].mean()) < 1e-12
            assert abs(se_n[r, m] - eb.naive_se(scores[rows, m])) < 1e-12
            assert abs(se_c[r, m] - eb.clustered_se(scores[rows, m], lab)) < 1e-12


def test_power_is_alpha_at_zero_and_80_at_2p8_se():
    assert abs(eb.power_two_sided(0, 1) - 0.05) < 1e-9
    assert abs(eb.power_two_sided(2.8016, 1) - 0.80) < 1e-3


def test_wilson_reference():
    lo, hi = eb.wilson(5, 50)
    assert abs(lo - 0.0435) < 5e-4 and abs(hi - 0.2136) < 5e-4
