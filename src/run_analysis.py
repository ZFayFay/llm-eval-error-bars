"""Run every pre-registered test and check. Writes results.json and checks/*.json. No number elsewhere is typed by hand.

Usage: python src/run_analysis.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import errorbars as eb
import simulate as sim

ROOT = Path(__file__).resolve().parents[1]
SEED, N_SIMS = 0, 2000
G_MAIN, N_GSM = 100, 300          # passages per simulated DROP eval, questions per simulated GSM8K eval


def summary(x):
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "min": float(x.min()), "max": float(x.max()), "mean": float(x.mean()),
            "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90)), "n": int(len(x))}


def load():
    d = pd.read_parquet(ROOT / "data" / "drop_scores.parquet")
    n_raw = len(d)
    d = d[d.passage_id.notna()].reset_index(drop=True)
    g = pd.read_parquet(ROOT / "data" / "gsm8k_scores.parquet")
    models = [c[3:] for c in d.columns if c.startswith("f1|")]
    return d, g, models, n_raw


def full_set(scores, clusters):
    """Per model, on the full question set: mean, naive SE, clustered SE."""
    return (scores.mean(axis=0), np.array([eb.naive_se(scores[:, m]) for m in range(scores.shape[1])]),
            np.array([eb.clustered_se(scores[:, m], clusters) for m in range(scores.shape[1])]))


def drop_coverage(scores, clusters, size, small_sample=False, replace=True):
    n_c, s, q = sim.cluster_sums(scores, clusters)
    idx = sim.draw(np.random.default_rng(SEED), len(n_c), size, N_SIMS, replace)
    mean, se_n, se_c, n = sim.evaluate(idx, n_c, s, q, small_sample)
    truth = scores.mean(axis=0)
    return {"naive": sim.coverage(mean, se_n, truth), "clustered": sim.coverage(mean, se_c, truth), "mean": mean, "se_n": se_n, "se_c": se_c,
            "n": n, "idx": idx, "truth": truth}


def adjacent(truth):
    order = np.argsort(truth, kind="stable")
    return [(int(order[i + 1]), int(order[i])) for i in range(len(order) - 1)]      # (higher, lower)


def main():
    d, g, models, n_raw = load()
    M = len(models)
    fam = json.load(open(ROOT / "data" / "families.json"))
    f1 = d[["f1|" + m for m in models]].to_numpy(float)
    em = d[["em|" + m for m in models]].to_numpy(float)
    acc = g[["acc|" + m for m in models]].to_numpy(float)
    pas = d.passage_id.to_numpy()
    sizes = d.groupby("passage_id").size()
    log = json.load(open(ROOT / "data" / "download_log.json"))
    trunc = [v["drop_truncated_share"] for v in log.values() if v["drop_truncated_share"] is not None]
    res = {"seed": SEED, "n_sims": N_SIMS, "passages_per_sim": G_MAIN, "gsm8k_questions_per_sim": N_GSM,
           "data": {"models": M, "drop_rows_in_files": n_raw, "drop_rows_used": len(d), "drop_passages": int(sizes.size),
                    "questions_per_passage": {"mean": float(sizes.mean()), "median": float(sizes.median()), "min": int(sizes.min()), "max": int(sizes.max())},
                    "gsm8k_questions": len(g), "answer_has_decimal_point_share": float(d.answer_has_decimal_point.mean()),
                    "truncated_prompt_share_mean": float(np.mean(trunc)), "truncated_prompt_share_max": float(np.max(trunc)),
                    "models_with_truncation_flag": len(trunc)}}
    checks = {}

    # ---- Full-set standard errors (H3)
    mean_f, se_n_f, se_c_f = full_set(f1, pas)
    ratio = se_c_f / se_n_f
    per_model = {m: {"family": fam[m], "drop_f1": float(mean_f[i]), "drop_naive_se": float(se_n_f[i]), "drop_clustered_se": float(se_c_f[i]),
                     "drop_se_ratio": float(ratio[i]), "gsm8k_acc": float(acc[:, i].mean())} for i, m in enumerate(models)}

    # ---- DROP coverage (H1, H2)
    main_run = drop_coverage(f1, pas, G_MAIN)
    for i, m in enumerate(models):
        per_model[m]["drop_coverage_naive"] = float(main_run["naive"][i])
        per_model[m]["drop_coverage_clustered"] = float(main_run["clustered"][i])
    res["questions_per_simulated_drop_eval"] = summary(main_run["n"])

    # ---- GSM8K coverage (H4)
    def gsm_cov(n_q):
        idx = sim.draw(np.random.default_rng(SEED), len(acc), n_q, N_SIMS)
        mean, se_n, _, _ = sim.evaluate(idx, np.ones(len(acc)), acc, acc**2)
        truth = acc.mean(axis=0)
        k = np.rint(mean * n_q)
        z = eb.Z95
        den = 1 + z**2 / n_q
        mid = (mean + z**2 / (2 * n_q)) / den
        half = z * np.sqrt(mean * (1 - mean) / n_q + z**2 / (4 * n_q**2)) / den
        return sim.coverage(mean, se_n, truth), (np.abs(mid - truth) <= half + 1e-12).mean(axis=0), mean, se_n, truth
    gsm = {n_q: gsm_cov(n_q) for n_q in [100, N_GSM, len(acc)]}
    for i, m in enumerate(models):
        per_model[m]["gsm8k_coverage_clt"] = float(gsm[N_GSM][0][i])
        per_model[m]["gsm8k_coverage_wilson"] = float(gsm[N_GSM][1][i])
    checks["gsm8k_sample_size"] = {str(n_q): {"clt": summary(v[0]), "wilson": summary(v[1]),
                                              "clt_models_below_90": [models[i] for i in np.where(v[0] < 0.90)[0]],
                                              "wilson_models_below_90": [models[i] for i in np.where(v[1] < 0.90)[0]]} for n_q, v in gsm.items()}

    # ---- Pairs (H5, H6, H7)
    def pair_block(scores, clusters, size, label):
        truth = scores.mean(axis=0)
        pairs = adjacent(truth)
        a, b = [p[0] for p in pairs], [p[1] for p in pairs]
        diff = scores[:, a] - scores[:, b]
        corr = np.array([np.corrcoef(scores[:, i], scores[:, j])[0, 1] for i, j in pairs])
        n_c, s, q = sim.cluster_sums(np.hstack([scores, diff]), clusters)
        idx = sim.draw(np.random.default_rng(SEED), len(n_c), size, N_SIMS)
        mean, se_n, se_c, _ = sim.evaluate(idx, n_c, s, q)
        K = scores.shape[1]
        dm, dse_n, dse_c = mean[:, K:], se_n[:, K:], se_c[:, K:]
        un = np.hypot(se_c[:, a], se_c[:, b])
        delta = diff.mean(axis=0)
        full_paired = np.array([eb.clustered_se(diff[:, k], clusters) for k in range(len(pairs))])
        full_unpaired = np.array([eb.unpaired_se(eb.clustered_se(scores[:, i], clusters), eb.clustered_se(scores[:, j], clusters)) for i, j in pairs])
        g_full = len(n_c)
        pred = np.array([eb.power_two_sided(delta[k], full_paired[k] * np.sqrt(g_full / size)) for k in range(len(pairs))])
        emp = (np.abs(dm) > eb.Z95 * dse_c).mean(axis=0)
        emp_un = (np.abs(dm) > eb.Z95 * un).mean(axis=0)
        rows = [{"higher": models[i], "lower": models[j], "same_family": fam[models[i]] == fam[models[j]], "true_difference": float(delta[k]),
                 "correlation": float(corr[k]), "full_paired_se": float(full_paired[k]), "full_unpaired_se": float(full_unpaired[k]),
                 "coverage_paired_clustered": float(sim.coverage(dm[:, [k]], dse_c[:, [k]], delta[k])[0]),
                 "coverage_paired_naive": float(sim.coverage(dm[:, [k]], dse_n[:, [k]], delta[k])[0]),
                 "coverage_unpaired_clustered": float(sim.coverage(dm[:, [k]], un[:, [k]], delta[k])[0]),
                 "power_predicted": float(pred[k]), "power_empirical_paired": float(emp[k]), "power_empirical_unpaired": float(emp_un[k]),
                 "wrong_sign_and_significant": float(((np.sign(dm[:, k]) != np.sign(delta[k])) & (np.abs(dm[:, k]) > eb.Z95 * dse_c[:, k])).mean())}
                for k, (i, j) in enumerate(pairs)]
        checks[f"pairs_{label}"] = rows
        return rows

    pd_rows = pair_block(f1, pas, G_MAIN, "drop")
    pg_rows = pair_block(acc, np.arange(len(acc)), N_GSM, "gsm8k")

    def col(rows, k, cond=lambda r: True):
        return np.array([r[k] for r in rows if cond(r)])

    all_corr = np.corrcoef(f1.T)[np.triu_indices(M, 1)]
    all_corr_g = np.corrcoef(acc.T)[np.triu_indices(M, 1)]
    gap = np.abs(col(pd_rows, "power_predicted") - col(pd_rows, "power_empirical_paired"))
    mid = [r for r in pd_rows if 0.2 <= r["power_predicted"] <= 0.9]

    # ---- Verdicts, by the pre-registered rules
    cn, cc = main_run["naive"], main_run["clustered"]
    c4 = gsm[N_GSM][0]
    cp = col(pd_rows, "coverage_paired_clustered")
    tighter = col(pd_rows, "full_paired_se") < col(pd_rows, "full_unpaired_se")
    H = {
        "H1": {"pass": bool(np.median(cn) < 0.90), "rule": "median naive coverage on DROP below 90%", "naive_coverage": summary(cn)},
        "H2": {"pass": bool(0.93 <= np.median(cc) <= 0.97 and cc.min() >= 0.90), "rule": "median clustered coverage in [93%, 97%] and no model below 90%",
               "clustered_coverage": summary(cc), "models_below_90": [models[i] for i in np.where(cc < 0.90)[0]],
               "models_below_93": [models[i] for i in np.where(cc < 0.93)[0]]},
        "H3": {"pass": bool(np.median(ratio) >= 2), "rule": "median ratio of clustered to naive SE on full DROP at least 2", "ratio": summary(ratio),
               "share_at_3_or_more": float((ratio >= 3).mean()), "paper_value": 3.05, "share_of_models_below_paper_value": float((ratio < 3.05).mean())},
        "H4": {"pass": bool(0.93 <= np.median(c4) <= 0.97 and c4.min() >= 0.90), "rule": "median CLT coverage on GSM8K in [93%, 97%] and no model below 90%",
               "clt_coverage": summary(c4), "models_below_90": [models[i] for i in np.where(c4 < 0.90)[0]]},
        "H5": {"pass": bool(0.3 <= np.median(col(pd_rows, "correlation")) <= 0.7), "rule": "median correlation of adjacent DROP pairs in [0.3, 0.7]",
               "drop_adjacent": summary(col(pd_rows, "correlation")), "gsm8k_adjacent": summary(col(pg_rows, "correlation")),
               "drop_adjacent_share_in_range": float(((col(pd_rows, "correlation") >= 0.3) & (col(pd_rows, "correlation") <= 0.7)).mean()),
               "gsm8k_adjacent_share_in_range": float(((col(pg_rows, "correlation") >= 0.3) & (col(pg_rows, "correlation") <= 0.7)).mean())},
        "H6": {"pass": bool(0.93 <= np.median(cp) <= 0.97 and tighter.mean() >= 0.90),
               "rule": "(a) median paired clustered coverage in [93%, 97%]; (b) paired SE below unpaired for at least 90% of adjacent pairs",
               "coverage_paired_clustered": summary(cp), "coverage_paired_naive": summary(col(pd_rows, "coverage_paired_naive")),
               "coverage_unpaired_clustered": summary(col(pd_rows, "coverage_unpaired_clustered")), "share_pairs_paired_tighter": float(tighter.mean()),
               "se_ratio_paired_over_unpaired": summary(col(pd_rows, "full_paired_se") / col(pd_rows, "full_unpaired_se")),
               "pairs_below_90": int((cp < 0.90).sum())},
        "H7": {"pass": bool(gap.mean() <= 0.05), "rule": "mean absolute gap between predicted and empirical power at most 5 points",
               "abs_gap": summary(gap), "abs_gap_when_predicted_power_20_to_90": summary([abs(r["power_predicted"] - r["power_empirical_paired"]) for r in mid]) if mid else None,
               "signed_gap_mean_predicted_minus_empirical": float((col(pd_rows, "power_predicted") - col(pd_rows, "power_empirical_paired")).mean()),
               "mean_power_paired": float(col(pd_rows, "power_empirical_paired").mean()), "mean_power_unpaired": float(col(pd_rows, "power_empirical_unpaired").mean()),
               "pairs_detected_80pct_paired": int((col(pd_rows, "power_empirical_paired") >= 0.8).sum()),
               "pairs_detected_80pct_unpaired": int((col(pd_rows, "power_empirical_unpaired") >= 0.8).sum()), "n_pairs": len(pd_rows)},
    }
    res["hypotheses"] = H

    # ---- Checks
    keep = ~d.answer_has_decimal_point.to_numpy()
    nb = drop_coverage(f1[keep], pas[keep], G_MAIN)
    _, sn, sc = full_set(f1[keep], pas[keep])
    e = drop_coverage(em, pas, G_MAIN)
    _, sne, sce = full_set(em, pas)
    checks["scoring_bug"] = {"questions_removed": int((~keep).sum()),
                             "without_decimal_answers": {"naive": summary(nb["naive"]), "clustered": summary(nb["clustered"]), "ratio": summary(sc / sn)},
                             "exact_match": {"naive": summary(e["naive"]), "clustered": summary(e["clustered"]), "ratio": summary(sce / sne)}}

    rank = d.groupby("passage_id").cumcount().to_numpy()
    cap = rank < 10
    c10 = drop_coverage(f1[cap], pas[cap], G_MAIN)
    _, sn10, sc10 = full_set(f1[cap], pas[cap])
    n_sim = main_run["n"]
    hit = np.abs(main_run["mean"] - main_run["truth"]) <= eb.Z95 * main_run["se_c"]
    terc = np.digitize(n_sim, np.percentile(n_sim, [33.3, 66.7]))
    checks["cluster_sizes"] = {"capped_at_10": {"questions": int(cap.sum()), "naive": summary(c10["naive"]), "clustered": summary(c10["clustered"]), "ratio": summary(sc10 / sn10)},
                               "clustered_coverage_by_eval_size_tercile": {["small", "middle", "large"][t]: float(hit[terc == t].mean()) for t in range(3)}}

    checks["number_of_passages"] = {}
    for size in [30, 100, 300]:
        for ss in [False, True]:
            r = drop_coverage(f1, pas, size, small_sample=ss)
            checks["number_of_passages"][f"{size}{'_small_sample_factor' if ss else ''}"] = {"naive": summary(r["naive"]), "clustered": summary(r["clustered"]),
                                                                                           "models_below_90": int((r["clustered"] < 0.90).sum())}
    wr = drop_coverage(f1, pas, G_MAIN, replace=False)
    checks["without_replacement"] = {"naive": summary(wr["naive"]), "clustered": summary(wr["clustered"]), "share_of_passages_drawn": G_MAIN / sizes.size}

    def by_family(rows):
        same = lambda r: r["same_family"]
        return {"same_family": summary(col(rows, "correlation", same)) if any(map(same, rows)) else None,
                "different_family": summary(col(rows, "correlation", lambda r: not same(r)))}
    fam_arr = np.array([fam[m] for m in models])
    iu = np.triu_indices(M, 1)
    same_all = fam_arr[iu[0]] == fam_arr[iu[1]]
    top = np.argsort(mean_f)[-15:]
    top_corr = np.corrcoef(f1[:, top].T)[np.triu_indices(15, 1)]
    checks["related_models"] = {"drop_adjacent": by_family(pd_rows), "gsm8k_adjacent": by_family(pg_rows),
                                "drop_all_pairs": {"all": summary(all_corr), "same_family": summary(all_corr[same_all]), "different_family": summary(all_corr[~same_all]),
                                                   "share_in_0.3_0.7": float(((all_corr >= 0.3) & (all_corr <= 0.7)).mean())},
                                "gsm8k_all_pairs": {"all": summary(all_corr_g), "share_in_0.3_0.7": float(((all_corr_g >= 0.3) & (all_corr_g <= 0.7)).mean())},
                                "drop_top15_models_all_pairs": {"all": summary(top_corr), "share_in_0.3_0.7": float(((top_corr >= 0.3) & (top_corr <= 0.7)).mean())}}

    def winner(mean, truth):
        w = mean.argmax(axis=1)
        excess = mean[np.arange(len(w)), w] - truth[w]
        rng = np.random.default_rng(SEED)
        boot = [excess[rng.integers(0, len(excess), len(excess))].mean() for _ in range(2000)]
        return {"mean_excess_of_winner": float(excess.mean()), "boot95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                "sample_winner_is_true_winner": float((w == truth.argmax()).mean()), "gap_between_true_top_two": float(np.sort(truth)[-1] - np.sort(truth)[-2])}
    checks["winners_curse"] = {"drop_100_passages": winner(main_run["mean"], main_run["truth"]),
                               "gsm8k_300_questions": winner(gsm[N_GSM][2], gsm[N_GSM][4]), "gsm8k_100_questions": winner(gsm[100][2], gsm[100][4])}
    # the same question inside a tight group: the 10 models closest to each other at the top of GSM8K after removing nothing; ranks 2 to 11 on DROP
    order = np.argsort(main_run["truth"])
    sub = order[-11:-1]
    checks["winners_curse"]["drop_ranks_2_to_11"] = winner(main_run["mean"][:, sub], main_run["truth"][sub])

    # ---- Added after seeing the results (not pre-registered): why the ratio differs so much between models
    dec = d.answer_has_decimal_point.to_numpy()
    by_pas = d.groupby("passage_id").answer_has_decimal_point.agg(["mean", "size", "sum"])
    heavy = by_pas["mean"] > 0.5
    _, sn_k, sc_k = full_set(f1[~dec], pas[~dec])
    rng = np.random.default_rng(SEED)
    rand = []
    for _ in range(20):                                   # remove the same number of questions at random instead
        k = np.sort(rng.permutation(len(f1))[: int((~dec).sum())])
        _, a_, b_ = full_set(f1[k], pas[k])
        rand.append(b_ / a_)
    rand = np.mean(rand, axis=0)
    top10 = np.argsort(mean_f)[-10:]
    res["post_hoc"] = {
        "ratio_vs_score_correlation": float(np.corrcoef(mean_f, ratio)[0, 1]),
        "ratio_models_f1_below_10pct": summary(ratio[mean_f < 0.10]), "ratio_models_f1_above_40pct": summary(ratio[mean_f > 0.40]),
        "decimal_questions": int(dec.sum()), "decimal_heavy_passages": int(heavy.sum()),
        "share_of_decimal_questions_in_heavy_passages": float(by_pas["sum"][heavy].sum() / dec.sum()),
        "questions_per_heavy_passage": float(by_pas["size"][heavy].mean()), "questions_per_other_passage": float(by_pas["size"][~heavy].mean()),
        "top10_f1_on_decimal_questions": float(f1[dec][:, top10].mean()), "top10_f1_on_other_questions": float(f1[~dec][:, top10].mean()),
        "top10_ratio_all_questions": summary(ratio[top10]), "top10_ratio_without_decimal": summary((sc_k / sn_k)[top10]),
        "top10_ratio_random_removal_same_count": summary(rand[top10]),
        "ratio_without_decimal_vs_score_correlation": float(np.corrcoef(f1[~dec].mean(axis=0), sc_k / sn_k)[0, 1]),
        "naive_coverage_top10": summary(cn[top10]), "naive_coverage_top10_without_decimal": summary(nb["naive"][top10]),
    }
    for i, m in enumerate(models):
        per_model[m]["drop_se_ratio_without_decimal"] = float((sc_k / sn_k)[i])
        per_model[m]["drop_f1_without_decimal"] = float(f1[~dec][:, i].mean())

    res["checks"] = {k: v for k, v in checks.items() if not k.startswith("pairs_")}
    res["per_model"] = per_model
    (ROOT / "checks").mkdir(exist_ok=True)
    for k, v in checks.items():
        json.dump(v, open(ROOT / "checks" / f"{k}.json", "w"), indent=1)
    json.dump(per_model, open(ROOT / "checks" / "per_model.json", "w"), indent=1)
    json.dump(res, open(ROOT / "results.json", "w"), indent=1)
    for k, v in H.items():
        print(k, "PASS" if v["pass"] else "FAIL", "|", v["rule"])


if __name__ == "__main__":
    main()
