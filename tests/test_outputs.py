"""The texts must agree with the result files: verdicts follow the rules, the README regenerates, the post's numbers are traceable."""
import json
import re
from pathlib import Path

import numpy as np

import build_readme
import simulate as sim
from build_readme import p

ROOT = Path(__file__).resolve().parents[1]
RES = json.load(open(ROOT / "results.json"))
H = RES["hypotheses"]


def test_verdicts_follow_the_preregistered_rules():
    pm = RES["per_model"].values()
    pairs = json.load(open(ROOT / "checks" / "pairs_drop.json"))
    naive = np.array([m["drop_coverage_naive"] for m in pm])
    clus = np.array([m["drop_coverage_clustered"] for m in pm])
    ratio = np.array([m["drop_se_ratio"] for m in pm])
    clt = np.array([m["gsm8k_coverage_clt"] for m in pm])
    corr = np.array([r["correlation"] for r in pairs])
    cov = np.array([r["coverage_paired_clustered"] for r in pairs])
    tighter = np.mean([r["full_paired_se"] < r["full_unpaired_se"] for r in pairs])
    gap = np.mean([abs(r["power_predicted"] - r["power_empirical_paired"]) for r in pairs])
    expect = {"H1": np.median(naive) < 0.90, "H2": 0.93 <= np.median(clus) <= 0.97 and clus.min() >= 0.90, "H3": np.median(ratio) >= 2,
              "H4": 0.93 <= np.median(clt) <= 0.97 and clt.min() >= 0.90, "H5": 0.3 <= np.median(corr) <= 0.7,
              "H6": 0.93 <= np.median(cov) <= 0.97 and tighter >= 0.90, "H7": gap <= 0.05}
    assert {k: bool(v) for k, v in expect.items()} == {k: v["pass"] for k, v in H.items()}


def test_readme_regenerates_from_results(tmp_path, monkeypatch):
    committed = (ROOT / "README.md").read_text()
    build_readme.main()
    assert (ROOT / "README.md").read_text() == committed


def test_draw_without_replacement_has_no_repeats():
    idx = sim.draw(np.random.default_rng(0), 50, 20, 30, replace=False)
    assert all(len(set(row)) == 20 for row in idx)


def test_every_number_in_the_post_comes_from_a_result_file():
    post = (ROOT / "medium_post.md").read_text()
    ph, ra, c = RES["post_hoc"], RES["review_additions"], RES["checks"]
    raw = json.load(open(ROOT / "checks" / "scoring_bug_raw_answers.json"))
    cut = [x["share_of_decimal_questions_answered_with_digits_before_the_point"] for x in raw.values()]
    low = [RES["per_model"][m]["gsm8k_coverage_clt"] for m in H["H4"]["models_below_90"]]
    g300 = c["gsm8k_sample_size"]["300"]["wilson"]
    must_contain = [
        f"{RES['data']['models']} open models", f"{RES['data']['drop_rows_used']:,} questions about {RES['data']['drop_passages']} passages",
        f"{RES['data']['gsm8k_questions']:,} grade-school", f"{RES['n_sims']:,} times", f"drew {RES['passages_per_sim']} passages",
        f"about {RES['data']['questions_per_passage']['mean']:.0f} questions per passage",
        f"{sum(v['pass'] for v in H.values())} passed".replace("5 passed", "five passed"),
        f"in {p(H['H1']['naive_coverage']['median'])} of simulated evals", f"right {p(H['H1']['naive_coverage']['min'])} of the time",
        f"truth in {p(H['H2']['clustered_coverage']['median'])} for the median", f"fell to {p(c['number_of_passages']['30']['clustered']['median'], 1)}",
        f"{RES['questions_per_simulated_drop_eval']['median']:,.0f}-question eval", f"about {ra['effective_questions_median_model']:.0f} independent",
        f"about {ra['effective_questions_best_model']:.0f}.", f"{RES['gsm8k_questions_per_sim']} questions: {p(H['H4']['clt_coverage']['median'], 1)}",
        f"{p(min(low))} to {p(max(low))} of evals", f"between {p(g300['min'], 1)} and {p(g300['max'], 1)}",
        f"{H['H3']['paper_value']} times", f"median was {H['H3']['ratio']['median']:.2f}", f"reached {H['H3']['ratio']['max']:.2f}",
        f"from {H['H3']['ratio']['min']:.2f} to {H['H3']['ratio']['max']:.2f}", f"correlation {ph['ratio_vs_score_correlation']:.2f}",
        f"about {ph['ratio_models_f1_below_10pct']['median']:.1f} for models under 10%", f"about {ph['ratio_models_f1_above_40pct']['median']:.1f} for models above 40%",
        f"{RES['review_additions']['models_f1_below_10pct']} score under 10%", f"{p(min(cut))} to {p(max(cut))} of their answers",
        f"averaged {p(ph['top10_f1_on_decimal_questions'])} F1 on these questions against {p(ph['top10_f1_on_other_questions'])}",
        f"{ph['decimal_heavy_passages']} large passages",
        f"from {ph['top10_ratio_all_questions']['median']:.2f} to {ph['top10_ratio_without_decimal']['median']:.2f}",
        f"took it to {ph['top10_ratio_same_count_removed_at_random_within_each_passage']['median']:.2f}",
        f"{p(H['H2']['clustered_coverage']['median'], 1)} with those questions and {p(c['scoring_bug']['without_decimal_answers']['clustered']['median'], 1)} without",
        f"gave {H['H7']['n_pairs']} pairs", f"was {H['H5']['drop_adjacent']['median']:.2f}, inside", f"it was {H['H5']['gsm8k_adjacent']['median']:.2f}, below",
        f"{p(H['H6']['se_ratio_paired_over_unpaired']['median'])} of the unpaired", f"gap in {p(H['H6']['coverage_paired_clustered']['median'], 1)} of evals",
        f"{p(H['H7']['mean_power_paired'])} of the time and the unpaired test {p(H['H7']['mean_power_unpaired'])}",
        f"within {100 * H['H7']['abs_gap']['mean']:.1f} points", f"only {H['H7']['pairs_detected_80pct_paired']} of the {H['H7']['n_pairs']} pairs",
    ]
    assert all(x["decimal_questions"] == ph["decimal_questions"] for x in raw.values())
    assert ph["share_of_decimal_questions_in_heavy_passages"] > 0.5          # "more than half of these questions"
    assert len(H["H4"]["models_below_90"]) == 3 and len(raw) == 5            # "three models", "five strongest models"
    missing = [s for s in must_contain if s not in post]
    assert not missing, missing


def test_post_style_rules():
    post = (ROOT / "medium_post.md").read_text()
    body = post.split("![Cover](figures/cover.png)")[1].split("\n*Code and data")[0]
    words = len(re.findall(r"[A-Za-z0-9][\w'.,%-]*", re.sub(r"!\[.*?\]\(.*?\)", "", body)))
    assert 1200 <= words <= 1500, words
    for banned in ["—", "delve", "crucial", "landscape", "game-changer", "Here's why", "?"]:
        assert banned not in post, banned
