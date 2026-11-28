"""Write README.md: results from results.json on top, the pre-registration text (prereg.md, unchanged) below.

Usage: python src/build_readme.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def p(x, d=0):
    return f"{100 * x:.{d}f}%"


def rng(s, d=0):
    return f"{p(s['median'], d)} (range {p(s['min'], d)} to {p(s['max'], d)})"


def main():
    r = json.load(open(ROOT / "results.json"))
    h, c, ph, dt = r["hypotheses"], r["checks"], r["post_hoc"], r["data"]
    v = lambda k: "PASS" if h[k]["pass"] else "FAIL"
    h1, h2, h3, h4, h5, h6, h7 = (h[f"H{i}"] for i in range(1, 8))
    g = c["gsm8k_sample_size"]
    np_ = c["number_of_passages"]
    wc = c["winners_curse"]
    rm = c["related_models"]
    sb = c["scoring_bug"]
    low = [r['per_model'][m] for m in h4['models_below_90']]
    low_acc = max(x['gsm8k_acc'] for x in low)
    low_cov_max = max(x['gsm8k_coverage_clt'] for x in low)
    a_, b_ = ph['top10_ratio_all_questions']['median'], ph['top10_ratio_without_decimal']['median']
    bug_share = (a_ - b_) / (a_ - 1)
    text = f"""# Do Anthropic's error bars for LLM evals hold on real leaderboard data?

## The question

Anthropic's paper "Adding Error Bars to Evals" (Evan Miller, 2024) tells people who report LLM benchmark scores to add a standard error, to use clustered standard errors when questions share a passage, and to compare two models on paired question-level differences. I tested these recommendations on real per-question results for {dt['models']} open models from the archived Hugging Face Open LLM Leaderboard, on DROP (reading comprehension, {dt['drop_rows_used']:,} questions on {dt['drop_passages']} passages) and GSM8K (math, {dt['gsm8k_questions']:,} questions).

## The answer in three lines

1. The methods work. On DROP the naive 95% error bar contained the model's true score in {p(h1['naive_coverage']['median'])} of simulated evals (median model) and in only {p(h1['naive_coverage']['min'])} for the best model. The clustered error bar contained it in {p(h2['clustered_coverage']['median'])}.
2. The size of the clustering effect did not replicate as a single number. The paper reports a clustered error 3.05 times the naive one on DROP. Here the ratio runs from {h3['ratio']['min']:.2f} to {h3['ratio']['max']:.2f} depending on the model (median {h3['ratio']['median']:.2f}), and a known scoring bug in this data accounts for a large part of the high values.
3. Paired comparison is the recommendation with the largest payoff. Over {h7['n_pairs']} pairs of neighboring models, the paired test had {p(h7['mean_power_paired'])} average power against {p(h7['mean_power_unpaired'])} for two separate error bars, with correct coverage.

Five of seven pre-registered claims passed. The two failures are reported in full below.

What is real and what is simulated: every score is a real model answer scored by the leaderboard harness. The "simulated evals" are random draws of passages or questions from those real results, so that the true score is known.

## How to run

```
pip install -r requirements.txt
python src/download.py        # optional: rebuilds data/*.parquet from Hugging Face (about 2.5 GB of downloads, reduced to 1 MB)
python src/run_analysis.py    # writes results.json and checks/*.json (about 15 seconds)
python src/make_figures.py
python src/build_readme.py
python -m pytest -q tests
```

`analysis.ipynb` walks through the same results with the charts. The reduced score tables are in `data/`, so the download step is not needed.

## Results against the pre-registered rules

Coverage means: the share of {r['n_sims']:,} simulated evals in which the 95% interval contained the model's score on the full benchmark. A correct interval gives 95%. The Monte Carlo standard error of one coverage number is about 0.5 points. Numbers are the median over models or pairs, with the range.

| | Claim from the paper | Pass rule (set before running) | Result | Verdict | What would have changed the verdict |
|---|---|---|---|---|---|
| H1 | Naive error bars are too narrow on clustered data | Median naive coverage on DROP below 90% | {rng(h1['naive_coverage'])} | {v('H1')} | Median {100 * (0.90 - h1['naive_coverage']['median']):.0f} points higher |
| H2 | Clustered standard errors fix it | Median in 93% to 97%, no model below 90% | {rng(h2['clustered_coverage'], 1)} | {v('H2')} | Median {100 * (h2['clustered_coverage']['median'] - 0.93):.1f} points lower |
| H3 | Clustered error on DROP is about 3 times the naive one | Median ratio at least 2 | median {h3['ratio']['median']:.2f} (range {h3['ratio']['min']:.2f} to {h3['ratio']['max']:.2f}); {p(h3['share_at_3_or_more'])} of models at 3 or more | {v('H3')} | A model list with more strong models: the ratio is {ph['ratio_models_f1_above_40pct']['median']:.2f} for models scoring above 40% |
| H4 | The CLT interval is right for independent questions | Median in 93% to 97%, no model below 90% (GSM8K, {r['gsm8k_questions_per_sim']} questions) | {rng(h4['clt_coverage'], 1)}; {len(h4['models_below_90'])} models below 90% | {v('H4')} | Dropping the {len(h4['models_below_90'])} models that score {p(low_acc)} or less on GSM8K |
| H5 | Question scores of two models correlate between 0.3 and 0.7 | Median correlation of neighboring DROP pairs in that range | median {h5['drop_adjacent']['median']:.2f} (range {h5['drop_adjacent']['min']:.2f} to {h5['drop_adjacent']['max']:.2f}) | {v('H5')} | Using GSM8K as the primary benchmark: median {h5['gsm8k_adjacent']['median']:.2f} |
| H6 | Paired analysis is valid and tighter | (a) median paired clustered coverage in 93% to 97%; (b) paired error smaller for at least 90% of pairs | (a) {rng(h6['coverage_paired_clustered'], 1)}; (b) {p(h6['share_pairs_paired_tighter'])} of pairs | {v('H6')} | Median coverage {100 * (h6['coverage_paired_clustered']['median'] - 0.93):.1f} points lower |
| H7 | The power formula predicts what an eval can detect | Mean absolute gap between predicted and observed power at most 5 points | mean gap {100 * h7['abs_gap']['mean']:.1f} points, largest {100 * h7['abs_gap']['max']:.1f} | {v('H7')} | Mean gap {0.05 / h7['abs_gap']['mean']:.0f} times larger |

![Coverage of naive and clustered error bars](figures/01_coverage.png)

### Notes on each result

**H1 and H2.** A simulated DROP eval is {r['passages_per_sim']} passages drawn with replacement, with all their questions (median {r['questions_per_simulated_drop_eval']['median']:.0f} questions). Naive coverage falls as the model gets better: {rng(ph['naive_coverage_top10'])} for the ten best models. Clustered coverage sits about one point under 95% for every model, which is the expected small-sample shortfall of the paper's formula at 100 clusters (see the passage-count check below). It passes the rule but it is not exactly 95%.

**H3 fails, and the reason is the most useful finding here.** The ratio of clustered to naive standard error is not a property of the benchmark alone. It rises with the model's score (correlation {ph['ratio_vs_score_correlation']:.2f} across models): {ph['ratio_models_f1_below_10pct']['median']:.2f} for the {ph['ratio_models_f1_below_10pct']['n']} models that score under 10%, and {ph['ratio_models_f1_above_40pct']['median']:.2f} for the {ph['ratio_models_f1_above_40pct']['n']} that score above 40%. The best model reaches {h3['ratio']['max']:.2f}, close to the paper's 3.05. My model list is weighted toward weak models, so the median fails my rule. I set the rule before seeing scores and I report it as a failure.

Then the post-hoc part (not pre-registered). This data has a known scoring bug that cuts answers at the first period, so answers with a decimal number score zero. The ten best models average {p(ph['top10_f1_on_decimal_questions'])} F1 on the {ph['decimal_questions']:,} questions with a decimal answer and {p(ph['top10_f1_on_other_questions'])} on the rest. Those questions sit together: {ph['decimal_heavy_passages']} passages hold {p(ph['share_of_decimal_questions_in_heavy_passages'])} of them, and these passages are large ({ph['questions_per_heavy_passage']:.0f} questions each against {ph['questions_per_other_passage']:.0f}). A bug that zeroes whole passages looks exactly like clustering. Without the decimal questions, the ratio for the ten best models drops from {ph['top10_ratio_all_questions']['median']:.2f} to {ph['top10_ratio_without_decimal']['median']:.2f}. Removing the same number of questions at random only moves it to {ph['top10_ratio_random_removal_same_count']['median']:.2f}. So on this data the bug accounts for about {p(bug_share)} of the excess over 1 for these models. The clustered standard error still did its job: it gave correct coverage with the bug in place ({p(h2['clustered_coverage']['median'], 1)}) and without those questions ({p(sb['without_decimal_answers']['clustered']['median'], 1)}). I cannot say what the paper's 3.05 is made of, because its per-question data is not public.

![Ratio of clustered to naive standard error](figures/02_se_ratio.png)

**H4 fails on the second half of the rule, as I expected.** The median is {p(h4['clt_coverage']['median'], 1)}, but for {len(h4['models_below_90'])} models that score {p(low_acc)} or less ({', '.join(m.split('/')[-1] for m in h4['models_below_90'])}) the CLT interval covers in {p(h4['clt_coverage']['min'])} to {p(low_cov_max)} of evals. With {r['gsm8k_questions_per_sim']} questions and 1% accuracy, an eval sees about {0.01 * r['gsm8k_questions_per_sim']:.0f} correct answers, and a symmetric interval around that is wrong. The Wilson interval, which costs nothing extra, stays between {p(g['300']['wilson']['min'], 1)} and {p(g['300']['wilson']['max'], 1)} for all models. With 100 questions the CLT interval drops below 90% for {len(g['100']['clt_models_below_90'])} models (worst {p(g['100']['clt']['min'])}); with all {dt['gsm8k_questions']:,} questions, for none. The same weakness applies to scores near 100%, which matters for saturated benchmarks; no model here is in that range, so that part is untested.

![CLT and Wilson coverage on GSM8K](figures/03_gsm8k_clt.png)

**H5 passes on DROP and would have failed on GSM8K.** Neighboring DROP pairs correlate at a median of {h5['drop_adjacent']['median']:.2f}, with {p(h5['drop_adjacent_share_in_range'])} of pairs inside 0.3 to 0.7. On GSM8K the median is {h5['gsm8k_adjacent']['median']:.2f} and only {p(h5['gsm8k_adjacent_share_in_range'])} of pairs are in range. The blog's range is for frontier models; these are 2023 open models, many of them weak, and weak models agree less. Sharing a base model raises the correlation: {rm['gsm8k_adjacent']['same_family']['median']:.2f} against {rm['gsm8k_adjacent']['different_family']['median']:.2f} on GSM8K, {rm['drop_adjacent']['same_family']['median']:.2f} against {rm['drop_adjacent']['different_family']['median']:.2f} on DROP. Part of the DROP correlation is also the scoring bug, which zeroes the same questions for every model.

**H6.** The paired clustered interval for the difference between two models covers the true difference in {p(h6['coverage_paired_clustered']['median'], 1)} of evals. The paired standard error is {p(h6['se_ratio_paired_over_unpaired']['median'])} of the unpaired one (median). Two details matter. Pairing without clustering is not enough on DROP: coverage {rng(h6['coverage_paired_naive'])}. And the usual habit of checking whether two error bars overlap is far too cautious: the unpaired interval covers in {p(h6['coverage_unpaired_clustered']['median'], 1)} of evals, which means it almost never calls a difference.

**H7.** The normal-approximation power formula, fed with the paired clustered variance, predicts the observed rejection rate within {100 * h7['abs_gap']['mean']:.1f} points on average. The caveat is circular by design: the variance comes from the same full dataset the simulations draw from, so this tests the normal approximation, not the harder problem of guessing the variance before running an eval. In practice the result is sobering: with {r['passages_per_sim']} passages (about {r['questions_per_simulated_drop_eval']['median']:,.0f} questions), only {h7['pairs_detected_80pct_paired']} of {h7['n_pairs']} neighboring pairs are detected at least 80% of the time with the paired test, and {h7['pairs_detected_80pct_unpaired']} with separate error bars.

![Power of paired and unpaired comparisons](figures/04_paired_power.png)

## Checks

| Check | What I did | Result |
|---|---|---|
| Scoring bug | Removed the {sb['questions_removed']:,} questions whose reference answer has a decimal number | Naive coverage {p(sb['without_decimal_answers']['naive']['median'])}, clustered {p(sb['without_decimal_answers']['clustered']['median'], 1)}, ratio {sb['without_decimal_answers']['ratio']['median']:.2f} (max {sb['without_decimal_answers']['ratio']['max']:.2f}). H1 and H2 hold, H3 fails by more |
| Other metric | Exact match instead of F1 | Naive {p(sb['exact_match']['naive']['median'])}, clustered {p(sb['exact_match']['clustered']['median'], 1)} at the median, but clustered coverage falls to {p(sb['exact_match']['clustered']['min'])} for a model with almost no exact matches. Same near-zero problem as H4 |
| Unequal passages | Capped every passage at 10 questions | Naive {p(c['cluster_sizes']['capped_at_10']['naive']['median'])}, clustered {p(c['cluster_sizes']['capped_at_10']['clustered']['median'], 1)}, ratio {c['cluster_sizes']['capped_at_10']['ratio']['median']:.2f}. Large passages drive much of the effect |
| Eval size | Clustered coverage for the smallest, middle and largest third of simulated evals | {p(c['cluster_sizes']['clustered_coverage_by_eval_size_tercile']['small'], 1)}, {p(c['cluster_sizes']['clustered_coverage_by_eval_size_tercile']['middle'], 1)}, {p(c['cluster_sizes']['clustered_coverage_by_eval_size_tercile']['large'], 1)} |
| Number of passages | 30, 100 and 300 passages | Clustered coverage {p(np_['30']['clustered']['median'], 1)}, {p(np_['100']['clustered']['median'], 1)}, {p(np_['300']['clustered']['median'], 1)}. At 30 passages {np_['30']['models_below_90']} models fall below 90%. The G/(G-1) factor adds {100 * (np_['30_small_sample_factor']['clustered']['median'] - np_['30']['clustered']['median']):.1f} points at 30 passages, not enough |
| Sampling without replacement | 100 of {dt['drop_passages']} passages, each at most once | Clustered coverage {p(c['without_replacement']['clustered']['median'], 1)}: slightly too wide, because the draw uses {p(c['without_replacement']['share_of_passages_drawn'])} of a finite set |
| GSM8K sample size | 100, 300 and all questions | CLT median {p(g['100']['clt']['median'], 1)}, {p(g['300']['clt']['median'], 1)}, {p(g['1319']['clt']['median'], 1)}; worst model {p(g['100']['clt']['min'])}, {p(g['300']['clt']['min'])}, {p(g['1319']['clt']['min'])} |
| Related models | Correlation by shared base model, and over all {rm['drop_all_pairs']['all']['n']:,} pairs | All DROP pairs: median {rm['drop_all_pairs']['all']['median']:.2f}, {p(rm['drop_all_pairs']['share_in_0.3_0.7'])} in range. All GSM8K pairs: median {rm['gsm8k_all_pairs']['all']['median']:.2f}, {p(rm['gsm8k_all_pairs']['share_in_0.3_0.7'])} in range |
| Winner's curse | Score of the top model in each simulated eval minus its true score | DROP: +{100 * wc['drop_100_passages']['mean_excess_of_winner']:.1f} points (the leader is {100 * wc['drop_100_passages']['gap_between_true_top_two']:.0f} points ahead, so the winner never changes). GSM8K with 100 questions: +{100 * wc['gsm8k_100_questions']['mean_excess_of_winner']:.1f} points [{100 * wc['gsm8k_100_questions']['boot95'][0]:.1f}, {100 * wc['gsm8k_100_questions']['boot95'][1]:.1f}], and the sample winner is the true winner in {p(wc['gsm8k_100_questions']['sample_winner_is_true_winner'])} of evals |
| Truncated prompts | Share of DROP prompts cut by the harness, for the {dt['models_with_truncation_flag']} models whose files record it | Mean {p(dt['truncated_prompt_share_mean'], 1)}; gpt2 {p(dt['truncated_prompt_share_max'])}. gpt2's DROP score is therefore mostly a score on cut prompts |

## Assumptions, stated

1. The model's score on the full question set is "the truth". This is true inside the simulation and an approximation outside it.
2. A simulated eval draws passages (or questions) with replacement. This treats the {dt['drop_passages']} passages as a stand-in for an unlimited supply of passages. The without-replacement check shows what changes.
3. A passage drawn twice counts as two clusters.
4. 95% intervals are mean plus or minus 1.96 standard errors, with no small-sample correction, as in the paper.
5. The only source of error studied is which questions are in the eval. Prompt wording, sampling temperature and repeated generations are outside this study.
6. Neighboring pairs are defined on the full-set ranking. They are the hard comparisons; pairs far apart are easy for any method.
7. The base-model labels in `data/families.json` are from memory of the model cards and may contain mistakes. They are used in one check only.
8. DROP in this data has {dt['drop_rows_in_files']:,} rows. One has a question id missing from the public DROP file and is dropped, leaving {dt['drop_rows_used']:,}. The paper reports 9,622 questions and 588 passages for its DROP, so the two versions differ slightly.
9. The pre-registration says 2,000 simulated evals with seed 0. Each block of the analysis starts its own generator at seed 0, so blocks with the same shape reuse the same draws.

## Deviations from the pre-registration

- The older result files have no question id. I matched them to the newer files by row order and checked the question text (all but 2 of 9,536 rows match exactly; the 2 are rows whose id is missing or duplicated in the public DROP file). All {dt['models']} models were kept.
- For some models the DROP file and the GSM8K file come from different runs, because the latest run with GSM8K is from after DROP was removed. `data/download_log.json` lists the files used.
- The "truncated" field turned out to be a token count, not a flag. I report the share of prompts with any truncation.
- The scoring-bug analysis under H3 was added after seeing the results and is labeled as such.

## What this cannot show

See the pre-registration below. In short: nothing about frontier models, nothing about recommendation 3 (resampling answers), and nothing about variance from prompts or seeds. The DROP scores here are a poor measure of model quality because of the scoring bug; they are used as real, messy per-question data.

## Glossary

- Standard error: how much a score would move if the eval were rebuilt with a fresh draw of questions.
- Naive standard error: assumes every question is independent of the others.
- Clustered standard error: allows questions about the same passage to be right or wrong together.
- Coverage: how often an interval contains the true value. A 95% interval should do so 95% of the time.
- Paired difference: for each question, model A's score minus model B's score. Hard questions are hard for both models, so the difference is less noisy than either score.
- Power: the chance that a test detects a difference that is really there.
- Wilson interval: an interval for a proportion that stays inside 0 to 100% and works for rare events.
- Winner's curse: the top score in a noisy ranking is biased upward, because being lucky helps you end up on top.

## Credit

Evan Miller, "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations", arXiv 2411.00640, and Anthropic's summary "A statistical approach to model evaluations". DROP: Dua et al., 2019. GSM8K: Cobbe et al., 2021. Per-question results: Hugging Face Open LLM Leaderboard (archived). The Wilson interval is from E. B. Wilson, 1927.

"""
    prereg = open(ROOT / "prereg.md").read()
    open(ROOT / "README.md", "w").write(text + prereg.replace("# Pre-registration\n", "# Pre-registration (committed before any score was downloaded, unchanged)\n", 1))
    print("README written,", len(text.split()), "words in the results part")


if __name__ == "__main__":
    main()
