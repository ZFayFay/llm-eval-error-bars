"""Write README.md: results from results.json on top, the pre-registration text (prereg.md, unchanged) below.

Usage: python src/build_readme.py
"""
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def p(x, d=0):
    """Percent with d decimals, rounding halves up (coverage values often sit exactly on a half)."""
    q = Decimal(1).scaleb(-d)
    return f"{(Decimal(repr(float(x))) * 100).quantize(q, rounding=ROUND_HALF_UP)}%"


def med_range(s, d=0):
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
    ra = r["review_additions"]
    n_pass = sum(x['pass'] for x in h.values())
    n_low = sum(x['gsm8k_acc'] < 0.015 for x in r['per_model'].values())
    log = json.load(open(ROOT / 'data' / 'download_log.json'))
    max_bad = max(x['drop_rows_not_matching_reference'] for x in log.values())
    n_cand = len(json.load(open(ROOT / 'data' / 'file_listing.json')))
    raw = json.load(open(ROOT / "checks" / "scoring_bug_raw_answers.json"))
    cut = [x["share_of_decimal_questions_answered_with_digits_before_the_point"] for x in raw.values()]
    per = [x["share_of_all_answers_containing_a_period"] for x in raw.values()]
    near = [x["share_of_decimal_questions_answered_with_that_integer_plus_or_minus_1"] for x in raw.values()]
    cutzero = [x["share_of_cut_answers_scored_zero"] for x in raw.values()]
    med_unpaired_power = sorted(x["power_empirical_unpaired"] for x in json.load(open(ROOT / "checks" / "pairs_drop.json")))[22]
    st = ra["models_f1_above_20pct"]
    seeds_med, seeds_min = ra["median_clustered_coverage_by_seed"], ra["min_clustered_coverage_by_seed"]
    text = f"""# Do Anthropic's error bars for LLM evals hold on real leaderboard data?

## The question

Anthropic's paper "Adding Error Bars to Evals" (Evan Miller, 2024) tells people who report LLM benchmark scores to add a standard error, to use clustered standard errors when several questions share a passage, and to compare two models on paired question-level differences. I tested these recommendations on real per-question results for {dt['models']} open models from the archived Hugging Face Open LLM Leaderboard, on DROP (reading comprehension, {dt['drop_rows_used']:,} questions on {dt['drop_passages']} passages) and GSM8K (math, {dt['gsm8k_questions']:,} questions).

## The answer in three lines

1. Most of the advice held. The naive 95% error bar, which treats every question as independent, contained the model's full-benchmark score in {p(h1['naive_coverage']['median'])} of simulated evals on DROP (median model). The clustered error bar, which lets questions about the same passage be right or wrong together, contained it in {p(h2['clustered_coverage']['median'])}. Both fall short for scores near zero: the plain interval on GSM8K ({p(h4['clt_coverage']['min'])} to {p(low_cov_max)} for {len(h4['models_below_90'])} models) and the clustered one on DROP exact match (worst model {p(sb['exact_match']['clustered']['min'])}).
2. How much wider the clustered error bar is depends on the model. The paper reports 3.05 times on DROP for its model. Here the ratio runs from {h3['ratio']['min']:.2f} to {h3['ratio']['max']:.2f} (median {h3['ratio']['median']:.2f}), it rises with the model's score, and a known scoring bug in this data inflates it for the strong models.
3. Comparing two models question by question roughly halved the error (median {p(h6['se_ratio_paired_over_unpaired']['median'])} of the unpaired one), while the interval for the gap stayed within a point of 95%.

{n_pass} of {len(h)} pre-registered rules passed. The failures are reported in full below.

What a team can do with this: report a clustered standard error whenever questions share a source, use a Wilson interval when a score is near 0% or 100%, compare models with a paired test, and when the clustered error is far above the naive one, look at per-passage scores before quoting it.

Real and simulated: every score is a real model answer scored by the leaderboard harness. The "simulated evals" are random draws of passages or questions from those real results, which makes the true score known.

![Coverage of naive and clustered error bars](figures/01_coverage.png)

## Results against the pre-registered rules

Coverage means the share of {r['n_sims']:,} simulated evals in which the 95% interval contained the model's score on the full benchmark. A correct interval gives 95%. Numbers are the median over models or pairs, with the range. The Monte Carlo standard error of one model's coverage is about 0.5 points; because all models share the same draws, the median over models moves by about 0.25 points from seed to seed (measured below).

| | Claim tested | Pass rule (set before running) | Result | Verdict | What would have changed the verdict |
|---|---|---|---|---|---|
| H1 | Naive error bars are too narrow on clustered data | Median naive coverage on DROP below 90% | {med_range(h1['naive_coverage'])} | {v('H1')} | Median {100 * (0.90 - h1['naive_coverage']['median']):.0f} points higher |
| H2 | Clustered standard errors fix it | Median in 93% to 97%, no model below 90% | {med_range(h2['clustered_coverage'], 1)} | {v('H2')} | Median {100 * (h2['clustered_coverage']['median'] - 0.93):.1f} points lower. Over ten seeds the median ranges {p(min(seeds_med), 1)} to {p(max(seeds_med), 1)}, so the margin is thin |
| H3 | Clustered error on DROP is about 3 times the naive one | Median ratio at least 2 | median {h3['ratio']['median']:.2f} (range {h3['ratio']['min']:.2f} to {h3['ratio']['max']:.2f}) | {v('H3')} | A list with more strong models: the median is {st['ratio']['median']:.2f} for the {st['n']} models above 20% F1 |
| H4 | The CLT interval is right for independent questions | Median in 93% to 97%, no model below 90% (GSM8K, {r['gsm8k_questions_per_sim']} questions) | {med_range(h4['clt_coverage'], 1)}; {len(h4['models_below_90'])} models below 90% | {v('H4')} | Dropping the {len(h4['models_below_90'])} models named in the note below |
| H5 | Question scores of two (frontier) models correlate between 0.3 and 0.7 | Median correlation of neighboring DROP pairs in that range | median {h5['drop_adjacent']['median']:.2f} (range {h5['drop_adjacent']['min']:.2f} to {h5['drop_adjacent']['max']:.2f}) | {v('H5')} | GSM8K as the primary benchmark: median {h5['gsm8k_adjacent']['median']:.2f} |
| H6 | Paired analysis is valid and tighter | (a) median paired clustered coverage in 93% to 97%; (b) paired error smaller for at least 90% of pairs | (a) {med_range(h6['coverage_paired_clustered'], 1)}; (b) {p(h6['share_pairs_paired_tighter'])} of pairs | {v('H6')} | Median coverage {100 * (h6['coverage_paired_clustered']['median'] - 0.93):.1f} points lower |
| H7 | The power formula predicts what an eval can detect | Mean absolute gap between predicted and observed power at most 5 points | mean gap {100 * h7['abs_gap']['mean']:.1f} points, largest {100 * h7['abs_gap']['max']:.1f} | {v('H7')} | Mean gap {0.05 / h7['abs_gap']['mean']:.0f} times larger |

How strong is this test. H2, H6 and H7 are partly true by construction: the simulation draws passages independently, which is the assumption the clustered formula makes. They test whether the formula's large-sample approximation is good at 100 passages with real, skewed scores. They cannot test whether "passage" is the right grouping, or whether passages are independent of each other.

### Notes on each result

**H1 and H2.** A simulated DROP eval is {r['passages_per_sim']} passages drawn with replacement, with all their questions (median {r['questions_per_simulated_drop_eval']['median']:,.0f} questions). The clustered interval sits about one point under 95% for the median model (range {p(h2['clustered_coverage']['min'], 1)} to {p(h2['clustered_coverage']['max'], 1)}). That shortfall is expected from the paper's formula at 100 clusters; using a t critical value and the usual G/(G-1) factor moves the median to {p(ra['clustered_coverage_with_t_and_small_sample_factor']['100']['median'], 1)}. The misses are lopsided for the best model: the interval sat entirely above the truth in {p(ra['best_model_interval_above_truth'], 1)} of evals and below it in {p(ra['best_model_interval_below_truth'], 1)}. Seed dependence: over seeds 0 to 9 the median naive coverage ranges {p(min(ra['median_naive_coverage_by_seed']), 1)} to {p(max(ra['median_naive_coverage_by_seed']), 1)}, the median clustered coverage {p(min(seeds_med), 1)} to {p(max(seeds_med), 1)}, and the worst model's clustered coverage {p(min(seeds_min), 1)} to {p(max(seeds_min), 1)}. Seed 0 is the pre-registered record.

A clustered error bar {h3['ratio']['median']:.2f} times the naive one means a design effect of {ra['design_effect']['median']:.1f}: for the median model, a {r['questions_per_simulated_drop_eval']['median']:,.0f}-question eval carries the information of about {ra['effective_questions_median_model']:.0f} independent questions, and for the best model about {ra['effective_questions_best_model']:.0f}.

Naive coverage is worst for strong models ({med_range(ph['naive_coverage_top10'])} for the ten best), but part of that is the scoring bug described next: without the affected questions it is {med_range(ph['naive_coverage_top10_without_decimal'])} for the same ten.

**H3: my rule failed; the paper's wording did not.** The paper says clustered errors "can be over 3X larger" and shows 3.05 for one model on DROP. My best model reaches {h3['ratio']['max']:.2f}, which is close to that. My pre-registered rule asked for a median of at least 2 across models, and the median is {h3['ratio']['median']:.2f}, so the rule fails and I report it as a failure. The useful part is why. The ratio is not a property of the benchmark alone. It rises with the model's score (correlation {ph['ratio_vs_score_correlation']:.2f} across models): {ph['ratio_models_f1_below_10pct']['median']:.2f} for the {ph['ratio_models_f1_below_10pct']['n']} models under 10% F1 and {ph['ratio_models_f1_above_40pct']['median']:.2f} for the {ph['ratio_models_f1_above_40pct']['n']} above 40%. My list is weighted toward weak models: {ra['models_f1_below_10pct']} of {dt['models']} score under 10%, and the median model scores exactly zero on {p(ra['models_scoring_exactly_zero_share_of_questions_median'])} of questions.

Then the post-hoc part (not pre-registered). This data has a known scoring bug: generation stopped at the first period, so an answer of "74.2" came out as "74" and scored zero. I checked the raw answers of the {len(raw)} strongest models whose files keep them (`src/check_scoring_bug.py`). On the {ph['decimal_questions']:,} questions whose reference answer has a decimal number, between {p(min(cut))} and {p(max(cut))} of answers are exactly the digits before the decimal point, and at most {p(max(per), 1)} of all answers contain a period at all. Almost all of these cut answers scored zero (at least {p(min(cutzero))}). As a placebo, answers equal to that integer plus or minus 1, which truncation cannot produce, make up {p(min(near))} to {p(max(near))}. An integer answer could in principle be the model's own rounding; the placebo rate says that is rare. The ten best models average {p(ph['top10_f1_on_decimal_questions'])} F1 on those questions against {p(ph['top10_f1_on_other_questions'])} on the rest, with {p(ph['top10_share_of_exact_zero_scores_decimal'])} exact zeros against {p(ph['top10_share_of_exact_zero_scores_other'])}.

Those questions sit together: {ph['decimal_heavy_passages']} passages in which more than half the questions have a decimal answer hold {p(ph['share_of_decimal_questions_in_heavy_passages'])} of them, and these passages are large ({ph['questions_per_heavy_passage']:.0f} questions each against {ph['questions_per_other_passage']:.0f}). When a scorer marks most of a passage's questions wrong, the formula sees questions that fail together, which is what clustering means. How much of the ratio this explains depends on the comparison, because removing questions also makes large passages smaller, and large passages raise the ratio on their own. For the ten best models (median ratio):

| Comparison | Ratio |
|---|---|
| All questions | {ph['top10_ratio_all_questions']['median']:.2f} |
| Decimal questions removed | {ph['top10_ratio_without_decimal']['median']:.2f} |
| Same number of questions removed from the same passages, at random | {ph['top10_ratio_same_count_removed_at_random_within_each_passage']['median']:.2f} |
| The {ph['decimal_heavy_passages']} decimal-heavy passages removed | {ph['top10_ratio_without_heavy_passages']['median']:.2f} |
| {ph['decimal_heavy_passages']} other passages of matched size removed | {ph['top10_ratio_without_size_matched_passages']['median']:.2f} |

Both matched controls point the same way: removing the affected content lowers the ratio more than removing the same amount of content of the same shape chosen without regard to the bug ({ph['top10_ratio_without_decimal']['median']:.2f} against {ph['top10_ratio_same_count_removed_at_random_within_each_passage']['median']:.2f}, and {ph['top10_ratio_without_heavy_passages']['median']:.2f} against {ph['top10_ratio_without_size_matched_passages']['median']:.2f}). The within-passage control picks questions at random, so it also removes some decimal questions, which makes it conservative. I do not put a single percentage on the bug's share. Two limits: the decimal flag is a partial proxy (number handling may hurt other questions too), and some decimal questions are hard arithmetic that these models might miss with a correct scorer. For weak models the ratio does not fall without these questions ({ph['ratio_models_changed_without_decimal']['weak_f1_below_10pct']['median']:.2f}), and the correlation between ratio and score drops from {ph['ratio_vs_score_correlation']:.2f} to {ph['ratio_without_decimal_vs_score_correlation']:.2f}. I cannot say what the paper's 3.05 is made of, because its per-question data is not public.

![Ratio of clustered to naive standard error](figures/02_se_ratio.png)

**H4 fails on the second half of the rule, as I expected.** The paper states the CLT for evals with "a large number of questions" and makes no claim about scores near zero, so this is a limit of the recommendation, not an error in the paper. The median is {p(h4['clt_coverage']['median'], 1)}, but for {len(h4['models_below_90'])} of the {n_low} models that score under 1.5% ({', '.join(m.split('/')[-1] for m in h4['models_below_90'])}) the CLT interval covers in {p(h4['clt_coverage']['min'])} to {p(low_cov_max)} of evals. Near zero, coverage jumps with the exact accuracy, so a model at 1.0% can pass while one at 1.1% fails. With {r['gsm8k_questions_per_sim']} questions and 1% accuracy an eval sees about {0.01 * r['gsm8k_questions_per_sim']:.0f} correct answers; for gpt2, {p(ra['gsm8k_share_of_evals_with_zero_correct']['gpt2'])} of evals have none, which gives a standard error of zero. The Wilson interval stays between {p(g['300']['wilson']['min'], 1)} and {p(g['300']['wilson']['max'], 1)} for all models. With 100 questions the CLT interval drops below 90% for {len(g['100']['clt_models_below_90'])} models (worst {p(g['100']['clt']['min'])}); with all {dt['gsm8k_questions']:,} questions, for none. The same weakness should apply to scores near 100%, which matters for saturated benchmarks; no model here is in that range, so that part is untested.

![CLT and Wilson coverage on GSM8K](figures/03_gsm8k_clt.png)

**H5 passes on DROP.** Anthropic's summary gives the 0.3 to 0.7 range for frontier models. Neighboring DROP pairs here correlate at a median of {h5['drop_adjacent']['median']:.2f}, with {p(h5['drop_adjacent_share_in_range'])} of pairs in range ({ph['h5_drop_adjacent_correlation_without_decimal']['median']:.2f} without the decimal questions, which the bug marks wrong for nearly every model). On GSM8K the median is {h5['gsm8k_adjacent']['median']:.2f} and {p(h5['gsm8k_adjacent_share_in_range'])} of pairs are in range, which may reflect how weak many of these models are. Sharing a base model raises the correlation: {rm['gsm8k_adjacent']['same_family']['median']:.2f} against {rm['gsm8k_adjacent']['different_family']['median']:.2f} on GSM8K, {rm['drop_adjacent']['same_family']['median']:.2f} against {rm['drop_adjacent']['different_family']['median']:.2f} on DROP.

**H6.** The paired clustered interval for the difference between two models covers the true difference in {p(h6['coverage_paired_clustered']['median'], 1)} of evals. Pairing without clustering is not enough on DROP: coverage {med_range(h6['coverage_paired_naive'])}. Treating the two scores as independent (the unpaired test) gives an interval so wide that it covers in {p(h6['coverage_unpaired_clustered']['median'], 2)} of evals, so it rarely flags a real gap (median power {p(med_unpaired_power, 1)}). A significant result with the wrong sign happened in at most {p(ra['drop_pairs_wrong_sign_and_significant_max'], 1)} of evals for any pair. On GSM8K the paired interval covers in {p(ra['gsm8k_pairs']['coverage_paired']['median'], 1)} and pairing helps less (average power {p(ra['gsm8k_pairs']['mean_power_paired'])} against {p(ra['gsm8k_pairs']['mean_power_unpaired'])}), because correlations are lower.

**H7.** The normal-approximation power formula, fed with the paired clustered variance, predicts the observed rejection rate within {100 * h7['abs_gap']['mean']:.1f} points on average. This is circular by design: the variance comes from the same full dataset the simulations draw from, so it tests the normal approximation and not the harder problem of guessing the variance before running an eval. Over {h7['n_pairs']} neighboring pairs the paired test rejected in {p(h7['mean_power_paired'])} of evals on average and the unpaired test in {p(h7['mean_power_unpaired'])}. With {r['passages_per_sim']} passages (about {r['questions_per_simulated_drop_eval']['median']:,.0f} questions), {h7['pairs_detected_80pct_paired']} of {h7['n_pairs']} neighboring pairs are detected at least 80% of the time with the paired test, and {h7['pairs_detected_80pct_unpaired']} with the unpaired one.

![Power of paired and unpaired comparisons](figures/04_paired_power.png)

## Checks

| Check | What I did | Result |
|---|---|---|
| Scoring bug | Removed the {sb['questions_removed']:,} questions whose reference answer has a digit followed by a period | Naive coverage {p(sb['without_decimal_answers']['naive']['median'])}, clustered {p(sb['without_decimal_answers']['clustered']['median'], 1)}. H1 and H2 hold. H3 still fails (median ratio {sb['without_decimal_answers']['ratio']['median']:.2f}, max {sb['without_decimal_answers']['ratio']['max']:.2f}); the ratio falls only for strong models |
| Other metric | Exact match instead of F1 | H2 fails on this metric: median clustered coverage {p(sb['exact_match']['clustered']['median'], 1)}, worst model {p(sb['exact_match']['clustered']['min'])}. {ra['exact_match_models_below_1pct']} of {dt['models']} models have under 1% exact match; for the others the median is {p(ra['exact_match_clustered_coverage_models_em_above_1pct']['median'], 1)} (worst {p(ra['exact_match_clustered_coverage_models_em_above_1pct']['min'], 1)}). Same near-zero problem as H4 |
| Stronger models only | The {st['n']} models above 20% F1 | Naive coverage {p(st['naive_coverage']['median'])}, clustered {p(st['clustered_coverage']['median'], 1)}, ratio {st['ratio']['median']:.2f}; without decimal questions naive {p(st['naive_coverage_without_decimal']['median'])}, ratio {st['ratio_without_decimal']['median']:.2f} |
| Unequal passages | Capped every passage at 10 questions | Naive {p(c['cluster_sizes']['capped_at_10']['naive']['median'])}, clustered {p(c['cluster_sizes']['capped_at_10']['clustered']['median'], 1)}, ratio {c['cluster_sizes']['capped_at_10']['ratio']['median']:.2f}. Large passages drive much of the effect |
| Eval size | Clustered coverage for the smallest, middle and largest third of simulated evals | {p(c['cluster_sizes']['clustered_coverage_by_eval_size_tercile']['small'], 1)}, {p(c['cluster_sizes']['clustered_coverage_by_eval_size_tercile']['middle'], 1)}, {p(c['cluster_sizes']['clustered_coverage_by_eval_size_tercile']['large'], 1)} |
| Number of passages | 30, 100 and 300 passages | Clustered coverage {p(np_['30']['clustered']['median'], 1)}, {p(np_['100']['clustered']['median'], 1)}, {p(np_['300']['clustered']['median'], 1)}. At 30 passages {np_['30']['models_below_90']} models fall below 90%. With a t critical value and the G/(G-1) factor: {p(ra['clustered_coverage_with_t_and_small_sample_factor']['30']['median'], 1)} at 30 passages |
| Sampling without replacement | 100 of {dt['drop_passages']} passages, each at most once | Clustered coverage {p(c['without_replacement']['clustered']['median'], 1)}: slightly too wide, because the draw uses {p(c['without_replacement']['share_of_passages_drawn'])} of a finite set |
| GSM8K sample size | 100, 300 and all questions | CLT median {p(g['100']['clt']['median'], 1)}, {p(g['300']['clt']['median'], 1)}, {p(g['1319']['clt']['median'], 1)}; worst model {p(g['100']['clt']['min'])}, {p(g['300']['clt']['min'])}, {p(g['1319']['clt']['min'])} |
| Related models | Correlation by shared base model, and over all {rm['drop_all_pairs']['all']['n']:,} pairs | All DROP pairs: median {rm['drop_all_pairs']['all']['median']:.2f}, {p(rm['drop_all_pairs']['share_in_0.3_0.7'])} in range. All GSM8K pairs: median {rm['gsm8k_all_pairs']['all']['median']:.2f}, {p(rm['gsm8k_all_pairs']['share_in_0.3_0.7'])} in range |
| Winner's curse | Score of the top model in each simulated eval minus its true score | GSM8K with 100 questions: +{100 * wc['gsm8k_100_questions']['mean_excess_of_winner']:.1f} points [{100 * wc['gsm8k_100_questions']['boot95'][0]:.1f}, {100 * wc['gsm8k_100_questions']['boot95'][1]:.1f}], and the sample winner is the true winner in {p(wc['gsm8k_100_questions']['sample_winner_is_true_winner'])} of evals. With 300 questions: +{100 * wc['gsm8k_300_questions']['mean_excess_of_winner']:.1f} points, {p(wc['gsm8k_300_questions']['sample_winner_is_true_winner'])}. On DROP the leader is {100 * wc['drop_100_passages']['gap_between_true_top_two']:.0f} points ahead and always wins, so there is no winner's curse to measure; its +{100 * wc['drop_100_passages']['mean_excess_of_winner']:.1f} point excess is the small bias of a mean over passages of unequal size |
| Truncated prompts | Share of DROP prompts cut by the harness, for the {dt['models_with_truncation_flag']} models whose files record it | Mean {p(dt['truncated_prompt_share_mean'], 1)}; gpt2 {p(dt['truncated_prompt_share_max'])}. gpt2's DROP score is mostly a score on cut prompts |

## Assumptions, stated

1. The model's score on the full question set is "the truth". This is true inside the simulation and an approximation outside it.
2. A simulated eval draws passages (or questions) independently and with replacement. This treats the {dt['drop_passages']} passages as a stand-in for an unlimited supply, and it assumes passages are independent of each other. Many DROP passages come from the same kind of source (game summaries, census pages), and this setup cannot detect that dependence.
3. A passage drawn twice counts as two clusters.
4. 95% intervals are mean plus or minus 1.96 standard errors with no small-sample correction, as in the paper.
5. The target is the mean over questions, so large passages weigh more. With a random number of questions per eval this estimator has a small bias, visible in the winner's curse row.
6. The only source of error studied is which questions are in the eval. Prompt wording, sampling temperature and repeated generations are outside this study.
7. Neighboring pairs are defined on the full-set ranking. They are the hard comparisons; pairs far apart are easy for any method.
8. Medians and correlations across models treat the {dt['models']} models as separate units, although 16 are built on Llama 2 and 9 on Mistral 7B.
9. Correlations are Pearson correlations, computed on F1 scores that are zero for most questions for many models.
10. The base-model labels in `data/families.json` are my own labels from the model names and cards and may contain mistakes. They are used in one check only.
11. DROP in this data has {dt['drop_rows_in_files']:,} rows. One has a question id missing from the public DROP file and is dropped, leaving {dt['drop_rows_used']:,}. The paper reports 9,622 questions and 588 passages for its DROP, so the versions differ slightly.

## Deviations from the pre-registration

- The candidate list had {n_cand} models; {n_cand - dt['models']} had no public result files and were never downloaded (`data/file_listing.json`).
- {ra['models_with_old_layout_drop_file']} of the {dt['models']} DROP files are in an older layout with no question id. I matched them to the newer files by row order and checked the question text (at most {max_bad} of {dt['drop_rows_in_files']:,} rows differ in any file, see `drop_rows_not_matching_reference` in `data/download_log.json`; these are rows whose id is missing or duplicated in the public DROP file). All {dt['models']} models were kept.
- For {ra['models_with_drop_and_gsm8k_from_different_runs']} models the DROP file and the GSM8K file come from different runs, because the latest run with GSM8K is from after DROP was removed. `data/download_log.json` lists the files used.
- The pre-registration says 2,000 simulated evals with seed 0. Each block of the analysis starts its own generator at seed 0, so blocks of the same shape reuse the same draws. Results for seeds 1 to 9 are reported next to H1 and H2.
- The "truncated" field turned out to be a token count, not a flag. I report the share of prompts with any truncation.
- Added after seeing the results, and labeled as such: the scoring-bug analysis under H3 and the check of raw answers, the ten-seed range, the stronger-models row, the t critical value, the effective number of questions, and the GSM8K paired results.
- The rules were committed to the local git history minutes before the download (commit `9e3385b`). There is no public timestamp older than the first push of this repository.

## How to run

```
pip install -r requirements.txt
python src/run_analysis.py    # writes results.json and checks/*.json (under a minute)
python src/make_figures.py
python src/build_readme.py
python -m pytest -q tests
```

The reduced score tables are in `data/`, so nothing needs to be downloaded. `python src/download.py` rebuilds them from Hugging Face (about 2.5 GB of downloads, reduced to 1 MB) and `python src/check_scoring_bug.py` repeats the raw-answer check. `analysis.ipynb` walks through the same results with the charts.

## What this cannot show

Nothing about frontier models, nothing about the paper's third recommendation (resampling answers), and nothing about variance from prompts or seeds. The DROP scores here are a poor measure of model quality because of the scoring bug; they are used as real, flawed per-question data. More in the pre-registration below.

## Glossary

- Standard error: how much a score would move if the eval were rebuilt with a fresh draw of questions.
- Naive standard error: assumes every question is independent of the others.
- Clustered standard error: allows questions about the same passage to be right or wrong together.
- Coverage: how often an interval contains the true value. A 95% interval should do so 95% of the time.
- F1: partial credit from 0 to 1 for the word overlap between the model's answer and the reference answer.
- Design effect: the squared ratio of clustered to naive standard error. Dividing the number of questions by it gives the number of independent questions the eval is worth.
- Paired difference: for each question, model A's score minus model B's score. Hard questions are hard for both models, so the difference is less noisy than either score.
- Power: the chance that a test detects a difference that is really there.
- Wilson interval: an interval for a proportion that stays inside 0 to 100% and behaves well near both ends.
- Winner's curse: the top score in a noisy ranking is biased upward, because being lucky helps a model end up on top.

## Credit

Evan Miller, "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations", arXiv 2411.00640, and Anthropic's summary "A statistical approach to model evaluations". DROP: Dua et al., 2019. GSM8K: Cobbe et al., 2021. Per-question results: Hugging Face Open LLM Leaderboard (archived). The Wilson interval is from E. B. Wilson, 1927.

"""
    prereg = open(ROOT / "prereg.md").read()
    open(ROOT / "README.md", "w").write(text + prereg.replace("# Pre-registration\n", "# Pre-registration (committed before any score was downloaded, unchanged)\n", 1))
    print("README written,", len(text.split()), "words in the results part")


if __name__ == "__main__":
    main()
