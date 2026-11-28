# Do Anthropic's error bars for LLM evals hold on real leaderboard data?

## The question

Anthropic's paper "Adding Error Bars to Evals" (Evan Miller, 2024) tells people who report LLM benchmark scores to add a standard error, to use clustered standard errors when several questions share a passage, and to compare two models on paired question-level differences. I tested these recommendations on real per-question results for 46 open models from the archived Hugging Face Open LLM Leaderboard, on DROP (reading comprehension, 9,535 questions on 582 passages) and GSM8K (math, 1,319 questions).

## The answer in three lines

1. Most of the advice held. The naive 95% error bar, which treats every question as independent, contained the model's full-benchmark score in 81% of simulated evals on DROP (median model). The clustered error bar, which lets questions about the same passage be right or wrong together, contained it in 94%. Both fall short for scores near zero: the plain interval on GSM8K (86% to 87% for 3 models) and the clustered one on DROP exact match (worst model 64%).
2. How much wider the clustered error bar is depends on the model. The paper reports 3.05 times on DROP for its model. Here the ratio runs from 1.33 to 2.98 (median 1.49), it rises with the model's score, and a known scoring bug in this data inflates it for the strong models.
3. Comparing two models question by question roughly halved the error (median 54% of the unpaired one), while the interval for the gap stayed within a point of 95%.

5 of 7 pre-registered rules passed. The failures are reported in full below.

What a team can do with this: report a clustered standard error whenever questions share a source, use a Wilson interval when a score is near 0% or 100%, compare models with a paired test, and when the clustered error is far above the naive one, look at per-passage scores before quoting it.

Real and simulated: every score is a real model answer scored by the leaderboard harness. The "simulated evals" are random draws of passages or questions from those real results, which makes the true score known.

![Coverage of naive and clustered error bars](figures/01_coverage.png)

## Results against the pre-registered rules

Coverage means the share of 2,000 simulated evals in which the 95% interval contained the model's score on the full benchmark. A correct interval gives 95%. Numbers are the median over models or pairs, with the range. The Monte Carlo standard error of one model's coverage is about 0.5 points; because all models share the same draws, the median over models moves by about 0.25 points from seed to seed (measured below).

| | Claim tested | Pass rule (set before running) | Result | Verdict | What would have changed the verdict |
|---|---|---|---|---|---|
| H1 | Naive error bars are too narrow on clustered data | Median naive coverage on DROP below 90% | 81% (range 51% to 86%) | PASS | Median 9 points higher |
| H2 | Clustered standard errors fix it | Median in 93% to 97%, no model below 90% | 94.0% (range 92.9% to 95.2%) | PASS | Median 0.9 points lower. Over ten seeds the median ranges 93.5% to 94.2%, so the margin is thin |
| H3 | Clustered error on DROP is about 3 times the naive one | Median ratio at least 2 | median 1.49 (range 1.33 to 2.98) | FAIL | A list with more strong models: the median is 2.28 for the 16 models above 20% F1 |
| H4 | The CLT interval is right for independent questions | Median in 93% to 97%, no model below 90% (GSM8K, 300 questions) | 94.8% (range 86.0% to 95.9%); 3 models below 90% | FAIL | Dropping the 3 models named in the note below |
| H5 | Question scores of two (frontier) models correlate between 0.3 and 0.7 | Median correlation of neighboring DROP pairs in that range | median 0.48 (range 0.21 to 0.79) | PASS | GSM8K as the primary benchmark: median 0.23 |
| H6 | Paired analysis is valid and tighter | (a) median paired clustered coverage in 93% to 97%; (b) paired error smaller for at least 90% of pairs | (a) 94.3% (range 93.2% to 95.6%); (b) 100% of pairs | PASS | Median coverage 1.2 points lower |
| H7 | The power formula predicts what an eval can detect | Mean absolute gap between predicted and observed power at most 5 points | mean gap 1.2 points, largest 5.4 | PASS | Mean gap 4 times larger |

How strong is this test. H2, H6 and H7 are partly true by construction: the simulation draws passages independently, which is the assumption the clustered formula makes. They test whether the formula's large-sample approximation is good at 100 passages with real, skewed scores. They cannot test whether "passage" is the right grouping, or whether passages are independent of each other.

### Notes on each result

**H1 and H2.** A simulated DROP eval is 100 passages drawn with replacement, with all their questions (median 1,630 questions). The clustered interval sits about one point under 95% for the median model (range 92.9% to 95.2%). That shortfall is expected from the paper's formula at 100 clusters; using a t critical value and the usual G/(G-1) factor moves the median to 94.4%. The misses are lopsided for the best model: the interval sat entirely above the truth in 4.6% of evals and below it in 2.0%. Seed dependence: over seeds 0 to 9 the median naive coverage ranges 79.9% to 81.6%, the median clustered coverage 93.5% to 94.2%, and the worst model's clustered coverage 91.7% to 93.3%. Seed 0 is the pre-registered record.

A clustered error bar 1.49 times the naive one means a design effect of 2.2: for the median model, a 1,630-question eval carries the information of about 730 independent questions, and for the best model about 183.

Naive coverage is worst for strong models (58% (range 51% to 68%) for the ten best), but part of that is the scoring bug described next: without the affected questions it is 76% (range 73% to 82%) for the same ten.

**H3: my rule failed; the paper's wording did not.** The paper says clustered errors "can be over 3X larger" and shows 3.05 for one model on DROP. My best model reaches 2.98, which is close to that. My pre-registered rule asked for a median of at least 2 across models, and the median is 1.49, so the rule fails and I report it as a failure. The useful part is why. The ratio is not a property of the benchmark alone. It rises with the model's score (correlation 0.98 across models): 1.43 for the 26 models under 10% F1 and 2.57 for the 8 above 40%. My list is weighted toward weak models: 26 of 46 score under 10%, and the median model scores exactly zero on 69% of questions.

Then the post-hoc part (not pre-registered). This data has a known scoring bug: generation stopped at the first period, so an answer of "74.2" came out as "74" and scored zero. I checked the raw answers of the 5 strongest models whose files keep them (`src/check_scoring_bug.py`). On the 1,540 questions whose reference answer has a decimal number, between 48% and 75% of answers are exactly the digits before the decimal point, and at most 3.1% of all answers contain a period at all. Almost all of these cut answers scored zero (at least 99%). As a placebo, answers equal to that integer plus or minus 1, which truncation cannot produce, make up 4% to 14%. An integer answer could in principle be the model's own rounding; the placebo rate says that is rare. The ten best models average 4% F1 on those questions against 55% on the rest, with 94% exact zeros against 33%.

Those questions sit together: 39 passages in which more than half the questions have a decimal answer hold 59% of them, and these passages are large (36 questions each against 15). When a scorer marks most of a passage's questions wrong, the formula sees questions that fail together, which is what clustering means. How much of the ratio this explains depends on the comparison, because removing questions also makes large passages smaller, and large passages raise the ratio on their own. For the ten best models (median ratio):

| Comparison | Ratio |
|---|---|
| All questions | 2.49 |
| Decimal questions removed | 1.63 |
| Same number of questions removed from the same passages, at random | 1.87 |
| The 39 decimal-heavy passages removed | 2.00 |
| 39 other passages of matched size removed | 2.55 |

Both matched controls point the same way: removing the affected content lowers the ratio more than removing the same amount of content of the same shape chosen without regard to the bug (1.63 against 1.87, and 2.00 against 2.55). The within-passage control picks questions at random, so it also removes some decimal questions, which makes it conservative. I do not put a single percentage on the bug's share. Two limits: the decimal flag is a partial proxy (number handling may hurt other questions too), and some decimal questions are hard arithmetic that these models might miss with a correct scorer. For weak models the ratio does not fall without these questions (1.51), and the correlation between ratio and score drops from 0.98 to 0.50. I cannot say what the paper's 3.05 is made of, because its per-question data is not public.

![Ratio of clustered to naive standard error](figures/02_se_ratio.png)

**H4 fails on the second half of the rule, as I expected.** The paper states the CLT for evals with "a large number of questions" and makes no claim about scores near zero, so this is a limit of the recommendation, not an error in the paper. The median is 94.8%, but for 3 of the 6 models that score under 1.5% (dolly-v2-12b, dolly-v2-7b, gpt2) the CLT interval covers in 86% to 87% of evals. Near zero, coverage jumps with the exact accuracy, so a model at 1.0% can pass while one at 1.1% fails. With 300 questions and 1% accuracy an eval sees about 3 correct answers; for gpt2, 13% of evals have none, which gives a standard error of zero. The Wilson interval stays between 94.1% and 97.4% for all models. With 100 questions the CLT interval drops below 90% for 8 models (worst 50%); with all 1,319 questions, for none. The same weakness should apply to scores near 100%, which matters for saturated benchmarks; no model here is in that range, so that part is untested.

![CLT and Wilson coverage on GSM8K](figures/03_gsm8k_clt.png)

**H5 passes on DROP.** Anthropic's summary gives the 0.3 to 0.7 range for frontier models. Neighboring DROP pairs here correlate at a median of 0.48, with 89% of pairs in range (0.43 without the decimal questions, which the bug marks wrong for nearly every model). On GSM8K the median is 0.23 and 31% of pairs are in range, which may reflect how weak many of these models are. Sharing a base model raises the correlation: 0.44 against 0.18 on GSM8K, 0.52 against 0.47 on DROP.

**H6.** The paired clustered interval for the difference between two models covers the true difference in 94.3% of evals. Pairing without clustering is not enough on DROP: coverage 91% (range 81% to 96%). Treating the two scores as independent (the unpaired test) gives an interval so wide that it covers in 99.95% of evals, so it rarely flags a real gap (median power 0.2%). A significant result with the wrong sign happened in at most 2.6% of evals for any pair. On GSM8K the paired interval covers in 94.9% and pairing helps less (average power 11% against 7%), because correlations are lower.

**H7.** The normal-approximation power formula, fed with the paired clustered variance, predicts the observed rejection rate within 1.2 points on average. This is circular by design: the variance comes from the same full dataset the simulations draw from, so it tests the normal approximation and not the harder problem of guessing the variance before running an eval. Over 45 neighboring pairs the paired test rejected in 26% of evals on average and the unpaired test in 8%. With 100 passages (about 1,630 questions), 5 of 45 neighboring pairs are detected at least 80% of the time with the paired test, and 0 with the unpaired one.

![Power of paired and unpaired comparisons](figures/04_paired_power.png)

## Checks

| Check | What I did | Result |
|---|---|---|
| Scoring bug | Removed the 1,540 questions whose reference answer has a digit followed by a period | Naive coverage 81%, clustered 94.3%. H1 and H2 hold. H3 still fails (median ratio 1.52, max 1.77); the ratio falls only for strong models |
| Other metric | Exact match instead of F1 | H2 fails on this metric: median clustered coverage 92.5%, worst model 64%. 23 of 46 models have under 1% exact match; for the others the median is 94.3% (worst 93.5%). Same near-zero problem as H4 |
| Stronger models only | The 16 models above 20% F1 | Naive coverage 62%, clustered 94.0%, ratio 2.28; without decimal questions naive 78%, ratio 1.60 |
| Unequal passages | Capped every passage at 10 questions | Naive 87%, clustered 94.4%, ratio 1.24. Large passages drive much of the effect |
| Eval size | Clustered coverage for the smallest, middle and largest third of simulated evals | 93.3%, 94.5%, 94.3% |
| Number of passages | 30, 100 and 300 passages | Clustered coverage 91.5%, 94.0%, 94.6%. At 30 passages 8 models fall below 90%. With a t critical value and the G/(G-1) factor: 93.1% at 30 passages |
| Sampling without replacement | 100 of 582 passages, each at most once | Clustered coverage 96.1%: slightly too wide, because the draw uses 17% of a finite set |
| GSM8K sample size | 100, 300 and all questions | CLT median 93.6%, 94.8%, 94.9%; worst model 50%, 86%, 92% |
| Related models | Correlation by shared base model, and over all 1,035 pairs | All DROP pairs: median 0.34, 59% in range. All GSM8K pairs: median 0.15, 10% in range |
| Winner's curse | Score of the top model in each simulated eval minus its true score | GSM8K with 100 questions: +2.2 points [2.0, 2.4], and the sample winner is the true winner in 78% of evals. With 300 questions: +0.5 points, 93%. On DROP the leader is 10 points ahead and always wins, so there is no winner's curse to measure; its +0.2 point excess is the small bias of a mean over passages of unequal size |
| Truncated prompts | Share of DROP prompts cut by the harness, for the 14 models whose files record it | Mean 7.3%; gpt2 97%. gpt2's DROP score is mostly a score on cut prompts |

## Assumptions, stated

1. The model's score on the full question set is "the truth". This is true inside the simulation and an approximation outside it.
2. A simulated eval draws passages (or questions) independently and with replacement. This treats the 582 passages as a stand-in for an unlimited supply, and it assumes passages are independent of each other. Many DROP passages come from the same kind of source (game summaries, census pages), and this setup cannot detect that dependence.
3. A passage drawn twice counts as two clusters.
4. 95% intervals are mean plus or minus 1.96 standard errors with no small-sample correction, as in the paper.
5. The target is the mean over questions, so large passages weigh more. With a random number of questions per eval this estimator has a small bias, visible in the winner's curse row.
6. The only source of error studied is which questions are in the eval. Prompt wording, sampling temperature and repeated generations are outside this study.
7. Neighboring pairs are defined on the full-set ranking. They are the hard comparisons; pairs far apart are easy for any method.
8. Medians and correlations across models treat the 46 models as separate units, although 16 are built on Llama 2 and 9 on Mistral 7B.
9. Correlations are Pearson correlations, computed on F1 scores that are zero for most questions for many models.
10. The base-model labels in `data/families.json` are my own labels from the model names and cards and may contain mistakes. They are used in one check only.
11. DROP in this data has 9,536 rows. One has a question id missing from the public DROP file and is dropped, leaving 9,535. The paper reports 9,622 questions and 588 passages for its DROP, so the versions differ slightly.

## Deviations from the pre-registration

- The candidate list had 52 models; 6 had no public result files and were never downloaded (`data/file_listing.json`).
- 32 of the 46 DROP files are in an older layout with no question id. I matched them to the newer files by row order and checked the question text (at most 2 of 9,536 rows differ in any file, see `drop_rows_not_matching_reference` in `data/download_log.json`; these are rows whose id is missing or duplicated in the public DROP file). All 46 models were kept.
- For 14 models the DROP file and the GSM8K file come from different runs, because the latest run with GSM8K is from after DROP was removed. `data/download_log.json` lists the files used.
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

# Pre-registration (committed before any score was downloaded, unchanged)

## What I am testing

Evan Miller (Anthropic) published "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations" (arXiv 2411.00640, November 2024), with a summary on Anthropic's site. It gives five recommendations for reporting LLM benchmark scores. I test the ones that can be tested with public per-question results, on models the paper did not use.

1. Use the Central Limit Theorem (CLT) to put a standard error on a benchmark score.
2. When questions come in related groups, such as several questions about one passage, use clustered standard errors. The paper's Table 4 reports a clustered standard error on DROP 3.05 times the naive one, and the blog says clustered errors "can be over three times as large as naive standard errors".
3. Reduce variance by resampling answers or using next-token probabilities. Not tested: it needs access to the models, and the public files hold one answer per question.
4. Compare two models on the per-question paired differences. The blog says question scores of frontier models are correlated "between 0.3 and 0.7".
5. Use power analysis to decide whether an eval can detect a given difference.

## Data

Real, public, per-question results from the archived Hugging Face Open LLM Leaderboard (`open-llm-leaderboard-old/details_*` datasets), runs from late 2023.

- Models: the fixed list in `data/models.json` (46 models). I wrote the candidate list from memory of well-known open models of that period, before seeing any score, and kept every candidate that has both a DROP and a GSM8K result file. If a model has several runs, I use the latest run that contains the file. A model is dropped only if its file does not have the expected number of rows, and I will list any such case.
- DROP (reading comprehension): 9,536 result rows, about 16 questions per passage on 582 passages. Score per question is the token F1 (0 to 1) recorded by the leaderboard harness. Passage ids come from the DROP validation set (`ucinlp/drop`), joined on the question id.
- GSM8K (grade-school math): 1,319 questions, score 0 or 1, no grouping. This is the control without clusters.

What I looked at before this commit: the list of files and their sizes for each model, the column names and first row of one DROP file (microsoft/phi-1_5), and the passage and question ids of the DROP validation set. No scores were aggregated.

Known problem with this data, stated up front: Hugging Face removed DROP from the leaderboard in December 2023 because of a scoring problem (generation stopped at the first period, which cut answers with decimal numbers, and number normalization was wrong). The scores are therefore a poor measure of model quality. This study is about the statistics of the recorded scores, not about which model is better. I add a robustness check that removes the questions most exposed to the bug.

## Setup: simulated evals with a known answer

For each model, its mean score on the full question set is treated as the truth. A simulated eval is a random draw from the full set, so I know the right answer and can count how often an interval contains it.

- DROP: draw 100 passages with replacement and keep all their questions (about 1,640 questions). This mimics how a clustered benchmark is built: the author picks passages, then writes questions about each.
- GSM8K: draw 300 questions with replacement.
- 2,000 simulated evals per model (and per model pair), numpy seed 0.

Definitions.

- Naive standard error: sample standard deviation (n - 1) of question scores divided by the square root of the number of questions.
- Clustered standard error: the paper's Equation 4, the naive variance plus the sum of cross products of centered scores within each passage, divided by n squared. No small-sample correction, as in the paper.
- 95% interval: mean plus or minus 1.96 standard errors.
- Coverage: share of simulated evals whose interval contains the truth. A correct 95% interval has coverage 95%. With 2,000 draws the Monte Carlo standard error of a coverage near 95% is about 0.5 points.
- Adjacent pairs: models sorted by full-set score; each model is paired with the next one (45 pairs per benchmark).
- Paired standard error: the paper's Equation 7 on per-question score differences, with the clustered version on DROP. Unpaired: square root of the sum of the two squared standard errors.

## Hypotheses and pass rules

Each hypothesis is the paper's claim. "Pass" means the claim held on this data.

| | Claim | Measure | Pass rule |
|---|---|---|---|
| H1 | Naive error bars are too narrow on clustered data | Coverage of the naive 95% interval on DROP, per model | Median across models below 90% |
| H2 | Clustered standard errors fix it | Coverage of the clustered 95% interval on DROP, per model | Median between 93% and 97%, and no model below 90% |
| H3 | The clustered error on DROP is about three times the naive one | Ratio of clustered to naive standard error on the full DROP set, per model | Median ratio at least 2. I also report the share of models at 3 or more and where the paper's 3.05 falls |
| H4 | The CLT interval is right when questions are independent | Coverage of the naive 95% interval on GSM8K, 300 questions | Median between 93% and 97%, and no model below 90% |
| H5 | Question scores of two models are correlated between 0.3 and 0.7 | Pearson correlation of question scores for adjacent pairs, on the full sets | Median between 0.3 and 0.7 on DROP. GSM8K reported next to it |
| H6 | Paired analysis is valid and tighter | (a) coverage of the paired clustered 95% interval for the true difference on DROP; (b) paired standard error below the unpaired one | (a) median between 93% and 97%; (b) true for at least 90% of adjacent pairs |
| H7 | The power formula predicts what an eval can detect | For each adjacent DROP pair: power predicted by the normal formula at 100 passages, against the share of simulated evals where the paired clustered test rejects at 5% | Mean absolute gap of 5 percentage points or less |

My expectations, written before running: H1, H2, H3 and H6 pass. H4 passes on the median but fails the "no model below 90%" part, because models that score near zero on GSM8K make the normal approximation poor. H5 I do not know: these are 2023 open models, many fine-tuned from the same base, which should push correlations up. H7 passes for pairs with moderate power and is off for pairs near 0% or 100%.

## Checks I will run and report, whatever they show

- DROP scoring bug: repeat H1 to H3 without the questions whose reference answer contains a digit followed by a period, and with exact match instead of F1.
- Unequal cluster sizes: passages have between 1 and 98 questions. Repeat H1 and H2 after capping each passage at 10 questions, and report coverage by sampled size.
- Number of passages: repeat H2 with 30 and with 300 passages, with and without the usual small-sample factor G / (G - 1).
- Sampling without replacement, to see how much the with-replacement choice matters.
- GSM8K sample size: repeat H4 with 100 and with 1,319 questions, and report coverage against the model's accuracy, with a Wilson interval next to the CLT one.
- Related models: split H5 by whether the two models share a base model (same family name), since shared training is a form of dependence the adjacent-pair design does not remove.
- Winner's curse: in each simulated eval of all models at once, record how much the top-ranked model's sample score exceeds its true score, and how often the sample winner is the true winner.
- Truncated prompts: report the share of rows flagged as truncated by the harness.

## What this setup cannot show

- Whether these methods hold for frontier models or for other benchmarks. The paper's own numbers come from Anthropic's models, which I cannot access.
- Anything about recommendation 3 (resampling answers).
- Variation from prompts, seeds or temperature. Every interval here covers one source of error only: which questions happened to be in the eval.
- Resampling from a fixed set of 9,536 questions is a stand-in for drawing new questions. It is the standard bootstrap assumption and it is an assumption.

## Credit

Evan Miller, "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations", arXiv 2411.00640. DROP: Dua et al., 2019. GSM8K: Cobbe et al., 2021. Per-question results: Hugging Face Open LLM Leaderboard.
