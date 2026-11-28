# Do Anthropic's error bars for LLM evals hold on real leaderboard data?

## The question

Anthropic's paper "Adding Error Bars to Evals" (Evan Miller, 2024) tells people who report LLM benchmark scores to add a standard error, to use clustered standard errors when questions share a passage, and to compare two models on paired question-level differences. I tested these recommendations on real per-question results for 46 open models from the archived Hugging Face Open LLM Leaderboard, on DROP (reading comprehension, 9,535 questions on 582 passages) and GSM8K (math, 1,319 questions).

## The answer in three lines

1. The methods work. On DROP the naive 95% error bar contained the model's true score in 81% of simulated evals (median model) and in only 51% for the best model. The clustered error bar contained it in 94%.
2. The size of the clustering effect did not replicate as a single number. The paper reports a clustered error 3.05 times the naive one on DROP. Here the ratio runs from 1.33 to 2.98 depending on the model (median 1.49), and a known scoring bug in this data accounts for a large part of the high values.
3. Paired comparison is the recommendation with the largest payoff. Over 45 pairs of neighboring models, the paired test had 26% average power against 8% for two separate error bars, with correct coverage.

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

Coverage means: the share of 2,000 simulated evals in which the 95% interval contained the model's score on the full benchmark. A correct interval gives 95%. The Monte Carlo standard error of one coverage number is about 0.5 points. Numbers are the median over models or pairs, with the range.

| | Claim from the paper | Pass rule (set before running) | Result | Verdict | What would have changed the verdict |
|---|---|---|---|---|---|
| H1 | Naive error bars are too narrow on clustered data | Median naive coverage on DROP below 90% | 81% (range 51% to 86%) | PASS | Median 9 points higher |
| H2 | Clustered standard errors fix it | Median in 93% to 97%, no model below 90% | 94.0% (range 92.9% to 95.2%) | PASS | Median 0.9 points lower |
| H3 | Clustered error on DROP is about 3 times the naive one | Median ratio at least 2 | median 1.49 (range 1.33 to 2.98); 0% of models at 3 or more | FAIL | A model list with more strong models: the ratio is 2.57 for models scoring above 40% |
| H4 | The CLT interval is right for independent questions | Median in 93% to 97%, no model below 90% (GSM8K, 300 questions) | 94.8% (range 86.0% to 95.9%); 3 models below 90% | FAIL | Dropping the 3 models that score 1% or less on GSM8K |
| H5 | Question scores of two models correlate between 0.3 and 0.7 | Median correlation of neighboring DROP pairs in that range | median 0.48 (range 0.21 to 0.79) | PASS | Using GSM8K as the primary benchmark: median 0.23 |
| H6 | Paired analysis is valid and tighter | (a) median paired clustered coverage in 93% to 97%; (b) paired error smaller for at least 90% of pairs | (a) 94.2% (range 93.2% to 95.5%); (b) 100% of pairs | PASS | Median coverage 1.2 points lower |
| H7 | The power formula predicts what an eval can detect | Mean absolute gap between predicted and observed power at most 5 points | mean gap 1.2 points, largest 5.4 | PASS | Mean gap 4 times larger |

![Coverage of naive and clustered error bars](figures/01_coverage.png)

### Notes on each result

**H1 and H2.** A simulated DROP eval is 100 passages drawn with replacement, with all their questions (median 1630 questions). Naive coverage falls as the model gets better: 58% (range 51% to 68%) for the ten best models. Clustered coverage sits about one point under 95% for every model, which is the expected small-sample shortfall of the paper's formula at 100 clusters (see the passage-count check below). It passes the rule but it is not exactly 95%.

**H3 fails, and the reason is the most useful finding here.** The ratio of clustered to naive standard error is not a property of the benchmark alone. It rises with the model's score (correlation 0.98 across models): 1.43 for the 26 models that score under 10%, and 2.57 for the 8 that score above 40%. The best model reaches 2.98, close to the paper's 3.05. My model list is weighted toward weak models, so the median fails my rule. I set the rule before seeing scores and I report it as a failure.

Then the post-hoc part (not pre-registered). This data has a known scoring bug that cuts answers at the first period, so answers with a decimal number score zero. The ten best models average 5% F1 on the 1,565 questions with a decimal answer and 56% on the rest. Those questions sit together: 41 passages hold 59% of them, and these passages are large (35 questions each against 15). A bug that zeroes whole passages looks exactly like clustering. Without the decimal questions, the ratio for the ten best models drops from 2.49 to 1.63. Removing the same number of questions at random only moves it to 2.31. So on this data the bug accounts for about 58% of the excess over 1 for these models. The clustered standard error still did its job: it gave correct coverage with the bug in place (94.0%) and without those questions (94.3%). I cannot say what the paper's 3.05 is made of, because its per-question data is not public.

![Ratio of clustered to naive standard error](figures/02_se_ratio.png)

**H4 fails on the second half of the rule, as I expected.** The median is 94.8%, but for 3 models that score 1% or less (dolly-v2-12b, dolly-v2-7b, gpt2) the CLT interval covers in 86% to 87% of evals. With 300 questions and 1% accuracy, an eval sees about 3 correct answers, and a symmetric interval around that is wrong. The Wilson interval, which costs nothing extra, stays between 94.0% and 97.4% for all models. With 100 questions the CLT interval drops below 90% for 8 models (worst 50%); with all 1,319 questions, for none. The same weakness applies to scores near 100%, which matters for saturated benchmarks; no model here is in that range, so that part is untested.

![CLT and Wilson coverage on GSM8K](figures/03_gsm8k_clt.png)

**H5 passes on DROP and would have failed on GSM8K.** Neighboring DROP pairs correlate at a median of 0.48, with 89% of pairs inside 0.3 to 0.7. On GSM8K the median is 0.23 and only 31% of pairs are in range. The blog's range is for frontier models; these are 2023 open models, many of them weak, and weak models agree less. Sharing a base model raises the correlation: 0.44 against 0.18 on GSM8K, 0.52 against 0.47 on DROP. Part of the DROP correlation is also the scoring bug, which zeroes the same questions for every model.

**H6.** The paired clustered interval for the difference between two models covers the true difference in 94.2% of evals. The paired standard error is 54% of the unpaired one (median). Two details matter. Pairing without clustering is not enough on DROP: coverage 91% (range 81% to 96%). And the usual habit of checking whether two error bars overlap is far too cautious: the unpaired interval covers in 100.0% of evals, which means it almost never calls a difference.

**H7.** The normal-approximation power formula, fed with the paired clustered variance, predicts the observed rejection rate within 1.2 points on average. The caveat is circular by design: the variance comes from the same full dataset the simulations draw from, so this tests the normal approximation, not the harder problem of guessing the variance before running an eval. In practice the result is sobering: with 100 passages (about 1,630 questions), only 5 of 45 neighboring pairs are detected at least 80% of the time with the paired test, and 0 with separate error bars.

![Power of paired and unpaired comparisons](figures/04_paired_power.png)

## Checks

| Check | What I did | Result |
|---|---|---|
| Scoring bug | Removed the 1,565 questions whose reference answer has a decimal number | Naive coverage 81%, clustered 94.3%, ratio 1.52 (max 1.77). H1 and H2 hold, H3 fails by more |
| Other metric | Exact match instead of F1 | Naive 82%, clustered 92.5% at the median, but clustered coverage falls to 64% for a model with almost no exact matches. Same near-zero problem as H4 |
| Unequal passages | Capped every passage at 10 questions | Naive 87%, clustered 94.4%, ratio 1.24. Large passages drive much of the effect |
| Eval size | Clustered coverage for the smallest, middle and largest third of simulated evals | 93.3%, 94.5%, 94.3% |
| Number of passages | 30, 100 and 300 passages | Clustered coverage 91.5%, 94.0%, 94.5%. At 30 passages 8 models fall below 90%. The G/(G-1) factor adds 0.5 points at 30 passages, not enough |
| Sampling without replacement | 100 of 582 passages, each at most once | Clustered coverage 96.0%: slightly too wide, because the draw uses 17% of a finite set |
| GSM8K sample size | 100, 300 and all questions | CLT median 93.6%, 94.8%, 94.8%; worst model 50%, 86%, 92% |
| Related models | Correlation by shared base model, and over all 1,035 pairs | All DROP pairs: median 0.34, 59% in range. All GSM8K pairs: median 0.15, 10% in range |
| Winner's curse | Score of the top model in each simulated eval minus its true score | DROP: +0.2 points (the leader is 10 points ahead, so the winner never changes). GSM8K with 100 questions: +2.2 points [2.0, 2.4], and the sample winner is the true winner in 78% of evals |
| Truncated prompts | Share of DROP prompts cut by the harness, for the 14 models whose files record it | Mean 7.3%; gpt2 97%. gpt2's DROP score is therefore mostly a score on cut prompts |

## Assumptions, stated

1. The model's score on the full question set is "the truth". This is true inside the simulation and an approximation outside it.
2. A simulated eval draws passages (or questions) with replacement. This treats the 582 passages as a stand-in for an unlimited supply of passages. The without-replacement check shows what changes.
3. A passage drawn twice counts as two clusters.
4. 95% intervals are mean plus or minus 1.96 standard errors, with no small-sample correction, as in the paper.
5. The only source of error studied is which questions are in the eval. Prompt wording, sampling temperature and repeated generations are outside this study.
6. Neighboring pairs are defined on the full-set ranking. They are the hard comparisons; pairs far apart are easy for any method.
7. The base-model labels in `data/families.json` are from memory of the model cards and may contain mistakes. They are used in one check only.
8. DROP in this data has 9,536 rows. One has a question id missing from the public DROP file and is dropped, leaving 9,535. The paper reports 9,622 questions and 588 passages for its DROP, so the two versions differ slightly.
9. The pre-registration says 2,000 simulated evals with seed 0. Each block of the analysis starts its own generator at seed 0, so blocks with the same shape reuse the same draws.

## Deviations from the pre-registration

- The older result files have no question id. I matched them to the newer files by row order and checked the question text (all but 2 of 9,536 rows match exactly; the 2 are rows whose id is missing or duplicated in the public DROP file). All 46 models were kept.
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
