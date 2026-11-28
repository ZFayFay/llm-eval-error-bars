# Do Anthropic's error bars for LLM evals hold on real leaderboard data?

Status: pre-registration. This file was committed before any model score was downloaded or computed. Results will be added above this section and this section will stay unchanged.

# Pre-registration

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
