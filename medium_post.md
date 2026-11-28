# I tested Anthropic's error bars for LLM evals on 46 open models. Most of the advice held.

*On real leaderboard data, the usual 95% error bar contained a model's full-benchmark score 81% of the time, the clustered one 94%, and how much wider the clustered one is depended on the model and on a scoring bug.*

![Cover](figures/cover.png)

When a lab says its model scores 64% on a benchmark and a rival scores 62%, almost nobody says how sure they are. In late 2024 Evan Miller at Anthropic published a paper, "Adding Error Bars to Evals", that explains how to do it properly. I took its recommendations and tested them on real per-question results for 46 open models from the old Hugging Face leaderboard. Before downloading any score I wrote seven of the paper's claims down as pass or fail rules, and five passed. The simple error bar most people compute was too narrow and the paper's fix repaired it. Comparing two models question by question roughly halved the error. The paper also shows a corrected error bar three times wider than the simple one on one benchmark. Here that ratio ran from 1.33 to 2.98 depending on the model, and part of the reason was a known scoring bug in my data.

## What the paper says

The key idea is that a benchmark is a sample. A different draw of questions would give a different score. The standard error measures how much the score would move from draw to draw, and a 95% interval is the score plus or minus about two standard errors.

The paper makes five recommendations, and I could test four with public data. The first is to compute the standard error with the Central Limit Theorem, the result that says an average of many independent values behaves like a bell curve. The second is to use clustered standard errors when questions come in groups, such as fifteen questions about one passage, because those questions tend to be right or wrong together. The third is to compare two models on their per-question differences, which I will call a paired test, and not on two separate scores. The fourth is to run a power analysis, a calculation of how likely a test is to detect a gap of a given size, before trusting an eval to separate two models. The fifth, asking the same question several times, needs access to the models.

## The setup

The archived Open LLM Leaderboard on Hugging Face stores every answer of every model it scored in late 2023. I listed well-known open models before looking at any score, from GPT-2 to Yi-34B, and kept the 46 that had files for two benchmarks. DROP is reading comprehension: 9,535 questions about 582 passages, so about 16 questions per passage. Each answer gets an F1 score, partial credit from 0 to 1 based on word overlap with the reference answer. GSM8K is 1,319 grade-school math problems with no grouping, which makes it the control.

Every score is a real model answer, and the only simulated part is which questions end up in the eval. For each model I treated its score on the full benchmark as the truth, drew 100 passages at random 2,000 times, and computed the error bars on each draw as if it were the whole eval. A correct 95% interval should contain the full-benchmark score in 95% of those draws. That share is called coverage.

The data has a known problem. Hugging Face removed DROP from the leaderboard in December 2023 because generation stopped at the first period, which cut answers with decimal numbers. These DROP scores are therefore a poor ranking of models. I used them as real per-question data with a flaw, and the flaw shows up later in the results. Many of the 46 models are also weak: 26 score under 10% on DROP.

## What happened

The naive error bar, the one that treats every question as independent, contained the true score in 81% of simulated evals for the median model, the one in the middle of the 46 on that measure. For Yi-34B, the best model on DROP, it was right 51% of the time. The clustered error bar from the paper contained the truth in 94% for the median model. That is one point short of 95%, because the formula runs a little narrow when there are few passages, and with 30 passages coverage fell to 91.5%.

![Coverage](figures/01_coverage.png)

I have run geo lift tests, and the logic is the same: the sample size is the number of regions, however many purchases each region holds. For the median model, a 1,630-question eval carried the information of about 730 independent questions. For the best model it was about 183.

On GSM8K, where questions are independent, the plain interval did its job with 300 questions: 94.8% for the median model. It failed for three models that score around 1%, where it covered in 86% to 87% of evals. With about three correct answers out of 300, a symmetric interval around the score is the wrong shape. The Wilson interval, a 1927 formula for proportions that behaves well near 0% and 100%, stayed between 94.1% and 97.4% for every model. This was one of my two failed rules, and I had predicted it. The paper only claims the method for large evals, so I read this as a limit of the method.

![GSM8K](figures/03_gsm8k_clt.png)

## The ratio depends on the model

The paper reports that on DROP its clustered standard error was 3.05 times the naive one. My rule was that the median model should show at least 2, and the median was 1.49, so my rule failed. The paper only says the ratio can exceed 3, and my best model reached 2.98. The ratio followed the model's score closely (correlation 0.98, where 1 means the two rise together exactly), from about 1.4 for models under 10% to about 2.6 for models above 40%.

Some of this is expected, since a model that gets almost everything wrong has little passage-level pattern to share. The rest pointed to the bug. I went back to the raw answers of the five strongest models that still had them. On questions whose reference answer has a decimal number, 48% to 75% of their answers were exactly the digits before the decimal point, such as "74" for "74.2", and almost all of those answers scored zero. The ten best models averaged 4% F1 on these questions against 55% on the rest. More than half of these questions sit in 39 large passages. If a scorer marks most of a passage's questions wrong, the formula sees questions that fail together, which is what clustering means.

![Ratio](figures/02_se_ratio.png)

Removing those questions took the ratio for the ten best models from 2.49 to 1.63. Removing the same number of questions picked at random from the same passages took it to 1.87, so the bug explains part of the drop and passage size explains part. I can't tell what the paper's 3.05 is made of, because its per-question data is not public. The method held up either way: clustered coverage was 94.0% with those questions and 94.3% without them.

## Comparing two models

I sorted the models by score and paired each with its neighbor, which gave 45 pairs. Anthropic's summary of the paper says question scores of frontier models correlate between 0.3 and 0.7. On DROP the median for my pairs was 0.48, inside that range. On GSM8K it was 0.23, below it, which may reflect how weak many of these models are.

Pairing gave the largest gain. The paired standard error was 54% of the unpaired one for the median pair, and the paired interval covered the true gap in 94.3% of evals against a target of 95%. Treating the two scores as independent gave an interval so wide that it rarely flagged a real gap. Averaged over the 45 pairs, the paired test detected the gap 26% of the time and the unpaired test 8%.

![Paired](figures/04_paired_power.png)

The power formula predicted those detection rates within 1.2 points on average. With about 1,600 questions, the paired test detected the gap at least 80% of the time for only 5 of the 45 pairs.

## What this can't show

These are 2023 open models, many of them weak, and the paper's numbers come from Anthropic's own models. I covered one source of error, the draw of questions, and nothing about prompts or sampling temperature. The simulation draws passages independently from a fixed set of 582, which is what the clustered formula assumes, so it tests the formula's accuracy at this sample size and leaves open whether "passage" is the right grouping.

## What I take from it

The paper's methods are sound and cheap, and I would use them as written with two additions: a Wilson interval when a score is near 0% or 100%, and a look at per-passage scores whenever the clustered error is much larger than the naive one. My opinion is that a leaderboard gap between neighbors should be read as a tie until someone shows a paired test.

If you have per-question results for two models, subtract them question by question, take the mean and the clustered standard error of the differences, and see whether the gap survives. In the repo that is one call to `paired_se`.

*Code and data behind every number in this post: [github.com/ZFayFay/llm-eval-error-bars](https://github.com/ZFayFay/llm-eval-error-bars). Credit: Evan Miller, "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations" (arXiv 2411.00640) and Anthropic's summary "A statistical approach to model evaluations". DROP by Dua et al. (2019), GSM8K by Cobbe et al. (2021), per-question results from the Hugging Face Open LLM Leaderboard.*
