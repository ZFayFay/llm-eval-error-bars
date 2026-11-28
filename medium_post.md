# I tested Anthropic's error bars for LLM evals on 46 open models. The methods held, and a scoring bug showed up as a statistic.

*On real leaderboard data, the usual error bar contained a model's true score 81% of the time instead of 95%, the clustered one 94%, and the paper's "three times larger" turned out to depend on the model.*

![Cover](figures/cover.png)

When a lab says its model scores 64% on a benchmark and a rival scores 62%, almost nobody says how sure they are. In late 2024 Evan Miller at Anthropic published a paper, "Adding Error Bars to Evals", that tells people how to do it properly. I took its recommendations and tested them on real per-question results for 46 open models from the old Hugging Face leaderboard. I wrote seven of the paper's claims down as pass or fail rules before downloading any score. Five passed. The simple error bar most people would compute was too narrow, the paper's fix worked, and comparing two models question by question beat everything else. One headline number, that the corrected error bar is about three times wider, did not hold as a single number, and chasing the reason led me to a scoring bug.

## What the paper says

The key idea is that a benchmark is a sample. The questions in it are a draw from all the questions someone could have written, and a different draw would give a different score. The standard error measures how much the score would move, and a 95% interval is the score plus or minus about two standard errors.

The paper makes five recommendations. I could test four with public data. Use the Central Limit Theorem, the result that says an average of many independent values behaves like a bell curve, to compute the standard error. Use clustered standard errors when questions come in groups, such as fifteen questions about one passage, because those questions tend to be right or wrong together. Compare two models on the per-question differences, not on two separate scores. And use a power analysis, a calculation of how likely a test is to detect a gap of a given size, before trusting an eval to separate two models. The fifth recommendation, asking the model the same question several times, needs access to the models, so I left it out.

## The setup

The archived Open LLM Leaderboard on Hugging Face stores every answer of every model it scored. I picked 46 well-known open models from late 2023 before looking at any score, from GPT-2 to Yi-34B, and took two benchmarks. DROP is reading comprehension: 9,535 questions about 582 passages, so about 16 questions per passage. GSM8K is 1,319 grade-school math problems with no grouping, which makes it the control.

All scores are real. What I simulated is the act of building an eval. For each model I treated its score on the full benchmark as the truth, then drew 100 passages at random, 2,000 times, and computed the error bars on each draw as if it were the whole eval. An honest 95% interval should contain the truth in 95% of those draws. The share that does is called coverage.

One warning about the data. Hugging Face removed DROP from the leaderboard in December 2023 because its scoring cut answers at the first period, which broke answers with decimal numbers. So these DROP scores are a poor ranking of models. I used them as real, messy per-question data, and that mess ended up mattering.

## What happened

The naive error bar, the one that treats every question as independent, contained the true score in 81% of simulated evals for the median model. It got worse as models got better: for Yi-34B, the best model on DROP, the 95% interval was right 51% of the time. The clustered error bar from the paper contained the truth in 94% for the median model, and no model fell below 92.9%. That is one point short of 95%, a known small-sample shortfall, and it grew when I cut evals to 30 passages (91.5%).

![Coverage](figures/01_coverage.png)

It is the same reason a geo lift test counts regions and not purchases. The eval has 100 passages' worth of independent information, not 1,600 questions' worth.

On GSM8K, where questions are independent, the plain interval did its job with 300 questions: 94.8% for the median model. It failed for three models that score 1% or less, where it covered in 86% to 87% of evals, because three correct answers out of 300 do not make a bell curve. The Wilson interval, an old formula built for proportions near zero, stayed between 94.1% and 97.4% for every model. This was one of my two failed claims, and I had predicted it.

## The number that did not replicate

The paper reports that on DROP its clustered standard error was 3.05 times the naive one. My rule was that the median model should show at least 2. The median was 1.49, so the claim failed. But the range ran from 1.33 to 2.98, and the ratio tracked the model's score almost perfectly, with a correlation of 0.98. Weak models sat near 1.4. Models scoring above 40% sat near 2.6.

Part of that makes sense. A model that gets almost everything wrong has little passage-level structure to share. The other part was the bug. The ten best models averaged 5% F1, a partial-credit score, on questions whose answer has a decimal number, against 56% on the rest. Those questions are packed into 41 large passages about things like census percentages. A bug that zeroes whole passages looks, to the formula, exactly like questions that fail together. When I removed those questions, the ratio for the ten best models dropped from 2.50 to 1.63. Removing the same number of questions at random only took it to 2.32.

![Ratio](figures/02_se_ratio.png)

So the clustered error bar was partly measuring a broken scorer. I find that reassuring more than damning. It gave correct coverage with the bug and without it, which is what a robust method should do. But a ratio near 3 should make you look at your passages before you quote it, and I can't tell what the paper's 3.05 is made of, because its per-question data is not public.

## Comparing two models

I sorted the models by score and paired each with its neighbor, which gave 45 close races. The paper's blog says question scores of two models correlate between 0.3 and 0.7. On DROP the median was 0.48 and the claim passed. On GSM8K it was 0.23, so the range is not universal.

Pairing paid off the most. The paired standard error was 54% of the unpaired one for the median pair, and the paired interval still covered the true gap in 94.2% of evals. Checking whether two separate error bars overlap, which is what most people do with a leaderboard, covered in 100% of evals, meaning it almost never calls a difference. Averaged over the 45 races, the paired test detected the gap 26% of the time and the two-error-bar approach 8%.

![Paired](figures/04_paired_power.png)

The power formula predicted those detection rates within 1.2 points on average. It also delivered the sobering part: with about 1,600 questions, only 5 of the 45 neighboring pairs could be told apart reliably.

## What this can't show

These are 2023 open models, many of them weak, and the paper's numbers come from Anthropic's own models. I covered one source of error, the draw of questions, and nothing about prompts or sampling temperature. Drawing from a fixed set of 582 passages stands in for writing new ones, which is an assumption.

## What I take from it

The paper's methods are sound and cheap, and I would use them as written, with two additions: a Wilson interval when a score is near 0% or 100%, and a look at the per-passage scores whenever the clustered error is much larger than the naive one. My opinion is that a leaderboard gap between neighbors should be read as a tie until someone shows a paired test.

If you have per-question results for two models, subtract them question by question, take the mean and the clustered standard error of the differences, and see whether the gap survives. The code does it in a few lines.

*Code, data and every number in this post: github.com/ZFayFay/llm-eval-error-bars. Credit: Evan Miller, "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations" (arXiv 2411.00640) and Anthropic's summary "A statistical approach to model evaluations". DROP by Dua et al. (2019), GSM8K by Cobbe et al. (2021), per-question results from the Hugging Face Open LLM Leaderboard.*
