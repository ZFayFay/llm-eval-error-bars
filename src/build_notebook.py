"""Write analysis.ipynb (cells only). Execute it with: jupyter nbconvert --to notebook --execute --inplace analysis.ipynb

Usage: python src/build_notebook.py
"""
from pathlib import Path

import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda t: C.append(nbf.v4.new_markdown_cell(t)); code = lambda t: C.append(nbf.v4.new_code_cell(t))
md("""# Do Anthropic's error bars for LLM evals hold on real leaderboard data?

This notebook reads the reduced per-question score tables in `data/` and the result files, and shows each result. Every number printed here comes from `results.json` or `checks/*.json`, which `src/run_analysis.py` writes.

Real: every score is a real model answer from the archived Open LLM Leaderboard. Simulated: the repeated "evals", which are random draws of passages or questions from those real results so that the true score is known.

The hypotheses and pass rules were committed before any score was downloaded (see the README).""")
code("""import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, display

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "results.json").exists())   # the repository folder
sys.path.insert(0, str(ROOT / "src"))
import errorbars as eb

# This notebook only reads. To rebuild the numbers: python src/run_analysis.py && python src/make_figures.py
res = json.load(open(ROOT / "results.json"))
H, checks = res["hypotheses"], res["checks"]""")
md("## 1. The data")
code("""drop = pd.read_parquet(ROOT / "data" / "drop_scores.parquet")
gsm = pd.read_parquet(ROOT / "data" / "gsm8k_scores.parquet")
print(res["data"])
drop.iloc[:5, :6]""")
md("One row per question. `passage_id` is the cluster: all questions about the same passage share it. The table below is one row per model, sorted by DROP score.")
code("""pm = pd.DataFrame(res["per_model"]).T.sort_values("drop_f1", ascending=False)
num = [c for c in pm.columns if c != "family"]
pm[num] = pm[num].astype(float).round(3)
pm""")
md("""## 2. The two standard errors, by hand, for one model

The naive standard error treats the 9,535 questions as independent. The clustered one (the paper's Equation 4) adds the cross products of centered scores inside each passage.""")
code("""best = pm.index[0]
d = drop[drop.passage_id.notna()]
s, c = d["f1|" + best].to_numpy(), d.passage_id.to_numpy()
print(best)
print("mean F1          ", round(s.mean(), 4))
print("naive SE         ", round(eb.naive_se(s), 4))
print("clustered SE     ", round(eb.clustered_se(s, c), 4))
print("ratio            ", round(eb.clustered_se(s, c) / eb.naive_se(s), 2))""")
md("## 3. H1 and H2: does the 95% interval contain the true score 95% of the time?")
code("""for k in ["H1", "H2"]:
    print(k, "PASS" if H[k]["pass"] else "FAIL", "|", H[k]["rule"])
    print(json.dumps({a: b for a, b in H[k].items() if a not in ("pass", "rule")}, indent=1))
display(Image(filename=str(ROOT / "figures" / "01_coverage.png"), width=760))""")
md("## 4. H3: how much wider is the clustered error bar?")
code("""print("H3", "PASS" if H["H3"]["pass"] else "FAIL", "|", H["H3"]["rule"])
print(json.dumps(H["H3"], indent=1))
print(json.dumps(res["post_hoc"], indent=1))
raw = json.load(open(ROOT / "checks" / "scoring_bug_raw_answers.json"))
display(pd.DataFrame({m: {k: v for k, v in x.items() if k != "examples"} for m, x in raw.items()}).T.round(3))
display(Image(filename=str(ROOT / "figures" / "02_se_ratio.png"), width=760))""")
md("The post-hoc block above (not pre-registered) shows the scoring bug. The table is from the raw answers of the strongest models: on questions whose reference answer has a decimal number, most answers are exactly the digits before the decimal point, and almost no answer contains a period. Those questions sit in a few large passages, and removing them lowers the ratio more than removing the same number of questions picked at random from the same passages.")
code("""pd.DataFrame(list(raw.values())[0]["examples"])""")
md("## 5. H4: the CLT interval on independent questions (GSM8K)")
code("""print("H4", "PASS" if H["H4"]["pass"] else "FAIL", "|", H["H4"]["rule"])
print(json.dumps(H["H4"], indent=1))
print(json.dumps(checks["gsm8k_sample_size"], indent=1)[:1500])
display(Image(filename=str(ROOT / "figures" / "03_gsm8k_clt.png"), width=760))""")
md("## 6. H5, H6, H7: comparing two models")
code("""for k in ["H5", "H6", "H7"]:
    print(k, "PASS" if H[k]["pass"] else "FAIL", "|", H[k]["rule"])
    print(json.dumps({a: b for a, b in H[k].items() if a not in ("pass", "rule")}, indent=1))
pairs = pd.DataFrame(json.load(open(ROOT / "checks" / "pairs_drop.json")))
display(pairs.sort_values("true_difference", ascending=False).round(3).head(12))
display(Image(filename=str(ROOT / "figures" / "04_paired_power.png"), width=760))""")
md("## 7. Checks")
code("""for k in ["scoring_bug", "cluster_sizes", "number_of_passages", "without_replacement", "related_models", "winners_curse"]:
    print("==", k)
    print(json.dumps(checks[k], indent=1))
print("== additions made in review (not pre-registered)")
print(json.dumps(res["review_additions"], indent=1))""")
md("""## 8. What this cannot show

- Nothing about frontier models: these are open models from 2023, and the paper's own numbers come from models I cannot access.
- Nothing about resampling answers (the paper's third recommendation).
- Only one source of error is covered: which questions are in the eval.
- The DROP scores carry a known scoring bug. They are real, messy per-question data, not a fair ranking of models.""")
nb["cells"] = C
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, str(Path(__file__).resolve().parents[1] / "analysis.ipynb"))
