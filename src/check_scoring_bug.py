"""Post-hoc check: look at the raw answers of the strongest models on DROP questions whose reference answer has a decimal number.

The leaderboard harness is known to have stopped generation at the first period. If so, the model's answer to "12.5" is cut to "12".
This script downloads the raw result files again (about 50 MB each), keeps only the predictions, and counts how often that happened.
Output: checks/scoring_bug_raw_answers.json
Usage: python src/check_scoring_bug.py
"""
import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE = "https://huggingface.co/datasets/open-llm-leaderboard-old/details_{}/resolve/main/{}"
N_MODELS = 5


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    log = json.load(open(ROOT / "data" / "download_log.json"))
    scores = pd.read_parquet(ROOT / "data" / "drop_scores.parquet")
    val = pd.read_parquet(RAW / "drop_validation.parquet").drop_duplicates("query_id").set_index("query_id")
    # the strongest models whose files keep the question id and the raw prediction (newer file layout)
    new = [m for m, v in log.items() if v["layout"].startswith("new")]
    top = sorted(new, key=lambda m: -scores["f1|" + m].mean())[:N_MODELS]
    dec = scores.answer_has_decimal_point.to_numpy()
    refs = [[str(a) for a in val.answers_spans[q]["spans"]] if q in val.index else [] for q in scores.query_id]
    out = {}
    for m in top:
        tmp = RAW / "tmp.parquet"
        urllib.request.urlretrieve(BASE.format(m.replace("/", "__"), urllib.parse.quote(log[m]["drop_file"])), tmp)
        pred = [str(p[0]).strip() for p in pq.read_table(tmp, columns=["predictions"]).column(0).to_pylist()]
        os.remove(tmp)
        f1 = scores["f1|" + m].to_numpy()
        has_period = [("." in p) for p in pred]
        # "cut at the decimal point": the answer is exactly the digits before the point of a reference answer
        cut = [any(re.fullmatch(r"\$?(\d[\d,]*)\.\d+.*", a) and p.replace("$", "") == re.match(r"\$?(\d[\d,]*)\.", a).group(1) for a in r)
               for p, r in zip(pred, refs)]
        # placebo: the answer is that integer plus or minus 1, which truncation cannot produce
        near = [any(re.fullmatch(r"\$?(\d[\d,]*)\.\d+.*", a) and p.replace("$", "").replace(",", "").isdigit()
                    and abs(int(p.replace("$", "").replace(",", "")) - int(re.match(r"\$?(\d[\d,]*)\.", a).group(1).replace(",", ""))) == 1 for a in r)
                for p, r in zip(pred, refs)]
        out[m] = {"decimal_questions": int(dec.sum()), "f1_on_decimal_questions": float(f1[dec].mean()), "f1_on_other_questions": float(f1[~dec].mean()),
                  "share_of_all_answers_containing_a_period": float(sum(has_period) / len(pred)),
                  "share_of_decimal_questions_answered_with_digits_before_the_point": float(sum(c for c, d in zip(cut, dec) if d) / dec.sum()),
                  "share_of_decimal_questions_answered_with_that_integer_plus_or_minus_1": float(sum(c for c, d in zip(near, dec) if d) / dec.sum()),
                  "share_of_cut_answers_scored_zero": float(sum(f == 0 for f, c, d in zip(f1, cut, dec) if c and d) / max(1, sum(c for c, d in zip(cut, dec) if d))),
                  "share_of_decimal_questions_scored_zero": float((f1[dec] == 0).mean()),
                  "examples": [{"reference": refs[i], "answer": pred[i][:60], "f1": float(f1[i])} for i in list(pd.Series(dec)[dec].index[:400:50])]}
        print(m, {k: round(v, 3) for k, v in out[m].items() if isinstance(v, float)}, flush=True)
    json.dump(out, open(ROOT / "checks" / "scoring_bug_raw_answers.json", "w"), indent=1)


if __name__ == "__main__":
    main()
