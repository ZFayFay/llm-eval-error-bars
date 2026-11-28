"""Download per-question DROP and GSM8K results for the models in data/models.json and keep only ids and scores.

The raw files hold full prompts and token ids (about 50 MB per model for DROP). Each is read and deleted; a small per-model cache of ids
and scores stays in data/raw/ (not in git) so the script can resume.
Output: data/drop_scores.parquet (one row per question, f1 and em per model), data/gsm8k_scores.parquet, data/download_log.json.
Usage: python src/download.py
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
DROP_URL = "https://huggingface.co/datasets/ucinlp/drop/resolve/main/data/validation-00000-of-00001.parquet"


def fetch(model, path, keys):
    """Return question ids, one list of scores per key, and the share of truncated prompts. Two file layouts exist."""
    tmp = RAW / "tmp.parquet"
    urllib.request.urlretrieve(BASE.format(model.replace("/", "__"), urllib.parse.quote(path)), tmp)
    cols = pq.ParquetFile(tmp).schema_arrow.names
    if "metrics" in cols:
        d = pd.read_parquet(tmp, columns=["example", "metrics", "truncated"])
        scores = {k: [float(x[k]) for x in d.metrics] for k in keys}
        trunc = float(d.truncated.map(lambda t: int(t[0]) > 0).mean())      # share of prompts with any truncation
        ids = d.example.tolist()
    else:                                   # older layout: one text column per metric, no question id
        d = pd.read_parquet(tmp, columns=keys + ["truncated"] + [c for c in ["question", "example"] if c in cols][:1])
        scores = {k: [float(x) for x in d[k]] for k in keys}
        trunc = None
        ids = d.iloc[:, -1].astype(str).tolist()
    os.remove(tmp)
    return ids, scores, trunc, "new" if "metrics" in cols else "old"


def latest(files):
    """Latest run (folder names are timestamps) whose file is not empty."""
    return sorted((p for p, size in files if size > 1e6 or "gsm8k" in p), key=lambda p: p.split("/")[0])[-1]


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    models = json.load(open(ROOT / "data" / "models.json"))
    listing = json.load(open(ROOT / "data" / "file_listing.json"))
    log, drop, gsm = {}, {}, {}
    for m in models:
        cache = RAW / (m.replace("/", "__") + ".json")
        if cache.exists():
            rec = json.load(open(cache))
        else:
            pd_, pg = latest(listing[m]["drop"]), latest(listing[m]["gsm8k"])
            (di, ds, dt, dl), (gi, gs, _, gl) = fetch(m, pd_, ["f1", "em"]), fetch(m, pg, ["acc"])
            rec = {"drop_file": pd_, "gsm8k_file": pg, "drop_id": di, "f1": ds["f1"], "em": ds["em"], "drop_truncated": dt,
                   "gsm_id": gi, "acc": gs["acc"], "layout": dl + "/" + gl}
            json.dump(rec, open(cache, "w"))
        log[m] = {"drop_file": rec["drop_file"], "gsm8k_file": rec["gsm8k_file"], "drop_rows": len(rec["f1"]), "gsm8k_rows": len(rec["acc"]),
                  "drop_truncated_share": rec["drop_truncated"], "layout": rec["layout"]}
        drop[m], gsm[m] = rec, rec
        print(m, log[m]["drop_rows"], log[m]["gsm8k_rows"], flush=True)

    # Row order is the same in every file. New-layout files carry the DROP question id; old-layout files carry the question text.
    src = RAW / "drop_validation.parquet"
    if not src.exists():
        urllib.request.urlretrieve(DROP_URL, src)
    val = pd.read_parquet(src).drop_duplicates("query_id").set_index("query_id")
    ref = next(drop[m]["drop_id"] for m in models if drop[m]["layout"].startswith("new"))
    ref_text = [val.question.get(q, "").strip() for q in ref]
    gref = gsm[models[0]]["gsm_id"]

    def aligned(m):
        """Same rows in the same order as the reference file. Logs how many DROP rows differ in question id or text."""
        ids = drop[m]["drop_id"]
        if len(ids) != len(ref) or gsm[m]["gsm_id"] != gref:
            log[m]["drop_rows_not_matching_reference"] = None
            return False
        if drop[m]["layout"].startswith("new"):
            bad = sum(a != b for a, b in zip(ids, ref))
        else:
            bad = sum(a.strip() != b for a, b in zip(ids, ref_text))
        log[m]["drop_rows_not_matching_reference"] = bad
        # up to 2 text mismatches are expected: one question id is missing from the public DROP file and one is duplicated in it
        return bad <= (0 if drop[m]["layout"].startswith("new") else 2)

    keep = [m for m in models if aligned(m)]
    for m in models:
        log[m]["kept"] = m in keep

    out = pd.DataFrame({"query_id": ref})
    out["passage_id"] = val.section_id.reindex(ref).values
    out["answer_has_decimal_point"] = [bool(q in val.index and any(re.search(r"\d\.", a) for a in val.answers_spans[q]["spans"])) for q in ref]   # a digit followed by a period
    for m in keep:
        out["f1|" + m] = drop[m]["f1"]
        out["em|" + m] = drop[m]["em"]
    out.to_parquet(ROOT / "data" / "drop_scores.parquet", index=False)
    g = pd.DataFrame({"question": gref})
    for m in keep:
        g["acc|" + m] = gsm[m]["acc"]
    g.to_parquet(ROOT / "data" / "gsm8k_scores.parquet", index=False)
    json.dump(log, open(ROOT / "data" / "download_log.json", "w"), indent=1)
    print("kept", len(keep), "of", len(models), "| drop rows", len(out), "passages", out.passage_id.nunique(), "| missing passage id", int(out.passage_id.isna().sum()))


if __name__ == "__main__":
    main()
