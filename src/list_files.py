"""List the DROP and GSM8K result files of each candidate model on the archived leaderboard.

Writes data/file_listing.json (model -> files with sizes) and data/models.json (models that have both files).
This is the step that fixed the model list before any score was read. Usage: python src/list_files.py
"""
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "https://huggingface.co/api/datasets/open-llm-leaderboard-old/details_{}/tree/main?recursive=true&limit=1000"


def main():
    old = json.load(open(ROOT / "data" / "file_listing.json"))      # the candidate list is the set of keys
    out = {}
    for model in old:
        try:
            tree = json.load(urllib.request.urlopen(API.format(model.replace("/", "__")), timeout=30))
        except Exception:                                            # gated or missing dataset
            out[model] = None
            continue
        pick = lambda task: [[x["path"], x["size"]] for x in tree if f"harness|{task}" in x["path"] and x["path"].endswith(".parquet")]
        out[model] = {"drop": pick("drop"), "gsm8k": pick("gsm8k")}
    models = sorted(m for m, v in out.items() if v and v["drop"] and v["gsm8k"] and max(size for _, size in v["drop"]) > 1e6)
    json.dump(out, open(ROOT / "data" / "file_listing.json", "w"), indent=1)
    json.dump(models, open(ROOT / "data" / "models.json", "w"), indent=1)
    print(len(models), "models with both files, of", len(out), "candidates")


if __name__ == "__main__":
    main()
