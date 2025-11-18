# tools/fetch_arxiv_sample.py
from datasets import load_dataset
import json, os
# load a small slice of arXiv abstracts
ds = load_dataset("gfissore/arxiv-abstracts-2021", split="train[:200]")
os.makedirs("eval/tests_arxiv", exist_ok=True)
for i, ex in enumerate(ds.select(range(6))):
    text = ex.get("abstract") or ex.get("summary") or ""
    out = {"id": f"arxiv{i+1}", "text": text}
    with open(f"eval/tests_arxiv/arxiv_test_{i+1}.json", "w") as f:
        json.dump(out, f, indent=2)
print("Wrote 6 arXiv testcases to eval/tests_arxiv/")
