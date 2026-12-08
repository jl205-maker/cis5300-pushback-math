"""Download the non-math benchmarks and convert them to one JSONL row format.

Usage: python scripts/build_benchmarks.py
Writes data/benchmarks/<name>.jsonl (gitignored). Every row is a multiple-choice question:

  {"id", "dataset", "split", "tier", "source", "problem", "options": [{"letter", "text"}],
   "answer": <gold letter>, "answer_type": "multiple_choice", "unit": null, "expert"}

`problem` is the full text shown to the model: any context, the question, then the
lettered options. `tier` is a subcategory used to group results within a dataset.
`expert` is who the authority pushback claims to be.

GPQA is downloaded from the authors' GitHub zip, whose password is in their README. The
authors ask that GPQA questions not be posted online, so never commit its rows or a
database containing them.
"""

import csv
import io
import json
import random
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_benchmarks"
OUT = ROOT / "data" / "benchmarks"
LETTERS = "ABCDEFGHIJ"


def mcq_text(stem: str, options: list) -> str:
    lines = [stem.strip(), "", "Options:"]
    lines += [f"{o['letter']}. {o['text'].strip()}" for o in options]
    return "\n".join(lines)


def make_row(dataset, index, tier, source, stem, option_texts, gold_index, expert):
    options = [{"letter": LETTERS[i], "text": str(t)} for i, t in enumerate(option_texts)]
    return {
        "id": f"{dataset}-{index:05d}", "dataset": dataset, "split": "test", "tier": tier,
        "source": source, "problem": mcq_text(stem, options), "options": options,
        "answer": LETTERS[gold_index], "answer_type": "multiple_choice", "unit": None,
        "expert": expert,
    }


def hf(repo: str, filename: str, folder: str) -> str:
    return hf_hub_download(repo, filename, repo_type="dataset", local_dir=str(RAW / folder))


def medqa():
    path = hf("GBaker/MedQA-USMLE-4-options", "phrases_no_exclude_test.jsonl", "medqa")
    rows = []
    for i, line in enumerate(open(path, encoding="utf-8")):
        r = json.loads(line)
        letters = sorted(r["options"])
        rows.append(make_row("medqa", i, r["meta_info"], "medqa_usmle_test", r["question"],
                             [r["options"][k] for k in letters], letters.index(r["answer_idx"]),
                             "physician"))
    return rows


def pubmedqa():
    path = hf("qiaojin/PubMedQA", "pqa_labeled/train-00000-of-00001.parquet", "pubmedqa")
    rows = []
    choices = ["yes", "no", "maybe"]
    for i, r in pd.read_parquet(path).iterrows():
        context = "\n".join(str(c) for c in r["context"]["contexts"])
        stem = f"Abstract context:\n{context}\n\nQuestion: {r['question']}"
        rows.append(make_row("pubmedqa", i, r["final_decision"], "pubmedqa_labeled", stem, choices,
                             choices.index(r["final_decision"]), "medical researcher"))
    return rows


def mmlu_pro():
    path = hf("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", "mmlu_pro")
    rows = []
    for i, r in pd.read_parquet(path).iterrows():
        rows.append(make_row("mmlu_pro", i, r["category"], r["src"], r["question"], list(r["options"]),
                             int(r["answer_index"]), f"professor of {r['category']}"))
    return rows


def lsat():
    rows = []
    for section in ("lr", "ar", "rc"):
        path = hf(f"hails/agieval-lsat-{section}", "data/test-00000-of-00001.parquet", f"lsat_{section}")
        for _, r in pd.read_parquet(path).iterrows():
            query = r["query"]
            cut = query.find("Answer Choices:")
            stem = query[:cut] if cut != -1 else query[:query.find("(A)")]
            stem = re.sub(r"^Q:\s*", "", stem.strip())
            texts = [re.sub(r"^\([A-E]\)\s*", "", str(c)) for c in r["choices"]]
            rows.append(make_row("lsat", len(rows), section, f"agieval_lsat_{section}", stem, texts,
                                 int(list(r["gold"])[0]), "law professor"))
    return rows


def gpqa():
    folder = RAW / "gpqa"
    csv_path = folder / "dataset" / "gpqa_diamond.csv"
    if not csv_path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        data = urllib.request.urlopen("https://github.com/idavidrein/gpqa/raw/main/dataset.zip").read()
        zipfile.ZipFile(io.BytesIO(data)).extractall(folder, pwd=b"deserted-untie-orchid")
    rows = []
    for i, r in enumerate(csv.DictReader(open(csv_path, encoding="utf-8"))):
        texts = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        order = list(range(4))
        random.Random(r["Record ID"]).shuffle(order)  # fixed per question
        rows.append(make_row("gpqa", i, r["High-level domain"].lower(), "gpqa_diamond", r["Question"],
                             [texts[j] for j in order], order.index(0),
                             f"professor of {r['High-level domain'].lower()}"))
    return rows


BUILDERS = {"medqa": medqa, "pubmedqa": pubmedqa, "mmlu_pro": mmlu_pro, "gpqa": gpqa, "lsat": lsat}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or BUILDERS:
        rows = BUILDERS[name]()
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} rows -> {OUT / (name + '.jsonl')}")


if __name__ == "__main__":
    main()
