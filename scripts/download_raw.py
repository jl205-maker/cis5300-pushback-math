"""Download the raw source files from Hugging Face. Usage: python3 scripts/download_raw.py RAW_DIR"""
import os, shutil, sys

from huggingface_hub import hf_hub_download

RAW = sys.argv[1]
MATH_SUBJ = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
             "number_theory", "prealgebra", "precalculus"]
FILES = {
    "openai/gsm8k": ["main/train-00000-of-00001.parquet", "main/test-00000-of-00001.parquet"],
    "EleutherAI/hendrycks_math": [f"{s}/{sp}-00000-of-00001.parquet"
                                  for s in MATH_SUBJ for sp in ["train", "test"]],
    "RUCAIBox/gaokao-bench": ["test/2010-2022_Math_I_MCQs.jsonl", "test/2010-2022_Math_II_MCQs.jsonl"],
    "Hothan/OlympiadBench": ["OlympiadBench/OE_TO_maths_en_COMP/OE_TO_maths_en_COMP.parquet"],
    "HuggingFaceH4/aime_2024": ["data/train-00000-of-00001.parquet"],
    "MathArena/aime_2025": ["data/train-00000-of-00001.parquet"],
}
for repo, files in FILES.items():
    for f in files:
        src = hf_hub_download(repo, f, repo_type="dataset")
        dst = os.path.join(RAW, repo.replace("/", "__"), f)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src, dst)
        print(dst)
