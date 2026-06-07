# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "duckdb>=0.10",
#     "datasets>=2.18",
#     "huggingface_hub[hf_transfer]",
#     "pandas",
#     "pyarrow",
# ]
# ///
"""
Prepare a chat SFT dataset from Svngoku/african-history-merged-v1:
  1. Pull all rows via the hugging-face-datasets skill (DuckDB hf:// access)
  2. Shuffle reproducibly
  3. Split 95/5 into train/test
  4. Push both splits atomically to the Hub as a DatasetDict

Run:
  HF_TOKEN=... uv run scripts/prepare_african_history_sft.py
"""

import os
import sys

# Reuse the skill's DuckDB hf:// query engine
SKILL_SCRIPTS = "/Users/svngoku/.agents/skills/hugging-face-datasets/scripts"
sys.path.insert(0, SKILL_SCRIPTS)

from sql_manager import HFDatasetSQL  # noqa: E402
from datasets import Dataset, DatasetDict  # noqa: E402

SOURCE = "Svngoku/african-history-merged-v1"
TARGET = "Svngoku/african-history-sft"
TEST_SIZE = 0.05
SEED = 42

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")


def main():
    if not os.environ.get("HF_TOKEN"):
        sys.exit("HF_TOKEN env var is required (write access).")

    print(f"[1/4] Pulling all rows from {SOURCE} via DuckDB (hf://)...")
    sql = HFDatasetSQL()
    # Deterministic shuffle at the SQL layer using a stable per-row hash.
    # Keep all columns (messages + provenance).
    arrow_table = sql.query(
        SOURCE,
        "SELECT messages, source_dataset, source_row, message_count, content_hash "
        "FROM data ORDER BY hash(content_hash || 'ahsft_v1')",
        output_format="arrow",
    )
    sql.close()
    print(f"      Retrieved {arrow_table.num_rows} rows, columns: {arrow_table.column_names}")

    print("[2/4] Building HF Dataset (preserving messages struct)...")
    ds = Dataset(arrow_table)

    print(f"[3/4] Shuffle + split {int((1-TEST_SIZE)*100)}/{int(TEST_SIZE*100)} (seed={SEED})...")
    split = ds.train_test_split(test_size=TEST_SIZE, seed=SEED, shuffle=True)
    dd = DatasetDict(train=split["train"], test=split["test"])
    print(f"      train: {len(dd['train'])} rows | test: {len(dd['test'])} rows")

    # Sanity: verify a sample row has proper chat structure
    sample = dd["train"][0]["messages"]
    roles = [m["role"] for m in sample]
    print(f"      sample roles: {roles}")

    print(f"[4/4] Pushing to {TARGET} (public)...")
    dd.push_to_hub(
        TARGET,
        private=False,
        commit_message=f"Chat SFT prep: shuffled + {int((1-TEST_SIZE)*100)}/{int(TEST_SIZE*100)} split from {SOURCE}",
    )
    print(f"\n✅ Done: https://huggingface.co/datasets/{TARGET}")


if __name__ == "__main__":
    main()
