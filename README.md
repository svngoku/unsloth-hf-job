# Unsloth Text SFT on HF Jobs

Fine-tune **text chat LLMs** with [Unsloth](https://github.com/unslothai/unsloth) on
[Hugging Face Jobs](https://huggingface.co/docs/hub/jobs) using self-contained
[PEP 723](https://docs.astral.sh/uv/guides/scripts/) `uv` scripts — no local GPU
required. Dependencies are declared inline in each script header and built
automatically on the remote A100.

> Full playbook, gotchas, and results log: **[`AGENTS.md`](AGENTS.md)**.

## Scripts

| Script | Purpose |
|--------|---------|
| [`scripts/sft-text.py`](scripts/sft-text.py) | Text chat SFT (LoRA) for instruct + 4-bit models (Qwen3, etc.). Chat-template pre-mapping + `train_on_responses_only`. |
| [`scripts/sft-gemma4.py`](scripts/sft-gemma4.py) | Gemma 4 text SFT via the official Unsloth recipe (`FastModel`, `gemma-4` template). See AGENTS.md §12 for the 12B "Unified" caveat. |
| [`scripts/prepare_african_history_sft.py`](scripts/prepare_african_history_sft.py) | Shuffle + 95/5 split a chat dataset and push train/test to the Hub. |

## Quickstart

```bash
hf auth whoami   # authenticate if needed: hf auth login

# Smoke test first (~$0.10)
hf jobs uv run scripts/sft-text.py \
  --flavor a100-large --secrets HF_TOKEN --timeout 30m \
  -- --dataset <user>/<chat-dataset> \
     --max-steps 10 --eval-split 0.1 \
     --output-repo <user>/<model>-test
```

See [`AGENTS.md`](AGENTS.md) for the full run configuration, monitoring tips,
and the debugged settings that worked.

## Results so far

| Model | Dataset | Outcome |
|-------|---------|---------|
| Qwen3-4B-Instruct | `Svngoku/youtube-summarization-sft` | ✅ merged, eval loss 0.965 ([model](https://huggingface.co/Svngoku/youtube-summarizer-qwen3-4b)) |
| — | `Svngoku/african-history-sft` | ✅ prepared: 25,552 train / 1,345 test |

## License

MIT (scripts). Datasets/models follow their respective upstream licenses.
