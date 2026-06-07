# AGENTS.md — Unsloth Text SFT on HF Jobs

> Playbook for fine-tuning **text** chat LLMs with Unsloth on Hugging Face Jobs.
> Written from a real, debugged run against `Svngoku/youtube-summarization-sft`.
> Read this before re-running or adapting the pipeline.

---

## 1. What this repo does

Fine-tunes a chat LLM (LoRA via Unsloth) on a **chat-format** dataset and pushes
the result to the HF Hub — all on a remote A100 via `hf jobs uv run`. No local GPU
needed. Dependencies are declared inline (PEP 723) in the script header, so `uv`
builds the environment automatically on the Job runner.

- **Script:** [`scripts/sft-text.py`](scripts/sft-text.py)
- **Dataset:** [`Svngoku/youtube-summarization-sft`](https://huggingface.co/datasets/Svngoku/youtube-summarization-sft) — 92 train / 11 test rows, `messages` column (system/user/assistant), text-only.
- **Output model:** [`Svngoku/youtube-summarizer-qwen3-4b`](https://huggingface.co/Svngoku/youtube-summarizer-qwen3-4b) — merged 16-bit.

---

## 2. Why a custom script (not the skill's stock scripts)

The `unsloth-hf-jobs` skill ships **VLM** scripts (`sft-qwen3-vl.py`,
`sft-gemma3-vlm.py`) and a continued-pretraining script. None fit a **text chat**
dataset:

| Stock script | Loader | Problem for this task |
|--------------|--------|-----------------------|
| `sft-qwen3-vl.py` | `FastVisionModel` + `UnslothVisionDataCollator` | Loads vision tower, expects `images` column |
| `sft-gemma3-vlm.py` | `FastVisionModel` | Same — VLM only |
| `continued-pretraining.py` | raw text completion | No chat template / response masking |

So `scripts/sft-text.py` was written using `FastLanguageModel` + chat-template
pre-mapping + `train_on_responses_only`.

---

## 3. The model: instruct + 4-bit quantized

Default base: **`unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit`**

- **Instruct** (not base): ships a chat template so `apply_chat_template` works and
  the model already understands system/user/assistant turns. Required for chat SFT.
- **4-bit (`-unsloth-bnb-4bit`)**: QLoRA-style memory savings. We train LoRA adapters
  on top; the frozen base stays quantized. Fits comfortably on one A100-80GB.
- **4B size**: deliberately small. The dataset is tiny (92 rows) — a bigger model
  overfits faster and costs more. Swap with `--base-model unsloth/Qwen3-8B-...` only
  if you have more data.

---

## 4. Run it

Authenticate once:

```bash
hf auth whoami   # should print your username; if not: hf auth login
```

### Step 1 — Smoke test (always do this first, ~$0.10)

```bash
hf jobs uv run scripts/sft-text.py \
  --flavor a100-large --secrets HF_TOKEN --timeout 30m \
  -- --dataset Svngoku/youtube-summarization-sft \
     --max-steps 10 --eval-split 0.1 \
     --output-repo Svngoku/youtube-summarizer-test
```

### Step 2 — Full run (the configuration that worked)

```bash
hf jobs uv run -d scripts/sft-text.py \
  --flavor a100-large --secrets HF_TOKEN --timeout 2h \
  -- --dataset Svngoku/youtube-summarization-sft \
     --num-epochs 3 --eval-split 0.1 \
     --max-seq-length 16384 \
     --batch-size 1 --gradient-accumulation 8 \
     --learning-rate 2e-4 \
     --merge-model \
     --output-repo Svngoku/youtube-summarizer-qwen3-4b
```

- `-d` runs **detached** so the job survives your terminal closing.
- `--merge-model` uploads a ready-to-use merged 16-bit model (omit it to push only
  the LoRA adapter, which is ~66 MB but needs the base model at inference).

---

## 5. Monitoring jobs

`hf jobs ps` is **broken in CLI v1.4.1** (crashes). Use the job ID instead:

```bash
# Status (stage: SCHEDULING | RUNNING | COMPLETED | ERROR)
hf jobs inspect <JOB_ID> | grep stage

# Logs (this FOLLOWS/streams — it blocks until the job ends)
hf jobs logs <JOB_ID>
```

Poll loop (macOS has no `timeout`, so poll `inspect` rather than tailing logs):

```bash
for i in $(seq 1 12); do
  st=$(hf jobs inspect <JOB_ID> 2>/dev/null | grep stage)
  echo "poll $i: $st"
  echo "$st" | grep -qiE "COMPLETED|ERROR|FAILED|CANCELED" && break
  sleep 60
done
```

Add live dashboards with `--trackio-space <user>/trackio`.

---

## 6. Gotchas hit during the real run (and the fixes)

These are encoded in `scripts/sft-text.py`. Don't regress them.

### 6.1 `fp16` vs `bf16` precision mismatch — **job crashed at trainer init**

```
TypeError: Unsloth: Model is in bfloat16 precision but you want to use float16.
Set fp16 to `False` and bf16 to `True`
```

A100 loads the model in bf16. **Fix:** use `bf16=True` (not `fp16=True`) in
`SFTConfig`. Fixed in script.

### 6.2 Chat formatting — `jinja2 ... dict object has no element 0`

A batched `formatting_func` broke because TRL probes it with a **single** example
first. **Fix:** drop `formatting_func`; instead `.map()` the dataset, applying
`tokenizer.apply_chat_template(messages)` per row into a `text` column, and set
`dataset_text_field="text"`. This is the robust pattern for chat data across TRL
versions. Fixed in script.

### 6.3 Silent data loss — 32% of rows dropped at `max_seq_length=4096`

```
Unsloth: Removed 26 out of 82 samples from train_dataset where all labels were -100
(no response found after truncation).
```

YouTube transcripts are long. At 4096 tokens the transcript fills the window and the
**assistant summary gets truncated off entirely** — with `train_on_responses_only`,
those rows have all-`-100` labels and are dropped. Effective dataset shrank to ~56
rows. **Fix:** raise `--max-seq-length` (16384 dropped **0** rows here). Always
check the logs for the "Removed N samples" line.

### 6.4 Eval OOM at long context — **job errored mid-epoch**

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 37.09 GiB
  ... in convert_to_fp32 ... evaluation_loop
```

Training is fine (Unsloth uses a fused cross-entropy that never materializes full
fp32 logits). But the **transformers eval loop upcasts** the full
`seq_len × vocab` logits to fp32 — at 16384 × 151936 that's ~37 GB. **Fix:**

- `bf16_full_eval=True` (keeps eval logits in bf16, halves the allocation)
- `per_device_eval_batch_size=1`, `eval_accumulation_steps=1`
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (reduces fragmentation)

All fixed in script. If you push `max_seq_length` even higher, you may need to
disable per-epoch eval or evaluate on a smaller subset.

---

## 7. Results log

| Run | max_seq | batch×accum | Dropped rows | Final train loss | Final eval loss | Outcome |
|-----|---------|-------------|--------------|------------------|-----------------|---------|
| smoke | 4096 | 2×4 | — | 1.29 | 1.12 | OK (10 steps) |
| full v1 | 4096 | 2×4 | **26/82 + 4/10** | 1.17 | 1.071 | merged, but lossy |
| full v2 | **16384** | **1×8** | **0** | 0.977 | **0.965** | ✅ best, merged |

The 16K run is the keeper: all data retained, lowest eval loss, no overfitting
(eval improved every epoch).

---

## 8. Key script options

| Option | Default | Notes |
|--------|---------|-------|
| `--base-model` | `unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit` | Must be **instruct + quantized** for chat SFT |
| `--dataset` | *required* | Needs a `messages` column (chat format) |
| `--output-repo` | *required* | HF repo to push to |
| `--num-epochs` | 1 | Overrides `--max-steps` |
| `--max-steps` | — | Use for smoke tests / streaming |
| `--eval-split` | 0.0 | `0.1` recommended to watch overfitting |
| `--max-seq-length` | 4096 | **Raise to 16384** for long transcripts (see §6.3) |
| `--batch-size` / `--gradient-accumulation` | 2 / 4 | Use `1 / 8` at long context to fit memory |
| `--lora-r` / `--lora-alpha` | 16 / 16 | Bump for more capacity (more VRAM) |
| `--learning-rate` | 2e-4 | Standard for LoRA |
| `--merge-model` | false | Push merged 16-bit (else adapter only) |
| `--streaming` | false | For datasets too big for RAM; needs `--max-steps` |
| `--trackio-space` | — | Live monitoring dashboard |

---

## 9. Hardware & cost

- `--flavor a100-large` (A100-80GB) — required at 16K context; ~$2.50/hr.
- Cheaper option: `l40s` (~$1.80/hr) works at shorter context / smaller models.
- This 3-epoch run took **~6 min of training** (+ env build + merge upload).
- List options: `hf jobs hardware`.

---

## 10. Using the trained model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Svngoku/youtube-summarizer-qwen3-4b"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")

messages = [
    {"role": "system", "content": "You are an expert YouTube video summarizer. Given a video transcript, produce a concise, well-structured summary with key points and takeaways."},
    {"role": "user", "content": "Summarize this YouTube video transcript:\n\n<transcript here>"},
]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(inputs, max_new_tokens=512)
print(tok.decode(out[0][inputs.shape[1]:], skip_special_tokens=True))
```

---

*Last updated after the successful 16384-context run (`6a25d510...`).*

---

## 11. Other scripts & datasets

### `scripts/prepare_african_history_sft.py`
Shuffles + 95/5 splits a chat dataset and pushes train/test to the Hub. Uses the
`hugging-face-datasets` skill's DuckDB `hf://` engine to pull rows, then
`datasets.train_test_split` (seed 42, disjoint) → `DatasetDict.push_to_hub`.
Produced [`Svngoku/african-history-sft`](https://huggingface.co/datasets/Svngoku/african-history-sft)
(25,552 train / 1,345 test).

### `scripts/sft-gemma4.py`
Gemma 4 **text** SFT per the [official Unsloth recipe](https://unsloth.ai/docs/models/gemma-4/train):
`FastModel` (not `FastLanguageModel`), `get_chat_template(tokenizer, "gemma-4")`,
strip leading `<bos>` after templating, and `train_on_responses_only` with Gemma 4
turn markers `<|turn>user\n` / `<|turn>model\n`.

---

## 12. ⚠️ Gemma 4 12B ("Unified") is BLOCKED on the public stack

Hit while trying to smoke-test `unsloth/gemma-4-12b-it`. Documented so we don't
re-litigate it.

**Model types (verified from each `config.json`):**

| Model | `model_type` | Loadable via public pip stack? |
|-------|--------------|-------------------------------|
| `gemma-4-12b-it` | `gemma4_unified` | ❌ No (see below) |
| `gemma-4-E4B-it` | `gemma4` | ✅ Yes |
| `gemma-4-31B-it` | `gemma4` | ✅ Yes |
| `gemma-4-26B-A4B-it` | `gemma4` | ✅ Yes |

**The unsatisfiable constraint (as of 2026-06):**
- `gemma4_unified` (12B) is only in **transformers > 5.5.0** (git main).
- `unsloth-zoo` (latest **2026.6.1**, incl. git HEAD) pins **transformers ≤ 5.5.0**.
- Released **transformers 5.5.0** raises `KeyError: 'gemma4_unified'`.

→ No resolvable combination. 12B only runs in **Unsloth Studio** (bundled build).
The other Gemma 4 sizes (`gemma4` arch) work fine with the released deps.

**Failure trail (5 smoke attempts, all fail fast / cheap):**
1. Released stack → `ValueError: ... model type 'gemma4_unified' ... not supported in transformers==5.5.0`.
2. + transformers git main → torch re-resolved too new → `CUDA driver too old (12090)`.
3. + `torch==2.10.0` → `NameError: auto_docstring` (released unsloth vs transformers main mismatch).
4. + unsloth/unsloth_zoo git → resolver conflict (`unsloth-zoo` needs `trl ≤ 0.24.0`, had 0.27.1).
5. + `trl==0.22.2` → resolver conflict (`unsloth-zoo` needs `transformers ≤ 5.5.0`, git main is > 5.5.0). **Dead end.**

**Retry recipe (when unsloth-zoo bumps its transformers cap > 5.5.0):**
swap `scripts/sft-gemma4.py` deps to the git stack (unsloth, unsloth_zoo,
transformers all from git; keep `torch==2.10.0`), then run with
`--base-model unsloth/gemma-4-12b-it`. Support-check one-liner is in the script
docstring.

