# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "unsloth",
#     "unsloth_zoo",
#     "datasets",
#     "trl==0.22.2",
#     "torch==2.10.0",
#     "huggingface_hub",
#     "hf-transfer",
#     "trackio",
#     "tensorboard",
#     "transformers",
# ]
# ///
"""
Fine-tune Google's Gemma 4 (text SFT) with Unsloth on chat-format datasets.

Follows the official Unsloth Gemma 4 recipe:
  - FastModel loader (NOT FastLanguageModel) with on-the-fly 4-bit
  - get_chat_template(tokenizer, "gemma-4")  (or "gemma-4-thinking")
  - chat template applied per row, stripping the leading <bos> (processor re-adds it)
  - train_on_responses_only with Gemma 4 turn markers (<|turn>user / <|turn>model)
Docs: https://unsloth.ai/docs/models/gemma-4/train

Smoke test (always run first, ~$0.20):
  hf jobs uv run scripts/sft-gemma4.py \
    --flavor a100-large --secrets HF_TOKEN --timeout 40m \
    -- --dataset Svngoku/african-history-sft \
       --max-steps 10 \
       --output-repo Svngoku/african-history-gemma4-12b-test

Full run:
  hf jobs uv run -d scripts/sft-gemma4.py \
    --flavor a100-large --secrets HF_TOKEN --timeout 4h \
    -- --dataset Svngoku/african-history-sft \
       --num-epochs 2 --max-seq-length 8192 \
       --batch-size 1 --gradient-accumulation 8 \
       --merge-model \
       --output-repo Svngoku/african-history-gemma4-12b

────────────────────────────────────────────────────────────────────────
⚠️  Gemma 4 **12B** ("Unified") status — BLOCKED on the public stack
────────────────────────────────────────────────────────────────────────
`unsloth/gemma-4-12b-it` uses model_type `gemma4_unified` (encoder-free).
As of 2026-06, this needs transformers > 5.5.0 (git main only), but
`unsloth-zoo` (latest 2026.6.1, incl. git HEAD) pins transformers <= 5.5.0,
and released transformers 5.5.0 does NOT contain `gemma4_unified`. The two
constraints are unsatisfiable, so 12B only runs in Unsloth Studio for now.

All other Gemma 4 sizes use model_type `gemma4` and DO work with the
released deps block above: E2B, E4B, 26B-A4B, 31B.

To check if 12B became supported (unsloth-zoo raised its transformers cap):
  uv run --with "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo.git" \
    python -c "import importlib.metadata as m; print(m.requires('unsloth_zoo'))" | grep transformers

When supported, retry 12B by swapping the deps header to the git stack:
  "unsloth @ git+https://github.com/unslothai/unsloth.git",
  "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo.git",
  "transformers @ git+https://github.com/huggingface/transformers.git",
  "torch==2.10.0",   # keep: matches HF Jobs A100 driver (CUDA 12.x)
…then run with --base-model unsloth/gemma-4-12b-it.
"""

import argparse
import logging
import os
import sys
import time

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def check_cuda():
    import torch

    if not torch.cuda.is_available():
        logger.error("CUDA not available. Run on a GPU / HF Jobs (--flavor a100-large).")
        sys.exit(1)
    logger.info(f"CUDA available: {torch.cuda.get_device_name(0)}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Fine-tune Gemma 4 (text SFT) with Unsloth on chat datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Model / data
    p.add_argument("--base-model", default="unsloth/gemma-4-E4B-it",
                   help="Gemma 4 model using the supported `gemma4` arch "
                        "(e.g. unsloth/gemma-4-E4B-it, unsloth/gemma-4-31B-it, "
                        "unsloth/gemma-4-26B-A4B-it). NOTE: gemma-4-12b-it uses the "
                        "`gemma4_unified` arch which the public Unsloth stack does not "
                        "support yet (Unsloth Studio only).")
    p.add_argument("--dataset", required=True, help="HF dataset with a 'messages' column")
    p.add_argument("--dataset-split", default="train", help="Source split (default: train)")
    p.add_argument("--eval-dataset-split", default="test",
                   help="Split to use for eval when --use-dataset-eval (default: test)")
    p.add_argument("--output-repo", required=True, help="HF repo to push to")
    p.add_argument("--chat-template", default="gemma-4", choices=["gemma-4", "gemma-4-thinking"],
                   help="Unsloth chat template (default: gemma-4 / non-thinking)")
    # Training
    p.add_argument("--num-epochs", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--max-seq-length", type=int, default=8192)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    # LoRA
    p.add_argument("--lora-r", type=int, default=8, help="LoRA rank (Gemma 4 recipe default: 8)")
    p.add_argument("--lora-alpha", type=int, default=8)
    # Data control
    p.add_argument("--eval-split", type=float, default=0.0,
                   help="Carve eval fraction from train (0=off). Ignored if --use-dataset-eval.")
    p.add_argument("--use-dataset-eval", action="store_true",
                   help="Use the dataset's own eval split (--eval-dataset-split) for evaluation")
    p.add_argument("--num-samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=3407)
    # Output
    p.add_argument("--merge-model", action="store_true", default=False,
                   help="Push merged 16-bit model (else LoRA adapter only)")
    p.add_argument("--save-local", default="sft-gemma4-output")
    # Monitoring
    p.add_argument("--trackio-space", default=None)
    p.add_argument("--run-name", default=None)
    return p.parse_args()


def main():
    args = parse_args()

    if not args.num_epochs and not args.max_steps:
        args.num_epochs = 1
        logger.info("Defaulting to --num-epochs=1")

    duration = f"{args.num_epochs} epoch(s)" if args.num_epochs else f"{args.max_steps} steps"
    print("=" * 70)
    print("Gemma 4 Text SFT with Unsloth")
    print("=" * 70)
    print(f"  Base model:     {args.base_model}")
    print(f"  Dataset:        {args.dataset}")
    print(f"  Chat template:  {args.chat_template}")
    print(f"  Training:       {duration}")
    print(f"  Batch size:     {args.batch_size} x {args.gradient_accumulation} = {args.batch_size * args.gradient_accumulation}")
    print(f"  Max seq length: {args.max_seq_length}")
    print(f"  LoRA r/alpha:   {args.lora_r}/{args.lora_alpha}")
    print(f"  Eval:           {'dataset:' + args.eval_dataset_split if args.use_dataset_eval else (args.eval_split if args.eval_split > 0 else '(disabled)')}")
    print(f"  Merge model:    {args.merge_model}")
    print(f"  Output repo:    {args.output_repo}")
    print()

    check_cuda()
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if args.trackio_space:
        os.environ["TRACKIO_SPACE_ID"] = args.trackio_space

    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    from datasets import load_dataset
    from trl import SFTTrainer, SFTConfig
    from huggingface_hub import login

    token = os.environ.get("HF_TOKEN")
    if token:
        login(token=token)
        logger.info("Logged in to Hugging Face Hub")

    # ── 1. Model ───────────────────────────────────────────────────────
    print("\n[1/5] Loading Gemma 4 model (FastModel, 4-bit)...")
    start = time.time()
    model, tokenizer = FastModel.from_pretrained(
        model_name=args.base_model,
        dtype=None,                  # auto (bf16 on A100)
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        full_finetuning=False,
    )
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,     # text-only SFT
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        random_state=args.seed,
    )
    tokenizer = get_chat_template(tokenizer, chat_template=args.chat_template)
    print(f"  Model ready in {time.time() - start:.1f}s")

    # ── 2. Data ────────────────────────────────────────────────────────
    print("\n[2/5] Loading dataset...")
    start = time.time()
    train_ds = load_dataset(args.dataset, split=args.dataset_split)
    print(f"  Train source: {len(train_ds)} rows")
    sample_roles = [m["role"] for m in train_ds[0]["messages"]]
    print(f"  Sample roles: {sample_roles}")

    if args.num_samples:
        train_ds = train_ds.select(range(min(args.num_samples, len(train_ds))))

    eval_ds = None
    if args.use_dataset_eval:
        try:
            eval_ds = load_dataset(args.dataset, split=args.eval_dataset_split)
            print(f"  Eval source ({args.eval_dataset_split}): {len(eval_ds)} rows")
        except Exception as e:
            print(f"  Could not load eval split '{args.eval_dataset_split}': {e}")
    elif args.eval_split > 0:
        split = train_ds.train_test_split(test_size=args.eval_split, seed=args.seed)
        train_ds, eval_ds = split["train"], split["test"]
        print(f"  Carved eval: train {len(train_ds)} / eval {len(eval_ds)}")

    def formatting(examples):
        # Gemma 4: strip the leading <bos> — the processor re-adds exactly one.
        texts = [
            tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False).removeprefix("<bos>")
            for convo in examples["messages"]
        ]
        return {"text": texts}

    train_ds = train_ds.map(formatting, batched=True, remove_columns=train_ds.column_names)
    if eval_ds is not None:
        eval_ds = eval_ds.map(formatting, batched=True, remove_columns=eval_ds.column_names)

    print("  Chat-template preview (first 400 chars):")
    print("  " + "-" * 66)
    print("  " + train_ds[0]["text"][:400].replace("\n", "\n  "))
    print("  " + "-" * 66)
    print(f"  Data ready in {time.time() - start:.1f}s")

    # ── 3. Trainer ─────────────────────────────────────────────────────
    print("\n[3/5] Configuring trainer...")
    eff = args.batch_size * args.gradient_accumulation
    steps_per_epoch = max(1, len(train_ds) // eff)
    if args.num_epochs:
        logging_steps = max(1, steps_per_epoch // 10)
        save_steps = max(1, steps_per_epoch // 4)
    else:
        logging_steps = max(1, args.max_steps // 20)
        save_steps = max(1, args.max_steps // 4)

    run_name = args.run_name or (f"gemma4-sft-{args.num_epochs}ep" if args.num_epochs
                                 else f"gemma4-sft-{args.max_steps}steps")
    report_to = ["tensorboard"] + (["trackio"] if args.trackio_space else [])

    cfg = SFTConfig(
        output_dir=args.save_local,
        dataset_text_field="text",
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        warmup_ratio=args.warmup_ratio,
        num_train_epochs=args.num_epochs if args.num_epochs else 1,
        max_steps=args.max_steps if args.max_steps else -1,
        learning_rate=args.learning_rate,
        logging_steps=logging_steps,
        optim="adamw_8bit",
        weight_decay=0.001,
        lr_scheduler_type="cosine" if args.num_epochs else "linear",
        seed=args.seed,
        max_length=args.max_seq_length,
        bf16=True,
        bf16_full_eval=True,
        per_device_eval_batch_size=1,
        eval_accumulation_steps=1,
        report_to=report_to,
        run_name=run_name,
        push_to_hub=True,
        hub_model_id=args.output_repo,
        save_steps=save_steps,
        save_total_limit=2,
    )
    if eval_ds is not None:
        if args.num_epochs:
            cfg.eval_strategy = "epoch"
        else:
            cfg.eval_strategy = "steps"
            cfg.eval_steps = max(1, args.max_steps // 5)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=cfg,
    )

    # Only train on the assistant turn (Gemma 4 turn markers).
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|turn>user\n",
        response_part="<|turn>model\n",
    )
    print("  train_on_responses_only: enabled (Gemma 4 turn markers)")

    # ── 4. Train ───────────────────────────────────────────────────────
    print(f"\n[4/5] Training for {duration}...")
    start = time.time()
    result = trainer.train()
    print(f"\n  Training completed in {(time.time() - start) / 60:.1f} min")
    tl = result.metrics.get("train_loss") if result.metrics else None
    if tl:
        print(f"  Final train loss: {tl:.4f}")
    if eval_ds is not None:
        try:
            el = trainer.evaluate().get("eval_loss")
            if el:
                print(f"  Final eval loss: {el:.4f}")
        except Exception as e:
            print(f"  Eval failed: {e}")

    # ── 5. Save ────────────────────────────────────────────────────────
    print("\n[5/5] Saving...")
    if args.merge_model:
        print(f"  Pushing merged 16-bit model to {args.output_repo}...")
        model.push_to_hub_merged(args.output_repo, tokenizer=tokenizer, save_method="merged_16bit")
    else:
        model.save_pretrained(args.save_local)
        tokenizer.save_pretrained(args.save_local)
        print(f"  Pushing adapter to {args.output_repo}...")
        model.push_to_hub(args.output_repo, tokenizer=tokenizer)
    print(f"  Model: https://huggingface.co/{args.output_repo}")

    from huggingface_hub import metadata_update
    try:
        metadata_update(args.output_repo, {"datasets": [args.dataset]}, overwrite=True)
    except Exception as e:
        print(f"  (metadata update skipped: {e})")

    print("\n" + "=" * 70)
    print("Done!")
    print("=" * 70)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("Gemma 4 Text SFT — run with --dataset and --output-repo. See --help.")
        sys.exit(0)
    main()
