# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "unsloth",
#     "datasets",
#     "trl==0.22.2",
#     "huggingface_hub[hf_transfer]",
#     "trackio",
#     "tensorboard",
#     "transformers==4.57.1",
# ]
# ///
"""
Fine-tune text LLMs using Unsloth with ~60% less VRAM and 2x faster training.
Supports chat-format datasets (messages column) for SFT.

Epoch-based training (recommended for small datasets):
    uv run sft-text.py \
        --dataset Svngoku/youtube-summarization-sft \
        --num-epochs 3 \
        --eval-split 0.1 \
        --output-repo your-username/youtube-summarizer

Run on HF Jobs:
    hf jobs uv run \
        https://huggingface.co/datasets/unsloth/jobs/raw/main/sft-text.py \
        --flavor a100-large --secrets HF_TOKEN --timeout 2h \
        -- --dataset Svngoku/youtube-summarization-sft \
           --num-epochs 3 \
           --eval-split 0.1 \
           --output-repo your-username/youtube-summarizer

Step-based quick test:
    uv run sft-text.py \
        --dataset Svngoku/youtube-summarization-sft \
        --max-steps 10 \
        --output-repo your-username/test-run
"""

import argparse
import logging
import os
import sys
import time

# Force unbuffered output for HF Jobs logs
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def check_cuda():
    """Check CUDA availability and exit if not available."""
    import torch

    if not torch.cuda.is_available():
        logger.error("CUDA is not available. This script requires a GPU.")
        logger.error("Run on a machine with a CUDA-capable GPU or use HF Jobs:")
        logger.error(
            "  hf jobs uv run <script-url> --flavor a100-large ..."
        )
        sys.exit(1)
    logger.info(f"CUDA available: {torch.cuda.get_device_name(0)}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune text LLMs with chat-format datasets using Unsloth",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Quick smoke test
    uv run sft-text.py \\
        --dataset Svngoku/youtube-summarization-sft \\
        --max-steps 10 \\
        --output-repo username/test-run

    # Full training with eval
    uv run sft-text.py \\
        --dataset Svngoku/youtube-summarization-sft \\
        --num-epochs 3 \\
        --eval-split 0.1 \\
        --output-repo username/youtube-summarizer

    # Custom base model with Trackio monitoring
    uv run sft-text.py \\
        --base-model unsloth/Qwen3-8B-unsloth-bnb-4bit \\
        --dataset your-username/your-dataset \\
        --num-epochs 2 \\
        --trackio-space username/trackio \\
        --output-repo username/custom-model
        """,
    )

    # Model and data
    parser.add_argument(
        "--base-model",
        default="unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit",
        help="Instruct + 4bit-quantized base model with a chat template "
        "(default: unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit)",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="HF dataset ID with a 'messages' column in chat format",
    )
    parser.add_argument(
        "--dataset-split",
        default="train",
        help="Dataset split to use for training (default: train)",
    )
    parser.add_argument(
        "--output-repo",
        required=True,
        help="HF Hub repo to push model to (e.g., 'username/model-name')",
    )

    # Training config
    parser.add_argument(
        "--num-epochs",
        type=float,
        default=None,
        help="Number of training epochs (overrides --max-steps)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Max training steps (default: None, uses epochs)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Per-device batch size (default: 2)",
    )
    parser.add_argument(
        "--gradient-accumulation",
        type=int,
        default=4,
        help="Gradient accumulation steps (default: 4). Effective batch = batch-size * this",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
        help="Learning rate (default: 2e-4)",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=4096,
        help="Maximum sequence length (default: 4096)",
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.05,
        help="Warmup ratio (default: 0.05)",
    )

    # LoRA config
    parser.add_argument(
        "--lora-r",
        type=int,
        default=16,
        help="LoRA rank (default: 16). Higher = more capacity but more VRAM",
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=16,
        help="LoRA alpha (default: 16)",
    )

    # Data options
    parser.add_argument(
        "--eval-split",
        type=float,
        default=0.0,
        help="Fraction of data for evaluation (0.0-0.5). Default: 0.0 (no eval)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Limit number of training samples (default: use all)",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        default=False,
        help="Stream large datasets instead of loading all into memory",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=3407,
        help="Random seed (default: 3407)",
    )

    # Output options
    parser.add_argument(
        "--merge-model",
        action="store_true",
        default=False,
        help="Merge LoRA into base model before uploading (larger but easier to use)",
    )
    parser.add_argument(
        "--save-local",
        default="sft-text-output",
        help="Local directory for checkpoints (default: sft-text-output)",
    )

    # Monitoring
    parser.add_argument(
        "--trackio-space",
        default=None,
        help="HF Space for Trackio dashboard (e.g., 'username/trackio')",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Custom run name for logging (default: auto-generated)",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Validate epochs/steps
    if args.streaming and args.num_epochs:
        logger.error("Cannot use --num-epochs with --streaming. Use --max-steps.")
        sys.exit(1)
    if args.streaming and not args.max_steps:
        args.max_steps = 500
        logger.info("Using default --max-steps=500 for streaming mode")
    if not args.streaming and not args.num_epochs and not args.max_steps:
        args.num_epochs = 1
        logger.info("Using default --num-epochs=1")

    duration_str = (
        f"{args.num_epochs} epoch(s)" if args.num_epochs else f"{args.max_steps} steps"
    )

    print("=" * 70)
    print("Text LLM Fine-tuning with Unsloth (SFT)")
    print("=" * 70)
    print("\nConfiguration:")
    print(f"  Base model:     {args.base_model}")
    print(f"  Dataset:        {args.dataset}")
    print(f"  Split:          {args.dataset_split}")
    print(f"  Streaming:      {args.streaming}")
    print(f"  Num samples:    {args.num_samples or 'all'}")
    print(f"  Eval split:     {args.eval_split if args.eval_split > 0 else '(disabled)'}")
    print(f"  Seed:           {args.seed}")
    print(f"  Training:       {duration_str}")
    print(f"  Batch size:     {args.batch_size} x {args.gradient_accumulation} = {args.batch_size * args.gradient_accumulation}")
    print(f"  Learning rate:  {args.learning_rate}")
    print(f"  Max seq length: {args.max_seq_length}")
    print(f"  LoRA rank:      {args.lora_r}")
    print(f"  Merge model:    {args.merge_model}")
    print(f"  Output repo:    {args.output_repo}")
    print(f"  Trackio:        {args.trackio_space or '(not configured)'}")
    print()

    # Check CUDA before heavy imports
    check_cuda()

    # Enable fast transfers
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    # Reduce CUDA fragmentation (helps long-context training/eval)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    if args.trackio_space:
        os.environ["TRACKIO_SPACE_ID"] = args.trackio_space
        logger.info(f"Trackio dashboard: https://huggingface.co/spaces/{args.trackio_space}")

    # Heavy imports
    from unsloth import FastLanguageModel
    from datasets import load_dataset, Dataset
    from trl import SFTTrainer, SFTConfig
    from huggingface_hub import login

    # Login
    token = os.environ.get("HF_TOKEN")
    if token:
        login(token=token)
        logger.info("Logged in to Hugging Face Hub")
    else:
        logger.warning("HF_TOKEN not set - model upload may fail")

    # ── 1. Load model ──────────────────────────────────────────────────
    print("\n[1/5] Loading model...")
    start = time.time()

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
        use_rslora=False,
    )
    print(f"  Model loaded in {time.time() - start:.1f}s")

    # ── 2. Load dataset ────────────────────────────────────────────────
    print(f"\n[2/5] Loading dataset ({'streaming' if args.streaming else 'non-streaming'})...")
    start = time.time()

    if args.streaming:
        dataset = load_dataset(args.dataset, split=args.dataset_split, streaming=True)
        num_samples = args.num_samples or 500

        sample = next(iter(dataset))
        msg_count = len(sample.get("messages", []))
        print(f"  Sample has {msg_count} messages")

        dataset = load_dataset(args.dataset, split=args.dataset_split, streaming=True)
        all_data = list(dataset.take(num_samples))
        print(f"  Loaded {len(all_data)} samples in {time.time() - start:.1f}s")

        if args.eval_split > 0:
            import random
            random.seed(args.seed)
            random.shuffle(all_data)
            split_idx = int(len(all_data) * (1 - args.eval_split))
            train_data = Dataset.from_list(all_data[:split_idx])
            eval_data = Dataset.from_list(all_data[split_idx:])
            print(f"  Train: {len(train_data)}, Eval: {len(eval_data)}")
        else:
            train_data = Dataset.from_list(all_data)
            eval_data = None
    else:
        dataset = load_dataset(args.dataset, split=args.dataset_split)
        print(f"  Dataset has {len(dataset)} samples")

        sample = dataset[0]
        msg_count = len(sample.get("messages", []))
        roles = [m["role"] for m in sample.get("messages", [])]
        print(f"  Sample: {msg_count} messages, roles: {roles}")

        if args.num_samples:
            dataset = dataset.select(range(min(args.num_samples, len(dataset))))
            print(f"  Limited to {len(dataset)} samples")

        if args.eval_split > 0:
            split = dataset.train_test_split(test_size=args.eval_split, seed=args.seed)
            train_data = split["train"]
            eval_data = split["test"]
            print(f"  Train: {len(train_data)}, Eval: {len(eval_data)}")
        else:
            train_data = dataset
            eval_data = None

    print(f"  Dataset ready in {time.time() - start:.1f}s")

    # ── 3. Configure trainer ───────────────────────────────────────────
    print("\n[3/5] Configuring trainer...")

    # Apply the chat template to the 'messages' column -> 'text' column.
    # Pre-mapping (instead of formatting_func) is the most robust approach
    # for chat datasets across TRL versions.
    def to_text(example):
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    train_data = train_data.map(to_text, remove_columns=train_data.column_names)
    if eval_data is not None:
        eval_data = eval_data.map(to_text, remove_columns=eval_data.column_names)

    # Show a formatted preview so we can verify the chat template in logs
    preview = train_data[0]["text"]
    print("  Chat-template preview (first 600 chars):")
    print("  " + "-" * 66)
    print(preview[:600].replace("\n", "\n  "))
    print("  " + "-" * 66)

    effective_batch = args.batch_size * args.gradient_accumulation
    num_train = len(train_data) if hasattr(train_data, "__len__") else (args.num_samples or 500)
    steps_per_epoch = max(1, num_train // effective_batch)

    # Run name
    if args.run_name:
        run_name = args.run_name
    elif args.num_epochs:
        run_name = f"sft-text-{args.num_epochs}ep"
    else:
        run_name = f"sft-text-{args.max_steps}steps"

    # Logging intervals
    if args.num_epochs:
        logging_steps = max(1, steps_per_epoch // 10)
        save_steps = max(1, steps_per_epoch // 4)
    else:
        logging_steps = max(1, args.max_steps // 20)
        save_steps = max(1, args.max_steps // 4)

    report_to = ["tensorboard"]
    if args.trackio_space:
        report_to.append("trackio")

    training_config = SFTConfig(
        output_dir=args.save_local,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        warmup_ratio=args.warmup_ratio,
        num_train_epochs=args.num_epochs if args.num_epochs else 1,
        max_steps=args.max_steps if args.max_steps else -1,
        learning_rate=args.learning_rate,
        logging_steps=logging_steps,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine" if args.num_epochs else "linear",
        seed=args.seed,
        max_seq_length=args.max_seq_length,
        bf16=True,
        # Keep eval in bf16 to avoid fp32 logit upcast OOM at long context
        bf16_full_eval=True,
        per_device_eval_batch_size=1,
        eval_accumulation_steps=1,
        dataset_text_field="text",
        report_to=report_to,
        run_name=run_name,
        push_to_hub=True,
        hub_model_id=args.output_repo,
        save_steps=save_steps,
        save_total_limit=3,
        packing=False,
    )

    if eval_data:
        if args.num_epochs:
            training_config.eval_strategy = "epoch"
            print("  Evaluation: every epoch")
        else:
            training_config.eval_strategy = "steps"
            training_config.eval_steps = max(1, args.max_steps // 5)
            print(f"  Evaluation: every {training_config.eval_steps} steps")

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_data,
        eval_dataset=eval_data,
        args=training_config,
    )

    # Train only on the assistant response (mask the prompt/transcript).
    # Best practice for chat SFT — avoids wasting capacity learning the input.
    try:
        from unsloth.chat_templates import train_on_responses_only

        trainer = train_on_responses_only(
            trainer,
            instruction_part="<|im_start|>user\n",
            response_part="<|im_start|>assistant\n",
        )
        print("  train_on_responses_only: enabled (Qwen3 chat markers)")
    except Exception as e:
        print(f"  train_on_responses_only: skipped ({e})")

    # ── 4. Train ───────────────────────────────────────────────────────
    print(f"\n[4/5] Training for {duration_str}...")
    if args.num_epochs:
        total_est = int(steps_per_epoch * args.num_epochs)
        print(f"  (~{steps_per_epoch} steps/epoch, ~{total_est} total steps)")
    start = time.time()

    train_result = trainer.train()

    train_time = time.time() - start
    print(f"\n  Training completed in {train_time / 60:.1f} minutes")

    if train_result.metrics:
        train_loss = train_result.metrics.get("train_loss")
        if train_loss:
            print(f"  Final train loss: {train_loss:.4f}")

    if eval_data:
        print("\n  Running final evaluation...")
        try:
            eval_results = trainer.evaluate()
            eval_loss = eval_results.get("eval_loss")
            if eval_loss:
                print(f"  Final eval loss: {eval_loss:.4f}")
                if train_loss:
                    ratio = eval_loss / train_loss
                    if ratio > 1.5:
                        print(f"  Warning: eval/train ratio {ratio:.1f}x — possible overfitting")
                    else:
                        print(f"  Eval/train ratio: {ratio:.2f} — generalizes well")
        except Exception as e:
            print(f"  Warning: evaluation failed: {e}")
            print("  Continuing to save model...")

    # ── 5. Save and push ───────────────────────────────────────────────
    print("\n[5/5] Saving model...")

    if args.merge_model:
        print("  Merging LoRA weights into base model...")
        print(f"  Pushing merged model to {args.output_repo}...")
        model.push_to_hub_merged(
            args.output_repo,
            tokenizer=tokenizer,
            save_method="merged_16bit",
        )
        print(f"  Merged model: https://huggingface.co/{args.output_repo}")
    else:
        model.save_pretrained(args.save_local)
        tokenizer.save_pretrained(args.save_local)
        print(f"  Saved locally to {args.save_local}/")

        print(f"  Pushing adapter to {args.output_repo}...")
        model.push_to_hub(args.output_repo, tokenizer=tokenizer)
        print(f"  Adapter: https://huggingface.co/{args.output_repo}")

    # Update model card
    from huggingface_hub import metadata_update
    metadata_update(args.output_repo, {"datasets": [args.dataset]}, overwrite=True)
    print(f"  Model card updated with dataset: {args.dataset}")

    print("\n" + "=" * 70)
    print("Done!")
    print("=" * 70)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("=" * 70)
        print("Text LLM Fine-tuning with Unsloth (SFT)")
        print("=" * 70)
        print("\nFine-tune text LLMs on chat-format datasets (messages column).")
        print("\nFeatures:")
        print("  - ~60% less VRAM with Unsloth optimizations")
        print("  - 2x faster training")
        print("  - Epoch-based or step-based training")
        print("  - Train/eval split for overfitting detection")
        print("  - Trackio integration for monitoring")
        print("\nQuick start:")
        print("\n  uv run sft-text.py \\")
        print("      --dataset Svngoku/youtube-summarization-sft \\")
        print("      --num-epochs 3 --eval-split 0.1 \\")
        print("      --output-repo your-username/youtube-summarizer")
        print("\nHF Jobs:")
        print("\n  hf jobs uv run <script-url> \\")
        print("      --flavor a100-large --secrets HF_TOKEN --timeout 2h \\")
        print("      -- --dataset Svngoku/youtube-summarization-sft \\")
        print("         --num-epochs 3 --eval-split 0.1 \\")
        print("         --output-repo your-username/youtube-summarizer")
        print("\nFor full help: uv run sft-text.py --help")
        print("=" * 70)
        sys.exit(0)

    main()
