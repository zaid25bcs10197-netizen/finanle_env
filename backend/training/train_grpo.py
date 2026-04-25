"""
train_grpo.py
GRPO fine-tuning of Llama-3-8B using the EvoAI Lab dataset.
Uses HuggingFace TRL GRPOTrainer.
Positive sample: gold_answer (chosen)
Contrastive negative: failure_correction (rejected)
Reward: from EvoAI dual-axis reward function
"""
import json
import sys
import os
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOTrainer, GRPOConfig

_DATA_PATH = "data/training_pairs.jsonl"
_REWARD_LOG_PATH = "data/reward_log.json"
_MODEL_ID = os.environ.get("EVOAI_BASE_MODEL", "meta-llama/Meta-Llama-3-8B")
_OUTPUT_DIR = "./evoai-grpo-output"


def load_dataset_from_disk(path: str = _DATA_PATH) -> Dataset:
    """
    Read JSONL training pairs and convert to HuggingFace Dataset.
    Exits gracefully if file doesn't exist or is empty.
    """
    data_path = Path(path)
    if not data_path.exists():
        print(
            f"[train_grpo] ERROR: Training data not found at '{path}'.\n"
            "Run the EvoAI Lab training loop first to generate data:\n"
            "  uvicorn app:app --reload  (then trigger steps via the UI or /api/run-steps)"
        )
        sys.exit(1)

    records = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[train_grpo] Warning: skipping malformed line: {e}")

    if not records:
        print(f"[train_grpo] ERROR: No valid records found in '{path}'. Cannot train.")
        sys.exit(1)

    print(f"[train_grpo] Loaded {len(records)} training pairs from {path}")

    # Ensure required columns exist; fill missing with empty strings
    cleaned = []
    for r in records:
        cleaned.append({
            "prompt": r.get("prompt", ""),
            "chosen": r.get("chosen", ""),
            "rejected": r.get("rejected", ""),
            "reward": float(r.get("reward", 0.0)),
        })

    return Dataset.from_list(cleaned)


def reward_function(completions, **kwargs) -> list:
    """
    Reward function for GRPOTrainer.
    Uses row-level reward values from the training batch when available.
    Falls back to 0.0 if no reward column is provided.
    """
    raw_rewards = kwargs.get("reward")
    if raw_rewards is None:
        return [0.0 for _ in completions]

    if hasattr(raw_rewards, "tolist"):
        values = raw_rewards.tolist()
    elif isinstance(raw_rewards, (int, float)):
        values = [float(raw_rewards)]
    else:
        values = list(raw_rewards)

    normalized = []
    for value in values:
        try:
            normalized.append(float(value))
        except (TypeError, ValueError):
            normalized.append(0.0)

    if len(normalized) < len(completions):
        normalized.extend([0.0] * (len(completions) - len(normalized)))
    return normalized[: len(completions)]


def main():
    print(f"[train_grpo] Loading base model: {_MODEL_ID}")
    print(f"[train_grpo] CUDA available: {torch.cuda.is_available()}")

    # ── Load dataset ───────────────────────────────────────────────────────
    dataset = load_dataset_from_disk(_DATA_PATH)

    # ── Load model and tokenizer ───────────────────────────────────────────
    # Use 4-bit quantisation if bitsandbytes is available (for Colab / limited GPU)
    load_kwargs = {
        "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
        "device_map": "auto" if torch.cuda.is_available() else None,
    }
    try:
        import bitsandbytes  # noqa: F401
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        print("[train_grpo] 4-bit quantisation enabled via bitsandbytes.")
    except ImportError:
        print("[train_grpo] bitsandbytes not available — loading in full precision.")

    tokenizer = AutoTokenizer.from_pretrained(_MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(_MODEL_ID, trust_remote_code=True, **load_kwargs)

    # ── GRPO config ────────────────────────────────────────────────────────
    grpo_config = GRPOConfig(
        output_dir=_OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-5,
        save_steps=50,
        logging_steps=10,
        report_to="none",
        remove_unused_columns=False,
    )

    # ── Trainer ────────────────────────────────────────────────────────────
    trainer = GRPOTrainer(
        model=model,
        config=grpo_config,
        train_dataset=dataset,
        reward_funcs=reward_function,
        processing_class=tokenizer,
    )

    print("[train_grpo] Starting GRPO training...")
    trainer.train()

    # ── Save final model ───────────────────────────────────────────────────
    final_dir = f"{_OUTPUT_DIR}/final"
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"[train_grpo] Model saved to {final_dir}")

    # ── Post-training summary ──────────────────────────────────────────────
    reward_log = []
    if Path(_REWARD_LOG_PATH).exists():
        try:
            with open(_REWARD_LOG_PATH, "r", encoding="utf-8") as f:
                reward_log = json.load(f)
        except (json.JSONDecodeError, OSError):
            pass

    if reward_log:
        rewards = [r.get("reward", 0.0) for r in reward_log]
        mean_reward = sum(rewards) / len(rewards)
        variance = sum((r - mean_reward) ** 2 for r in rewards) / len(rewards)
        std_reward = variance ** 0.5
        positive_count = sum(1 for r in reward_log if r.get("is_positive", False))

        print(f"\n{'='*50}")
        print(f"  EvoAI Lab — GRPO Training Summary")
        print(f"{'='*50}")
        print(f"  Training pairs:  {len(dataset)}")
        print(f"  Mean reward:     {mean_reward:.4f}")
        print(f"  Reward std:      {std_reward:.4f}")
        print(f"  Positive steps:  {positive_count}/{len(reward_log)}")
        print(f"  Model output:    {final_dir}")
        print(f"{'='*50}")
    else:
        print("[train_grpo] No reward log found — skipping summary statistics.")


if __name__ == "__main__":
    main()
