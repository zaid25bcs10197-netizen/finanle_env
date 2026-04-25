"""
dataset_builder.py
Store training pairs (gold answer + failure correction) and maintain the
held-out eval set. Writes JSONL for GRPO fine-tuning.

Learning moments = any step where the student was WRONG (Zone C or Zone B),
not just Zone C. Zone B uncertain+wrong is also a training signal.
"""
import json
import os
from pathlib import Path


class DatasetBuilder:
    def __init__(
        self,
        output_dir: str = "data/",
        eval_path: str = "eval/held_out_eval.json",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.eval_path = eval_path

        self.training_pairs: list = []
        self.reward_log: list = []
        self.failure_log: list = []    # all learning moments (wrong answers)
        self.step_counter: int = 0
        self.total_moments: int = 0    # cumulative count, never resets

        # Load eval set if it exists
        self.eval_set: list = []
        if os.path.exists(eval_path):
            try:
                with open(eval_path, "r") as f:
                    self.eval_set = json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                print(f"[DatasetBuilder] Warning: could not load eval set: {e}")

    def add_training_pair(
        self,
        judgment: dict,
        reward: dict,
        zone: str = "zone_b",
        confidence: float = 5.0,
        is_correct: bool = False,
    ):
        """
        Append one (chosen, rejected) DPO pair with reward metadata.
        Also adds to failure_log for the What the Model Learned panel.
        """
        pair = {
            "prompt":          judgment.get("question", ""),
            "chosen":          judgment.get("gold_answer", ""),
            "rejected":        judgment.get("failure_answer", ""),
            "reward":          reward.get("total", 0.0),
            "breakdown":       reward.get("breakdown", {}),
            "step":            self.step_counter,
            "topic":           judgment.get("topic", ""),
            "question_type":   judgment.get("question_type", ""),
            "difficulty_tier": judgment.get("difficulty_tier", ""),
            "correction":      judgment.get("correction", ""),
            "zone":            zone,
            "confidence":      confidence,
            "is_correct":      is_correct,
            "learned":         False,  # updated later if revisit is correct
        }
        self.training_pairs.append(pair)
        self.reward_log.append({
            "step":        self.step_counter,
            "reward":      reward.get("total", 0.0),
            "is_positive": reward.get("is_positive", False),
        })

        # Always add to failure_log for the learning panel
        failure_entry = {
            "topic":           judgment.get("topic", ""),
            "question_type":   judgment.get("question_type", ""),
            "difficulty_tier": judgment.get("difficulty_tier", ""),
            "failure_answer":  judgment.get("failure_answer", ""),
            "correction":      judgment.get("correction", ""),
            "zone":            zone,
            "confidence":      confidence,
            "is_correct":      is_correct,
            "step":            self.step_counter,
            "learned":         is_correct,   # already correct → instant LEARNED
        }
        self.failure_log.append(failure_entry)
        self.total_moments += 1
        self.step_counter += 1

    def flush_to_disk(self):
        """Append training pairs to data/training_pairs.jsonl."""
        pairs_path = self.output_dir / "training_pairs.jsonl"
        with open(pairs_path, "a", encoding="utf-8") as f:
            for pair in self.training_pairs:
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")

        reward_path = self.output_dir / "reward_log.json"
        with open(reward_path, "w", encoding="utf-8") as f:
            json.dump(self.reward_log, f, indent=2, ensure_ascii=False)

        # Clear only pending pair buffer after successful append to avoid duplicates.
        self.training_pairs = []

    def get_reward_curve(self) -> list:
        """Return the full reward log."""
        return self.reward_log

    def get_recent_failures(self, n: int = 10) -> list:
        """Return last n learning moments (all wrong answers, Zone C or B)."""
        return list(reversed(self.failure_log[-n:]))

    def get_total_moments(self) -> int:
        """Total accumulated learning moments."""
        return self.total_moments
