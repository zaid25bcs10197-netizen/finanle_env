"""
pipeline.py
Master orchestrator for the EvoAI Lab training loop.
Runs: adversary → teachers → disagreement filter → verifier →
calibration probe → critic → judge → reward → dataset → loop.

Adaptive difficulty:
  pass_rate < 0.30 for 3 consecutive non-skipped steps → adversary.decrease_difficulty()
  pass_rate > 0.70 for 3 consecutive non-skipped steps → adversary.increase_difficulty()
"""
import asyncio
import logging

from backend.agents.adversary import Adversary
from backend.agents.teacher import TeacherPanel
from backend.agents.calibration_probe import CalibrationProbe
from backend.agents.critic import Critic
from backend.agents.judge import Judge
from backend.core.disagreement import DisagreementDetector
from backend.core.verifier import Verifier
from backend.core.calibration_map import CalibrationMap
from backend.core.reward import RewardCalculator
from backend.core.dataset_builder import DatasetBuilder

logger = logging.getLogger(__name__)

# Adaptive difficulty thresholds
_PASS_RATE_TOO_LOW  = 0.30   # < 30% passing → decrease difficulty
_PASS_RATE_TOO_HIGH = 0.70   # > 70% passing → increase difficulty
_ADAPT_WINDOW       = 3      # consecutive real steps before adapting


class EvoAIPipeline:
    def __init__(self, groq_api_key: str, config: dict = None):
        if config is None:
            config = {}

        self.groq_api_key = groq_api_key
        self.config = config

        # ── Agents ─────────────────────────────────────────────────────────
        self.adversary       = Adversary(groq_api_key)      # starts at tier 2
        self.teacher_panel   = TeacherPanel(groq_api_key)
        self.calibration_probe = CalibrationProbe(groq_api_key)
        self.critic          = Critic(groq_api_key)
        self.judge           = Judge(groq_api_key)

        # ── Core ───────────────────────────────────────────────────────────
        self.disagreement_detector = DisagreementDetector(
            threshold=config.get("disagreement_threshold", 0.70)
        )
        self.verifier = Verifier(
            groq_api_key,
            faiss_index_path=config.get("faiss_index_path", "eval/faiss_index"),
        )
        self.calibration_map     = CalibrationMap()
        self.reward_calculator   = RewardCalculator()
        self.dataset_builder     = DatasetBuilder(
            output_dir=config.get("output_dir", "data/"),
            eval_path=config.get("eval_path", "eval/held_out_eval.json"),
        )

        # Attach calibration map to probe so it can look up prev_zone
        self.calibration_probe.attach_map(self.calibration_map)

        # ── State ──────────────────────────────────────────────────────────
        self.step = 0
        self.real_step = 0                  # non-skipped steps only
        self.reward_history: list = []
        self.filter_pass_rate_history: list = []

        # Adaptive difficulty tracking
        self._low_pass_streak  = 0          # consecutive real steps with low pass rate
        self._high_pass_streak = 0          # consecutive real steps with high pass rate

    async def run_step(self) -> dict:
        """Execute one full training step. Returns a result dict."""
        # Step 1: Adversary generates a targeted question
        question_data = await self.adversary.generate_question(
            self.calibration_map, self.step
        )

        # Step 2: Three teachers answer in parallel
        teacher_outputs = await self.teacher_panel.answer_all(question_data["question"])

        # Step 3: Disagreement filter
        passed = self.disagreement_detector.filter(teacher_outputs)
        pass_rate = self.disagreement_detector.pass_rate

        if not passed:
            logger.info(f"[Step {self.step}] Skipped — teachers agree (pass_rate={pass_rate:.2f})")
            self.step += 1
            return {
                "skipped":    True,
                "reason":     "teachers_agree",
                "step":       self.step - 1,
                "pass_rate":  pass_rate,
                "difficulty_tier": self.adversary.difficulty_tier,
            }

        # ── Real step from here ────────────────────────────────────────────

        # Step 4: Verifier labels each teacher's answer
        verified = await self.verifier.verify_all(question_data, teacher_outputs)

        # Step 5: Calibration probe — captures prev_zone BEFORE update, then updates map
        probe_result = await self.calibration_probe.probe(
            question=question_data["question"],
            correct_answer=verified["gold_label"],
            topic=question_data.get("topic", "logic"),
            question_type=question_data.get("question_type", "reasoning"),
            difficulty_tier=question_data.get("difficulty_tier", "moderate"),
            calibration_map=self.calibration_map,
        )

        # Step 6a: Critic evaluates reasoning quality
        critic_scores = await self.critic.evaluate_all(
            question_data["question"], teacher_outputs
        )

        # Step 6b: Judge synthesises gold answer + failure correction
        judgment = await self.judge.synthesise(
            question=question_data["question"],
            teacher_outputs=teacher_outputs,
            verified_labels=verified["labels"],
            probe_result=probe_result,
            critic_scores=critic_scores,
        )

        # Step 7: Compute reward (with training_step for warmup scaling)
        reward = self.reward_calculator.compute(
            probe_result,
            judgment,
            critic_scores,
            training_step=self.real_step,
        )

        # Step 8: Persist training pair — also save Zone B failures
        zone = probe_result.get("zone", "zone_b")
        is_valid = judgment.get("is_valid_pair", False)
        is_learning_moment = is_valid and (
            not probe_result.get("is_correct", True)   # wrong answer = learning moment
            or zone in ("zone_c", "zone_b")
        )
        if is_learning_moment:
            self.dataset_builder.add_training_pair(
                judgment, reward,
                zone=zone,
                confidence=probe_result.get("confidence", 5),
                is_correct=probe_result.get("is_correct", False),
            )

        # Track reward history
        self.reward_history.append({
            "step":        self.step,
            "reward":      reward["total"],
            "is_positive": reward["is_positive"],
        })

        # ── Adaptive difficulty based on pass_rate ─────────────────────────
        self.real_step += 1
        if pass_rate < _PASS_RATE_TOO_LOW:
            self._low_pass_streak  += 1
            self._high_pass_streak  = 0
        elif pass_rate > _PASS_RATE_TOO_HIGH:
            self._high_pass_streak += 1
            self._low_pass_streak   = 0
        else:
            self._low_pass_streak   = 0
            self._high_pass_streak  = 0

        if self._low_pass_streak >= _ADAPT_WINDOW:
            self.adversary.decrease_difficulty()
            self._low_pass_streak = 0

        if self._high_pass_streak >= _ADAPT_WINDOW:
            self.adversary.increase_difficulty()
            self._high_pass_streak = 0

        # Flush dataset every 50 real steps
        if self.real_step > 0 and self.real_step % 50 == 0:
            self.dataset_builder.flush_to_disk()
            logger.info(f"[Step {self.step}] Dataset flushed to disk.")

        self.step += 1
        map_snapshot = self.calibration_map.snapshot()

        return {
            "skipped":          False,
            "step":             self.step - 1,
            "question":         question_data["question"],
            "question_data":    question_data,
            "teacher_outputs":  teacher_outputs,
            "verified":         verified,
            "probe_result":     probe_result,
            "critic_scores":    critic_scores,
            "judgment":         judgment,
            "reward":           reward["total"],
            "reward_breakdown": reward["breakdown"],
            "is_positive":      reward["is_positive"],
            "calibration_map":  map_snapshot,
            "zone_counts": {
                "zone_c": map_snapshot.get("zone_c_count", 0),
                "zone_b": map_snapshot.get("zone_b_count", 0),
                "green":  map_snapshot.get("green_count", 0),
            },
            "pass_rate":         pass_rate,
            "difficulty_tier":   self.adversary.difficulty_tier,
            # For WebSocket failure feed
            "failure": {
                "topic":           judgment.get("topic", ""),
                "question_type":   judgment.get("question_type", ""),
                "difficulty_tier": judgment.get("difficulty_tier", ""),
                "failure_answer":  judgment.get("failure_answer", ""),
                "correction":      judgment.get("correction", ""),
                "zone":            zone,
                "confidence":      probe_result.get("confidence", 5),
                "is_correct":      probe_result.get("is_correct", False),
            } if is_learning_moment else None,
        }

    async def run_loop(self, max_steps: int = 1000):
        """Run the training loop up to max_steps steps."""
        logger.info(f"[Pipeline] Starting training loop for {max_steps} steps.")
        for _ in range(max_steps):
            try:
                result = await self.run_step()
                if result.get("skipped"):
                    logger.info(f"  → skipped (reason: {result.get('reason')})")
                else:
                    logger.info(
                        f"  → step={result['step']} "
                        f"reward={result['reward']:.3f} "
                        f"zone={result['probe_result'].get('zone','?')} "
                        f"tier={result['difficulty_tier']}"
                    )
            except Exception as e:
                logger.error(f"[Pipeline] Step error: {e}", exc_info=True)

        self.dataset_builder.flush_to_disk()
        logger.info("[Pipeline] Training loop complete. Dataset flushed.")

    def reset(self):
        """Reset step counter, calibration map, reward history, and difficulty."""
        self.step             = 0
        self.real_step        = 0
        self.reward_history   = []
        self.filter_pass_rate_history = []
        self._low_pass_streak  = 0
        self._high_pass_streak = 0
        self.calibration_map.reset()
        self.adversary.difficulty_tier = 2    # reset to tier 2
        self.adversary.force_escalate = False
        logger.info("[Pipeline] Reset complete.")
