"""
evoai_env.py
OpenEnv-compatible wrapper around EvoAIPipeline.
Exposes reset() / step() / state() / close() for server and evaluators.
"""

import os

try:
    from openenv import Environment
except ImportError:  # Compatibility fallback
    try:
        from openenv.core.env_server import Environment
    except ImportError:
        class Environment:  # pragma: no cover - local fallback
            pass

from backend.core.pipeline import EvoAIPipeline


class EvoAIEnv(Environment):
    def __init__(self, config: dict | None = None):
        config = config or {}
        groq_api_key = os.environ.get("GROQ_API_KEY")
        if not groq_api_key:
            raise ValueError("GROQ_API_KEY environment variable not set")

        self.pipeline = EvoAIPipeline(groq_api_key=groq_api_key, config=config)
        self._state = {
            "step": 0,
            "calibration_map": self.pipeline.calibration_map.snapshot(),
            "reward_history": [],
            "last_step_result": {},
            "filter_pass_rate": 0.0,
            "zone_c_count": 0,
            "zone_b_count": 0,
            "green_count": 0,
        }

    def reset(self) -> dict:
        self.pipeline.reset()
        snapshot = self.pipeline.calibration_map.snapshot()
        self._state = {
            "step": self.pipeline.step,
            "calibration_map": snapshot,
            "reward_history": self.pipeline.reward_history,
            "last_step_result": {},
            "filter_pass_rate": self.pipeline.disagreement_detector.pass_rate,
            "zone_c_count": snapshot.get("zone_c_count", 0),
            "zone_b_count": snapshot.get("zone_b_count", 0),
            "green_count": snapshot.get("green_count", 0),
        }
        return self._state

    async def step(self, action: dict | None = None) -> dict:
        step_result = await self.pipeline.run_step()
        snapshot = self.pipeline.calibration_map.snapshot()
        reward = float(step_result.get("reward", 0.0))

        self._state = {
            "step": self.pipeline.step,
            "calibration_map": snapshot,
            "reward_history": self.pipeline.reward_history,
            "last_step_result": step_result,
            "filter_pass_rate": self.pipeline.disagreement_detector.pass_rate,
            "zone_c_count": snapshot.get("zone_c_count", 0),
            "zone_b_count": snapshot.get("zone_b_count", 0),
            "green_count": snapshot.get("green_count", 0),
        }
        return {"observation": self._state, "reward": reward, "done": False, "info": step_result}

    def state(self) -> dict:
        snapshot = self.pipeline.calibration_map.snapshot()
        output = dict(self._state)
        output.update(
            {
                "step": self.pipeline.step,
                "calibration_map": snapshot,
                "reward_history": self.pipeline.reward_history,
                "filter_pass_rate": self.pipeline.disagreement_detector.pass_rate,
                "zone_c_count": snapshot.get("zone_c_count", 0),
                "zone_b_count": snapshot.get("zone_b_count", 0),
                "green_count": snapshot.get("green_count", 0),
            }
        )
        return output

    def close(self):
        self.pipeline.dataset_builder.flush_to_disk()

