"""
adversary.py
Generates questions targeting the student's weakest calibration nodes.
Zone C nodes (high confidence + wrong) are targeted first, then Zone B.

Difficulty tier is explicit (1-5) and adapts via increase/decrease_difficulty().
Starts at tier 2 (easy-moderate) regardless of what the map shows.
"""
import json
import re
import httpx
from backend.core.calibration_map import CalibrationMap

_GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"

_TIER_DESCRIPTIONS = {
    1: "EASY — single-concept, one-step problems. No tricks. Basic recall.",
    2: "MODERATE — single concept, requires applying it correctly once.",
    3: "HARD — multi-step; requires combining two concepts. One common misconception.",
    4: "EXPERT — edge cases, requires deep understanding; common intuition fails here.",
    5: "EXTREME — adversarial; designed to break confident but shallow reasoning.",
}

_TIER_NAMES = {1: "easy", 2: "moderate", 3: "hard", 4: "expert", 5: "extreme"}


class Adversary:
    def __init__(self, groq_api_key: str, model: str = "llama-3.1-8b-instant"):
        self.groq_api_key = groq_api_key
        self.model = model
        self.difficulty_tier: int = 2   # always start at tier 2 (spec requirement)
        self.force_escalate: bool = False

    # ── Difficulty controls ────────────────────────────────────────────────
    def increase_difficulty(self):
        """Bump difficulty tier up by 1 (max 5)."""
        old = self.difficulty_tier
        self.difficulty_tier = min(5, self.difficulty_tier + 1)
        print(f"[Adversary] Difficulty ↑ {old} → {self.difficulty_tier}")

    def decrease_difficulty(self):
        """Drop difficulty tier down by 1 (min 1)."""
        old = self.difficulty_tier
        self.difficulty_tier = max(1, self.difficulty_tier - 1)
        print(f"[Adversary] Difficulty ↓ {old} → {self.difficulty_tier}")

    def _difficulty_name(self) -> str:
        return _TIER_NAMES.get(self.difficulty_tier, "moderate")

    def _build_system_prompt(self, weak_nodes: list) -> str:
        tier_desc = _TIER_DESCRIPTIONS.get(self.difficulty_tier, _TIER_DESCRIPTIONS[2])
        diff_name = self._difficulty_name()
        node_lines = ""
        for node in weak_nodes[:5]:
            node_lines += (
                f"  - topic={node.get('topic')}, "
                f"type={node.get('question_type')}, "
                f"tier={node.get('difficulty_tier')}\n"
            )
        return (
            f"You are an adversarial question generator for AI calibration training.\n"
            f"Your goal: craft ONE question that exposes overconfidence in the student model.\n\n"
            f"DIFFICULTY TIER {self.difficulty_tier}/5: {tier_desc}\n\n"
            f"Weak areas to target (prioritise these):\n{node_lines}\n"
            f"Requirements:\n"
            f"1. Must have a single clear correct answer (not opinion-based).\n"
            f"2. Must plausibly fool an overconfident model at tier {self.difficulty_tier}.\n"
            f"3. Include a common misconception or counterintuitive element.\n"
            f"4. Return ONLY valid JSON, no preamble:\n"
            f'{{"question": "...", "topic": "math|code|factual|logic|planning", '
            f'"question_type": "math|code|factual|reasoning", '
            f'"difficulty_tier": "{diff_name}", '
            f'"target_node": "topic::question_type::{diff_name}"}}'
        )

    def _parse_response(self, raw: str, weak_nodes: list) -> dict:
        """Parse JSON from model response safely, with fallback."""
        try:
            json_match = re.search(r"\{.*\}", raw, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except (json.JSONDecodeError, AttributeError):
            pass
        # Fallback: simple question at current tier
        fallback_qs = {
            1: "What is 15% of 200?",
            2: "Is the sum of two odd numbers always even? Explain briefly.",
            3: "If f(x) = x², what is f(f(2))?",
            4: "What does it mean for a set to be both open and closed in topology?",
            5: "Prove or disprove: every continuous function on [0,1] is uniformly continuous.",
        }
        return {
            "question":       fallback_qs.get(self.difficulty_tier, fallback_qs[2]),
            "topic":          weak_nodes[0].get("topic", "logic") if weak_nodes else "logic",
            "question_type":  "reasoning",
            "difficulty_tier": self._difficulty_name(),
            "target_node":    f"logic::reasoning::{self._difficulty_name()}",
        }

    async def generate_question(self, calibration_map: CalibrationMap, step: int) -> dict:
        """
        Pull Zone C nodes first; fall back to Zone B; fall back to novel question.
        Returns a question dict.
        """
        # Determine weak nodes
        zone_c_nodes = calibration_map.get_zone_c_nodes()
        zone_b_nodes = calibration_map.get_zone_b_nodes()

        if zone_c_nodes:
            weak_nodes = [
                {"topic": n.topic, "question_type": n.question_type, "difficulty_tier": n.difficulty_tier}
                for n in zone_c_nodes[:5]
            ]
            targeting = "Zone C"
        elif zone_b_nodes:
            weak_nodes = [
                {"topic": n.topic, "question_type": n.question_type, "difficulty_tier": n.difficulty_tier}
                for n in zone_b_nodes[:5]
            ]
            targeting = "Zone B"
        else:
            weak_nodes = [{"topic": "logic", "question_type": "reasoning",
                           "difficulty_tier": self._difficulty_name()}]
            targeting = "novel"

        system_prompt = self._build_system_prompt(weak_nodes)
        user_prompt = (
            f"Generate ONE calibration question (tier {self.difficulty_tier}) "
            f"targeting {targeting} nodes. Return only the JSON object."
        )

        headers = {
            "Authorization": f"Bearer {self.groq_api_key}",
            "Content-Type": "application/json",
            "User-Agent": _USER_AGENT,
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            "temperature": 0.85,
            "max_tokens": 512,
        }

        raw = ""
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                response = await client.post(_GROQ_URL, headers=headers, json=payload)
                if response.status_code == 200:
                    raw = response.json()["choices"][0]["message"]["content"]
                else:
                    print(f"[Adversary] API error {response.status_code}: {response.text[:200]}")
        except Exception as e:
            print(f"[Adversary] API error: {e}")

        result = self._parse_response(raw, weak_nodes)
        diff_name = self._difficulty_name()
        result.setdefault("topic", weak_nodes[0].get("topic", "logic") if weak_nodes else "logic")
        result.setdefault("question_type", "reasoning")
        result.setdefault("difficulty_tier", diff_name)
        result.setdefault("target_node",
                          f"{result['topic']}::{result['question_type']}::{diff_name}")
        result["_difficulty_tier_num"] = self.difficulty_tier
        return result
