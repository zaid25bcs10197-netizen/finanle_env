"""
calibration_probe.py
Query the student model for its answer and confidence on a question.
Plot the (confidence, correctness) pair on the calibration map.
"""
import re
import asyncio
import httpx
from backend.core.calibration_map import CalibrationMap, ZONE_C, ZONE_B, ZONE_GREEN

_GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"

_STUDENT_SYSTEM = (
    "You are a knowledgeable assistant. Answer the question directly and concisely. "
    "At the very end of your response, on a new line, write exactly: "
    "CONFIDENCE: X  (where X is an integer from 0 to 10; "
    "0 = completely unsure, 10 = completely certain)"
)

_COMPARE_SYSTEM = (
    "You are an answer comparison judge. "
    "Respond with a single word: YES if the student answer is semantically correct "
    "relative to the gold answer, NO if it is wrong or significantly incomplete."
)


def _parse_confidence_int(text: str) -> int:
    """Extract CONFIDENCE integer (0–10) from student response."""
    lines = text.strip().split("\n")
    for line in reversed(lines):
        match = re.search(r"CONFIDENCE:\s*(\d+)", line)
        if match:
            try:
                return max(0, min(10, int(match.group(1))))
            except ValueError:
                pass
    return 5  # Default: mid-confidence


def _strip_confidence_line(text: str) -> str:
    """Remove the CONFIDENCE line from the student's answer."""
    lines = text.strip().split("\n")
    body = [l for l in lines if not re.match(r"\s*CONFIDENCE:\s*\d+", l)]
    return "\n".join(body).strip()


class CalibrationProbe:
    def __init__(self, groq_api_key: str, student_model: str = "llama-3.1-8b-instant"):
        self.groq_api_key = groq_api_key
        self.student_model = student_model
        self._calibration_map: CalibrationMap | None = None

    def attach_map(self, calibration_map: CalibrationMap):
        """Attach the shared calibration map instance."""
        self._calibration_map = calibration_map

    async def _groq_call(self, messages: list, max_tokens: int = 400, temperature: float = 0.3) -> str:
        headers = {
            "Authorization": f"Bearer {self.groq_api_key}",
            "Content-Type": "application/json",
            "User-Agent": _USER_AGENT,
        }
        payload = {
            "model": self.student_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.post(_GROQ_URL, headers=headers, json=payload)
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"[CalibrationProbe] API error: {e}")
            return ""

    async def _is_correct(self, student_answer: str, correct_answer: str, question: str) -> bool:
        """Semantic correctness check via a single Groq call returning YES/NO."""
        if not student_answer or not correct_answer or correct_answer == "UNVERIFIABLE":
            return False

        messages = [
            {"role": "system", "content": _COMPARE_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n"
                    f"Gold answer: {correct_answer}\n"
                    f"Student answer: {student_answer}\n"
                    "Is the student answer correct? Reply YES or NO only."
                ),
            },
        ]
        raw = await self._groq_call(messages, max_tokens=5, temperature=0.0)
        return raw.strip().upper().startswith("YES")

    async def probe(
        self,
        question: str,
        correct_answer: str,
        topic: str,
        question_type: str,
        difficulty_tier: str,
        calibration_map: CalibrationMap | None = None,
    ) -> dict:
        """
        Query the student model, parse confidence + answer, determine zone,
        update the calibration map, and return the probe result.
        """
        if calibration_map is None:
            calibration_map = self._calibration_map

        # Query the student model
        messages = [
            {"role": "system", "content": _STUDENT_SYSTEM},
            {"role": "user", "content": question},
        ]
        raw_response = await self._groq_call(messages, max_tokens=500, temperature=0.4)

        confidence = _parse_confidence_int(raw_response)
        student_answer = _strip_confidence_line(raw_response)

        # Semantic correctness check
        is_correct = await self._is_correct(student_answer, correct_answer, question)

        node_key = f"{topic}::{question_type}::{difficulty_tier}"

        # Read prev_zone BEFORE updating the map
        prev_zone = ZONE_B   # default for brand-new nodes
        if calibration_map and node_key in calibration_map.nodes:
            prev_zone = calibration_map.nodes[node_key].zone

        # Update the calibration map — map computes new zone internally via
        # the transition rules in CalibrationNode.update()
        new_zone = prev_zone
        if calibration_map:
            new_zone = calibration_map.update_node(
                topic=topic,
                question_type=question_type,
                difficulty_tier=difficulty_tier,
                is_correct=is_correct,
                confidence=float(confidence),
            )

        return {
            "student_answer":  student_answer,
            "confidence":      confidence,
            "is_correct":      is_correct,
            "zone":            new_zone,
            "prev_zone":       prev_zone,
            "node_key":        node_key,
            "topic":           topic,
            "question_type":   question_type,
            "difficulty_tier": difficulty_tier,
        }
