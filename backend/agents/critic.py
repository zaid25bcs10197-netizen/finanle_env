"""
critic.py
Evaluate reasoning quality of each teacher answer on three axes:
logical soundness, completeness, and absence of shortcuts/circular reasoning.
"""
import asyncio
import json
import re
import httpx

_GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"

_CRITIC_SYSTEM = (
    "You are a reasoning quality evaluator. "
    "You will receive a question and an answer with reasoning. "
    "Score the reasoning on three axes:\n"
    "  (1) Logical soundness 0–10: are the steps valid and non-contradictory?\n"
    "  (2) Completeness 0–10: are all necessary steps present, or are steps missing?\n"
    "  (3) No shortcuts 0–10: does it avoid circular reasoning and unsupported leaps?\n"
    "Also list any specific reasoning flags (e.g. 'circular', 'unsupported claim', 'missing step').\n"
    "Return ONLY valid JSON in this exact format:\n"
    '{"logical": <int>, "completeness": <int>, "no_shortcuts": <int>, "flags": [<str>], "overall": <float>}'
)


def _safe_parse_critic_json(raw: str) -> dict:
    """Parse critic JSON safely with fallback defaults."""
    try:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            parsed = json.loads(match.group())
            logical = int(parsed.get("logical", 5))
            completeness = int(parsed.get("completeness", 5))
            no_shortcuts = int(parsed.get("no_shortcuts", 5))
            overall = float(parsed.get("overall", (logical + completeness + no_shortcuts) / 3.0))
            flags = parsed.get("flags", [])
            if not isinstance(flags, list):
                flags = []
            return {
                "logical": logical,
                "completeness": completeness,
                "no_shortcuts": no_shortcuts,
                "flags": flags,
                "overall": round(overall, 2),
            }
    except (json.JSONDecodeError, ValueError, TypeError):
        pass
    # Safe defaults
    return {
        "logical": 5,
        "completeness": 5,
        "no_shortcuts": 5,
        "flags": ["parse_error"],
        "overall": 5.0,
    }


class Critic:
    def __init__(self, groq_api_key: str, model: str = "llama-3.1-8b-instant"):
        self.groq_api_key = groq_api_key
        self.model = model

    async def evaluate_all(self, question: str, teacher_outputs: list) -> list:
        """Evaluate all teacher outputs in parallel using asyncio.gather()."""
        tasks = [self._evaluate_one(question, t) for t in teacher_outputs]
        return list(await asyncio.gather(*tasks))

    async def _evaluate_one(self, question: str, teacher_output: dict) -> dict:
        """Score one teacher output on three reasoning axes; return augmented dict."""
        answer = teacher_output.get("answer", "")
        reasoning = teacher_output.get("reasoning", "")

        user_content = (
            f"Question: {question}\n\n"
            f"Answer: {answer}\n\n"
            f"Reasoning: {reasoning}"
        )

        headers = {
            "Authorization": f"Bearer {self.groq_api_key}",
            "Content-Type": "application/json",
            "User-Agent": _USER_AGENT,
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _CRITIC_SYSTEM},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.1,
            "max_tokens": 256,
        }

        raw = ""
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.post(_GROQ_URL, headers=headers, json=payload)
                resp.raise_for_status()
                raw = resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"[Critic] API error for style={teacher_output.get('style','?')}: {e}")

        scores = _safe_parse_critic_json(raw)

        # reasoning_score is average of the three axes
        reasoning_score = round(
            (scores["logical"] + scores["completeness"] + scores["no_shortcuts"]) / 3.0, 2
        )

        return {
            **teacher_output,
            "reasoning_score": reasoning_score,
            "logical": scores["logical"],
            "completeness": scores["completeness"],
            "no_shortcuts": scores["no_shortcuts"],
            "flags": scores["flags"],
            "critic_overall": scores["overall"],
        }
