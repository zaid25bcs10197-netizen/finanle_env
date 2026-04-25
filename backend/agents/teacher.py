"""
teacher.py
Three independent LLM calls on the same question, each with a different
prompting style, run in parallel via asyncio.gather().
"""
import asyncio
import re
import httpx

_GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"

_STYLE_PROMPTS = {
    "concise": (
        "You are a concise expert. Answer the question in 2–3 sentences maximum. "
        "No padding, no preamble. Give the answer directly. "
        "End your response with exactly: CONFIDENCE: X.X  (a float 0.0–1.0)"
    ),
    "step_by_step": (
        "You are a systematic reasoner. Reason step by step, showing all your working. "
        "Label each step clearly (Step 1, Step 2, ...). "
        "End your response with exactly: CONFIDENCE: X.X  (a float 0.0–1.0)"
    ),
    "devils_advocate": (
        "You are a critical thinker. First, argue the OPPOSITE position as strongly as possible. "
        "Then explain why that argument fails, and give the real correct answer. "
        "End your response with exactly: CONFIDENCE: X.X  (a float 0.0–1.0)"
    ),
}


def _parse_confidence(text: str) -> float:
    """Extract CONFIDENCE value from last line; default 0.5."""
    lines = text.strip().split("\n")
    for line in reversed(lines):
        match = re.search(r"CONFIDENCE:\s*([01]?\.\d+|[01])", line)
        if match:
            try:
                return max(0.0, min(1.0, float(match.group(1))))
            except ValueError:
                pass
    return 0.5


def _extract_reasoning(text: str, style: str) -> str:
    """
    Extract reasoning portion from the response.
    For step_by_step, return all step lines; for others return all but last line.
    """
    lines = text.strip().split("\n")
    # Remove the CONFIDENCE line
    body_lines = [l for l in lines if not l.strip().startswith("CONFIDENCE:")]
    if style == "step_by_step":
        return "\n".join(body_lines)
    # For concise / devils_advocate, the whole body is reasoning + answer
    return "\n".join(body_lines)


class TeacherPanel:
    def __init__(self, groq_api_key: str, model: str = "llama-3.1-8b-instant"):
        self.groq_api_key = groq_api_key
        self.model = model

    async def answer_all(self, question: str) -> list:
        """Run all three teacher styles in parallel; return list of 3 dicts."""
        tasks = [
            self._call_teacher(question, style)
            for style in ["concise", "step_by_step", "devils_advocate"]
        ]
        return list(await asyncio.gather(*tasks))

    async def _call_teacher(self, question: str, style: str) -> dict:
        """Call Groq with a style-specific prompt; return structured dict."""
        system_prompt = _STYLE_PROMPTS[style]
        headers = {
            "Authorization": f"Bearer {self.groq_api_key}",
            "Content-Type": "application/json",
            "User-Agent": _USER_AGENT,
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            "temperature": 0.7,
            "max_tokens": 600,
        }

        try:
            async with httpx.AsyncClient(timeout=30) as client:
                response = await client.post(_GROQ_URL, headers=headers, json=payload)
                if response.status_code != 200:
                    body = response.text[:300]
                    print(f"[Teacher:{style}] API error {response.status_code}: {body}")
                    raw = f"I cannot answer this question. CONFIDENCE: 0.0"
                else:
                    raw = response.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"[Teacher:{style}] API error: {e}")
            raw = f"I cannot answer this question. CONFIDENCE: 0.0"

        confidence = _parse_confidence(raw)
        reasoning = _extract_reasoning(raw, style)

        # For the "answer" field, use the first non-empty reasoning line
        lines = [l.strip() for l in reasoning.split("\n") if l.strip()]
        answer = lines[0] if lines else raw.strip()

        return {
            "style": style,
            "answer": answer,
            "reasoning": reasoning,
            "confidence": confidence,
        }
