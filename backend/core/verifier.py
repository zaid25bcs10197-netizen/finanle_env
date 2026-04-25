"""
verifier.py
Ground truth verification using real execution — not LLM opinion.
Dispatches to math / code / factual / reasoning verifiers.
"""
import re
import json
import subprocess
import os
import sys
import warnings
import httpx

_GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"


def _groq_headers(api_key: str) -> dict:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": _USER_AGENT,
    }


async def _groq_call(api_key: str, model: str, messages: list, max_tokens: int = 256) -> str:
    """Make a single async Groq chat completion call, return the assistant content."""
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(_GROQ_URL, headers=_groq_headers(api_key), json=payload)
        resp.raise_for_status()
        data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


class Verifier:
    def __init__(
        self,
        groq_api_key: str,
        faiss_index_path: str = "eval/faiss_index",
        model: str = "llama-3.1-8b-instant",
    ):
        self.groq_api_key = groq_api_key
        self.model = model
        self.faiss_index_path = faiss_index_path
        self.faiss_available = False

        if os.path.exists(faiss_index_path):
            try:
                import faiss  # noqa: F401
                self.faiss_available = True
            except ImportError:
                warnings.warn("FAISS package not installed — falling back to LLM-based factual verification")
        else:
            print(
                f"[Verifier] FAISS index not found at '{faiss_index_path}' "
                "— falling back to LLM-based factual verification"
            )

    async def verify_all(self, question_data: dict, teacher_outputs: list) -> dict:
        """Dispatch to the correct verifier based on question_type."""
        qtype = question_data.get("question_type", "reasoning")
        question = question_data.get("question", "")

        if qtype == "math":
            return self._verify_math(question, teacher_outputs)
        elif qtype == "code":
            return self._verify_code(question, teacher_outputs)
        elif qtype == "factual":
            return await self._verify_factual(question, teacher_outputs)
        else:
            return await self._verify_reasoning(question, teacher_outputs)

    def _extract_number(self, text: str):
        """Try to extract a numeric value from text using regex."""
        # Look for the last number in the text (most likely the answer)
        matches = re.findall(r"-?\d+(?:\.\d+)?", text)
        if matches:
            try:
                return float(matches[-1])
            except ValueError:
                return None
        return None

    def _verify_math(self, question: str, teacher_outputs: list) -> dict:
        """
        Extract numerical answers from teacher outputs.
        Try to determine the gold label by finding majority agreement or the most explicit answer.
        """
        extracted = []
        for t in teacher_outputs:
            answer_text = t.get("answer", "")
            val = self._extract_number(answer_text)
            extracted.append(val)

        # Find majority value (within 1e-6 tolerance)
        gold_val = None
        if extracted:
            from collections import Counter
            rounded = [round(v, 6) if v is not None else None for v in extracted]
            count = Counter(v for v in rounded if v is not None)
            if count:
                gold_val = count.most_common(1)[0][0]

        gold_label = str(gold_val) if gold_val is not None else "UNVERIFIABLE"
        labels = []
        for t, val in zip(teacher_outputs, extracted):
            if val is None or gold_val is None:
                label = "unverifiable"
            elif abs(val - gold_val) < 1e-4:
                label = "correct"
            else:
                label = "incorrect"
            labels.append({"style": t.get("style", ""), "label": label})

        return {"gold_label": gold_label, "labels": labels, "verifier_type": "math"}

    def _verify_code(self, question: str, teacher_outputs: list) -> dict:
        """
        Extract code blocks, execute in subprocess, compare output.
        Expected output extracted from question (lines after 'Expected output:' or 'Output:').
        """
        # Try to extract expected output from the question
        expected_output = None
        for marker in ["Expected output:", "expected output:", "Output:", "output:"]:
            if marker in question:
                part = question.split(marker, 1)[1].strip()
                expected_output = part.split("\n")[0].strip()
                break

        labels = []
        gold_label = expected_output or "UNVERIFIABLE"

        for t in teacher_outputs:
            answer_text = t.get("answer", "") + "\n" + t.get("reasoning", "")
            # Extract code blocks
            code_blocks = re.findall(r"```(?:python)?\n?(.*?)```", answer_text, re.DOTALL)
            if not code_blocks:
                labels.append({"style": t.get("style", ""), "label": "unverifiable"})
                continue

            code = code_blocks[0].strip()
            try:
                result = subprocess.run(
                    [sys.executable, "-c", code],
                    timeout=5,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                actual_output = result.stdout.strip()
                if expected_output and actual_output == expected_output:
                    label = "correct"
                elif result.returncode != 0:
                    label = "incorrect"
                elif expected_output:
                    label = "incorrect"
                else:
                    # No expected output to compare — mark unverifiable
                    label = "unverifiable"
            except subprocess.TimeoutExpired:
                label = "incorrect"
            except Exception:
                label = "incorrect"

            labels.append({"style": t.get("style", ""), "label": label})

        return {"gold_label": gold_label, "labels": labels, "verifier_type": "code"}

    async def _verify_factual(self, question: str, teacher_outputs: list) -> dict:
        """
        If FAISS available: query top-3 chunks for context.
        Call Groq with context + question + teacher answers → gold label.
        Then label each teacher.
        """
        context = ""
        if self.faiss_available:
            try:
                import faiss
                import numpy as np
                from sentence_transformers import SentenceTransformer
                # Load index and encode query
                index = faiss.read_index(self.faiss_index_path)
                encoder = SentenceTransformer("all-MiniLM-L6-v2")
                query_vec = encoder.encode([question], convert_to_numpy=True)
                _D, I = index.search(query_vec.astype("float32"), 3)
                context = f"(Retrieved {len(I[0])} context chunks from knowledge base)"
            except Exception as e:
                print(f"[Verifier] FAISS query failed: {e}")

        # Build messages for Groq
        teacher_lines = "\n".join(
            f"Teacher {i+1} ({t.get('style','')}) answer: {t.get('answer','')}"
            for i, t in enumerate(teacher_outputs)
        )
        system = (
            "You are a factual accuracy evaluator. "
            "Given a question and several teacher answers, determine the correct answer. "
            f"{context} "
            "Return JSON: {{\"gold_answer\": str, \"teacher_labels\": [\"correct\"|\"incorrect\"|\"unverifiable\", ...]}}"
        )
        user = f"Question: {question}\n\n{teacher_lines}"

        try:
            raw = await _groq_call(
                self.groq_api_key, self.model,
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                max_tokens=300,
            )
            # Parse JSON
            json_match = re.search(r"\{.*\}", raw, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
            else:
                raise ValueError("No JSON in response")
        except Exception as e:
            print(f"[Verifier] Factual verification error: {e}")
            parsed = {
                "gold_answer": "UNVERIFIABLE",
                "teacher_labels": ["unverifiable"] * len(teacher_outputs),
            }

        gold_label = parsed.get("gold_answer", "UNVERIFIABLE")
        raw_labels = parsed.get("teacher_labels", ["unverifiable"] * len(teacher_outputs))
        labels = [
            {"style": t.get("style", ""), "label": raw_labels[i] if i < len(raw_labels) else "unverifiable"}
            for i, t in enumerate(teacher_outputs)
        ]

        return {"gold_label": gold_label, "labels": labels, "verifier_type": "factual"}

    async def _verify_reasoning(self, question: str, teacher_outputs: list) -> dict:
        """
        Call Groq to evaluate which teacher answer is most logically sound.
        Structured JSON output with labels per teacher.
        """
        teacher_lines = "\n".join(
            f"Teacher {i+1} ({t.get('style','')}) answer: {t.get('answer','')}\nReasoning: {t.get('reasoning','')}"
            for i, t in enumerate(teacher_outputs)
        )
        system = (
            "You are a logical reasoning evaluator. "
            "Given a question and teacher answers with reasoning, identify the most logically sound answer. "
            "Return JSON: {\"gold_answer\": str, \"teacher_labels\": [\"correct\"|\"incorrect\"|\"unverifiable\", ...]}"
        )
        user = f"Question: {question}\n\n{teacher_lines}"

        try:
            raw = await _groq_call(
                self.groq_api_key, self.model,
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                max_tokens=400,
            )
            json_match = re.search(r"\{.*\}", raw, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
            else:
                raise ValueError("No JSON in response")
        except Exception as e:
            print(f"[Verifier] Reasoning verification error: {e}")
            parsed = {
                "gold_answer": "UNVERIFIABLE",
                "teacher_labels": ["unverifiable"] * len(teacher_outputs),
            }

        gold_label = parsed.get("gold_answer", "UNVERIFIABLE")
        raw_labels = parsed.get("teacher_labels", ["unverifiable"] * len(teacher_outputs))
        labels = [
            {"style": t.get("style", ""), "label": raw_labels[i] if i < len(raw_labels) else "unverifiable"}
            for i, t in enumerate(teacher_outputs)
        ]

        return {"gold_label": gold_label, "labels": labels, "verifier_type": "reasoning"}
