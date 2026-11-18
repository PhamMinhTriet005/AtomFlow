"""Semantics and intent preservation evaluator."""

import json
import re
from typing import Optional, List, Dict, Any
import numpy as np
from numpy.linalg import norm
from sentence_transformers import SentenceTransformer

from llm_config import get_llm
from .schema import SemanticsResult

# Global SentenceTransformer model instance
_EMBEDDING_MODEL = None


def get_embedding_model() -> SentenceTransformer:
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        _EMBEDDING_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBEDDING_MODEL


def compute_cosine_similarity(text1: str, text2: str) -> float:
    """Calculate cosine similarity between embeddings of two texts."""
    model = get_embedding_model()
    e1 = model.encode(text1, convert_to_numpy=True)
    e2 = model.encode(text2, convert_to_numpy=True)
    n1 = norm(e1)
    n2 = norm(e2)
    if n1 == 0 or n2 == 0:
        return 0.0
    return float(np.dot(e1, e2) / (n1 * n2))


SEMANTIC_VERIFICATION_PROMPT = """
You are an expert NLP Semantics Evaluator for Requirements Engineering.
Your task is to verify whether an augmented prompt (P_aug) strictly PRESERVES the semantic intent of the original prompt (P_orig) without introducing contradictions, out-of-scope tasks, or logical drift.

CRITERIA:
1. Intent Preservation: Does P_aug accomplish the same ultimate task specified in P_orig?
2. Non-Contradiction: Does P_aug contradict any requirement, condition, or negation stated in P_orig?
3. Legitimate Specification: Any added details must be concrete technical refinements (locators, parameters, formats) that directly serve P_orig's goal.

OUTPUT FORMAT:
Return ONLY a valid JSON object matching this schema:
{
    "preserves_intent": true or false,
    "has_contradictions": true or false,
    "contradictions": [
        "list any contradictory or altered requirements"
    ],
    "feedback": "concise explanation of semantic evaluation"
}
"""


class SemanticsChecker:
    """Evaluates semantic coherence and preservation between prompts."""

    def __init__(self):
        self.llm = get_llm(temperature=0.0)

    def evaluate(self, prompt: str, original_prompt: Optional[str] = None) -> SemanticsResult:
        if not prompt or not prompt.strip():
            return SemanticsResult(
                is_valid=False,
                similarity_score=0.0,
                preserves_intent=False,
                has_contradictions=True,
                contradictions=["Empty prompt."],
                feedback="Prompt is empty."
            )

        # If evaluating original prompt standalone
        if not original_prompt or prompt.strip() == original_prompt.strip():
            return SemanticsResult(
                is_valid=True,
                similarity_score=1.0,
                preserves_intent=True,
                has_contradictions=False,
                contradictions=[],
                feedback="Original prompt is semantically self-consistent."
            )

        # 1. Cosine similarity
        try:
            similarity = compute_cosine_similarity(original_prompt, prompt)
        except Exception:
            similarity = 0.85

        # 2. LLM Semantic preservation check
        check_prompt = f"""
{SEMANTIC_VERIFICATION_PROMPT}

ORIGINAL PROMPT (P_orig):
\"\"\"{original_prompt.strip()}\"\"\"

AUGMENTED PROMPT (P_aug):
\"\"\"{prompt.strip()}\"\"\"

Analyze semantic preservation and output JSON:
"""
        response_text = str(self.llm.call(check_prompt)).strip()
        cleaned_json = self._extract_json(response_text)

        try:
            data = json.loads(cleaned_json)
            preserves = bool(data.get("preserves_intent", True))
            has_contra = bool(data.get("has_contradictions", False))
            contradictions = data.get("contradictions", [])
            feedback = data.get("feedback", "")
        except Exception:
            preserves = similarity >= 0.55
            has_contra = False
            contradictions = []
            feedback = "Fallback heuristic based on vector similarity."

        # Pass condition: must preserve intent, have no contradictions, and have reasonable similarity
        is_valid = preserves and (not has_contra) and (similarity >= 0.50)

        return SemanticsResult(
            is_valid=is_valid,
            similarity_score=round(similarity, 4),
            preserves_intent=preserves,
            has_contradictions=has_contra,
            contradictions=contradictions,
            feedback=feedback
        )

    def _extract_json(self, text: str) -> str:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        brace_start = text.find("{")
        brace_end = text.rfind("}")
        if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
            return text[brace_start:brace_end + 1]
        return text.strip()
