"""Prompt Augmenter for enriching incomplete prompts while preserving semantics."""

from typing import List, Optional
from llm_config import get_llm


AUGMENTATION_SYSTEM_PROMPT = """
You are an expert Automation Requirement Specialist.
Your task is to enrich an incomplete automation prompt (P_current) by specifying the missing technical details, while strictly preserving the user's original objective from P_orig.

AUGMENTATION GUIDELINES:
1. Provide Concrete Details: Fill in any missing locators (e.g., ID, name, XPath, CSS selector), data values (e.g., specific strings, test emails, numbers), file paths (e.g., "reports/invoices.csv"), or explicit condition thresholds.
2. Maintain Strict Semantic Fidelity: Do NOT contradict, remove, or alter the original intent of P_orig.
3. Keep It Natural & Direct: Produce a single, cohesive, self-contained automation instruction without conversational filler.
4. Output ONLY the enriched prompt text. Do not include markdown quotes, explanations, or headings.
"""


def augment_prompt(
    prompt: str,
    original_prompt: str,
    missing_aspects: Optional[List[str]] = None,
    semantic_feedback: Optional[str] = None,
) -> str:
    """
    Enrich prompt P_i into P_{i+1} by adding required technical specifications.

    Args:
        prompt: Current prompt (P_i).
        original_prompt: Original user prompt (P_0).
        missing_aspects: Missing details flagged by Completeness checker.
        semantic_feedback: Feedback from Semantics checker.

    Returns:
        The enriched prompt string (P_{i+1}).
    """
    llm = get_llm(temperature=0.3)

    missing_info = "\n- ".join(missing_aspects) if missing_aspects else "Missing technical identifiers, parameters, or targets."
    feedback_info = f"\nSemantic Alignment Note: {semantic_feedback}" if semantic_feedback else ""

    user_message = f"""
ORIGINAL PROMPT (P_orig):
"{original_prompt.strip()}"

CURRENT PROMPT (P_current):
"{prompt.strip()}"

IDENTIFIED GAPS TO RESOLVE:
- {missing_info}{feedback_info}

Please generate an enriched, fully specified version of this prompt that resolves all missing details while remaining faithful to the original intent:
"""

    response = llm.call(f"{AUGMENTATION_SYSTEM_PROMPT}\n\n{user_message}")
    augmented_text = str(response).strip()

    # Strip any accidental quotation marks or markdown code fences
    if augmented_text.startswith("```") and augmented_text.endswith("```"):
        lines = augmented_text.splitlines()
        augmented_text = "\n".join(lines[1:-1]).strip()
    if augmented_text.startswith('"') and augmented_text.endswith('"'):
        augmented_text = augmented_text[1:-1].strip()

    return augmented_text if augmented_text else prompt
