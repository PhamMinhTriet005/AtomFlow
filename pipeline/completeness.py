"""Completeness evaluator for automation requirements."""

import json
import re
from typing import Dict, Any, List

from llm_config import get_llm
from .schema import CompletenessResult


COMPLETENESS_SYSTEM_PROMPT = """
You are an expert RPA and Software Engineering Requirements Evaluator.
Your task is to analyze whether a user prompt contains enough technical information to implement an automated RPA function without ambiguity.

CRITERIA FOR COMPLETENESS:
1. Target Specification: Are elements, selectors, URLs, applications, tables, or buttons concretely identified (e.g., "Submit button on registration page", "Contacts table", "orders.csv") rather than vague (e.g., "the button", "the page", "the document")?
2. Input Data & Values: If the action inputs, writes, calculates, or compares data, are specific values, types, or rules specified (e.g., "'john@example.com'", "sum of 10, 20, 30", "status == 'Active'") rather than vague ("the data", "the credentials", "appropriate value")?
3. Destination / Output: If data is extracted, transformed, or stored, is the destination (file path, variable name, database, format) specified?
4. Conditions & Logic: If conditional, are the condition thresholds and corresponding branches explicitly defined?

OUTPUT FORMAT:
Return ONLY a valid JSON object matching this schema:
{
    "is_complete": true or false,
    "status": "Enough information" or "Lack of information",
    "completeness_score": float between 0.0 and 1.0,
    "identified_actions": [
        {
            "action": "short description of action",
            "target": "target element or system",
            "is_target_specified": true or false,
            "data_value": "data value or null",
            "is_data_specified": true or false
        }
    ],
    "missing_fields": [
        "concise descriptions of what technical details are missing"
    ],
    "feedback": "summary explanation of completeness"
}
"""


class CompletenessChecker:
    """Evaluates automation prompt completeness."""

    def __init__(self):
        self.llm = get_llm(temperature=0.0)

    def evaluate(self, prompt: str) -> CompletenessResult:
        if not prompt or not prompt.strip():
            return CompletenessResult(
                is_complete=False,
                completeness_score=0.0,
                status="Lack of information",
                missing_fields=["The prompt is empty."],
                feedback="Empty prompt provided."
            )

        evaluation_prompt = f"""
{COMPLETENESS_SYSTEM_PROMPT}

PROMPT TO EVALUATE:
\"\"\"{prompt.strip()}\"\"\"

Analyze the prompt and output the JSON result:
"""
        response_text = self.llm.call(evaluation_prompt)
        response_text = str(response_text).strip()

        # Parse JSON from response
        cleaned_json = self._extract_json(response_text)
        try:
            data = json.loads(cleaned_json)
        except Exception:
            # Fallback heuristic if JSON parsing fails
            is_vague = any(word in prompt.lower() for word in [
                "the button", "the document", "the page", "the field",
                "appropriate", "required data", "relevant field", "the information"
            ])
            return CompletenessResult(
                is_complete=not is_vague,
                completeness_score=0.5 if is_vague else 0.8,
                status="Lack of information" if is_vague else "Enough information",
                missing_fields=["Missing specific element locators or values"] if is_vague else [],
                feedback="Heuristic fallback assessment."
            )

        is_complete = bool(data.get("is_complete", False))
        score = float(data.get("completeness_score", 1.0 if is_complete else 0.4))
        status = "Enough information" if is_complete else "Lack of information"
        missing_fields = data.get("missing_fields", [])
        if not is_complete and not missing_fields:
            missing_fields = ["Unspecified execution details or parameters."]

        return CompletenessResult(
            is_complete=is_complete,
            completeness_score=score,
            status=status,
            missing_fields=missing_fields,
            identified_actions=data.get("identified_actions", []),
            feedback=data.get("feedback", "")
        )

    def _extract_json(self, text: str) -> str:
        """Extract JSON substring from code fences or raw text."""
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        brace_start = text.find("{")
        brace_end = text.rfind("}")
        if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
            return text[brace_start:brace_end + 1]
        return text.strip()
