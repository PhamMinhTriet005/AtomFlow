"""Explicit implementation and encapsulation of all codebase baselines.

Each baseline in this module directly corresponds to a specific component
or stage in the RPA Code Harvester framework.
"""

import ast
import json
import re
from typing import Dict, Any, Tuple, Optional
import numpy as np
from numpy.linalg import norm
from sentence_transformers import SentenceTransformer

from llm_config import get_llm

# ==============================================================================
# 1. COMPLETENESS EVALUATION BASELINES
# ==============================================================================

def baseline_llm_only_completeness(prompt: str) -> Dict[str, Any]:
    """
    Baseline 1.1: LLM-Only Direct Assessment.
    Corresponds to `using_LLM_only()` in `experiments/test/evaluation_tmp.py`
    and `experiments/result/evaluation/llm_only.txt`.

    Directly asks the model in zero-shot whether the prompt has enough information.
    """
    llm = get_llm(temperature=0.0)
    system_prompt = f"""
Does the prompt "{prompt}" have enough information to understand and automate?
If that prompt has enough information return "Enough information".
Else return "Lack of information".

RULES:
1. Return "Enough information" or "Lack of information" as the conclusion.
2. Provide a brief explanation.
"""
    response_text = str(llm.call(system_prompt)).strip()
    is_enough = "enough information" in response_text.lower() and "lack of information" not in response_text.lower()
    return {
        "baseline_name": "UsingLLMsOnly",
        "status": "Enough information" if is_enough else "Lack of information",
        "is_complete": is_enough,
        "score": 1.0 if is_enough else 0.0,
        "raw_response": response_text
    }


def baseline_5_metrics_completeness(prompt: str) -> Dict[str, Any]:
    """
    Baseline 1.2: 5 Software Engineering Requirement Metrics (Ra1-Ra5).
    Corresponds to `evaluating_with_5_metrics()` in `experiments/test/evaluation_tmp.py`
    and `experiments/result/evaluation/using_5_metrics.txt`.

    Evaluates requirement against classical SE metrics: Correctness (Ra1),
    Unambiguity (Ra2), Atomic Completeness (Ra3), Atomic Verifiability (Ra4),
    and Atomic Undecomposability (Ra5).
    """
    llm = get_llm(temperature=0.0)
    system_prompt = f"""
Evaluate the following requirement based on these requirement engineering metrics:
REQUIREMENT: "{prompt}"

METRICS:
Ra1 - Requirement Correctness: Does it properly define a genuine system need?
Ra2 - Requirement Unambiguity: Is it clear and unambiguous to users?
Ra3 - Requirement Atomic Completeness: Does it include everything necessary to fully understand functionality?
Ra4 - Requirement Atomic Verifiability: Can this requirement be tested with a deterministic pass/fail result?
Ra5 - Requirement Atomic Undecomposability: Would further breakup into separate parts be extremely difficult or detract from usability?

RULES:
If all metrics PASS, return "Enough information".
If any metric FAILS, return "Lack of information".
"""
    response_text = str(llm.call(system_prompt)).strip()
    is_enough = "enough information" in response_text.lower() and "lack of information" not in response_text.lower()
    return {
        "baseline_name": "Testwith5Metrics(Ra1–Ra5)",
        "status": "Enough information" if is_enough else "Lack of information",
        "is_complete": is_enough,
        "score": 1.0 if is_enough else 0.0,
        "raw_response": response_text
    }


# ==============================================================================
# 2. SEMANTICS & INTENT PRESERVATION BASELINES
# ==============================================================================

_EMBED_MODEL = None

def get_embed_model() -> SentenceTransformer:
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        _EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBED_MODEL


def baseline_cosine_similarity(p1: str, p2: str) -> Dict[str, Any]:
    """
    Baseline 2.1: Pure Vector Cosine Similarity.
    Corresponds to `using_cosine_similarity()` in `experiments/test/similarity.py`
    and `experiments/result/similarity/cs_result.txt`.

    Computes dense vector similarity using all-MiniLM-L6-v2 embeddings.
    Note: Known to fail on negation/contradiction pairs (yields false-positive >0.90 similarity).
    """
    model = get_embed_model()
    e1 = model.encode(p1, convert_to_numpy=True)
    e2 = model.encode(p2, convert_to_numpy=True)
    n1, n2 = norm(e1), norm(e2)
    similarity = float(np.dot(e1, e2) / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0

    # Vector threshold typically set at 0.80
    passed = similarity >= 0.80
    return {
        "baseline_name": "CosineSimilarity",
        "similarity_score": round(similarity, 4),
        "passed": passed,
        "limitation": "Cannot detect logical negations or inverted business rules (e.g., Active vs Inactive)."
    }


# ==============================================================================
# 3. CODE GENERATION BASELINES
# ==============================================================================

def baseline_direct_codegen(prompt: str) -> Dict[str, Any]:
    """
    Baseline 4.1: Direct Code Generation without Standardization or Verification.
    Corresponds to raw `code_gen.py` without AST self-repair or standardization guidelines.
    """
    llm = get_llm(temperature=0.3)
    user_prompt = f"""
Write a Python function to execute this requirement:
"{prompt}"

Return only Python source code inside a markdown code block.
"""
    response_text = str(llm.call(user_prompt)).strip()
    match = re.search(r"```(?:python|py)?\s*\n([\s\S]*?)```", response_text, re.IGNORECASE)
    code = match.group(1).strip() if match else response_text

    is_valid = False
    syntax_error = None
    try:
        ast.parse(code)
        is_valid = True
    except SyntaxError as e:
        syntax_error = f"Line {e.lineno}: {e.msg}"

    has_keyword = "@keyword" in code
    return {
        "baseline_name": "Direct Zero-Shot CodeGen",
        "code": code,
        "is_syntax_valid": is_valid,
        "has_keyword_decorator": has_keyword,
        "syntax_error": syntax_error
    }
