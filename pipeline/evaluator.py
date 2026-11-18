"""Unified Completeness & Semantics Evaluator."""

from typing import Optional, List
from .schema import CheckResult
from .completeness import CompletenessChecker
from .semantics import SemanticsChecker

_completeness_checker = None
_semantics_checker = None


def get_completeness_checker() -> CompletenessChecker:
    global _completeness_checker
    if _completeness_checker is None:
        _completeness_checker = CompletenessChecker()
    return _completeness_checker


def get_semantics_checker() -> SemanticsChecker:
    global _semantics_checker
    if _semantics_checker is None:
        _semantics_checker = SemanticsChecker()
    return _semantics_checker


def check_completeness_and_semantics(
    prompt: str,
    original_prompt: Optional[str] = None,
    is_augmented: bool = False,
) -> CheckResult:
    """
    Evaluate whether a prompt satisfies both Completeness and Semantic Validity.

    Args:
        prompt: The current prompt (P0, P1, P2, ...).
        original_prompt: The base user prompt (P0).
        is_augmented: True if checking an augmented prompt (P1, P2, ...).

    Returns:
        CheckResult containing status ("PASS" or "FAIL") and detailed metrics.
    """
    comp_checker = get_completeness_checker()
    sem_checker = get_semantics_checker()

    # 1. Evaluate completeness
    completeness = comp_checker.evaluate(prompt)

    # 2. Evaluate semantics
    ref_prompt = original_prompt if is_augmented else None
    semantics = sem_checker.evaluate(prompt, original_prompt=ref_prompt)

    # 3. Overall decision
    passed = completeness.is_complete and semantics.is_valid
    status_label = "PASS" if passed else "FAIL"

    failure_reasons: List[str] = []
    if not completeness.is_complete:
        missing = ", ".join(completeness.missing_fields) if completeness.missing_fields else "Unspecified parameters"
        failure_reasons.append(f"Incomplete information: {missing}")

    if not semantics.is_valid:
        if semantics.has_contradictions:
            contra = ", ".join(semantics.contradictions) if semantics.contradictions else "Contradiction detected"
            failure_reasons.append(f"Semantic contradiction: {contra}")
        elif not semantics.preserves_intent:
            failure_reasons.append(f"Intent drift: {semantics.feedback}")
        elif semantics.similarity_score < 0.50:
            failure_reasons.append(f"Low semantic similarity to original prompt ({semantics.similarity_score:.2f})")

    return CheckResult(
        passed=passed,
        status_label=status_label,
        completeness=completeness,
        semantics=semantics,
        failure_reasons=failure_reasons,
    )
