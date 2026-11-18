"""Baseline Pipeline: Direct Prompt Evaluation and CodeGen without Iterative Augmentation."""

import time
from typing import Optional

from llm_config import get_gpt_config
from .schema import BaselineResult, CheckResult
from .evaluator import check_completeness_and_semantics
from .codegen import generate_rpa_code


def run_baseline_pipeline(
    prompt: str,
    prompt_id: str = "BASE-001",
    verbose: bool = False,
    reference_code: Optional[str] = None,
) -> BaselineResult:
    """
    Execute the Baseline Pipeline (Direct / Zero-Shot):
    Takes original prompt P0 -> Checks Completeness & Semantics -> Directly runs CodeGen.

    Args:
        prompt: Initial prompt (P0).
        prompt_id: Identifier.
        verbose: Log output.
        reference_code: Sample code for CodeGen.

    Returns:
        BaselineResult.
    """
    start_time = time.time()
    model_name = get_gpt_config().get("model", "unknown")

    if verbose:
        print(f"\n[BASELINE] Evaluating P0: \"{prompt.strip()}\"")

    check_result: CheckResult = check_completeness_and_semantics(
        prompt=prompt,
        original_prompt=prompt,
        is_augmented=False
    )

    if verbose:
        print(f"[BASELINE] Initial Check: {check_result.status_label}")
        print("[BASELINE] Generating Code directly from P0...")

    generated_code, is_code_valid = generate_rpa_code(
        validated_prompt=prompt,
        reference_code=reference_code
    )

    elapsed = round(time.time() - start_time, 2)

    return BaselineResult(
        prompt_id=prompt_id,
        prompt=prompt.strip(),
        initial_check=check_result,
        passed=check_result.passed,
        generated_code=generated_code,
        is_code_valid=is_code_valid,
        execution_time_seconds=elapsed,
        model_name=model_name,
    )
