"""Iterative Framework Pipeline: Check (Completeness & Semantics) -> Augmentation Loop -> CodeGen."""

import time
from typing import Optional, List, Dict, Any

from llm_config import get_gpt_config
from .schema import FrameworkResult, CheckResult
from .evaluator import check_completeness_and_semantics
from .augmenter import augment_prompt
from .codegen import generate_rpa_code


def run_framework_pipeline(
    prompt: str,
    prompt_id: str = "USR-001",
    max_iterations: int = 3,
    verbose: bool = True,
    reference_code: Optional[str] = None,
) -> FrameworkResult:
    """
    Execute the core framework flow:
    P0 -> Check (Completeness & Semantics)
      - If PASS: print PASS -> CodeGen Block -> Done
      - If FAIL: Augment to P1 -> Double Check (Completeness & Semantics)
          - If PASS: print PASS -> CodeGen Block -> Done
          - If FAIL: Augment to P2 -> Loop until PASS or max iterations.

    Args:
        prompt: Initial user / original prompt (P0).
        prompt_id: Identifier for tracking.
        max_iterations: Maximum augmentation attempts.
        verbose: Whether to print console progression logs.
        reference_code: Optional sample implementation for CodeGen.

    Returns:
        FrameworkResult containing execution history, status, and generated code.
    """
    start_time = time.time()
    model_name = get_gpt_config().get("model", "unknown")

    original_prompt = prompt.strip()
    current_prompt = original_prompt
    iteration = 0
    history: List[Dict[str, Any]] = []
    final_status = "FAIL"

    if verbose:
        print("\n" + "=" * 60)
        print(f"🚀 [FRAMEWORK PIPELINE] Starting evaluation for prompt: {prompt_id}")
        print(f"Original Prompt (P0): \"{original_prompt}\"")
        print("=" * 60)

    while iteration <= max_iterations:
        if verbose:
            print(f"\n--- [Iteration {iteration}] Checking Completeness & Semantics for P{iteration} ---")
            if iteration > 0:
                print(f"Current Prompt (P{iteration}): \"{current_prompt}\"")

        # Step 1: Check Completeness & Semantics
        check_result: CheckResult = check_completeness_and_semantics(
            prompt=current_prompt,
            original_prompt=original_prompt,
            is_augmented=(iteration > 0)
        )

        history.append({
            "iteration": iteration,
            "prompt": current_prompt,
            "passed": check_result.passed,
            "completeness_status": check_result.completeness.status,
            "completeness_score": check_result.completeness.completeness_score,
            "missing_fields": check_result.completeness.missing_fields,
            "semantics_valid": check_result.semantics.is_valid,
            "similarity_score": check_result.semantics.similarity_score,
            "failure_reasons": check_result.failure_reasons,
        })

        if check_result.passed:
            # Condition met! Print PASS and proceed directly to CodeGen
            final_status = "PASS"
            if verbose:
                print(">>> PASS <<<")
                print(f"Prompt P{iteration} is complete and semantically valid.")
                print(f"Moving to CodeGen Block...")
            break
        else:
            if verbose:
                print(f">>> FAIL <<<")
                for reason in check_result.failure_reasons:
                    print(f"  • {reason}")

            if iteration == max_iterations:
                if verbose:
                    print(f"⚠️ Reached maximum iterations ({max_iterations}). Proceeding to CodeGen Block with best-effort prompt.")
                break

            # In case it fails, augment it: P_i -> P_{i+1}
            next_iter = iteration + 1
            if verbose:
                print(f"Augmenting prompt P{iteration} -> P{next_iter}...")

            current_prompt = augment_prompt(
                prompt=current_prompt,
                original_prompt=original_prompt,
                missing_aspects=check_result.completeness.missing_fields,
                semantic_feedback=check_result.semantics.feedback
            )
            iteration += 1

    # CodeGen Block
    if verbose:
        print("\n" + "-" * 40)
        print("⚙️  [CodeGen Block] Generating Standardized RPA Python Function...")
        print("-" * 40)

    generated_code, is_code_valid = generate_rpa_code(
        validated_prompt=current_prompt,
        reference_code=reference_code
    )

    elapsed = round(time.time() - start_time, 2)

    if verbose:
        print(f"CodeGen Complete. Valid Python Syntax: {is_code_valid} | Elapsed Time: {elapsed}s\n")
        print("Generated RPA Code:")
        print(generated_code)
        print("=" * 60 + "\n")

    return FrameworkResult(
        prompt_id=prompt_id,
        original_prompt=original_prompt,
        final_prompt=current_prompt,
        status=final_status,
        total_iterations=iteration,
        history=history,
        generated_code=generated_code,
        is_code_valid=is_code_valid,
        execution_time_seconds=elapsed,
        model_name=model_name,
    )
