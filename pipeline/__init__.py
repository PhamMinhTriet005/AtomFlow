"""RPA Code Harvester - Iterative Prompt Augmentation & Code Generation Pipeline."""

from .schema import (
    CompletenessResult,
    SemanticsResult,
    CheckResult,
    FrameworkResult,
    BaselineResult,
    TrialMetric,
)
from .evaluator import check_completeness_and_semantics
from .augmenter import augment_prompt
from .codegen import generate_rpa_code
from .framework import run_framework_pipeline
from .baseline import run_baseline_pipeline

__all__ = [
    "CompletenessResult",
    "SemanticsResult",
    "CheckResult",
    "FrameworkResult",
    "BaselineResult",
    "TrialMetric",
    "check_completeness_and_semantics",
    "augment_prompt",
    "generate_rpa_code",
    "run_framework_pipeline",
    "run_baseline_pipeline",
]
