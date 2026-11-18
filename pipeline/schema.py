"""Data structures and schemas for the RPA Code Harvester pipeline."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class CompletenessResult:
    """Result of prompt completeness evaluation."""
    is_complete: bool
    completeness_score: float
    status: str  # "Enough information" or "Lack of information"
    missing_fields: List[str] = field(default_factory=list)
    identified_actions: List[Dict[str, Any]] = field(default_factory=list)
    feedback: str = ""


@dataclass
class SemanticsResult:
    """Result of prompt semantic validity and preservation evaluation."""
    is_valid: bool
    similarity_score: float = 1.0
    preserves_intent: bool = True
    has_contradictions: bool = False
    contradictions: List[str] = field(default_factory=list)
    feedback: str = ""


@dataclass
class CheckResult:
    """Combined Completeness & Semantics check result."""
    passed: bool
    status_label: str  # "PASS" or "FAIL"
    completeness: CompletenessResult
    semantics: SemanticsResult
    failure_reasons: List[str] = field(default_factory=list)

    @property
    def summary(self) -> str:
        if self.passed:
            return "PASS: Both Completeness and Semantics criteria satisfied."
        reasons = "; ".join(self.failure_reasons) if self.failure_reasons else "Requirements unmet."
        return f"FAIL: {reasons}"


@dataclass
class FrameworkResult:
    """Output of the iterative framework pipeline."""
    prompt_id: str
    original_prompt: str
    final_prompt: str
    status: str  # "PASS" or "FAIL"
    total_iterations: int
    history: List[Dict[str, Any]] = field(default_factory=list)
    generated_code: Optional[str] = None
    is_code_valid: bool = False
    execution_time_seconds: float = 0.0
    model_name: str = ""


@dataclass
class BaselineResult:
    """Output of the direct baseline pipeline without augmentation."""
    prompt_id: str
    prompt: str
    initial_check: CheckResult
    passed: bool
    generated_code: Optional[str] = None
    is_code_valid: bool = False
    execution_time_seconds: float = 0.0
    model_name: str = ""


@dataclass
class TrialMetric:
    """Paired evaluation comparing baseline and framework for a single prompt."""
    prompt_id: str
    domain: str
    expected_label: str  # "FULLY_SPECIFIED" or "INSUFFICIENTLY_SPECIFIED"
    original_prompt: str
    baseline: BaselineResult
    framework: FrameworkResult
