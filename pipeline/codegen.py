"""Standardized RPA Python Code Generator."""

import ast
from datetime import date
from pathlib import Path
import re
from typing import Optional, Tuple

from llm_config import get_llm

STANDARDIZE_FILE = Path(__file__).resolve().parents[1] / "standardize.md"


def get_standardization_guide() -> str:
    if STANDARDIZE_FILE.exists():
        return STANDARDIZE_FILE.read_text(encoding="utf-8")
    return """
## Standard RPA Function
@keyword("<keyword_name>")
def <function_name>(<parameters>):
    \"\"\"
    Generated Date: YYYY-MM-DD
    Functionality: Description
    \"\"\"
    <function_body>
"""


CODEGEN_SYSTEM_PROMPT = """
You are an expert Senior Python RPA Engineer.
Your task is to generate exactly ONE production-ready, standardized Python RPA function implementing the requirement described in the prompt.

SPECIFICATION RULES:
1. Decorator: You MUST decorate the function with `@keyword("<descriptive_keyword_name>")`.
2. Documentation: Include a docstring stating:
   - Generated Date: {current_date}
   - Functionality: Clear explanation of what the function accomplishes.
   - Args and Returns: Type hints and explanations.
3. Quality & Safety:
   - Use standard Python libraries (e.g. re, os, pathlib, json, csv, datetime) or standard RPA patterns.
   - Include proper try-except error handling.
4. Output: Return ONLY executable Python source code. Do NOT include markdown commentary outside the code fence.
"""


def extract_python_code(response_text: str) -> str:
    """Extract python source code from model response."""
    code_blocks = re.findall(
        r"```(?:python|py)?\s*\n(.*?)```",
        response_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if code_blocks:
        return code_blocks[0].strip()
    return response_text.strip()


def validate_python_syntax(code: str) -> Tuple[bool, Optional[str]]:
    """Validate python code syntax using ast.parse."""
    try:
        ast.parse(code)
        return True, None
    except SyntaxError as e:
        return False, f"Syntax error at line {e.lineno}: {e.msg}"


def generate_rpa_code(validated_prompt: str, reference_code: Optional[str] = None) -> Tuple[str, bool]:
    """
    Generate a standardized RPA Python function from the validated prompt.

    Args:
        validated_prompt: The prompt that passed Completeness & Semantics checks.
        reference_code: Optional sample implementation code to reference.

    Returns:
        Tuple of (generated_code_string, is_syntax_valid_bool).
    """
    llm = get_llm(temperature=0.2)
    today_str = date.today().isoformat()

    system_prompt = CODEGEN_SYSTEM_PROMPT.format(current_date=today_str)
    guide = get_standardization_guide()

    reference_section = ""
    if reference_code and reference_code.strip():
        reference_section = f"\nREFERENCE CODE FOR STYLE & API PATTERNS:\n```python\n{reference_code.strip()}\n```\n"

    user_prompt = f"""
STANDARDIZATION GUIDELINES:
{guide}
{reference_section}
REQUIREMENT:
\"\"\"{validated_prompt.strip()}\"\"\"

Generate the complete, valid Python RPA function:
"""

    response = llm.call(f"{system_prompt}\n\n{user_prompt}")
    code = extract_python_code(str(response))

    is_valid, error = validate_python_syntax(code)

    # Attempt automatic repair if syntax error occurred
    if not is_valid:
        repair_prompt = f"""
Fix the syntax error in the following Python RPA function:
ERROR: {error}

CODE:
```python
{code}
```

Return ONLY the corrected, valid Python code:
"""
        repaired_response = llm.call(repair_prompt)
        repaired_code = extract_python_code(str(repaired_response))
        repaired_valid, _ = validate_python_syntax(repaired_code)
        if repaired_valid:
            return repaired_code, True

    return code, is_valid
