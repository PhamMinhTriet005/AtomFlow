"""Main Entry Point for RPA Code Harvester.

Executes the Iterative Framework Pipeline:
User Prompt (P0) -> Check (Completeness & Semantics)
  - If PASS -> print PASS -> CodeGen Block
  - If FAIL -> Augment P0 -> P1 -> Double Check (Completeness & Semantics)
      - If PASS -> print PASS -> CodeGen Block
      - If FAIL -> Augment P1 -> P2 ... (Loop)
"""

import argparse
import sys
from pathlib import Path

from pipeline import run_framework_pipeline

RPA_OUTPUT_FILE = Path("rpa_code.py")
SAMPLE_TEST_FILE = Path("test.py")


def load_reference_code() -> str:
    """Load sample code from test.py or rpa_code.py if available."""
    if SAMPLE_TEST_FILE.exists():
        try:
            return SAMPLE_TEST_FILE.read_text(encoding="utf-8")
        except Exception:
            pass
    return ""


def append_to_rpa_library(code: str, file_path: Path = RPA_OUTPUT_FILE) -> None:
    """Append verified RPA function to the target library."""
    try:
        content = f"\n\n# --- Automatically Generated RPA Function ---\n{code.strip()}\n"
        with open(file_path, "a", encoding="utf-8") as f:
            f.write(content)
        print(f"✅ Successfully appended generated function to {file_path.name}")
    except Exception as e:
        print(f"⚠️ Could not write to {file_path}: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RPA Code Harvester: Iterative Prompt Validation, Augmentation, and Code Generation."
    )
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        help="Input user prompt describing the RPA task."
    )
    parser.add_argument(
        "--max-iterations", "-m",
        type=int,
        default=3,
        help="Maximum augmentation attempts (default: 3)."
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Automatically append the generated code to rpa_code.py."
    )

    args = parser.parse_args()

    user_prompt = args.prompt
    if not user_prompt:
        print("=" * 60)
        print("🤖 RPA Code Harvester - Iterative Framework Pipeline")
        print("=" * 60)
        user_prompt = input("Enter your automation prompt: ").strip()

    if not user_prompt:
        print("❌ Error: The prompt cannot be empty.", file=sys.stderr)
        sys.exit(1)

    reference_code = load_reference_code()

    # Execute the framework flow
    result = run_framework_pipeline(
        prompt=user_prompt,
        prompt_id="USER-PROMPT",
        max_iterations=args.max_iterations,
        verbose=True,
        reference_code=reference_code
    )

    if result.is_code_valid and (args.save or input("\nSave generated function to rpa_code.py? (y/N): ").strip().lower() == "y"):
        append_to_rpa_library(result.generated_code)


if __name__ == "__main__":
    main()
