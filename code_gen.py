import ast
import re

from llm_config import get_llm

llm = get_llm(temperature=0.3)


def generate_code(contents_prompt: str) -> str:
    final_prompt = (
        "Write a Python function that applies the requirement in this description:\n"
        f"{contents_prompt}\n\n"
        "Return only valid Python source code. Do not include explanations, numbered "
        "lists, or Markdown. If you use a Markdown code fence, include only Python "
        "source inside it."
    )

    response_text = llm.call(final_prompt)
    if not isinstance(response_text, str):
        raise TypeError("The GPT model returned a non-text response instead of Python code.")

    if not response_text or not response_text.strip():
        raise ValueError("The GPT model returned an empty response instead of Python code.")

    code_blocks = re.findall(
        r"```(?:python|py)?\s*\n(.*?)```",
        response_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    candidates = code_blocks or [response_text.strip()]
    syntax_error = None

    for candidate in candidates:
        candidate = candidate.strip()
        try:
            ast.parse(candidate)
        except SyntaxError as error:
            syntax_error = error
            continue
        return candidate

    if syntax_error is not None:
        raise ValueError(
            "The GPT model's response did not contain valid Python code. "
            f"Syntax error on line {syntax_error.lineno}: {syntax_error.msg}"
        ) from syntax_error

    raise ValueError("The GPT model's response did not contain a Python code block.")
