"""Centralized configuration for the GPT Model via CrewAI LLM."""

import os
from typing import Any, Dict, Optional
from crewai import LLM
from dotenv import load_dotenv

load_dotenv()


def get_gpt_config() -> Dict[str, Any]:
    """Retrieve GPT configuration from environment variables.

    Expected environment variables:
      - GPT_MODEL: Model identifier (e.g., 'gpt-4o', 'gpt-4-turbo', or provider-specific model)
      - GPT_API_KEY: API key for the model provider
      - OPEN_AI_BASE: Base URL for OpenAI-compatible endpoint (optional)
    """
    load_dotenv()

    gpt_api_key = os.getenv("GPT_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not gpt_api_key:
        raise ValueError(
            "GPT_API_KEY is not configured in the .env file. "
            "Please add GPT_API_KEY to your .env file."
        )

    gpt_model = os.getenv("GPT_MODEL") or os.getenv("OPENAI_MODEL")
    if not gpt_model:
        raise ValueError(
            "GPT_MODEL is not configured in the .env file. "
            "Please add GPT_MODEL to your .env file."
        )

    open_ai_base = (
        os.getenv("OPEN_AI_BASE")
        or os.getenv("OPENAI_API_BASE")
        or os.getenv("OPENAI_BASE_URL")
    )

    config: Dict[str, Any] = {
        "model": gpt_model,
        "api_key": gpt_api_key,
    }
    if open_ai_base and open_ai_base.strip():
        config["base_url"] = open_ai_base.strip()

    return config


def get_llm(temperature: Optional[float] = None) -> LLM:
    """Instantiate and return a CrewAI LLM configured for the GPT model."""
    config = get_gpt_config()
    if temperature is not None:
        config["temperature"] = temperature
    return LLM(**config)
