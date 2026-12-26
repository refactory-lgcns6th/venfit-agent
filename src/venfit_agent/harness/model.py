"""Explicit local model setup. The server and offline tests never load a developer's .env."""

import os

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel


def local_anthropic_model(*, upper: bool = False) -> BaseChatModel:
    if os.getenv("LLM_PROVIDER") != "anthropic":
        raise ValueError("로컬 실모델은 LLM_PROVIDER=anthropic 설정이 필요합니다.")
    model_key = "LLM_MODEL_UPPER" if upper else "LLM_MODEL_DEFAULT"
    model_id = os.getenv(model_key, "").strip()
    if not model_id:
        raise ValueError(f"{model_key} 설정이 필요합니다.")
    if not os.getenv("ANTHROPIC_API_KEY", "").strip():
        raise ValueError("ANTHROPIC_API_KEY 설정이 필요합니다.")
    # Each attempt must pass through the harness, including future retries.
    return init_chat_model(model_id, model_provider="anthropic", max_retries=0)
