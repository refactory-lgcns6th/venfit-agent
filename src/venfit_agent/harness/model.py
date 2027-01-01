"""Explicit local model setup. The server and offline tests never load a developer's .env."""

import os

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel


class LocalModelConfigError(ValueError):
    """Only configuration names may reach the local chat error message."""

    def __init__(self, *names: str):
        super().__init__(f".env에서 다음 설정을 확인해 주세요. {', '.join(names)}")


def local_anthropic_model(*, upper: bool = False, timeout: float = 60) -> BaseChatModel:
    invalid = []
    if os.getenv("LLM_PROVIDER") != "anthropic":
        invalid.append("LLM_PROVIDER")
    model_key = "LLM_MODEL_UPPER" if upper else "LLM_MODEL_DEFAULT"
    model_id = os.getenv(model_key, "").strip()
    if not model_id:
        invalid.append(model_key)
    if not os.getenv("ANTHROPIC_API_KEY", "").strip():
        invalid.append("ANTHROPIC_API_KEY")
    if invalid:
        raise LocalModelConfigError(*invalid)
    # Each attempt must pass through the harness, including future retries.
    # 기본값은 제한이 없어, 네트워크가 바뀌어 연결이 끊기면 끝없이 기다린다.
    return init_chat_model(model_id, model_provider="anthropic", max_retries=0, timeout=timeout)


def bedrock_client():
    """The pod's role signs the calls. Titan embeddings are only allowed in the Seoul region."""
    import boto3  # Here, so that a laptop runs without it.
    from botocore.config import Config

    retries = {"mode": "standard", "total_max_attempts": 3}
    config = Config(connect_timeout=3, read_timeout=5, retries=retries)
    return boto3.client("bedrock-runtime", region_name="ap-northeast-2", config=config)
