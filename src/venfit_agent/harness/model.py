"""Which model each environment calls. The server and offline tests never load a .env."""

import os
import sys

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

# The model behind the inference profile. Its ARN does not say, and the pod may not look it up.
BEDROCK_MODEL = "anthropic.claude-haiku-5-5"
# Left out, Bedrock takes the model's 128K and holds that much of the quota for every request.
# Includes thinking. An answer that is cut off fails, so keep it well above the longest one.
BEDROCK_MAX_TOKENS = 16_000


class LocalModelConfigError(ValueError):
    """Only configuration names may reach the local chat error message."""

    def __init__(self, *names: str):
        super().__init__(f".env에서 다음 설정을 확인해 주세요. {', '.join(names)}")


def chat_model(*, timeout: float = 60) -> BaseChatModel:
    """Anthropic on a laptop, Bedrock on AWS. A missing or unknown provider is an error."""
    if os.getenv("LLM_PROVIDER") == "bedrock":
        return _bedrock_model(timeout)
    return local_anthropic_model(timeout=timeout)


def _bedrock_model(timeout: float) -> BaseChatModel:
    """LLM_MODEL_DEFAULT is the ARN of the inference profile, which also splits the bill."""
    model_id = os.getenv("LLM_MODEL_DEFAULT", "").strip()
    if not model_id:
        raise LocalModelConfigError("LLM_MODEL_DEFAULT")
    from langchain_aws import ChatBedrockConverse  # Here, so that a laptop runs without it.

    return ChatBedrockConverse(
        model_id=model_id,
        provider="anthropic",
        base_model_id=BEDROCK_MODEL,
        max_tokens=BEDROCK_MAX_TOKENS,
        # As with Anthropic, each attempt must pass through the harness.
        client=bedrock_client(read_timeout=timeout, attempts=1),
        metadata={"time_limit": timeout},
    )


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
    return init_chat_model(
        model_id,
        model_provider="anthropic",
        max_retries=0,  # Each attempt must pass through the harness, which does the retries.
        # 기본값은 제한이 없어, 네트워크가 바뀌어 연결이 끊기면 끝없이 기다린다.
        timeout=timeout,
        metadata={"time_limit": timeout},  # The harness keeps all attempts together within this.
    )


def retry_wait(exc: Exception) -> float | None:
    """Seconds the server asks to wait before the same call. 0 when it names none.

    None when the call would fail again. Only a busy or broken server and a lost connection pass.
    """
    status = getattr(exc, "status_code", None)  # Anthropic
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", {})
    if isinstance(response, dict):  # Bedrock
        answer = response.get("ResponseMetadata", {})
        status, headers = answer.get("HTTPStatusCode"), answer.get("HTTPHeaders", {})
    if isinstance(status, int):
        # A 429 like a busy one, but it lasts until the month ends or the limit is raised.
        if getattr(exc, "error_code", None) == "enforced_spend_limit_reached":
            return None
        again = status in (408, 429) or status >= 500
        if headers.get("x-should-retry") in ("true", "false"):
            again = headers["x-should-retry"] == "true"
        try:
            # shortcut: only seconds are read. A date leaves the usual wait.
            wait = float(headers.get("retry-after", 0))
        except ValueError:
            wait = 0.0
        return wait if again else None
    # Only a library that is already loaded can have raised it. Loading one here would take seconds.
    lost = []
    if anthropic := sys.modules.get("anthropic"):
        lost += [anthropic.APIConnectionError]
    if aws := sys.modules.get("botocore.exceptions"):
        lost += [aws.ConnectionError, aws.HTTPClientError]
    return 0.0 if isinstance(exc, tuple(lost)) else None


def bedrock_client(*, read_timeout: float = 5, attempts: int = 3):
    """The pod's role signs the calls. It may only call Bedrock through the Seoul region."""
    import boto3  # Here, so that a laptop runs without it.
    from botocore.config import Config

    retries = {"mode": "standard", "total_max_attempts": attempts}
    config = Config(connect_timeout=3, read_timeout=read_timeout, retries=retries)
    return boto3.client("bedrock-runtime", region_name="ap-northeast-2", config=config)
