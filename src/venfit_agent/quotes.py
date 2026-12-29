"""R-04. Reads quotation values for the backend, which runs QUOTE_EXTRACT and saves the result."""

import asyncio
import logging
from functools import lru_cache
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, Response
from pydantic import BaseModel, Field, model_validator

from .harness import ExecutionHarness, RunContext
from .harness.model import local_anthropic_model
from .service import ApiError, ErrorResponse, verify_caller
from .tools.quotation import Extracted, RequestedItem, extract, extractor

logger = logging.getLogger(__name__)
PATH = "/agent/v1/quotes/extract"
# The backend gives up after 120 seconds and sends the request again. Stop before that, so the
# first model call does not keep running next to the second.
TIMEOUT = 110


class QuoteRequest(BaseModel, extra="forbid"):
    task_run_id: UUID = Field(alias="taskRunId")
    purchase_request_id: UUID = Field(alias="purchaseRequestId")
    purchase_request_line_id: UUID = Field(alias="purchaseRequestLineId")
    mail_body: str | None = Field(None, alias="mailBody")
    markdown: str | None = None
    item_name: str = Field(alias="itemName", pattern=r"\S")
    item_code: str | None = Field(None, alias="itemCode")
    specs: list | dict | None = None

    @model_validator(mode="after")
    def check_text(self):
        if not any(text and text.strip() for text in (self.mail_body, self.markdown)):
            raise ValueError("메일 본문이나 견적서 텍스트가 필요합니다.")
        return self


@lru_cache
def _extractor() -> ExecutionHarness:
    return extractor(local_anthropic_model())


def resolve_extractor(caller: Annotated[None, Depends(verify_caller)]) -> ExecutionHarness:
    try:
        return _extractor()
    except ValueError as exc:
        logger.error("모델 설정 확인 실패: %s", type(exc).__name__)
        raise ApiError(503, "POLICY_UNAVAILABLE", "모델 설정을 확인할 수 없습니다.") from None


async def extract_quote(
    body: QuoteRequest,
    harness: Annotated[ExecutionHarness, Depends(resolve_extractor)],
    response: Response,
) -> Extracted:
    scope = RunContext(
        # R-04 names no tenant or user, and this run has no tool that would need them.
        tenant_id="unknown",
        actor_id="backend",
        task_run_id=str(body.task_run_id),
        trace_id=uuid4().hex,
        agent_id="quotation",
        stage="REPLY",
        purchase_request_id=str(body.purchase_request_id),
        purchase_request_line_id=str(body.purchase_request_line_id),
    )
    item = RequestedItem(
        name=body.item_name, code=(body.item_code or "").strip() or None, specs=body.specs or None
    )
    try:
        async with asyncio.timeout(TIMEOUT):
            extracted, result = await extract(harness, scope, item, body.mail_body, body.markdown)
        reason = result.reason
    except TimeoutError:
        extracted, reason = None, "TIMEOUT"
    if extracted is None:
        error = ApiError(503, "POLICY_UNAVAILABLE", "견적 항목을 추출하지 못했습니다.")
        error.trace_id = scope.trace_id
        log = {
            "trace_id": scope.trace_id,
            "pr_id": scope.purchase_request_id,
            "agent_id": scope.agent_id,
        }
        logger.warning("견적 추출 실패 %s %s", scope.task_run_id, reason, extra=log)
        raise error
    response.headers["X-Trace-Id"] = scope.trace_id
    return extracted


def install_quotes(app: FastAPI) -> None:
    app.add_api_route(
        PATH,
        extract_quote,
        methods=["POST"],
        responses={
            401: {"model": ErrorResponse, "description": "AUTH_REQUIRED"},
            422: {"model": ErrorResponse, "description": "VALIDATION_FAILED"},
            503: {"model": ErrorResponse, "description": "POLICY_UNAVAILABLE"},
        },
    )
