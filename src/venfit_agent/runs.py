"""R-02. Accepts a run, answers 202 at once, and reports the result through T-34."""

import asyncio
import logging
import os
from functools import lru_cache
from typing import Annotated, Literal
from uuid import UUID

from fastapi import Depends, FastAPI, Request, Response
from pydantic import BaseModel, Field, create_model, model_validator

from .clients.backend import ToolClient
from .harness import ExecutionHarness, RunContext
from .harness.model import chat_model
from .harness.state import ToolError
from .log import current_trace
from .service import ApiError, ErrorResponse, verify_caller
from .tools import (
    final_review,
    followup_mail,
    item_search,
    legal_review,
    negotiation_mail,
    negotiation_target,
    rfq_mail,
)
from .tools.embedding import embedder
from .tools.recommendation import RecommendationFailed, Steps, recommend
from .tools.reinquiry_mail import QUESTIONS, draft_reinquiry, writer
from .tools.rfq_mail import DraftFailed

logger = logging.getLogger(__name__)
PATH = "/agent/v1/runs"
# Kubernetes kills the pod 30 seconds after SIGTERM. uvicorn first waits up to 5 seconds for open
# requests (see Dockerfile), so these two waits must stay within the remaining 25.
WORK_GRACE = 10
REPORT_GRACE = 15


class Body(BaseModel, extra="forbid", str_strip_whitespace=True, str_min_length=1): ...


Ids = Annotated[list[UUID], Field(min_length=1)]
FIELDS = {
    "VENDOR_RECOMMEND": {"evalRunId": UUID, "itemName": str},
    "RECOMMEND_MORE": {"evalRunId": UUID, "shownRound": int},
    "RECOMMEND_RERUN": {"evalRunId": UUID},
    "EVIDENCE_COLLECT": {
        "evalRunId": UUID,
        "targets": Annotated[list[object], Field(min_length=1)],
    },
    "RFQ_DRAFT": {"rfqId": UUID, "rfqVendorIds": Ids},
    "REMINDER_DRAFT": {"rfqVendorIds": Ids},
    "REINQUIRY_DRAFT": {
        "draftId": UUID,
        "rfqVendorId": UUID,
        "missingFields": Annotated[list[Literal[*QUESTIONS]], Field(min_length=1)],
    },
    "NOTICE_DRAFT": {"draftIds": Ids, "rfqVendorIds": Ids, "reason": str},
    "QUOTE_COMPARE": {"quoteId": UUID},
    "NEGO_TARGET": {"rfqVendorIds": Ids, "quoteComparisonId": UUID},
    "NEGOTIATION_DRAFT": {"draftId": UUID, "draftVersionId": UUID},
    "LEGAL_REVIEW": {"draftId": UUID, "versionNo": int, "payloadHash": str},
    "FINAL_REVIEW": {"quoteComparisonId": UUID},
}
INPUTS = {
    task: create_model(
        task,
        __base__=Body,
        **{name: (kind, ...) for name, kind in fields.items()},
    )
    for task, fields in FIELDS.items()
}


class RunRequest(Body):
    task_run_id: UUID = Field(alias="taskRunId")
    task: Literal[*FIELDS]
    purchase_request_id: UUID = Field(alias="purchaseRequestId")
    purchase_request_line_id: UUID = Field(alias="purchaseRequestLineId")
    input: dict[str, object]
    resume: bool = False

    @model_validator(mode="after")
    def check_input(self):
        INPUTS[self.task].model_validate(self.input)
        return self


class RunAccepted(BaseModel):
    task_run_id: UUID = Field(alias="taskRunId")


async def compare_quotes(run: RunRequest, tools: ToolClient, caller: dict[str, str]) -> None:
    # T-17 compares every current quote of the line, so quoteId is not sent.
    path = f"/purchase-request-lines/{run.purchase_request_line_id}/comparisons"
    await tools.call("POST", path, **caller, payload={})


def scope_of(caller: dict[str, str]) -> RunContext:
    return RunContext(
        task_run_id=caller["run_id"],
        trace_id=current_trace.get(),
        agent_id=caller["agent_id"],
        stage=caller["stage"],
        purchase_request_id=caller["pr_id"],
        purchase_request_line_id=caller["line_id"],
    )


@lru_cache
def rfq_writer() -> ExecutionHarness:
    return rfq_mail.writer(chat_model(timeout=rfq_mail.TIMEOUT))


async def write_rfqs(run: RunRequest, tools: ToolClient, caller: dict[str, str]) -> None:
    vendor_ids = [str(v) for v in INPUTS[run.task].model_validate(run.input).rfqVendorIds]
    await rfq_mail.draft_rfqs(rfq_writer(), tools, scope_of(caller), vendor_ids)


@lru_cache
def reminder_writer() -> ExecutionHarness:
    return followup_mail.reminder_writer(chat_model(timeout=rfq_mail.TIMEOUT))


async def write_reminders(run: RunRequest, tools: ToolClient, caller: dict[str, str]) -> None:
    vendor_ids = [str(v) for v in INPUTS[run.task].model_validate(run.input).rfqVendorIds]
    await followup_mail.draft_reminders(reminder_writer(), tools, scope_of(caller), vendor_ids)


@lru_cache
def notice_writer() -> ExecutionHarness:
    return followup_mail.notice_writer(chat_model(timeout=rfq_mail.TIMEOUT))


async def write_notices(run: RunRequest, tools: ToolClient, caller: dict[str, str]) -> None:
    # T-14 finds the open draft by vendor, so draftIds is not sent.
    asked = INPUTS[run.task].model_validate(run.input)
    vendor_ids = [str(v) for v in asked.rfqVendorIds]
    await followup_mail.draft_notices(
        notice_writer(), tools, scope_of(caller), vendor_ids, asked.reason
    )


@lru_cache
def reinquiry_writer() -> ExecutionHarness:
    return writer(chat_model(timeout=rfq_mail.TIMEOUT))


async def write_reinquiry(run: RunRequest, tools: ToolClient, caller: dict[str, str]) -> None:
    asked = INPUTS[run.task].model_validate(run.input)
    vendor_id = str(asked.rfqVendorId)
    await draft_reinquiry(
        reinquiry_writer(), tools, scope_of(caller), vendor_id, asked.missingFields
    )


@lru_cache
def target_writer() -> ExecutionHarness:
    return negotiation_target.writer(chat_model(timeout=negotiation_target.TIMEOUT))


async def propose_targets(run: RunRequest, tools: ToolClient, caller: dict[str, str]) -> None:
    asked = INPUTS[run.task].model_validate(run.input)
    vendor_ids = [str(v) for v in asked.rfqVendorIds]
    await negotiation_target.propose_targets(
        target_writer(), tools, scope_of(caller), str(asked.quoteComparisonId), vendor_ids
    )


@lru_cache
def negotiation_writer() -> ExecutionHarness:
    return negotiation_mail.writer(chat_model(timeout=rfq_mail.TIMEOUT))


async def write_negotiation(run: RunRequest, tools: ToolClient, caller: dict[str, str]) -> None:
    asked = INPUTS[run.task].model_validate(run.input)
    await negotiation_mail.draft_negotiation(
        negotiation_writer(),
        tools,
        scope_of(caller),
        draft_id=str(asked.draftId),
        target_id=str(asked.draftVersionId),
    )


@lru_cache
def legal_questioner() -> ExecutionHarness:
    return legal_review.questioner(chat_model(timeout=rfq_mail.TIMEOUT))


@lru_cache
def legal_reviewer() -> ExecutionHarness:
    return legal_review.reviewer(chat_model(timeout=rfq_mail.TIMEOUT))


async def review_legal(run: RunRequest, tools: ToolClient, caller: dict[str, str]) -> None:
    asked = INPUTS[run.task].model_validate(run.input)
    outcome = await legal_review.review_mail(
        legal_questioner(),
        legal_reviewer(),
        tools,
        scope_of(caller),
        draft_id=str(asked.draftId),
        version_no=asked.versionNo,
        payload_hash=asked.payloadHash,
    )
    if outcome.reason:
        raise DraftFailed(outcome.reason, outcome.status)


@lru_cache
def review_writer() -> ExecutionHarness:
    return final_review.writer(chat_model(timeout=rfq_mail.TIMEOUT))


async def prepare_review(run: RunRequest, tools: ToolClient, caller: dict[str, str]) -> None:
    asked = INPUTS[run.task].model_validate(run.input)
    await final_review.prepare_review(
        review_writer(), tools, scope_of(caller), str(asked.quoteComparisonId)
    )


@lru_cache
def recommendation_steps(embedding_model: str) -> Steps:
    embed = embedder(embedding_model)
    return Steps.build(chat_model(timeout=item_search.TIMEOUT), embed)


async def recommend_vendors(run: RunRequest, tools: ToolClient, caller: dict[str, str]) -> None:
    asked = INPUTS[run.task].model_validate(run.input)
    # T-07 compares this name with the one of the stored vectors, so a laptop needs it too.
    embedding_model = os.getenv("TERM_EMBEDDING_MODEL_ID", "").strip()
    if not embedding_model:
        raise RecommendationFailed("EMBEDDING_MODEL_MISSING")
    steps = recommendation_steps(embedding_model)
    scope = scope_of(caller)
    await recommend(steps, tools, scope, asked.evalRunId, asked.itemName, embedding_model)


# Task name -> the X-Agent-Id and X-Stage the API spec sets for it, and the work.
# Others are refused with 422.
WORK = {
    "VENDOR_RECOMMEND": ("recommendation", "RECOMMEND", recommend_vendors),
    "RFQ_DRAFT": ("quotation", "RFQ", write_rfqs),
    "REMINDER_DRAFT": ("quotation", "REPLY", write_reminders),
    "NOTICE_DRAFT": ("quotation", "RFQ", write_notices),
    "QUOTE_COMPARE": ("quotation", "COMPARE", compare_quotes),
    "REINQUIRY_DRAFT": ("quotation", "REPLY", write_reinquiry),
    "NEGO_TARGET": ("negotiation", "COMPARE", propose_targets),
    "NEGOTIATION_DRAFT": ("negotiation", "COMPARE", write_negotiation),
    "LEGAL_REVIEW": ("negotiation", "COMPARE", review_legal),
    "FINAL_REVIEW": ("handoff", "ERP_TRANSFER", prepare_review),
}


class Runs:
    """Runs of this process only."""

    def __init__(self):
        # shortcut: ended runs stay here until restart so a resent request does not run twice;
        # drop old ones if the count ever matters.
        self.tasks: dict[UUID, asyncio.Task] = {}
        self.working: set[asyncio.Task] = set()

    def running(self, run_id: UUID) -> bool:
        return run_id in self.tasks and not self.tasks[run_id].done()

    def start(self, run: RunRequest, tools: ToolClient, trace_id: str) -> None:
        self.tasks[run.task_run_id] = asyncio.create_task(self._execute(run, tools, trace_id))

    async def _execute(self, run: RunRequest, tools: ToolClient, trace_id: str) -> None:
        agent_id, stage, work = WORK[run.task]
        caller = {
            "agent_id": agent_id,
            "run_id": str(run.task_run_id),
            "pr_id": str(run.purchase_request_id),
            "line_id": str(run.purchase_request_line_id),
            "stage": stage,
        }
        log = {"trace_id": trace_id, "pr_id": caller["pr_id"], "agent_id": agent_id}
        task = asyncio.current_task()
        self.working.add(task)
        status, reason = "FAILED", "SERVER_SHUTDOWN"
        try:
            await work(run, tools, caller)
            status, reason = "DONE", None
        except asyncio.CancelledError:
            pass  # Only close() cancels, and only during the work. The report must still go out.
        except ToolError as exc:
            reason = exc.code or f"HTTP_{exc.status}"
        except DraftFailed as exc:
            status, reason = exc.status, str(exc)
        except RecommendationFailed as exc:
            reason = str(exc)
        except Exception as exc:
            reason = type(exc).__name__
        finally:
            self.working.discard(task)
        if reason:
            logger.warning("작업 실패 %s %s %s", run.task, run.task_run_id, reason, extra=log)
        try:
            await tools.finish(**caller, status=status, reason=reason)
        except Exception:
            logger.error("작업 종료 보고 실패 %s", run.task_run_id, exc_info=True, extra=log)
            # The backend still sees it as running. Forget it so a resend starts over.
            del self.tasks[run.task_run_id]

    async def close(self) -> None:
        active = {task: run_id for run_id, task in self.tasks.items() if not task.done()}
        if not active:
            return
        await asyncio.wait(active, timeout=WORK_GRACE)
        for task in self.working:
            task.cancel()
        _, late = await asyncio.wait(active, timeout=REPORT_GRACE)
        if late:
            ids = ", ".join(str(active[task]) for task in late)
            logger.error("종료 시간 안에 보고하지 못한 작업: %s", ids)


# Must stay async without awaiting: the duplicate check and start are then one step.
async def start_run(
    run: RunRequest,
    caller: Annotated[None, Depends(verify_caller)],
    request: Request,
    response: Response,
) -> RunAccepted:
    if run.task not in WORK:
        raise ApiError(422, "VALIDATION_FAILED", "아직 지원하지 않는 작업입니다.")
    runs: Runs = request.app.state.runs
    if run.resume and not runs.running(run.task_run_id):
        raise ApiError(409, "NOT_RESUMABLE", "이어서 실행할 수 없는 작업입니다.")
    trace_id = current_trace.get()
    if run.task_run_id not in runs.tasks:
        try:
            tools = ToolClient.configured()
        except (KeyError, OSError, ValueError) as exc:
            logger.error("도구 API 설정 확인 실패: %s", type(exc).__name__)
            raise ApiError(
                503, "POLICY_UNAVAILABLE", "도구 API 설정을 확인할 수 없습니다."
            ) from None
        runs.start(run, tools, trace_id)
    response.headers["X-Trace-Id"] = trace_id
    return RunAccepted(taskRunId=run.task_run_id)


def install_runs(app: FastAPI) -> None:
    app.add_api_route(
        PATH,
        start_run,
        methods=["POST"],
        status_code=202,
        responses={
            401: {"model": ErrorResponse, "description": "AUTH_REQUIRED"},
            409: {"model": ErrorResponse, "description": "NOT_RESUMABLE"},
            422: {"model": ErrorResponse, "description": "VALIDATION_FAILED"},
            503: {"model": ErrorResponse, "description": "POLICY_UNAVAILABLE"},
        },
    )
