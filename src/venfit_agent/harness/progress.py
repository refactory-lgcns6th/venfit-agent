"""Call records and optional in-process notifications.

Never forward prompts, arguments or results in a notification or a record.
"""

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from time import monotonic_ns, time_ns
from uuid import uuid4

from langchain_core.language_models import BaseChatModel

from ..roles import AgentId
from .state import CallRecord, RunResult, RunState, ToolError

type Listener = Callable[[dict[str, str | int]], None]
_listener = ContextVar[Listener | None]("progress_listener", default=None)
type Content = dict[str, dict[str, object]]
_content = ContextVar[Content | None]("collected_content", default=None)

ERROR_CODE = re.compile(r"[A-Z][A-Z0-9_]{0,63}")
STEP_STATUS = {"DONE": "OK", "STOPPED": "BLOCKED", "FAILED": "ERROR"}


@contextmanager
def observe(callback: Listener) -> Iterator[None]:
    token = _listener.set(callback)
    try:
        yield
    finally:
        _listener.reset(token)


@contextmanager
def collect_content() -> Iterator[Content]:
    """Raw input and output by span ID, for local experiments on synthetic data only."""
    content: Content = {}
    token = _content.set(content)
    try:
        yield content
    finally:
        _content.reset(token)


def _keep(span_id: str, key: str, value: object) -> None:
    content = _content.get()
    if content is not None and value is not None:
        content.setdefault(span_id, {})[key] = value


def _open_span(content: object):
    span_id = uuid4().hex[:16]
    _keep(span_id, "input", content)
    start_ns, started = time_ns(), monotonic_ns()

    def close(output: object = None) -> dict:
        end_ns = start_ns + monotonic_ns() - started
        _keep(span_id, "output", output)
        return {"span_id": span_id, "start_ns": start_ns, "end_ns": end_ns}

    return span_id, close


def start_step(state: RunState, agent_id: AgentId, text: str):
    """Record one agent visit apart from calls, which list only models and tools."""
    span_id, close = _open_span(text)

    def finish(result: RunResult) -> None:
        status = STEP_STATUS[result.status]
        span = close(result.answer)
        state.steps.append(CallRecord(agent_id, "agent", status, error_code=result.reason, **span))

    return span_id, finish


def start_call(
    state: RunState, name: str, *, model: BaseChatModel | None = None, content: object = None
):
    """Bind a separate timer and recorder to each call, including parallel tool calls."""
    callback = _listener.get()
    kind, label, model_id = "tool", name, None
    if model is not None:
        # On Bedrock model_id is an ARN with the account number, and base_model_id is the name.
        names = (getattr(model, key, None) for key in ("base_model_id", "model_id", "model"))
        model_id = next(filter(None, names), None)
        if not isinstance(model_id, str) or not model_id:
            model_id = model._llm_type
        kind, label = "model", model_id

    def emit(status, ms, **usage):
        # A disconnected monitor must not change the outcome of a call.
        if callback is not None:
            with suppress(Exception):
                callback({"kind": kind, "name": label, "state": status, "ms": ms, **usage})

    emit("start", 0)
    _, close = _open_span(content)

    def finish(status, input_tokens=None, output_tokens=None, *, error=None, output=None):
        span = close(output)
        http_status = code = None
        if isinstance(error, ToolError):
            http_status = error.status
            if isinstance(error.code, str) and ERROR_CODE.fullmatch(error.code):
                code = error.code
        state.calls.append(
            CallRecord(
                state.scope.agent_id,
                name,
                status,
                parent_id=state.step_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                model_id=model_id,
                http_status=http_status,
                error_code=code,
                **span,
            )
        )
        usage = {}
        if input_tokens is not None:
            usage["input_tokens"] = input_tokens
        if output_tokens is not None:
            usage["output_tokens"] = output_tokens
        elapsed_ms = (span["end_ns"] - span["start_ns"]) // 1_000_000
        emit("end" if status == "OK" else status.lower(), elapsed_ms, **usage)

    return finish
