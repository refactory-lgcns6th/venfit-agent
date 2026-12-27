"""Optional in-process call notifications. Never forward prompts, arguments or results."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from functools import partial
from time import monotonic_ns

from langchain_core.language_models import BaseChatModel

from .state import RunState

type Listener = Callable[[dict[str, str | int]], None]
_listener = ContextVar[Listener | None]("progress_listener", default=None)


@contextmanager
def observe(callback: Listener) -> Iterator[None]:
    token = _listener.set(callback)
    try:
        yield
    finally:
        _listener.reset(token)


def start_call(state: RunState, name: str, *, model: BaseChatModel | None = None):
    """Bind a separate timer and recorder to each call, including parallel tool calls."""
    record = partial(state.record, name)
    callback = _listener.get()
    if callback is None:
        return record

    kind = "tool" if model is None else "model"
    if model is not None:
        model_id = getattr(model, "model_id", None) or getattr(model, "model", None)
        name = model_id if isinstance(model_id, str) and model_id else model._llm_type

    def emit(status, ms, **usage):
        # A disconnected monitor must not change the outcome of a call.
        with suppress(Exception):
            callback({"kind": kind, "name": name, "state": status, "ms": ms, **usage})

    emit("start", 0)
    started = monotonic_ns()

    def finish(status, input_tokens=None, output_tokens=None):
        record(status, input_tokens, output_tokens)
        usage = {}
        if input_tokens is not None:
            usage["input_tokens"] = input_tokens
        if output_tokens is not None:
            usage["output_tokens"] = output_tokens
        elapsed_ms = (monotonic_ns() - started) // 1_000_000
        emit("end" if status == "OK" else status.lower(), elapsed_ms, **usage)

    return finish
