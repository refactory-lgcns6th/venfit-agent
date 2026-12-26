import asyncio
import json

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ToolCallRequest
from langchain.messages import AIMessage, ToolMessage
from langchain.tools import BaseTool

from .state import RunState, ToolArtifact

MAX_TOOL_CALLS = 12
MAX_IDENTICAL_CALLS = 3
MAX_CONCURRENT_MODELS = 3


class RunStoppedError(Exception):
    """Policy rejection before dispatch."""


class CallError(Exception):
    """Sanitized failure code for a model or tool invocation."""


def validate_batch(state: RunState, message: AIMessage, tools: dict[str, BaseTool]) -> None:
    # LangGraph may fan out tool calls. Check the entire batch before any can start.
    if message.invalid_tool_calls or not (message.tool_calls or message.text.strip()):
        raise RunStoppedError("VALIDATION_FAILED")
    if len(state.call_ids) + len(message.tool_calls) > MAX_TOOL_CALLS:
        raise RunStoppedError("TOOL_CALL_LIMIT")
    for call in message.tool_calls:
        name, args, call_id = call["name"], call["args"], call.get("id")
        if name not in state.allowed:
            raise RunStoppedError("TOOL_NOT_ALLOWED")
        if not call_id or call_id in state.call_ids:
            raise RunStoppedError("VALIDATION_FAILED")
        schema = tools[name].tool_call_schema
        if isinstance(schema, dict) or not args.keys() <= schema.model_fields.keys():
            raise RunStoppedError("VALIDATION_FAILED")
        try:
            validated = schema.model_validate(args, strict=True)
            key = (name, json.dumps(validated.model_dump(), sort_keys=True, allow_nan=False))
        except (TypeError, ValueError):
            raise RunStoppedError("VALIDATION_FAILED") from None
        state.call_ids.add(call_id)
        state.repetitions[key] += 1
        if state.repetitions[key] > MAX_IDENTICAL_CALLS:
            raise RunStoppedError("REPEATED_CALL")


class ExecutionMiddleware(AgentMiddleware):
    def __init__(self):
        self._model_slots = asyncio.Semaphore(MAX_CONCURRENT_MODELS)

    async def awrap_model_call(self, request: ModelRequest, handler):
        state: RunState = request.runtime.context
        tools = {t.name: t for t in request.tools if t.name in state.allowed}
        try:
            async with self._model_slots:
                response = await handler(request.override(tools=list(tools.values())))
        except Exception:
            state.record("model", "ERROR")
            raise CallError("MODEL_ERROR") from None

        message = response.result[-1] if response.result else None
        if not isinstance(message, AIMessage):
            state.record("model", "BLOCKED")
            raise RunStoppedError("VALIDATION_FAILED")
        usage = message.usage_metadata or {}
        tokens = (usage.get("input_tokens"), usage.get("output_tokens"))
        try:
            validate_batch(state, message, tools)
        except RunStoppedError:
            state.record("model", "BLOCKED", *tokens)
            raise
        state.record("model", "OK", *tokens)
        return response

    async def awrap_tool_call(self, request: ToolCallRequest, handler):
        state: RunState = request.runtime.context
        name = request.tool_call["name"]
        if name not in state.allowed or request.tool is None or request.tool.return_direct:
            raise RunStoppedError("TOOL_NOT_ALLOWED")
        try:
            result = await handler(request)
        except Exception:
            state.record(name, "ERROR")
            raise CallError("TOOL_ERROR") from None
        if not isinstance(result, ToolMessage) or result.status == "error":
            state.record(name, "ERROR")
            raise CallError("TOOL_ERROR")
        state.record(name, "OK")
        if result.artifact is not None:
            state.artifacts.append(ToolArtifact(name, result.artifact))
        return result
