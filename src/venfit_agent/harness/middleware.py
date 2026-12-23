import asyncio
import json

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ToolCallRequest
from langchain.messages import AIMessage, ToolMessage
from langchain.tools import BaseTool

from .state import AgentId, CallRecord, RunState, ToolArtifact

# API v0.5. Keep writes and mixed read/write tools closed until their policies are implemented.
READ_TOOLS: dict[AgentId, frozenset[str]] = {
    "buyer": frozenset({"T-05", "T-06", "T-08", "T-09", "T-23", "T-26", "T-28"}),
    "requester": frozenset({"T-05", "T-23", "T-26"}),
    "intake": frozenset({"T-02", "T-07", "T-27"}),
    "recommendation": frozenset({"T-07", "T-08", "T-09", "T-25", "T-28", "T-32"}),
    "metadata": frozenset({"T-08", "T-09", "T-11", "T-12"}),
    "quotation": frozenset({"T-01", "T-15", "T-26"}),
    "negotiation": frozenset({"T-08", "T-19", "T-26", "T-29"}),
}
MAX_TOOL_CALLS = 12
MAX_IDENTICAL_CALLS = 3
MAX_CONCURRENT_MODELS = 3


class StopRun(Exception):
    """Policy rejection before dispatch."""


class CallFailure(Exception):
    """Sanitized failure code for a model or tool invocation."""


def validate_batch(state: RunState, message: AIMessage, tools: dict[str, BaseTool]) -> None:
    # LangGraph may fan out tool calls. Check the entire batch before any can start.
    if message.invalid_tool_calls or not (message.tool_calls or message.text.strip()):
        raise StopRun("VALIDATION_FAILED")
    if len(state.call_ids) + len(message.tool_calls) > MAX_TOOL_CALLS:
        raise StopRun("TOOL_CALL_LIMIT")
    for call in message.tool_calls:
        name, args, call_id = call["name"], call["args"], call.get("id")
        if name not in state.allowed:
            raise StopRun("TOOL_NOT_ALLOWED")
        if not call_id or call_id in state.call_ids:
            raise StopRun("VALIDATION_FAILED")
        schema = tools[name].tool_call_schema
        if isinstance(schema, dict) or not args.keys() <= schema.model_fields.keys():
            raise StopRun("VALIDATION_FAILED")
        try:
            schema.model_validate(args, strict=True)
            key = (name, json.dumps(args, sort_keys=True, allow_nan=False))
        except (TypeError, ValueError):
            raise StopRun("VALIDATION_FAILED") from None
        state.call_ids.add(call_id)
        state.repetitions[key] += 1
        if state.repetitions[key] > MAX_IDENTICAL_CALLS:
            raise StopRun("REPEATED_CALL")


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
            state.calls.append(CallRecord("model", "ERROR"))
            raise CallFailure("MODEL_ERROR") from None

        message = response.result[-1] if response.result else None
        if not isinstance(message, AIMessage):
            state.calls.append(CallRecord("model", "BLOCKED"))
            raise StopRun("VALIDATION_FAILED")
        usage = message.usage_metadata or {}
        tokens = (usage.get("input_tokens"), usage.get("output_tokens"))
        try:
            validate_batch(state, message, tools)
        except StopRun:
            state.calls.append(CallRecord("model", "BLOCKED", *tokens))
            raise
        state.calls.append(CallRecord("model", "OK", *tokens))
        return response

    async def awrap_tool_call(self, request: ToolCallRequest, handler):
        state: RunState = request.runtime.context
        name = request.tool_call["name"]
        if name not in state.allowed or request.tool is None or request.tool.return_direct:
            raise StopRun("TOOL_NOT_ALLOWED")
        try:
            result = await handler(request)
        except Exception:
            state.calls.append(CallRecord(name, "ERROR"))
            raise CallFailure("TOOL_ERROR") from None
        if not isinstance(result, ToolMessage) or result.status == "error":
            state.calls.append(CallRecord(name, "ERROR"))
            raise CallFailure("TOOL_ERROR")
        state.calls.append(CallRecord(name, "OK"))
        if result.artifact is not None:
            state.artifacts.append(ToolArtifact(name, result.artifact))
        return result
