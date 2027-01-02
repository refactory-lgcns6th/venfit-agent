import asyncio
import json
import logging
from random import uniform

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ToolCallRequest
from langchain.agents.structured_output import StructuredOutputValidationError
from langchain.messages import AIMessage, ToolMessage
from langchain.tools import BaseTool

from .model import retry_wait
from .permissions import PermissionDeniedError, RunStoppedError, ToolPolicy
from .progress import start_call
from .state import RunState, ToolArtifact, ToolError

logger = logging.getLogger(__name__)

MAX_TOOL_CALLS = 12
MAX_IDENTICAL_CALLS = 3
MAX_CONCURRENT_MODELS = 3
# Seconds to wait before the second and the third attempt (SYS-10).
RETRY_DELAYS = (1, 4)


class CallError(Exception):
    """Sanitized failure code for a model or tool invocation."""


class TransientError(CallError):
    """The model was busy or cut off, so the same call may work after this many seconds or more."""

    def __init__(self, code: str, wait: float):
        super().__init__(code)
        self.wait = wait


def validate_batch(state: RunState, message: AIMessage, tools: dict[str, BaseTool]) -> None:
    # LangGraph may fan out tool calls. Check the entire batch before any can start.
    if message.invalid_tool_calls or not (message.tool_calls or message.text.strip()):
        raise RunStoppedError("VALIDATION_FAILED")
    if len(state.call_ids) + len(message.tool_calls) > MAX_TOOL_CALLS:
        raise RunStoppedError("TOOL_CALL_LIMIT")
    for call in message.tool_calls:
        name, args, call_id = call["name"], call["args"], call.get("id")
        if name not in tools:
            raise PermissionDeniedError("TOOL_NOT_ALLOWED")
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
    def __init__(self, policy: ToolPolicy):
        self.policy = policy
        self._model_slots = asyncio.Semaphore(MAX_CONCURRENT_MODELS)

    async def awrap_model_call(self, request: ModelRequest, handler):
        """Retry a transient error, with all attempts together inside one call's time limit."""
        clock = asyncio.get_running_loop().time
        async with self._model_slots:
            ends = clock() + (request.model.metadata or {}).get("time_limit", 60)
            for delay in (*RETRY_DELAYS, None):
                try:
                    return await self._call_model(request, handler, ends)
                except TransientError as exc:
                    if delay is None:
                        raise
                    # Calls that failed together do not return together.
                    delay = max(delay * uniform(1, 1.5), exc.wait)
                    if clock() + delay >= ends:
                        raise
                    await asyncio.sleep(delay)

    async def _call_model(self, request: ModelRequest, handler, ends: float):
        """One attempt, with its own permission check and record."""
        state: RunState = request.runtime.context
        record = start_call(state, "model", model=request.model, content=request.messages)
        try:
            async with asyncio.timeout_at(ends):
                after_tool = isinstance(request.messages[-1], ToolMessage)
                if not after_tool:
                    state.allowed = await self.policy.visible(state.scope, state.allowed)
                # Handed-off inputs can contain targets even without a visible tool.
                if after_tool or len(state.path) > 1:
                    await self.policy.require(state, state.allowed)
                tools = {t.name: t for t in request.tools if t.name in state.allowed}
                response = await handler(request.override(tools=list(tools.values())))
        except RunStoppedError:
            record("BLOCKED")
            raise
        except StructuredOutputValidationError as exc:
            usage = exc.ai_message.usage_metadata or {}
            record("BLOCKED", usage.get("input_tokens"), usage.get("output_tokens"))
            raise RunStoppedError("VALIDATION_FAILED") from None
        except Exception as exc:
            # The message may contain prompts or credentials, so keep only the type.
            scope = state.scope
            logger.warning(
                "model call failed: %s",
                type(exc).__name__,
                extra={
                    "trace_id": scope.trace_id,
                    "pr_id": scope.purchase_request_id,
                    "agent_id": scope.agent_id,
                },
            )
            record("ERROR")
            wait = retry_wait(exc)
            if wait is None:
                raise CallError("MODEL_ERROR") from None
            raise TransientError("MODEL_ERROR", wait) from None

        message = response.result[-1] if response.result else None
        if not isinstance(message, AIMessage):
            record("BLOCKED")
            raise RunStoppedError("VALIDATION_FAILED")
        usage = message.usage_metadata or {}
        tokens = (usage.get("input_tokens"), usage.get("output_tokens"))
        try:
            if state.allowed:
                # Recheck the complete batch before LangGraph can fan out any call.
                await self.policy.require(state, state.allowed)
            validate_batch(state, message, tools)
        except RunStoppedError:
            record("BLOCKED", *tokens)
            raise
        record("OK", *tokens, output=message)
        return response

    async def awrap_tool_call(self, request: ToolCallRequest, handler):
        state: RunState = request.runtime.context
        name = request.tool_call["name"]
        if name not in state.allowed or request.tool is None or request.tool.return_direct:
            raise PermissionDeniedError("TOOL_NOT_ALLOWED")
        record = start_call(state, name, content=request.tool_call["args"])
        try:
            await self.policy.require(state, {name})
        except PermissionDeniedError:
            record("BLOCKED")
            raise
        try:
            result = await handler(request)
        except RunStoppedError:
            record("BLOCKED")
            raise
        except Exception as exc:
            record("ERROR", error=exc)
            # 백엔드는 권한이 없거나 회수되면 403이나 404로 거절한다. 앞서 조회한 내용도 답하지 않는다.
            if isinstance(exc, ToolError) and exc.status in {403, 404}:
                raise PermissionDeniedError("PERMISSION_DENIED") from None
            raise CallError("TOOL_ERROR") from None
        if not isinstance(result, ToolMessage) or result.status == "error":
            record("ERROR")
            raise CallError("TOOL_ERROR")
        record("OK", output=result.text)
        if result.artifact is not None:
            state.artifacts.append(ToolArtifact(name, result.artifact, request.tool_call["args"]))
        return result
