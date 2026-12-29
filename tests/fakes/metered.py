"""Explicit local-model spending cap shared by chat and AI grading, independent of seed resets."""

import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from time import monotonic
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field, ValidationError

from venfit_agent.harness.model import LocalModelConfigError
from venfit_agent.harness.permissions import RunStoppedError
from venfit_agent.roles import AGENTS

LEDGER = Path(__file__).resolve().parents[2] / ".venfit-paid.sqlite3"
RUN = "/runs/chat-demo"
OUTPUT_LIMIT = 1024
LIMITS = {
    "calls": "VENFIT_MAX_CALLS",
    "tokens": "VENFIT_MAX_TOKENS",
    "usd": "VENFIT_MAX_USD",
    "input_rate": "VENFIT_INPUT_USD_PER_M",
    "output_rate": "VENFIT_OUTPUT_USD_PER_M",
}


def metered(model, request, purpose="chat"):
    """Require per-developer caps and prices for the explicitly configured model."""
    if getattr(model, "max_retries", 0) != 0:
        raise ValueError("모델 재시도를 꺼 주세요.")
    try:
        return Metered(
            delegate=model,
            request=request,
            purpose=purpose,
            model_id=getattr(model, "model", None) or os.environ["LLM_MODEL_DEFAULT"],
            **{field: os.getenv(name) for field, name in LIMITS.items()},
        )
    except ValidationError as exc:
        fields = {error["loc"][0] for error in exc.errors(include_input=False) if error["loc"]}
        invalid = [name for field, name in LIMITS.items() if field in fields]
        if invalid:
            raise LocalModelConfigError(*invalid) from None
        raise ValueError("실모델 설정을 확인해 주세요.") from None
    except (KeyError, ValueError):
        raise ValueError("실모델 호출·토큰·비용 한도와 모델 단가를 확인해 주세요.") from None


class Metered(BaseChatModel):
    delegate: BaseChatModel = Field(exclude=True)
    request: Callable = Field(exclude=True)
    purpose: Literal["chat", "judge"]
    model_id: str
    calls: int = Field(gt=0)
    tokens: int = Field(gt=0)
    usd: Decimal = Field(gt=0, allow_inf_nan=False)
    input_rate: Decimal = Field(gt=0, allow_inf_nan=False, decimal_places=6)
    output_rate: Decimal = Field(gt=0, allow_inf_nan=False, decimal_places=6)
    history: list[BaseMessage] = Field(default_factory=list, exclude=True)
    usage: list[dict] = Field(default_factory=list)

    @property
    def _llm_type(self):
        return "local-metered"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self.bind(tools=tools, tool_choice=tool_choice, **kwargs)

    def _generate(self, *args, **kwargs):
        raise RuntimeError("Use the async execution harness.")

    def cost(self, inputs, outputs):
        return (inputs * self.input_rate + outputs * self.output_rate) / 1_000_000

    def reserve(self, tokens, cost):
        # Serialize across local CLI and chat processes before either can call a paid API.
        with closing(sqlite3.connect(LEDGER)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "CREATE TABLE IF NOT EXISTS paid(id INTEGER PRIMARY KEY,model TEXT,purpose TEXT,"
                "reserved_tokens INTEGER,estimated_usd TEXT,tokens INTEGER,usd TEXT)"
            )
            rows = db.execute(
                "SELECT COALESCE(tokens,reserved_tokens), COALESCE(usd,estimated_usd) FROM paid"
            ).fetchall()
            if (
                len(rows) >= self.calls
                or sum(row[0] for row in rows) + tokens > self.tokens
                or sum(Decimal(row[1]) for row in rows) + cost > self.usd
            ):
                raise RunStoppedError("USAGE_LIMIT_REACHED")
            return db.execute(
                "INSERT INTO paid(model,purpose,reserved_tokens,estimated_usd) VALUES(?,?,?,?)",
                (self.model_id, self.purpose, tokens, str(cost)),
            ).lastrowid

    async def _agenerate(
        self,
        messages,
        stop=None,
        run_manager=None,
        tools=(),
        tool_choice=None,
        response_format=None,
        **kwargs,
    ):
        model = self.delegate
        if response_format:
            model = model.bind_tools(
                tools, tool_choice=tool_choice, response_format=response_format
            )
        elif tools:
            model = model.bind_tools(tools, tool_choice=tool_choice)
        if self.history:
            first = int(isinstance(messages[0], SystemMessage))
            messages = [*messages[:first], *self.history, *messages[first:]]
        # Reserve UTF-8 bytes plus formatting overhead for synthetic text and tool schemas.
        inputs = sum(len(m.model_dump_json().encode()) for m in messages) + 1024
        if tools:
            inputs += len(str(model.kwargs["tools"]).encode())
        inputs += len(str(response_format or "").encode())
        estimate = self.cost(inputs, OUTPUT_LIMIT)
        total = inputs + OUTPUT_LIMIT
        remaining = (await self.request("GET", RUN + "/budget"))["remaining"]
        if (
            remaining["calls"] <= 0
            or remaining["tokens"] < total
            or remaining["timeSec"] <= 0
            or Decimal(str(remaining["costUsd"])) < estimate
        ):
            raise RunStoppedError("USAGE_LIMIT_REACHED")
        prompt = messages[0].text if messages and isinstance(messages[0], SystemMessage) else ""
        agent = next((k for k, v in AGENTS.items() if prompt.startswith(v.name)), self.purpose)
        key = self.reserve(total, estimate)
        reservation = dict(
            status="STARTED",
            agent=agent,
            judgmentName=self.purpose,
            modelId=self.model_id,
            estimatedCostUsd=float(estimate),
        )
        try:
            started = await self.request("POST", RUN + "/usage", reservation)
            usage_id = started["llmUsageId"]
            if started["status"] != "STARTED" or not usage_id:
                raise RunStoppedError("USAGE_LIMIT_REACHED")
        except BaseException:
            with closing(sqlite3.connect(LEDGER)) as db, db:
                db.execute("DELETE FROM paid WHERE id=?", (key,))
            raise
        start = monotonic()
        result = dict(
            llmUsageId=usage_id, status="ERROR", inputTokens=None, outputTokens=None, costUsd=None
        )
        try:
            message = await model.ainvoke(messages, stop=stop, max_tokens=OUTPUT_LIMIT)
            if message.usage_metadata:
                sent = message.usage_metadata["input_tokens"]
                received = message.usage_metadata["output_tokens"]
                cost = self.cost(sent, received)
                with closing(sqlite3.connect(LEDGER)) as db, db:
                    db.execute(
                        "UPDATE paid SET tokens=?,usd=? WHERE id=?",
                        (sent + received, str(cost), key),
                    )
                result.update(inputTokens=sent, outputTokens=received, costUsd=float(cost))
            result["status"] = "FORMAT_ERROR" if message.invalid_tool_calls else "PASS"
            return ChatResult(generations=[ChatGeneration(message=message)])
        finally:
            result["latencyMs"] = int((monotonic() - start) * 1000)
            self.usage.append(
                {**result, "estimatedCostUsd": float(estimate), "purpose": self.purpose}
            )
            await self.request("POST", RUN + "/usage", result)
