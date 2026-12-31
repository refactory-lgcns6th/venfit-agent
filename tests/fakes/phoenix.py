"""Opt-in local OTLP and Phoenix experiments.

Tool experiments export only the allowlisted summary. Local chat and requester turns add steps
and synthetic content.
"""

import json
import os
from datetime import UTC, datetime
from uuid import uuid4

import httpx
from langchain_core.messages import AIMessage
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.trace.v1.trace_pb2 import Span, Status

from venfit_agent.roles import AGENTS

from .lab import PROGRESS

SUMMARY = (
    "case",
    "repeat",
    "model",
    "prompt",
    "code",
    "dataset",
    "tools",
    "status",
    "reason",
    "latencyMs",
    "inputTokens",
    "outputTokens",
    "paidCalls",
    "costUsd",
    "judgeCostUsd",
    "passed",
    "failures",
    "judgeScore",
    "intent",
    "allowedTools",
)
LOCAL = "http://127.0.0.1:6006"


def local_phoenix():
    endpoint = os.getenv("VENFIT_LOCAL_PHOENIX")
    return Phoenix(endpoint) if endpoint else None


def sanitized(row):
    return {name: row[name] for name in SUMMARY if name in row}


def iso(ns):
    return datetime.fromtimestamp(ns / 1e9, UTC).isoformat()


def attr(key, value):
    kind = "int_value" if isinstance(value, int) else "string_value"
    return KeyValue(key=key, value=AnyValue(**{kind: value}))


def span_name(record):
    if record.name == "agent":
        return AGENTS[record.agent_id].name
    if record.name == "model":
        return "모델"
    return f"{record.name} {PROGRESS.get(record.name, '')}".strip()


def plain(message):
    calls = [{"name": c["name"], "args": c["args"]} for c in getattr(message, "tool_calls", ())]
    return {"role": message.type, "content": message.text} | (
        {"tool_calls": calls} if calls else {}
    )


def mime_type(text):
    try:
        structured = isinstance(json.loads(text), dict | list)
    except (ValueError, RecursionError):
        structured = False
    return "application/json" if structured else "text/plain"


def content_attrs(values):
    for key, value in values.items():
        if isinstance(value, AIMessage):
            value = plain(value) if value.tool_calls else value.text
        elif isinstance(value, list):
            value = [plain(m) for m in value]
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        yield attr(key + ".value", text)
        yield attr(key + ".mime_type", mime_type(text))


def child_attrs(record):
    """Status and error code only. Exception text never reaches this module."""
    kind = {"agent": "AGENT", "model": "LLM"}.get(record.name, "TOOL")
    yield attr("openinference.span.kind", kind)
    if kind == "TOOL":
        yield attr("tool.name", record.name)
    for key, value in (
        ("llm.model_name", record.model_id),
        ("llm.token_count.prompt", record.input_tokens),
        ("llm.token_count.completion", record.output_tokens),
    ):
        if value is not None:
            yield attr(key, value)
    if record.http_status:
        yield from content_attrs(
            {"output": {"status": record.http_status, "code": record.error_code}}
        )


class Phoenix:
    def __init__(self, url=LOCAL, *, transport=None):
        if url not in {LOCAL, "http://localhost:6006"}:
            raise ValueError("로컬 Phoenix 주소를 확인하세요.")
        self.url = url
        self.transport = transport
        self.project = "venfit-local"
        self.experiment = None
        self.examples = {}

    def client(self):
        return httpx.AsyncClient(
            base_url=self.url, timeout=1.5, trust_env=False, transport=self.transport
        )

    async def trace(self, row, *, session=None, records=(), content=None):
        """Without a session this sends one summary span and no content."""
        content = content or {}
        trace_id = bytes.fromhex(row["traceId"])
        root_id = bytes.fromhex(row.get("spanId") or uuid4().hex[:16])
        request = ExportTraceServiceRequest()
        resource = request.resource_spans.add()
        resource.resource.attributes.append(attr("openinference.project.name", self.project))
        spans = resource.scope_spans.add().spans
        span = spans.add(
            trace_id=trace_id,
            span_id=root_id,
            kind=Span.SPAN_KIND_INTERNAL,
            name=f"채팅 · {row['intent']}" if session else "venfit." + row["case"],
            start_time_unix_nano=row["startNs"],
            end_time_unix_nano=row["endNs"],
            status=Status(
                code=Status.STATUS_CODE_OK if row["status"] == "DONE" else Status.STATUS_CODE_ERROR,
                message=(session and row["reason"]) or "",
            ),
        )
        span.attributes.extend(
            [
                attr("openinference.span.kind", "AGENT"),
                attr("metadata", json.dumps(sanitized(row))),
                attr("venfit.tools", ",".join(row["tools"])),
            ]
        )
        for field, key in [("inputTokens", "prompt"), ("outputTokens", "completion")]:
            # Phoenix adds up every span, so a run with model spans must not repeat their tokens.
            if not records and row.get(field) is not None:
                span.attributes.append(attr("llm.token_count." + key, row[field]))
        span.attributes.extend(content_attrs(content.get(root_id.hex(), {})))
        for r in records:
            ok = r.status == "OK"
            detail = " ".join(str(v) for v in (r.http_status, r.error_code) if v) or r.status
            child = spans.add(
                trace_id=trace_id,
                span_id=bytes.fromhex(r.span_id),
                parent_span_id=bytes.fromhex(r.parent_id) if r.parent_id else root_id,
                kind=Span.SPAN_KIND_INTERNAL,
                name=span_name(r),
                start_time_unix_nano=r.start_ns,
                end_time_unix_nano=r.end_ns,
                status=Status(
                    code=Status.STATUS_CODE_OK if ok else Status.STATUS_CODE_ERROR,
                    message="" if ok else detail,
                ),
            )
            child.attributes.extend(child_attrs(r))
            child.attributes.extend(content_attrs(content.get(r.span_id, {})))
        if session:
            for span in spans:
                span.attributes.append(attr("session.id", session))
        try:
            async with self.client() as client:
                r = await client.post(
                    "/v1/traces",
                    content=request.SerializeToString(),
                    headers={"Content-Type": "application/x-protobuf"},
                )
                r.raise_for_status()
            return "sent"
        except httpx.HTTPError:
            return "missing"

    async def start(self, ids, repeat, versions):
        name = "venfit-" + versions["dataset"]
        async with self.client() as client:
            found = (
                (await client.get("/v1/datasets", params={"name": name}))
                .raise_for_status()
                .json()["data"]
            )
            dataset = next((v["id"] for v in found if v["name"] == name), None)
            if not dataset:
                r = await client.post(
                    "/v1/datasets/upload?sync=true",
                    json={"name": name, "inputs": [{"case": k} for k in ids]},
                )
                dataset = r.raise_for_status().json()["data"]["dataset_id"]
            base = f"/v1/datasets/{dataset}"
            data = (await client.get(base + "/examples")).raise_for_status().json()["data"]
            self.examples = {v["input"]["case"]: v["id"] for v in data["examples"]}
            if set(self.examples) != set(ids):
                raise ValueError("데이터셋 사례가 일치하지 않습니다.")
            r = await client.post(
                base + "/experiments",
                json={
                    "name": versions["model"] + "-" + uuid4().hex[:8],
                    "repetitions": repeat,
                    "metadata": versions,
                    "version_id": data["version_id"],
                },
            )
            info = r.raise_for_status().json()["data"]
            self.experiment = info["id"]
            self.project = info.get("project_name") or self.project

    async def record(self, row):
        if not self.experiment:
            return "missing"
        times = {"start_time": iso(row["startNs"]), "end_time": iso(row["endNs"])}
        payload = {
            **times,
            "dataset_example_id": self.examples[row["case"]],
            "repetition_number": row["repeat"],
            "output": sanitized(row),
            "trace_id": row["traceId"],
        }
        async with self.client() as client:
            r = await client.post(f"/v1/experiments/{self.experiment}/runs", json=payload)
            key = r.raise_for_status().json()["data"]["id"]
            for kind, name, score in (
                ("CODE", "rules", int(row["passed"])),
                ("LLM", "clarity", row["judgeScore"]),
            ):
                if score is not None:
                    r = await client.post(
                        "/v1/experiment_evaluations",
                        json={
                            **times,
                            "experiment_run_id": key,
                            "annotator_kind": kind,
                            "name": name,
                            "result": {"score": score},
                        },
                    )
                    r.raise_for_status()
        return "sent"
