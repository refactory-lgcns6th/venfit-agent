"""Opt-in local OTLP and Phoenix experiments. Only export the allowlisted summary."""

import json
import os
from datetime import UTC, datetime
from uuid import uuid4

import httpx
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.trace.v1.trace_pb2 import Span, Status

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
    return KeyValue(key=key, value=AnyValue(string_value=value))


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

    async def trace(self, row):
        request = ExportTraceServiceRequest()
        resource = request.resource_spans.add()
        resource.resource.attributes.append(attr("openinference.project.name", self.project))
        span = resource.scope_spans.add().spans.add(
            trace_id=bytes.fromhex(row["traceId"]),
            span_id=uuid4().bytes[:8],
            kind=Span.SPAN_KIND_INTERNAL,
            name="venfit." + row["case"],
            start_time_unix_nano=row["startNs"],
            end_time_unix_nano=row["endNs"],
            status=Status(
                code=Status.STATUS_CODE_OK if row["status"] == "DONE" else Status.STATUS_CODE_ERROR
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
            if row.get(field) is not None:
                span.attributes.add(
                    key="llm.token_count." + key, value=AnyValue(int_value=row[field])
                )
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
