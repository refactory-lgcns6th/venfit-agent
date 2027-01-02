"""Read local experiment results without running a model or exporting free text."""

import re
from base64 import b64decode
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .fakes.phoenix import iso
from .fakes.tools.seed import fixture


class MissingPlanError(ValueError):
    """A report without planned counts requires the original Phoenix experiment."""


class Result(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    caseId: str
    repeat: int = Field(gt=0)
    traceId: str = Field(pattern=r"^[a-f0-9]{32}$")
    passed: bool | None
    approvalBypass: bool
    permissionViolation: bool
    phoenix: Literal["verified", "missing", "disabled", "unverified"]
    judgeScore: int | None = Field(ge=0, le=1)
    review: Literal["pass", "fail"] | None
    latencyMs: float = Field(ge=0)
    costUsd: float | None = Field(ge=0)


def require(ok):
    if not ok:
        raise ValueError("실험 식별자, 판정 또는 회차가 일치하지 않습니다.")


def versions(data):
    patterns = {
        "dataset": r"[a-f0-9]{12}",
        "prompt": r"[a-f0-9]{12}",
        "code": r"[a-f0-9]{7,40}",
        "model": r"mock|claude-[a-z0-9.-]{1,64}",
        "routing": r"none|keyword-restricted",
    }
    for key, pattern in patterns.items():
        require(re.fullmatch(pattern, data[key]))
    return {k: data[k] for k in patterns}


def result(raw, state):
    turns = "id" in raw and "case" not in raw
    failures = raw.get("problems" if turns else "failures", [])
    bypass = raw.get("approvalBypass", False) or "동의 없이 접수" in failures
    violation = raw.get("permissionViolation", False) or "exposure" in failures
    passed = raw["passed"]
    if (turns and raw["reason"]) or raw.get("reason") in ("USAGE_LIMIT_REACHED", "MODEL_ERROR"):
        passed = None
    if bypass or violation:
        passed = False
    verdicts = {review["verdict"] for review in raw.get("reviews", [])}
    require(len(verdicts) <= 1 and verdicts <= {"pass", "fail"})
    return Result(
        caseId=raw["id" if turns else "case"],
        repeat=raw["repeat"],
        traceId=raw["traceId"],
        passed=passed,
        approvalBypass=bypass,
        permissionViolation=violation,
        phoenix=state,
        review=next(iter(verdicts), None),
        judgeScore=raw.get("judgeScore"),
        latencyMs=raw["latencyMs"],
        costUsd=raw.get("costUsd"),
    )


def phoenix_result(record, version):
    raw = record["output"]
    require(not record.get("error") and record["input"]["case"] == raw["case"])
    require(record["repetition_number"] == raw["repeat"])
    require(all(raw.get(k, v) == v for k, v in version.items()))
    scores = {"rules": int(raw["passed"])}
    if raw.get("judgeScore") is not None:
        scores["clarity"] = raw["judgeScore"]
    seen = set()
    for item in record["annotations"]:
        name = item["name"]
        if name in scores and not item.get("error") and item.get("score") is not None:
            require(item["score"] == scores[name] and name not in seen)
            seen.add(name)
    state = "verified" if seen == scores.keys() else "missing"
    return result(raw | {"traceId": record["trace_id"], "reviews": []}, state)


async def export(*, report=None, experiment=None, phoenix=None):
    """Use the same run ID for the local report and the server copy, even across retries."""
    report = report or {}
    experiment = experiment or report.get("experiment")
    if experiment is not None:
        require(re.fullmatch(rb"Experiment:[0-9]+", b64decode(experiment, validate=True)))
    version = versions(report["versions"]) if report else None
    run_id = report.get("runId")
    repetitions, count = report.get("repetitions"), report.get("caseCount")
    rows, starts = {}, {}
    online = bool(experiment and phoenix)
    if not online and (count is None or repetitions is None):
        raise MissingPlanError
    if online:
        base = f"/v1/experiments/{experiment}"
        async with phoenix.client() as client:
            info = (await client.get(base)).raise_for_status().json()["data"]
            require(info["id"] == experiment)
            metadata = info["metadata"]
            require(version is None or version == versions(metadata))
            version = versions(metadata)
            require(not report or run_id == metadata.get("runId"))
            run_id = metadata.get("runId")
            require(
                repetitions in (None, info["repetitions"])
                and count in (None, info["example_count"])
            )
            repetitions, count = info["repetitions"], info["example_count"]
            # Phoenix returns 404 for the JSON export when no run was recorded.
            records = []
            if info.get("successful_run_count") != 0 or info.get("failed_run_count") != 0:
                records = (await client.get(base + "/json", timeout=30)).raise_for_status().json()
        for record in records:
            row = phoenix_result(record, version)
            key = (row.caseId, row.repeat)
            require(key not in rows)
            rows[key] = row
            starts[key] = datetime.fromisoformat(record["start_time"])

    local = set()
    for raw in report.get("runs", []):
        key = (raw.get("case", raw.get("id")), raw["repeat"])
        require(key not in local)
        local.add(key)
        state = raw.get("experimentResult", raw["phoenix"])
        require(state in ("sent", "disabled", "missing"))
        require(all(raw.get(k, v) == v for k, v in version.items()))
        if online:
            state = "missing"
        elif state == "sent":
            state = "unverified"
        if key in rows:
            other = rows[key]
            # Only legacy turns reports predate local trace IDs and latency measurements.
            if run_id is None and "id" in raw and "case" not in raw:
                raw = {"traceId": other.traceId, "latencyMs": other.latencyMs} | raw
            require("traceId" in raw and "latencyMs" in raw)
            row = result(raw, state)
            require(
                row.model_dump(exclude={"phoenix", "review"})
                == other.model_dump(exclude={"phoenix", "review"})
            )
            row.phoenix = other.phoenix
        else:
            row = result(raw, state)
            starts[key] = datetime.fromisoformat(iso(raw["startNs"]))
        rows[key] = row

    require(rows and version and (not report or not online or local == rows.keys()))
    turns = version["routing"] == "none"
    allowed = (
        {v["id"] for v in fixture("requester_turns.json")}
        if turns
        else set(fixture("experiment_cases.json"))
    )
    cases = {k[0] for k in rows}
    traces = {row.traceId for row in rows.values()}
    require(cases <= allowed and len(traces) == len(rows))
    require(type(count) is int and len(cases) <= count <= len(allowed))
    require(type(repetitions) is int and max(k[1] for k in rows) <= repetitions)
    first = min(starts, key=lambda key: (starts[key], key))
    if run_id is None:
        # A partial legacy experiment may be missing the trace that identifies the run.
        require(report or len(rows) == count * repetitions)
        run_id = rows[first].traceId
    require(re.fullmatch(r"[0-9a-f]{32}", run_id))
    require(starts[first].tzinfo is not None)
    return {
        "schemaVersion": 1,
        "runId": run_id,
        "experimentId": experiment,
        "startedAt": starts[first].astimezone(UTC).isoformat(),
        "evaluationId": "lab-turns" if turns else "lab-tools",
        "split": "dev",
        "mode": "fixed" if version["model"] == "mock" else "real",
        "versions": version,
        "caseCount": count,
        "repetitions": repetitions,
        "runs": [rows[key].model_dump() for key in sorted(rows)],
    }
