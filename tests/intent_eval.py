"""Score requester intent classification against the labeled sentences."""

import tempfile
from pathlib import Path
from uuid import uuid4

import httpx
from dotenv import load_dotenv
from langchain_core.messages import AIMessage

from venfit_agent.harness import RunContext
from venfit_agent.harness.model import local_anthropic_model
from venfit_agent.intent import INSTRUCTIONS, classifier, classify

from .experiments import ROOT, save, versions
from .fakes.chat import FixedChatModel
from .fakes.http_tools import HttpTools
from .fakes.metered import metered
from .fakes.tools.seed import fixture
from .fakes.tools.server import create_app


def always_general(messages):
    """Check the command for free. The score says nothing about the instructions."""
    return AIMessage(content='{"intents":["GENERAL"]}')


async def run(path, *, real=False):
    async def check(harness, scope, case):
        got, result = await classify(harness, scope, case["text"], has_draft=case["draft"])
        passed = set(got) == set(case["expect"])
        return {"got": got, "reason": result.reason, "passed": passed}

    cases = fixture("requester_intents.json")
    return await evaluate(path, cases, always_general, classifier, INSTRUCTIONS, check, real)


async def evaluate(path, cases, mock, build, instructions, check, real):
    model = FixedChatModel(reply=mock)
    name = "mock"
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        if real:
            load_dotenv(ROOT / ".env")
            api = HttpTools(transport=httpx.ASGITransport(create_app(Path(tmp) / "demo.sqlite")))
            model = metered(local_anthropic_model(), api.request)
            name = model.model_id
        harness = build(model)
        for case in cases:
            scope = RunContext(
                tenant_id="local",
                actor_id="local-requester",
                task_run_id=uuid4().hex,
                trace_id=uuid4().hex,
                agent_id="requester",
                channel="REQUESTER",
                conversation_id=uuid4().hex,
                turn_id=uuid4().hex,
            )
            rows.append({**case, **await check(harness, scope, case)})
            if rows[-1]["reason"] in ("USAGE_LIMIT_REACHED", "MODEL_ERROR"):
                break
    usage = model.usage if real else []
    report = {
        "versions": versions([c["id"] for c in cases], instructions, name) | {"routing": "none"},
        "total": len(cases),
        "paidCalls": len(usage),
        # Unsettled calls keep their estimate, so the sum never understates spending.
        "costUsd": sum(
            u["estimatedCostUsd"] if u["costUsd"] is None else u["costUsd"] for u in usage
        ),
        "usage": usage,
        "runs": rows,
    }
    save(path, report)
    return report


def summary(report):
    rows = report["runs"]
    scored = [r for r in rows if not r["reason"]]
    right = sum(r["passed"] for r in scored)
    lines = [f"맞음 {right}/{report['total']}, 틀림 {len(scored) - right}"]
    if len(scored) < report["total"]:
        lines[0] += f", 채점 못 함 {report['total'] - len(scored)}"
    if report["versions"]["model"] == "mock":
        lines[0] += " (가짜 AI가 모두 GENERAL로 답한 점수. 명령 확인용)"
    for r in rows:
        if r["reason"]:
            lines.append(f"채점 못 함 {r['id']} {r['reason']}")
        elif not r["passed"]:
            draft = " [초안 있음]" if r["draft"] else ""
            lines.append(f"틀림 {r['id']}{draft} {r['text']}")
            lines.append(f"     정답 {'+'.join(r['expect'])} / 답 {'+'.join(r['got'])}")
    lines.append(f"유료 호출 {report['paidCalls']}번, ${report['costUsd']:.4f}")
    return "\n".join(lines)
