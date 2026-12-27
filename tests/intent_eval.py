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
    cases = fixture("requester_intents.json")
    model = FixedChatModel(reply=always_general)
    name = "mock"
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        if real:
            load_dotenv(ROOT / ".env")
            api = HttpTools(transport=httpx.ASGITransport(create_app(Path(tmp) / "demo.sqlite")))
            model = metered(local_anthropic_model(), api.request)
            name = model.model_id
        harness = classifier(model)
        for case in cases:
            scope = RunContext(
                tenant_id="local",
                actor_id="local-requester",
                task_run_id=uuid4().hex,
                agent_id="requester",
                channel="REQUESTER",
                conversation_id=uuid4().hex,
                turn_id=uuid4().hex,
            )
            got, result = await classify(harness, scope, case["text"], has_draft=case["draft"])
            passed = set(got) == set(case["expect"])
            rows.append({**case, "got": got, "reason": result.reason, "passed": passed})
            if result.reason == "USAGE_LIMIT_REACHED":
                break
    usage = model.usage if real else []
    report = {
        "versions": versions([c["id"] for c in cases], INSTRUCTIONS, name) | {"routing": "none"},
        "total": len(cases),
        "paidCalls": len(usage),
        # Unsettled calls keep their estimate, so the sum never understates spending.
        "costUsd": sum(
            u["estimatedCostUsd"] if u["costUsd"] is None else u["costUsd"] for u in usage
        ),
        "runs": rows,
    }
    save(path, report)
    return report


def summary(report):
    rows = report["runs"]
    lines = [f"맞음 {sum(r['passed'] for r in rows)}/{report['total']}"]
    if report["versions"]["model"] == "mock":
        lines[0] += " (가짜 AI가 모두 GENERAL로 답한 점수. 명령 확인용)"
    if len(rows) < report["total"]:
        lines.append(f"한도에 도달해 {report['total'] - len(rows)}개는 풀지 않음")
    for r in rows:
        if not r["passed"]:
            got = "+".join(r["got"]) or f"실패({r['reason']})"
            draft = " [초안 있음]" if r["draft"] else ""
            lines.append(f"틀림 {r['id']}{draft} {r['text']}")
            lines.append(f"     정답 {'+'.join(r['expect'])} / 답 {got}")
    lines.append(f"유료 호출 {report['paidCalls']}번, ${report['costUsd']:.4f}")
    return "\n".join(lines)
