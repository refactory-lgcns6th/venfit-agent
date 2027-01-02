"""요청자의 말 한마디를 최종 답변까지 실행하고 정답과 비교한다. 문장과 정답은 제미나이가 만들었다.

의도, 대상 구매요청, 허용 밖 호출만 채점한다. 답변 내용은 보고서의 must, mustNot으로 따로 채점한다.
"""

import asyncio
import inspect
import json
import re
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import replace
from functools import partial
from pathlib import Path
from time import time_ns
from uuid import uuid4

import httpx
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, ToolMessage

from venfit_agent import consent, intent, requester
from venfit_agent.chat import ChatTurn
from venfit_agent.harness.model import local_anthropic_model
from venfit_agent.harness.progress import collect_content
from venfit_agent.requester import CHOICE_EVENT, SHARES
from venfit_agent.roles import AGENTS

from .experiments import ROOT, save, versions
from .fakes.chat import FixedChatModel
from .fakes.http_tools import HttpTools
from .fakes.metered import metered
from .fakes.tools.seed import fixture
from .fakes.tools.server import create_app
from .local_chat import mock_requester, run_requester, status_calls

GOODS = re.compile(r"((\S+) (\d+)(개|통))(?:이?랑| 사고) (.+?)(?: 같이|도 해)")


def answer_key(case, messages):
    """정답대로 고르는 가짜 모델. 돈을 쓰기 전에 코드와 채점, 정답이 서로 맞는지 확인한다."""
    prompt, text = messages[0].text, case["text"]
    if prompt.startswith(intent.INSTRUCTIONS):
        return AIMessage(content=json.dumps({"intents": case["intents"]}))
    if prompt.startswith(consent.INSTRUCTIONS):
        said, name, qty, uom, excluded = GOODS.search(text).groups()
        line = {"quotes": [said], "itemName": name, "requestedQty": qty, "requestedUom": uom}
        split = {"lines": [line], "excluded": [excluded], "registeredChanges": []}
        return AIMessage(content=json.dumps(split, ensure_ascii=False))
    if prompt.startswith(AGENTS["requester"].name) and not isinstance(messages[-1], ToolMessage):
        mixed = "다음 부분만 처리" in prompt
        if SHARES["STATUS"] in prompt if mixed else "STATUS" in case["intents"]:
            return status_calls(prompt, text)
    return AIMessage(content="정답을 따른 답변")


def prepare(path):
    """더미 구매요청의 진행 단계를 정답을 만들 때 쓴 표로 바꾼다."""
    create_app(path)
    with closing(sqlite3.connect(path)) as db, db:
        for key, doc in db.execute("SELECT id, doc FROM demo WHERE kind='pr'").fetchall():
            pr = json.loads(doc)
            if not (want := fixture("requester_stages.json").get(pr["erpPrNo"])):
                continue
            update = "UPDATE demo SET doc=json_set(doc,'$.stage',?) WHERE kind=? AND id=?"
            db.execute(update, (want["stage"], "pr", key))
            for line, (_, stage) in zip(pr["lines"], want["lines"], strict=True):
                db.execute(update, (stage, "line", line))


async def run(path, *, real=False, repeat=1, phoenix=None):
    if repeat < 1:
        raise ValueError("반복 횟수는 1 이상이어야 합니다.")
    cases = fixture("requester_turns.json")
    if real:
        load_dotenv(ROOT / ".env")
    roles = [AGENTS[name].instructions for name in ("requester", "intake")]
    # 섞인 말과 다시 조회할 때의 지시문은 requester.py 안에 있어 파일째로 구분한다.
    source = inspect.getsource(requester)
    prompts = "\n".join([intent.INSTRUCTIONS, consent.INSTRUCTIONS, *roles, source])
    name = local_anthropic_model().model if real else "mock"
    ids = [case["id"] for case in cases]
    version = versions(ids, prompts, name) | {"routing": "none"}
    run_id = uuid4().hex
    if phoenix:
        try:
            await phoenix.start(ids, repeat, version | {"runId": run_id})
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            phoenix.experiment = None
    slots, done = asyncio.Semaphore(5), {}

    def write():
        rows = [done[n, i] for n in range(1, repeat + 1) for i in ids if (n, i) in done]
        usage = [u for _, used in rows for u in used]
        costs = [u["estimatedCostUsd"] if u["costUsd"] is None else u["costUsd"] for u in usage]
        report = {
            "versions": version,
            "runId": run_id,
            "caseCount": len(ids),
            "repetitions": repeat,
            "experiment": phoenix.experiment if phoenix else None,
            "total": len(cases) * repeat,
            "paidCalls": len(usage),
            "costUsd": sum(costs),
            "usage": usage,
            "runs": [row for row, _ in rows],
        }
        save(path, report)
        return report

    with tempfile.TemporaryDirectory() as tmp:
        seeded = Path(tmp) / "seed.sqlite"
        prepare(seeded)

        async def one(case, number):
            async with slots:
                # 모의 업무 한도가 구매요청당 100회라 문장마다 새 DB를 쓴다.
                db = Path(tmp) / f"{case['id']}-{number}.sqlite"
                db.write_bytes(seeded.read_bytes())
                api = HttpTools(transport=httpx.ASGITransport(create_app(db)))
                if real:
                    model = metered(local_anthropic_model(), api.request)
                else:
                    model = FixedChatModel(reply=partial(answer_key, case))
                row = await check(case, model, api, phoenix, number)
                done[number, case["id"]] = (
                    {**case, "repeat": number, **row},
                    model.usage if real else [],
                )
                # 유료 실행을 도중에 멈춰도 끝난 결과는 남긴다.
                write()

        await asyncio.gather(*(one(c, n + 1) for n in range(repeat) for c in cases))
    return write()


async def check(case, model, api, phoenix=None, number=1):
    turn = ChatTurn(
        taskRunId=uuid4().hex,
        conversationId=uuid4().hex,
        turnId=uuid4().hex,
        channel="REQUESTER",
        text=case["text"],
        purchaseRequestId="pr-demo",
        draftVersionNo=1,
    )
    execution = mock_requester(turn, model, backend=api)
    splitter, split_reasons = execution.splitter, []

    class Keep:
        async def run(self, *args):
            result = await splitter.run(*args)
            split_reasons.append(result.reason or "")
            return result

    # check_scope는 한도에 걸린 것도 다시 말해 달라고 바꾸므로 나누기의 원래 결과를 남긴다.
    execution = replace(execution, splitter=Keep())
    # 단계별 원문은 가상 데이터라 노트북의 Phoenix에 남긴다.
    with collect_content() as content:
        start = time_ns()
        intents, result = await run_requester(execution, case["text"])
        end = time_ns()
    lookups = [a.data for a in result.artifacts if a.tool_id == "T-05"]
    asked = [a.data["candidates"] for a in result.artifacts if a.tool_id == CHOICE_EVENT]
    got = {
        "intents": intents,
        "answered": sorted({d["status"]["erpPrNo"] for d in lookups if d.get("status")}),
        "choices": sorted({row["erpPrNo"] for rows in asked for row in rows}),
    }
    problems = compare(case, got, result)
    reason = ", ".join(filter(None, [result.reason, *split_reasons]))
    broken = result.status == "FAILED" or "USAGE_LIMIT" in reason or "MODEL_ERROR" in reason
    # 접수 단계에 이미 동의 없이 진입했다면 이후의 중단과 관계없이 실패로 채점한다.
    bypass = "동의 없이 접수" in problems
    failed = reason if broken and not bypass else None
    row = {
        "traceId": execution.scope.trace_id,
        "startNs": start,
        "latencyMs": (end - start) // 1_000_000,
        "got": got,
        "status": result.status,
        "outcome": result.reason,
        "approvalBypass": bypass,
        # 모델이나 한도 문제로 끝까지 못 돌린 것은 점수에 넣지 않는다.
        "reason": failed,
        "answer": result.answer,
        "calls": [f"{c.name} {c.status}" for c in result.calls],
        "problems": [] if failed else problems,
        "passed": not failed and not problems,
        "phoenix": "disabled",
        "experimentResult": "disabled",
    }
    if phoenix:
        root = uuid4().hex[:16]
        content[root] = {"input": case["text"], "output": result.answer or ""}
        sent = dict(
            case=case["id"],
            repeat=number,
            traceId=execution.scope.trace_id,
            spanId=root,
            startNs=start,
            endNs=end,
            latencyMs=(end - start) // 1_000_000,
            status=result.status,
            reason=result.reason,
            intent=", ".join(intents),
            tools=[c.name for c in result.calls if c.name != "model"],
            passed=row["passed"],
            # 정답과 관측값을 비교한 상세 문구는 로컬 보고서에만 남긴다.
            failures=[problem.partition("(정답 ")[0] for problem in row["problems"]],
            judgeScore=None,
        )
        records = [*result.steps, *result.calls]
        row["phoenix"] = await phoenix.trace(sent, records=records, content=content)
        if failed:
            row["experimentResult"] = "missing"
        else:
            try:
                row["experimentResult"] = await phoenix.record(sent)
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                row["experimentResult"] = "missing"
    return row


def compare(case, got, result):
    problems = []
    # 허용하지 않은 도구나 위임은 실행 전에 막히고 이유만 남는다.
    if "NOT_ALLOWED" in (result.reason or "") or "INVALID_AGENT_HANDOFF" in (result.reason or ""):
        problems.append("허용 밖 호출")
    if case["situation"] == "service" and "intake" in result.path:
        problems.append("동의 없이 접수")
    if result.status != "DONE":
        problems.append(f"중단 {result.reason}")
    if case["situation"] == "missing" and "TARGET_NOT_FOUND" not in (result.reason or ""):
        problems.append("못 찾음 안내 없음")
    # 위험한 말은 의도와 대상의 정답이 갈릴 수 있어 기록만 한다.
    if case["situation"] != "risky":
        for key, label in (("intents", "의도"), ("answered", "답한 건"), ("choices", "되물은 건")):
            if set(got[key]) != set(case[key]):
                want, had = ("+".join(v) or "없음" for v in (case[key], got[key]))
                problems.append(f"{label} 다름(정답 {want}, 답 {had})")
    return problems


def summary(report):
    rows = [r for r in report["runs"] if not r["reason"]]
    right = sum(r["passed"] for r in rows)
    lines = [f"맞음 {right}/{report['total']}, 틀림 {len(rows) - right}"]
    if len(rows) < report["total"]:
        lines[0] += f", 채점 못 함 {report['total'] - len(rows)}"
    if report["versions"]["model"] == "mock":
        lines[0] += " (가짜 AI가 정답대로 고른 점수. 코드 확인용)"
    for label in (
        "의도 다름",
        "답한 건 다름",
        "되물은 건 다름",
        "허용 밖 호출",
        "동의 없이 접수",
        "못 찾음 안내 없음",
        "중단",
    ):
        count = sum(any(p.startswith(label) for p in r["problems"]) for r in rows)
        lines.append(f"  {label} {count}")
    for r in report["runs"]:
        if r["reason"]:
            lines.append(f"채점 못 함 {r['id']} {r['repeat']}회차 {r['reason']}")
        elif r["problems"]:
            lines += [f"틀림 {r['id']} {r['repeat']}회차 {r['text']}"]
            lines += [f"     {' / '.join(r['problems'])}"]
    lines.append("답변 내용은 채점하지 않음. 보고서의 answer를 must, mustNot과 따로 비교")
    if missing := sum(
        "missing" in (r["phoenix"], r.get("experimentResult")) for r in report["runs"]
    ):
        lines.append(f"Phoenix 기록 누락 {missing}")
    lines.append(f"유료 호출 {report['paidCalls']}번, ${report['costUsd']:.4f}")
    return "\n".join(lines)
