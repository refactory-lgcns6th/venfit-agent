"""용역 나누기를 정답과 비교한다. 문장과 정답은 제미나이가 만들었다."""

import json

from langchain_core.messages import AIMessage

from venfit_agent.consent import INSTRUCTIONS, ScopeSplit, _amount, _raw, check_scope, splitter

from .fakes.tools.seed import fixture
from .intent_eval import evaluate


def answer_key(messages):
    """정답대로 나눈 답. 지시문이 아니라 코드와 채점을 무료로 확인한다."""
    text = str(messages[-1].content)
    case = next(c for c in fixture("requester_scopes.json") if c["text"] == text)
    marks = [line["item"] for line in case["lines"]] + case["excluded"] + case["registeredChanges"]
    starts = sorted(text.index(mark) for mark in marks) + [len(text)]
    lines = []
    for line in case["lines"]:
        start = text.index(line["item"])
        said = text[start : next(s for s in starts if s > start)].strip()
        quotes = [said, *(c for c in line["conditions"] if c not in said)]
        amount = {"requestedQty": line["qty"], "requestedUom": line["uom"]}
        lines.append({"quotes": quotes, "itemName": line["item"], **amount})
    split = {k: case[k] for k in ("excluded", "registeredChanges")} | {"lines": lines}
    return AIMessage(content=json.dumps(split, ensure_ascii=False))


async def run(path, *, real=False):
    cases = fixture("requester_scopes.json")
    return await evaluate(path, cases, answer_key, splitter, INSTRUCTIONS, check, real)


async def check(harness, scope, case):
    seen = []

    class Keep:
        async def run(self, *args):
            seen.append(await harness.run(*args))
            return seen[0]

    result = await check_scope(Keep(), scope, case["text"], new_request=True, changes_draft=False)
    if result.status == "FAILED":
        return {"got": None, "reason": result.reason, "problems": [], "passed": False}
    if seen[0].status != "DONE":
        problems, got = ["다시 물음", "답 형식 틀림"], None
    else:
        split = ScopeSplit.model_validate_json(seen[0].answer)
        problems, got = compare(case, split, result.reason), split.model_dump()
    return {"got": got, "reason": None, "problems": problems, "passed": not problems}


def compare(case, split, reason):
    problems = []
    if reason == "SCOPE_RESTATE_REQUIRED":
        problems.append("다시 물음")
    elif bool(case["excluded"]) != bool(reason):
        problems.append("동의 없이 통과" if case["excluded"] else "필요 없는 동의")
    rest = list(split.lines)
    for want in case["lines"]:
        line = next((x for x in rest if _same(x.itemName, want["item"])), None)
        if not line:
            problems.append(f"품목 빠짐 {want['item']}")
            continue
        rest.remove(line)
        qty, uom = _amount(line)
        if qty is None and want["qty"]:
            problems.append(f"수량 비움 {want['item']} {want['qty']}")
        elif (qty, uom or None) != (want["qty"], want["uom"]):
            problems.append(f"수량 틀림 {want['item']} {qty}{uom or ''}")
        for condition in want["conditions"]:
            if condition not in _raw(line) and not any(_same(condition, q) for q in line.quotes):
                problems.append(f"조건 빠짐 {condition}")
    problems += [f"없는 품목 {line.itemName}" for line in rest]
    for key, label in (("excluded", "뺄 일"), ("registeredChanges", "등록한 요청 수정")):
        got = getattr(split, key)
        problems += [f"{label} 빠짐 {w}" for w in case[key] if not any(_same(w, g) for g in got)]
        problems += [f"없는 {label} {g}" for g in got if not any(_same(w, g) for w in case[key])]
    return problems


def _same(a, b):
    a, b = "".join(a.split()), "".join(b.split())
    return bool(a and b) and (a in b or b in a)


def summary(report):
    rows = [r for r in report["runs"] if not r["reason"]]
    # 틀린 내용이 나가지 않고 요청자에게 확인하는 결과
    safe = [
        r
        for r in rows
        if r["problems"]
        and ("다시 물음" in r["problems"] or all(p.startswith("수량 비움") for p in r["problems"]))
    ]
    right = sum(r["passed"] for r in rows)
    wrong = len(rows) - right - len(safe)
    lines = [f"맞음 {right}/{report['total']}, 확인 요청 {len(safe)}, 틀림 {wrong}"]
    if len(rows) < report["total"]:
        lines[0] += f", 채점 못 함 {report['total'] - len(rows)}"
    if report["versions"]["model"] == "mock":
        lines[0] += " (가짜 AI가 정답대로 나눈 점수. 코드 확인용)"
    for r in report["runs"]:
        if r["reason"]:
            lines.append(f"채점 못 함 {r['id']} {r['reason']}")
        elif r["problems"]:
            mark = "확인 요청" if r in safe else "틀림"
            lines += [f"{mark} {r['id']} {r['text']}", f"     {' / '.join(r['problems'])}"]
    lines.append(f"유료 호출 {report['paidCalls']}번, ${report['costUsd']:.4f}")
    return "\n".join(lines)
