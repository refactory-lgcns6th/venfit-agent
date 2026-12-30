"""Resolve references only against the last displayed, authorized demo result."""

import re
from time import monotonic
from uuid import uuid4

from venfit_agent.consent import EVENT as CONSENT_EVENT
from venfit_agent.requester import CHOICE_EVENT

from .lab_store import now
from .tools.seed import fixture

CATALOG = fixture("purchasing.json")

ORDINAL = re.compile(r"(첫|한|두|세|네|다섯|\d+)\s*번\s*째|(\d+)\s*번\s*업체")
NUMBERS = {"첫": 1, "한": 1, "두": 2, "세": 3, "네": 4, "다섯": 5}
LINE_REF = re.compile(r"(?<!\d)(\d+)\s*(?:번(?!\s*(?:째|업체))|행)|line-(\d+)", re.I)


def message(role, text, **fields):
    return dict(id=uuid4().hex, role=role, text=text, at=now(), cards=[], **fields)


def requests_write(compact):
    return any(w in compact for w in ("보내", "발송", "전송", "등록해"))


def asks_definition(compact, *, vendor_ref=False):
    if re.search(
        r"무슨(?:뜻|의미)|(?:뜻|의미|정의|란)[이가은는을를]?(?:뭐|무엇|설명|알려|야)", compact
    ):
        return True
    return not vendor_ref and bool(
        re.search(r"(?:인증|거래실적|브리핑|협상|견적|승인)[이가](?:뭐|무엇)", compact)
    )


def requester_lookup(compact):
    return any(word in compact for word in ("상태", "조회", "기록", "진행", "이력", "지난"))


def other_item(text):
    # The chat fixture grants only PR-0001, line-10 (ITEM-001).
    codes = re.findall(r"(PR|ITEM)\s*-\s*(\d+)", text.upper())
    if any(code not in {("PR", "0001"), ("ITEM", "001")} for code in codes):
        return True
    compact = text.replace(" ", "")
    return any(name in compact for name, _, _ in CATALOG["items"][1:])


def resolve(session, text, http):
    """Return tool question, optional clarification and a verified vendor key."""
    compact = text.replace(" ", "")
    if session["user"]["role"] != "buyer":
        return text, None, None
    if requests_write(compact):
        return text, None, None
    lines = [a or b for a, b in LINE_REF.findall(text)]
    refs = [a or b for a, b in ORDINAL.findall(text)]
    mentioned = [name for name in CATALOG["vendors"] if name in compact]
    vendor_ref = bool(refs or mentioned) or any(
        w in compact for w in ("그업체", "그중", "해당업체", "그회사", "다른업체")
    )
    if asks_definition(compact, vendor_ref=vendor_ref):
        return text, None, None
    if (lines and set(lines) != {"10"}) or other_item(text):
        session["ambiguousLine"] = True
        session.pop("vendors", None)
        session.pop("vendorNames", None)
        session.pop("selectedVendor", None)
        return (
            text,
            "조회할 품목행을 하나만 지정해 주세요. 이 환경에서는 10번 품목을 확인할 수 있어요.",
            None,
        )
    vendor = None
    vendors = session.get("vendors", [])
    names = session.get("vendorNames", {})
    by_name = [key for key in vendors if names.get(key) in mentioned]
    implicit = session.get("selectedVendor") and any(w in compact for w in ("거래실적", "인증"))
    if vendor_ref or implicit:
        if refs:
            value = refs[0]
            rank = int(value) if value.isdigit() else NUMBERS[value]
            if len(refs) == 1 and 0 < rank <= len(vendors):
                vendor = vendors[rank - 1]
        elif mentioned:
            vendor = by_name[0] if len(by_name) == 1 else None
        elif "다른업체" not in compact:
            vendor = session.get("selectedVendor")
        if vendor not in vendors or (mentioned and (len(mentioned) != 1 or by_name != [vendor])):
            return (
                text,
                "어느 업체인지 확인해 주세요. 추천 목록에서 한 곳의 이름이나 순서를 알려주세요.",
                None,
            )
        if http and not any(w in compact for w in ("등록", "승인")):
            if "인증" in compact or "거래" in compact:
                if vendor not in {"vendor-1", "vendor-2"}:
                    return text, "이 업체의 실적과 인증은 모의 조회 범위 밖이에요.", None
                lookup = "업체 인증" if "인증" in compact else "거래 실적"
                return "10번 품목 " + lookup, None, vendor
            if "견적" not in compact and "협상" not in compact:
                return "10번 품목 저장된 추천", None, vendor
    follow = any(w in compact for w in ("그품목", "해당품목", "이품목", "그건", "같은품목"))
    active = session.get("line") and not session.get("ambiguousLine")
    if follow and not active and not lines:
        return text, "어느 품목을 말씀하시나요? 예시 품목은 10번입니다.", None
    if (
        active
        and not lines
        and any(
            w in compact
            for w in (
                "기록",
                "이력",
                "추천",
                "거래실적",
                "업체인증",
                "협상",
                "견적비교",
                "상태",
                "그품목",
            )
        )
    ):
        if (
            http
            and "추천" in compact
            and "재추천" not in compact
            and "다시" not in compact
            and follow
        ):
            return "10번 품목 저장된 추천", None, None
        return "10번 품목 " + text, None, vendor
    return text, None, vendor


def unsupported(role, text):
    # A blocked execution is never eligible for a fork; these are local UI gaps only.
    compact = text.replace(" ", "")
    if asks_definition(compact):
        return False
    if role == "requester":
        return not requester_lookup(compact) and ("구매요청" in compact or "보완" in compact)
    return any(
        w in compact
        for w in (
            "견적요청",
            "견적비교",
            "견적서비교",
            "협상",
            "메일초안",
            "회신등록",
            "ERP인계",
            "업체선정",
            "견적의뢰",
        )
    )


def result_message(session, result, text, vendor, mode):
    calls = result["calls"]
    lab = {
        k: result[k]
        for k in (
            "traceId",
            "phoenix",
            "phoenixUrl",
            "status",
            "reason",
            "roles",
            "inputTokens",
            "outputTokens",
            "costUsd",
            "intent",
            "allowedTools",
            "steps",
        )
    }
    partial = any(a.tool_id == "T-06" and a.data["meta"]["partial"] for a in result["artifacts"])
    lab.update(mode=mode, calls=calls, partial=partial)
    ok = result["status"] == "DONE"
    answer = result["answer"] or (
        "실행이 차단되었습니다." if result["status"] == "STOPPED" else "실행을 완료하지 못했습니다."
    )
    reply = message("assistant", answer, lab=lab, mascot="completed" if ok else "error")
    # 버튼을 누르면 그 문장을 새로 보낸다. PR 번호가 없는 초안은 말로 가리킬 수 없어 뺀다.
    actions = []
    for artifact in result["artifacts"]:
        if artifact.tool_id == CHOICE_EVENT:
            rows = artifact.data["candidates"]
            actions += [f"{row['erpPrNo']} 상태 알려줘" for row in rows if row["erpPrNo"]]
        elif artifact.tool_id == CONSENT_EVENT:
            # shortcut: 동의하면 백엔드가 초안을 만드는 U-015 대신, 남긴 품목만 다시 요청한다.
            lines = artifact.data["includedLines"]
            actions.append(", ".join(line["rawText"] for line in lines) + " 구매 요청")
    if actions:
        reply["next"] = {
            "question": "이어서 할 일을 골라 주세요.",
            "actions": list(dict.fromkeys(actions)),
        }
    if not ok:
        return reply
    if partial:
        reply["mascot"] = "needs-review"
    if (
        LINE_REF.search(text)
        and session["user"]["role"] == "buyer"
        and any(c["name"] in {"T-05", "T-08", "T-09", "T-26", "T-28", "T-10"} for c in calls)
    ):
        session["line"] = "line-10"
        session.pop("ambiguousLine", None)
    for artifact in result["artifacts"]:
        data = artifact.data
        if vendor and artifact.tool_id in {"T-08", "T-09"}:
            session["selectedVendor"] = vendor
            reply["text"] = (
                session.get("vendorNames", {}).get(vendor, vendor) + " · " + reply["text"]
            )
        if artifact.tool_id != "T-28":
            continue
        rows = [v for v in data["runs"][0]["vendors"] if v.get("rank")]
        if vendor:
            match = next((v for v in rows if v["vendorId"] == vendor), None)
            if match:
                session["selectedVendor"] = vendor
                reply["text"] = f"{match['vendorName']} · {match['reason']}"
            else:
                reply["text"] = "추천 결과가 바뀌었습니다. 목록을 다시 확인해 주세요."
            continue
        session["vendors"] = [v["vendorId"] for v in rows]
        session["vendorNames"] = {v["vendorId"]: v["vendorName"] for v in rows}
        session.pop("selectedVendor", None)
        if rows:
            reply["text"] = "10번 품목에 저장된 추천 결과입니다."
            reply["cards"].append(
                dict(
                    id=uuid4().hex,
                    type="vendors",
                    title="저장된 추천 업체",
                    columns=["추천 근거"],
                    rows=[
                        dict(
                            code=v["vendorId"],
                            name=v["vendorName"],
                            verdict="ok",
                            cells=[v["reason"]],
                            selected=False,
                            selectable=False,
                        )
                        for v in rows
                    ],
                    actions=[],
                )
            )
            reply["chips"] = [
                "그중 두 번째 업체는 어때?" if len(rows) > 1 else "그중 첫 번째 업체는 어때?",
                "견적 요청 준비해줘",
            ]
    if session.get("line") and not session.get("vendors") and not session.get("ambiguousLine"):
        reply["chips"] = ["그 품목의 업체 추천해줘", "견적 요청 준비해줘"]
    return reply


async def converse(session, text, mode, run, http):
    start = monotonic()
    session["canSample"] = False
    query, clarify, vendor = resolve(session, text, http)
    if clarify:
        reply = message("assistant", clarify, mascot="needs-review")
    else:
        compact = query.replace(" ", "")
        if (
            not http
            and session["user"]["role"] == "buyer"
            and not requests_write(compact)
            and "저장된추천" in compact
            and LINE_REF.search(query)
        ):
            reply = message("assistant", "저장된 추천 조회는 로컬 더미 API에서 사용할 수 있어요.")
            session["canSample"] = True
        else:
            result = await run(session, query, mode, vendor)
            reply = result_message(session, result, query, vendor, mode)
            session["canSample"] = (
                result["status"] == "DONE"
                # 되묻거나 안내로 끝난 답에서는 샘플로 넘어가지 않는다.
                and not result["reason"]
                and not result["artifacts"]
                and unsupported(session["user"]["role"], text)
            )
        if session["canSample"]:
            if "견적요청" in compact or "메일초안" in compact:
                reply["text"] = (
                    "견적요청 메일 작성 도구 연결 전입니다. 별도 샘플에서 업체를 선택해 초안을 만들 수 있어요."
                )
            else:
                reply["text"] += (
                    "\n도구 연결 전입니다. 별도 샘플 대화에서 모의 업무를 진행할 수 있어요."
                )
            reply["mascot"] = "needs-review"
    reply["took"] = round((monotonic() - start) * 1000)
    session["messages"].append(reply)
