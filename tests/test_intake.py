"""새 요청을 초안에 저장하는 경로. 백엔드의 T-03·T-38 규칙은 모의 전송으로 흉내 낸다."""

import asyncio
import json
import time
from datetime import datetime, timedelta
from decimal import Decimal

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from venfit_agent.chat import RequesterExecution, resolve_chat
from venfit_agent.clients.backend import ToolClient
from venfit_agent.consent import splitter
from venfit_agent.harness import ExecutionHarness, RunContext
from venfit_agent.harness.permissions import role_permissions
from venfit_agent.intake import Intake, change_extractor, extractor
from venfit_agent.intent import classifier
from venfit_agent.main import app
from venfit_agent.orchestration import AgentGraph
from venfit_agent.tools.rfq_mail import KST

from .fakes.chat import FixedChatModel
from .test_chat_api import HEADERS, PATH, TURN

DAY = (datetime.now(KST) + timedelta(days=7)).date().isoformat()
TEXT = "M8 볼트 1,000개 길이 20mm로 다음 주까지 사 줘. 장갑도 필요해"
SCOPE = RunContext(
    agent_id="requester",
    stage="CHAT",
    channel="REQUESTER",
    task_run_id=TURN["taskRunId"],
    trace_id="t",
    conversation_id=TURN["conversationId"],
    turn_id=TURN["turnId"],
    purchase_request_id="draft-1",
)


def spec(name, value=None, unit=None, low=None, high=None):
    return {"specName": name, "unit": unit, "value": value, "minValue": low, "maxValue": high}


def item(name, *quotes, **values):
    empty = {"requestedQty": None, "requestedUom": None, "specs": [], "missingSpecs": []}
    dates = {"dateQuote": None, "requestedDeliveryDate": None}
    return {"itemName": name, "quotes": quotes} | empty | dates | values


BOLT = item(
    "볼트",
    "M8 볼트 1,000개 길이 20mm로 다음 주까지",
    requestedQty="1,000",
    requestedUom="개",
    specs=[spec("나사 규격", "M8"), spec("길이", "20", "mm")],
    dateQuote="다음 주까지",
    requestedDeliveryDate=DAY,
)
GLOVES = item("장갑", "장갑도 필요해", missingSpecs=["크기"])


class Backend:
    """한 초안만 가진 백엔드. 저장 요청이 명세와 다르면 거절한다."""

    def __init__(self, version=1, save_error=None, read_status=200, lines=(), deleted=(), erp=()):
        self.version, self.save_error, self.read_status = version, save_error, read_status
        self.saves, self.lines, self.deleted = [], [dict(line) for line in lines], deleted
        self.unconfirmed = {}
        # ERP 품목 목록, 또는 조회 조건을 받아 응답을 정하는 함수
        self.erp, self.searches, self.conversions = erp, [], []

    def search(self, request):
        """품목명은 띄어쓰기와 대소문자를 빼고 일부만 맞아도, 품목코드는 똑같을 때만 찾는다."""
        query = dict(request.url.params)
        self.searches.append(query)
        assert request.headers["X-Agent-Id"] == "intake" and request.headers["X-Pr-Id"] == "draft-1"
        if callable(self.erp):
            return self.erp(query)
        name = "".join(query.get("name", "").split()).lower()
        items = [
            row
            for row in self.erp
            if name in "".join(row["standardName"].split()).lower()
            and query.get("code", row["itemCode"]) == row["itemCode"]
        ]
        result = ("NONE", "SINGLE", "MULTIPLE")[min(len(items), 2)]
        return httpx.Response(200, json={"data": {"result": result, "items": items}})

    def convert(self, request):
        """단위의 글자가 ERP와 똑같을 때만 바꾸고, 주문 단위의 소수는 거절한다. 초안은 바꾸지 않는다."""
        line_id, sent = request.url.path.split("/")[-2], request.headers
        assert sent["X-Pr-Line-Id"] == line_id
        assert (sent["X-Agent-Id"], sent["X-Pr-Id"]) == ("intake", "draft-1")
        body = json.loads(request.content)
        self.conversions.append((line_id, body))
        line = next(row for row in self.lines if row["purchaseRequestLineId"] == line_id)
        item = next(row for row in self.erp if row["itemCode"] == body["itemCode"])
        asked, unit, pack = line["requestedUom"], item["orderUnit"], item.get("packageRule") or {}
        factor = (
            "1.000" if asked == unit else pack.get("qty") if asked == pack.get("unit") else None
        )
        total = factor and Decimal(line["requestedQty"]) * Decimal(factor)
        if not factor or total % 1:
            return httpx.Response(422, json={"error": {"code": "CONVERSION_UNKNOWN"}})
        evidence = {"kind": "ERP_PACK", "fromUnit": asked, "toUnit": unit}
        evidence |= {"itemCode": item["itemCode"], "conversionFactor": factor}
        data = {"erpQty": f"{total:.3f}", "erpUom": unit, "conversionEvidence": evidence}
        return httpx.Response(200, json={"data": data})

    def __call__(self, request):
        if request.url.path == "/tools/v1/erp/items":
            return self.search(request)
        if request.url.path.endswith("/uom-conversion"):
            assert request.method == "POST"
            return self.convert(request)
        assert request.url.path == "/tools/v1/purchase-requests/draft-1/draft"
        sent = request.headers
        assert (sent["X-Agent-Id"], sent["X-Pr-Id"], sent["X-Stage"]) == (
            "intake",
            "draft-1",
            "CHAT",
        )
        if request.method == "GET":
            assert "X-Pr-Line-Id" not in sent
            # 읽기 실패를 저장 뒤에만 시험할 때는 함수로 받는다.
            status = self.read_status(self) if callable(self.read_status) else self.read_status
            if status != 200:
                return httpx.Response(status, json={})
            data = {"versionNo": self.version, "lines": self.lines}
            return httpx.Response(200, json={"data": data})
        body = json.loads(request.content)
        self.saves.append(body)
        if isinstance(self.save_error, Exception):
            raise self.save_error
        if self.save_error:
            status, code, *details = self.save_error
            return httpx.Response(status, json={"error": {"code": code, "details": details}})
        if sent["If-Match"] != str(self.version) or body["versionNo"] != self.version:
            return httpx.Response(409, json={"error": {"code": "VERSION_MISMATCH"}})
        stored = {line["lineNo"]: line for line in self.lines}
        targets = []
        for line in body["lines"]:
            if line["lineNo"] in self.deleted:
                error = {"code": "VALIDATION_FAILED", "details": [{"field": "lineNo"}]}
                return httpx.Response(422, json={"error": error})
            if line["lineNo"] in stored:
                assert line["purchaseRequestLineId"] == f"line-{line['lineNo']}"
                targets.append(line["purchaseRequestLineId"])
            else:
                assert "purchaseRequestLineId" not in line
        # 기존 품목행을 고칠 때만 그중 하나를 헤더에 적는다.
        assert sent.get("X-Pr-Line-Id") in (targets or [None])
        self.version += 1
        for line in body["lines"]:
            if line["lineNo"] in stored:
                self.edit(stored[line["lineNo"]], line)
                continue
            asked = {name for name in line["missingFields"] if name != "specs"}
            assert asked == {
                name
                for name in ("requestedQty", "requestedUom", "requestedDeliveryDate")
                if line[name] is None
            }
            missing = [*line["missingFields"], "erpItemCode"]
            key = f"line-{line['lineNo']}"
            line = line | {
                "purchaseRequestLineId": key,
                "missingFields": missing,
                "needsReconfirm": [],
            }
            self.lines.append(line)
        data = {"purchaseRequestId": "draft-1", "versionNo": self.version}
        return httpx.Response(200, json={"data": data})

    def edit(self, line, sent):
        """null은 저장된 값을 지키고, 규격은 이름별로 합치고, 품목이 바뀌면 이전 값을 재확인한다."""
        fields = ("itemName", "requestedQty", "requestedUom", "requestedDeliveryDate")
        new = {name: sent[name] for name in fields if sent[name] is not None}
        renamed = line["itemName"] and new.get("itemName", line["itemName"]) != line["itemName"]
        old = {s["specName"]: s for s in (line["specs"] or {}).get("specList", [])}
        told = {s["specName"]: s for s in (sent["specs"] or {}).get("specList", [])}
        specs = old | {name: self.merge(old.get(name, {}), s) for name, s in told.items()}
        again = {*line["needsReconfirm"]}
        if renamed:
            again |= {"specs", "requestedQty", "requestedUom"}
            self.unconfirmed.pop(line["lineNo"], None)
        if "specs" in again:
            # 이전 규격은 이름마다 다른 값을 받아야 풀린다. 새 이름의 규격을 더해도 풀리지 않는다.
            left = self.unconfirmed.get(line["lineNo"]) or {
                name: set(s) - {"specName"} for name, s in old.items()
            }
            for name in left.keys() & told.keys():
                if specs[name] != old[name]:
                    left[name] -= set(told[name])
            left = {name: parts & set(specs[name]) for name, parts in left.items()}
            left = {name: parts for name, parts in left.items() if parts}
            self.unconfirmed[line["lineNo"]] = left
            again -= set() if left else {"specs"}
        # 같은 값을 다시 보내도 요청자가 확인한 것으로 보지 않는다.
        again -= {f for f in fields if not line[f] or new.get(f, line[f]) != line[f]}
        line["needsReconfirm"] = [
            name for name in ("specs", *fields, "erpItemCode") if name in again
        ]
        missing = [name for name in line["missingFields"] if name not in new and name != "specs"]
        if "specs" in sent["missingFields"] or (
            "specs" in line["missingFields"]
            and (not renamed or not specs)
            and old.keys() >= specs.keys()
        ):
            missing.insert(0, "specs")
        # 두 목록은 겹치지 않고, 재확인 중인 항목은 누락에서 빠진다.
        missing = [name for name in missing if name not in line["needsReconfirm"]]
        if line.get("erpItemCode"):
            # 품목이 달라지면 고른 코드를 지우고, 수량이나 단위만 바뀌면 다시 확인한다.
            if renamed or specs != old:
                line["erpItemCode"] = None
                missing.append("erpItemCode")
            elif any(new.get(f, line[f]) != line[f] for f in ("requestedQty", "requestedUom")):
                line["needsReconfirm"].append("erpItemCode")
        line |= new | {"missingFields": missing}
        line["specs"] = {"category": [], "specList": list(specs.values())} if specs else None

    @staticmethod
    def merge(old, sent):
        """말하지 않은 단위와, 범위끼리 합칠 때의 반대쪽 경계는 저장된 값을 지킨다."""
        bounds = {"minValue", "maxValue"}
        both = bounds & old.keys() and bounds & sent.keys()
        return {k: v for k, v in old.items() if k == "unit" or both and k in bounds} | sent


@pytest.fixture
def intake(tmp_path):
    token = tmp_path / "token"
    token.write_text("t")

    def build(backend, lines, lookup=role_permissions):
        def reply(_):
            return AIMessage(json.dumps({"lines": lines}, ensure_ascii=False))

        transport = httpx.MockTransport(backend)
        client = ToolClient("http://backend/tools/v1", token, transport)
        model = FixedChatModel(reply=reply)
        return Intake(extractor(model, lookup), change_extractor(model, lookup), client)

    return build


@pytest.fixture
def save(intake):
    def run(text, lines, backend=None, **kwargs):
        backend = backend or Backend()
        built = intake(backend, lines, **kwargs)
        return asyncio.run(built.save_new(SCOPE, 1, text)), backend

    return run


@pytest.fixture
def ask(intake, monkeypatch):
    """채팅으로 보내고 받은 이벤트를 돌려준다."""

    def send(backend, intents=("NEW_REQUEST",), version=1, text=TEXT, split=None):
        def fixed(answer):
            return FixedChatModel(reply=lambda _: AIMessage(answer))

        harness = ExecutionHarness(fixed("답변"), lookup_permissions=role_permissions)
        execution = RequesterExecution(
            SCOPE,
            AgentGraph(harness),
            classifier(fixed(json.dumps({"intents": intents}))),
            splitter(fixed(json.dumps(split))),
            intake(backend, [BOLT, GLOVES]),
        )
        monkeypatch.setitem(app.dependency_overrides, resolve_chat, lambda: execution)
        target = {"purchaseRequestId": "draft-1", "draftVersionNo": version}
        with TestClient(app) as client:
            body = TURN | {"channel": "REQUESTER", "text": text} | target
            response = client.post(PATH, headers=HEADERS, json=body)
        frames = [frame.splitlines() for frame in response.text.rstrip().split("\n\n")]
        return [(name[7:], json.loads(data[6:])) for name, data in frames]

    return send


ITEM = {"itemCode": "BT-8", "standardName": "육각 볼트", "spec": "M8 x 20", "orderUnit": "EA"}


def test_new_request_is_saved_and_only_missing_values_are_asked(ask):
    # 명세의 나머지 항목은 화면에 보내지 않는다.
    backend = Backend(erp=[ITEM | {"packageRule": None}])
    events = ask(backend)
    [saved] = backend.saves
    assert saved == {
        "versionNo": 1,
        "lines": [
            {
                "lineNo": 1,
                "rawText": "M8 볼트 1,000개 길이 20mm로 다음 주까지",
                "itemName": "볼트",
                "specs": {
                    "specList": [
                        {"specName": "나사 규격", "categorical": "M8"},
                        {"specName": "길이", "unit": "mm", "value": 20},
                    ]
                },
                "requestedQty": "1000",
                "requestedUom": "개",
                "requestedDeliveryDate": DAY,
                "missingFields": [],
            },
            {
                "lineNo": 2,
                "rawText": "장갑도 필요해",
                "itemName": "장갑",
                "specs": None,
                "requestedQty": None,
                "requestedUom": None,
                "requestedDeliveryDate": None,
                "missingFields": [
                    "specs",
                    "requestedQty",
                    "requestedUom",
                    "requestedDeliveryDate",
                ],
            },
        ],
    }
    assert [name for name, _ in events] == [
        "turn.started",
        "intent",
        "message.delta",
        "draft.updated",
        "clarification",
        "item.choice",
        "turn.completed",
    ]
    assert events[2][1]["text"] == (
        "말씀하신 품목을 초안에 저장했습니다. 아직 등록되지 않았습니다.\n"
        f"1. 볼트 1000개, 나사 규격 M8, 길이 20mm, 희망 입고일 {DAY}\n"
        "2. 장갑\n"
        "   확인 필요: 규격(크기), 수량, 단위, 희망 입고일\n"
        "확인이 필요한 내용은 이어서 말씀해 주세요.\n"
        "1번 품목: ERP에서 1건을 찾았습니다. 아래에서 맞는 품목을 골라 주세요. "
        "요청하신 수량(1000개)을 ERP 주문 단위(EA)로 정확히 바꾸지 못했습니다. "
        "전체 수량을 EA 단위까지 붙여 다시 말씀해 주세요."
    )
    assert events[3][1] == {"purchaseRequestId": "draft-1", "versionNo": 2}
    assert events[4][1] == {
        "purchaseRequestLineId": "line-2",
        "fields": ["specs", "requestedQty", "requestedUom", "requestedDeliveryDate"],
    }
    # 물어볼 것이 남은 장갑은 아직 찾지 않는다.
    assert backend.searches == [{"name": "볼트"}]
    assert events[5][1] == {"purchaseRequestLineId": "line-1", "result": "SINGLE", "items": [ITEM]}


def test_nothing_is_saved_before_the_requester_agrees_to_leave_services_out(ask):
    backend = Backend()
    bolt = {"quotes": ["볼트 100개"], "itemName": "볼트"}
    bolt |= {"requestedQty": "100", "requestedUom": "개"}
    events = ask(
        backend,
        intents=("NEW_REQUEST", "OUT_OF_SCOPE"),
        text="볼트 100개 사고 설비 점검도 해 줘",
        split={"lines": [bolt], "excluded": ["설비 점검"], "registeredChanges": []},
    )
    assert "scope.consent.required" in [name for name, _ in events]
    assert backend.saves == []


def test_other_answers_stay_when_the_save_fails(ask):
    events = ask(Backend(save_error=(503, None)), intents=("GENERAL", "NEW_REQUEST"))
    texts = [data["text"] for name, data in events if name == "message.delta"]
    assert texts[0] == "답변" and "저장됐는지 확인하지 못했습니다" in texts[1]
    assert "draft.updated" not in [name for name, _ in events]


@pytest.mark.parametrize(
    ("text", "lines", "reason"),
    [
        ("부품 좀 사고 싶어", [], "ITEM_REQUIRED"),
        ("볼트 10개 사 줘", [item("너트", "너트 10개")], "ITEM_UNCLEAR"),
        ("볼트 10개 사 줘", [item("볼트", "볼트 10개"), item("", "10개")], "ITEM_UNCLEAR"),
        # "열두 개"를 "두 개"로 줄이면 수량이 달라진다.
        (
            "볼트 열두 개 사 줘",
            [item("볼트", "볼트", "두 개", requestedQty="2", requestedUom="개")],
            "ITEM_UNCLEAR",
        ),
    ],
)
def test_nothing_is_saved_when_an_item_does_not_match_the_message(save, text, lines, reason):
    result, backend = save(text, lines)
    assert (result.status, result.reason, backend.saves) == ("DONE", reason, [])
    assert "저장하지 않았습니다" in result.answer


@pytest.mark.parametrize(
    ("text", "values", "field"),
    [
        ("볼트 약 10개", {"requestedQty": "10", "requestedUom": "개"}, "requestedQty"),
        ("볼트 10개 이하", {"requestedQty": "10", "requestedUom": "개"}, "requestedQty"),
        ("볼트 최소 10개", {"requestedQty": "10", "requestedUom": "개"}, "requestedQty"),
        ("볼트 10개", {"requestedQty": "100", "requestedUom": "개"}, "requestedQty"),
        ("볼트 10개", {"requestedQty": "10", "requestedUom": "박스"}, "requestedUom"),
        ("볼트 빨리", {"dateQuote": None, "requestedDeliveryDate": DAY}, "requestedDeliveryDate"),
        (
            "볼트 내일까지",
            {"dateQuote": "모레", "requestedDeliveryDate": DAY},
            "requestedDeliveryDate",
        ),
        (
            "볼트 1월 5일까지",
            {"dateQuote": "1월 5일", "requestedDeliveryDate": "2020-01-05"},
            "requestedDeliveryDate",
        ),
        *(
            (f"볼트 {said}", {"dateQuote": quote, "requestedDeliveryDate": DAY}, field)
            for field in ["requestedDeliveryDate"]
            for said, quote in [
                ("1월 중순쯤", "1월 중순쯤"),
                ("1월 중순까지", "1월 중순"),
                ("1월 15일쯤", "1월 15일"),
                ("대략 1월 15일", "1월 15일"),
                ("다음 달 초", "다음 달 초"),
                ("최대한 빨리", "최대한 빨리"),
            ]
        ),
        (
            "볼트 언젠가",
            {"dateQuote": "언젠가", "requestedDeliveryDate": "미정"},
            "requestedDeliveryDate",
        ),
    ],
)
def test_a_value_the_requester_did_not_clearly_say_is_asked(save, text, values, field):
    _, backend = save(text, [item("볼트", text, **values)])
    [line] = backend.saves[0]["lines"]
    assert line[field] is None and field in line["missingFields"]


@pytest.mark.parametrize(
    ("text", "told", "sent"),
    [
        ("길이 1,500mm", spec("길이", "1,500", "mm"), {"unit": "mm", "value": 1500}),
        ("길이 1234567.5", spec("길이", "1234567.5"), {"value": 1234567.5}),
        ("크기 0402", spec("크기", "0402"), {"categorical": "0402"}),
        ("지름 1,5", spec("지름", "1,5"), {"categorical": "1,5"}),
        ("내압 10bar 이상", spec("내압", unit="bar", low="10"), {"unit": "bar", "minValue": 10}),
        ("길이 20", spec("길이", "20"), {"value": 20}),
        # 모델이 짐작하거나 바꿔 적은 단위
        ("길이 20", spec("길이", "20", "mm"), None),
        ("경도 50 이상", spec("경도", unit="도", low="50"), None),
        ("온도 80", spec("온도", "80", "도"), None),
        ("무게 5 키로", spec("무게", "5", "kg"), None),
        ("단위 cm 20", spec("길이", "20", "m"), None),
        ("경도 HRC 50mm", spec("경도", "50", "HRC"), None),
        ("경도HRC50", spec("경도", "50", "HRC"), {"unit": "HRC", "value": 50}),
        ("길이 20mm", spec("길이", "20mm", "mm"), {"unit": "mm", "value": 20}),
        ("치수 20x30x5mm", spec("내경", "20", "mm"), {"unit": "mm", "value": 20}),
        ("길이 20으로", spec("길이", "20"), {"value": 20}),
        ("길이 20 SUS304", spec("길이", "20"), {"value": 20}),
        (
            "온도 -20~80℃",
            spec("온도", unit="℃", low="-20", high="80"),
            {"unit": "℃", "minValue": -20, "maxValue": 80},
        ),
        (
            "온도 20도에서 80도까지",
            spec("온도", unit="도", low="20", high="80"),
            {"unit": "도", "minValue": 20, "maxValue": 80},
        ),
        ("내압 최대 10bar", spec("내압", unit="bar", high="10"), {"unit": "bar", "maxValue": 10}),
        ("재질 SUS304", spec("재질", "SUS304"), {"categorical": "SUS304"}),
        # 어림잡은 값은 정해진 값으로 저장하지 않는다.
        ("길이 약 20mm", spec("길이", "20", "mm"), None),
        ("길이 약 20mm", spec("길이", "약 20", "mm"), None),
        ("길이 약 20mm", spec("길이", "20mm"), None),
        ("길이 20mm 정도", spec("길이", "20", "mm"), None),
        ("길이 20 mm쯤", spec("길이", "20", "mm"), None),
        ("재질 대충 SUS304", spec("재질", "SUS304"), None),
        ("온도 약 20~80℃", spec("온도", unit="℃", low="20", high="80"), None),
        # 다른 규격의 단위나 잘린 단위를 붙이면 값이 달라진다.
        ("두께 2cm 폭 30mm", spec("두께", "2", "mm"), None),
        ("길이 20mm", spec("길이", "20", "m"), None),
        ("길이 20mm", spec("길이", "20"), None),
        ("길이 8인치", spec("길이", "8", "mm"), None),
        # 이상과 이하를 뒤집거나 빼면 조건이 달라진다.
        ("내압 10bar 이하", spec("내압", unit="bar", low="10"), None),
        ("내압 10bar 이상", spec("내압", unit="bar", high="10"), None),
        ("내압 10bar 이상", spec("내압", "10", "bar"), None),
        ("내압 10bar 초과", spec("내압", unit="bar", low="10"), None),
        ("최대한 20mm", spec("길이", "20", "mm"), None),
        ("온도 −20℃", spec("온도", "20", "℃"), None),
        ("온도 마이너스 20℃", spec("온도", "20", "℃"), None),
        ("넓이 20m²", spec("넓이", "20", "m"), None),
        ("최소한 20mm", spec("길이", "20", "mm"), None),
        ("적어도 20mm", spec("길이", "20", "mm"), None),
        ("최소 두께 20mm", spec("두께", unit="mm", low="20"), {"unit": "mm", "minValue": 20}),
        # 영하와 음수 부호를 빠뜨리면 다른 온도가 된다.
        ("영하 20도 이하", spec("온도", unit="도", high="20"), None),
        ("온도 -20℃", spec("온도", "20", "℃"), None),
        # 같은 값이 다른 조건으로 또 나오거나 조건이 엇갈리면 정하지 않는다.
        ("길이 20mm 폭 20mm 이상", spec("길이", "20", "mm"), None),
        ("최대 20mm 이상", spec("길이", unit="mm", low="20"), None),
        # 잘라 옮긴 값과 단위는 다른 규격이다.
        ("압력 10kg/cm2", spec("압력", "10", "kg"), None),
        ("재질 SUS304L", spec("재질", "SUS304"), None),
        ("내압 10bar보다 크게", spec("내압", "10", "bar"), None),
        ("온도 20~80℃", spec("온도", "20", "℃"), None),
        ("온도 20℃ 압력 80bar", spec("온도", unit="℃", low="20", high="80"), None),
        # 말하지 않은 값, 뒤집힌 범위, 두 가지로 적은 값은 보내지 않고 묻는다.
        ("길이 20", spec("재질", "SUS304"), None),
        ("온도 80~20", spec("온도", low="80", high="20"), None),
        ("길이 20", spec("길이", "20", low="20"), None),
        ("길이 길게", spec("길이", low="길게"), None),
    ],
)
def test_only_specs_found_in_the_message_are_saved(save, text, told, sent):
    _, backend = save(f"볼트 {text}", [item("볼트", f"볼트 {text}", specs=[told])])
    [line] = backend.saves[0]["lines"]
    assert line["specs"] == (sent and {"specList": [{"specName": told["specName"]} | sent]})
    assert ("specs" in line["missingFields"]) is (sent is None)


@pytest.mark.parametrize(
    ("text", "told", "sent"),
    [
        ("M8x20 - 10개", spec("길이", "20"), {"value": 20}),
        ("M8x20 - 10개", spec("나사", "M8x20"), {"categorical": "M8x20"}),
        ("M8x20 - 10개", spec("나사", "M8"), {"categorical": "M8"}),
        ("길이 20mm - 10개", spec("길이", "20", "mm"), {"unit": "mm", "value": 20}),
        ("재질 SUS304 - 10개", spec("재질", "SUS304"), {"categorical": "SUS304"}),
        ("20mm10개", spec("길이", "20", "mm"), {"unit": "mm", "value": 20}),
        ("10개 - 20mm", spec("길이", "20", "mm"), {"unit": "mm", "value": 20}),
        ("20-30mm 10개", spec("길이", unit="mm", low="20", high="30"), {"minValue": 20}),
        ("20-30mm 10개", spec("길이", "30", "mm"), None),
        ("20x30mm 10개", spec("크기", "20x30", "mm"), {"unit": "mm", "categorical": "20x30"}),
        ("M8x20mm 10개", spec("나사", "M8x20", "mm"), {"unit": "mm", "categorical": "M8x20"}),
        ("공차 ±0.1mm", spec("공차", "±0.1", "mm"), {"unit": "mm", "categorical": "±0.1"}),
        ("전원 AC220V", spec("전원", "AC220", "V"), {"unit": "V", "categorical": "AC220"}),
        ("크기 20x30cm2", spec("크기", "20x30", "cm"), None),
        ("길이 약20mm", spec("길이", "약20mm"), None),
        ("길이 20mm쯤", spec("길이", "20mm쯤"), None),
        ("재질 약산성용", spec("용도", "약산성용"), {"categorical": "약산성용"}),
        ("길이 20 미리", spec("길이", "20", "mm"), None),
        ("길이 20mm~", spec("길이", "20", "mm"), None),
        ("온도 20~80℃ 이하", spec("온도", unit="℃", low="20", high="80"), {"maxValue": 80}),
        # 단위를 앞에 쓰는 규격
        ("경도 HRC 50 이상", spec("경도", unit="HRC", low="50"), {"unit": "HRC", "minValue": 50}),
        ("경도 HRC50 이상", spec("경도", unit="HRC", low="50"), {"unit": "HRC", "minValue": 50}),
        ("조도 Ra 1.6", spec("조도", "1.6", "Ra"), {"unit": "Ra", "value": 1.6}),
        ("HRC 58~62", spec("경도", unit="HRC", low="58", high="62"), {"unit": "HRC"}),
        ("경도 약 HRC 50", spec("경도", "50", "HRC"), None),
        ("경도 HRC 50 이상", spec("경도", "50", "HRC"), None),
        ("폭 20 mm 30 두께", spec("두께", "30", "mm"), None),
        # 말한 단위를 확인하지 못하면 단위만 빼고 저장하지 않는다.
        ("20x30센티", spec("크기", "20x30", "cm"), None),
        ("20x30 cm", spec("크기", "20x30", "mm"), None),
        ("압력계 bar 눈금 10", spec("압력", "10", "bar"), None),
        # 수량과 수가 같고 단위의 앞부분이 겹치는 규격
        ("약 10mm 호스 10m", spec("두께", "10", "mm"), None),
        ("5~10mm 호스 10m", spec("두께", "10", "mm"), None),
        ("최소 10mm 호스 10m", spec("두께", unit="mm", low="10"), {"unit": "mm", "minValue": 10}),
        # 다른 말에 붙은 어림말과 조건
        ("M8 다음주쯤 10개", spec("나사", "M8"), {"categorical": "M8"}),
        ("길이 20mm 월말쯤 10개", spec("길이", "20", "mm"), {"unit": "mm", "value": 20}),
        ("M8 열개 이상", spec("나사", "M8"), {"categorical": "M8"}),
        ("적어도 다음 주까지 M8", spec("나사", "M8"), {"categorical": "M8"}),
        ("길이 20mm 내외경 가공", spec("길이", "20", "mm"), {"unit": "mm", "value": 20}),
        ("10mm 두께 이상", spec("두께", unit="mm", low="10"), {"unit": "mm", "minValue": 10}),
    ],
)
def test_words_joined_to_something_else_do_not_change_the_spec(save, text, told, sent):
    bolt = item("볼트", f"볼트 {text}", requestedQty="10", requestedUom="개", specs=[told])
    _, backend = save(f"볼트 {text}", [bolt])
    specs = backend.saves[0]["lines"][0]["specs"]
    assert (specs is None) if sent is None else (specs["specList"][0].items() >= sent.items())


@pytest.mark.parametrize(
    ("text", "quotes", "values", "field"),
    [
        (
            "볼트 길이 20mm 정도로 10개",
            ["볼트 길이 20mm", "10개"],
            [spec("길이", "20", "mm")],
            "specs",
        ),
        ("볼트 영하 20도용", ["볼트", "20도용"], [spec("온도", "20", "도")], "specs"),
        ("볼트 내압 10bar 이상", ["볼트 내압 10bar"], [spec("내압", "10", "bar")], "specs"),
        ("1월 15일쯤까지 볼트", ["1월 15일", "볼트"], "1월 15일", "requestedDeliveryDate"),
        ("약 1월 15일까지 볼트", ["1월 15일까지 볼트"], "1월 15일까지", "requestedDeliveryDate"),
        ("볼트 1월 15일경이면 좋겠어요", ["볼트 1월 15일"], "1월 15일", "requestedDeliveryDate"),
        ("볼트 1월 15일경!", ["볼트 1월 15일"], "1월 15일", "requestedDeliveryDate"),
        ("볼트 1월 초면 돼요", ["볼트 1월 초면"], "1월 초면", "requestedDeliveryDate"),
        ("볼트 2~3일 뒤", ["볼트 2~3일 뒤"], "2~3일 뒤", "requestedDeliveryDate"),
        ("볼트 2~3일 뒤", ["볼트 2~3일 뒤"], "3일 뒤", "requestedDeliveryDate"),
        ("볼트 1월 15일경입니다", ["볼트 1월 15일"], "1월 15일", "requestedDeliveryDate"),
        ("볼트 1월 15일경도 됨", ["볼트 1월 15일경도"], "1월 15일경도", "requestedDeliveryDate"),
        ("볼트 다음 달 초라도", ["볼트 다음 달"], "다음 달", "requestedDeliveryDate"),
        ("볼트 11월 15일까지", ["볼트 11월 15일까지"], "1월 15일까지", "requestedDeliveryDate"),
        ("볼트 12일 뒤", ["볼트 12일 뒤"], "2일 뒤", "requestedDeliveryDate"),
        ("볼트 1/15", ["볼트 1/15"], "1/1", "requestedDeliveryDate"),
        ("볼트 다다음 주까지", ["볼트 다다음 주까지"], "다음 주까지", "requestedDeliveryDate"),
    ],
)
def test_words_the_model_left_out_of_the_quotes_are_checked(save, text, quotes, values, field):
    told = {"specs": values}
    if field == "requestedDeliveryDate":
        told = {"dateQuote": values, "requestedDeliveryDate": DAY}
    _, backend = save(text, [item("볼트", *quotes, **told)])
    [line] = backend.saves[0]["lines"]
    assert line[field] is None and field in line["missingFields"]


def test_another_item_with_a_rough_spec_does_not_blur_this_one(save):
    bolt = item("볼트", "볼트 길이 20mm", specs=[spec("길이", "20", "mm")])
    nut = item("너트", "너트 길이 약 20mm", specs=[spec("길이", "20", "mm")])
    _, backend = save("볼트 길이 20mm, 너트 길이 약 20mm", [bolt, nut])
    first, second = backend.saves[0]["lines"]
    assert first["specs"] and second["specs"] is None


@pytest.mark.parametrize("quote", ["1월 15일", "1월 15일까지"])
@pytest.mark.parametrize("name", ["초경 엔드밀", "경광등", "경첩", "초음파 센서", "중국산 볼트"])
def test_an_item_name_after_the_date_does_not_make_it_vague(save, name, quote):
    text = f"{quote} {name} 10개"
    dates = {"dateQuote": quote, "requestedDeliveryDate": DAY}
    _, backend = save(text, [item(name, text, **dates)])
    assert backend.saves[0]["lines"][0]["requestedDeliveryDate"] == DAY


def test_a_closed_date_is_not_joined_to_the_next_word(save):
    text = "1월 15일까지 초 10개"
    dates = {"dateQuote": "1월 15일까지", "requestedDeliveryDate": DAY}
    _, backend = save(text, [item("초", text, **dates)])
    assert backend.saves[0]["lines"][0]["requestedDeliveryDate"] == DAY


@pytest.mark.parametrize("filler", ["-", "1", "1-", "1x", "1~", "약 ", "최소 ", ","])
def test_long_repeated_text_does_not_stall_the_server(save, filler):
    text = f"약 {filler * (1800 // len(filler))} 볼트 길이 20mm".strip()
    told = {"specs": [spec("길이", "20", "mm")], "dateQuote": text, "requestedDeliveryDate": DAY}
    started = time.perf_counter()
    save(text, [item("볼트", text, **told)])
    assert time.perf_counter() - started < 1


@pytest.mark.parametrize(
    "end", ["\n이상입니다.", "\n\n이상입니다", ", 이상입니다", "\n이상 감사합니다", ",이상"]
)
@pytest.mark.parametrize("copied", [True, False])
def test_closing_words_are_not_read_as_a_condition(save, end, copied):
    nut = f"너트 길이 20mm 50개{end}"
    text = f"볼트 길이 20mm 100개\n{nut}"
    told = {"specs": [spec("길이", "20", "mm")], "requestedUom": "개"}
    quote = nut if copied else "너트 길이 20mm 50개"
    lines = [
        item("볼트", "볼트 길이 20mm 100개", requestedQty="100", **told),
        item("너트", quote, requestedQty="50", **told),
    ]
    _, backend = save(text, lines)
    assert [line["requestedQty"] for line in backend.saves[0]["lines"]] == ["100", "50"]
    assert all(line["specs"] for line in backend.saves[0]["lines"])


@pytest.mark.parametrize("said", ["볼트 10개 이상입니다", "볼트 10개\n이상으로", "볼트 10개 이상"])
def test_a_condition_is_not_read_as_closing_words(save, said):
    _, backend = save(said, [item("볼트", said, requestedQty="10", requestedUom="개")])
    assert backend.saves[0]["lines"][0]["requestedQty"] is None


def test_unit_is_not_shown_without_an_amount(save):
    bolt = item("볼트", "볼트 약 10개", requestedQty="10", requestedUom="개")
    result, _ = save("볼트 약 10개", [bolt])
    assert "1. 볼트\n" in result.answer


def test_two_values_for_the_same_spec_are_asked(save):
    twice = [spec("길이", "20"), spec("길이 ", "30")]
    _, backend = save("볼트 길이 20 30", [item("볼트", "볼트 길이 20 30", specs=twice)])
    [line] = backend.saves[0]["lines"]
    assert line["specs"] is None and "specs" in line["missingFields"]


@pytest.mark.parametrize(
    ("error", "status", "reason"),
    [
        ((409, "VERSION_MISMATCH"), "DONE", "VERSION_MISMATCH"),
        ((409, "DRAFT_NOT_EDITABLE"), "DONE", "DRAFT_NOT_EDITABLE"),
        ((403, "FORBIDDEN"), "STOPPED", "PERMISSION_DENIED"),
        ((404, "NOT_FOUND"), "STOPPED", "PERMISSION_DENIED"),
        ((422, "VALIDATION_FAILED"), "FAILED", "TOOL_ERROR"),
        # 저장을 마친 뒤 응답만 잃었을 수 있어 저장하지 못했다고 하지 않는다.
        ((503, None), "DONE", "SAVE_UNKNOWN"),
        (httpx.ReadTimeout("t"), "DONE", "SAVE_UNKNOWN"),
    ],
)
def test_a_failed_save_is_sent_once_and_never_reported_as_saved(save, error, status, reason):
    result, backend = save(TEXT, [BOLT], Backend(save_error=error))
    assert (result.status, result.reason, len(backend.saves)) == (status, reason, 1)
    assert result.artifacts == () and "초안에 저장했습니다" not in (result.answer or "")
    assert [(call.name, call.status) for call in result.calls] == [
        ("model", "OK"),
        ("T-03", "ERROR"),
    ]


def test_saved_draft_is_reported_even_when_reading_it_back_fails(save):
    result, _ = save(TEXT, [BOLT, GLOVES], Backend(read_status=503))
    assert result.reason == "DRAFT_SAVED" and "초안에 저장했습니다" in result.answer
    assert [artifact.tool_id for artifact in result.artifacts] == ["draft.updated"]


def test_nothing_runs_without_intake_permission(save):
    async def lookup(scope):
        return None if scope.agent_id == "intake" else await role_permissions(scope)

    result, backend = save(TEXT, [BOLT], lookup=lookup)
    assert (result.status, result.reason) == ("STOPPED", "PERMISSION_DENIED")
    assert backend.saves == [] and result.scope == SCOPE
