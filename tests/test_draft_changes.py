"""작성 중인 초안을 이어서 말한 내용으로 고치는 경로."""

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from venfit_agent.chat import RequesterExecution, resolve_chat
from venfit_agent.clients.backend import ToolClient
from venfit_agent.consent import splitter
from venfit_agent.harness import ExecutionHarness
from venfit_agent.harness.permissions import role_permissions
from venfit_agent.intake import BUTTON, Intake, change_extractor, extractor
from venfit_agent.intent import classifier
from venfit_agent.main import app
from venfit_agent.orchestration import AgentGraph

from .fakes.chat import FixedChatModel
from .test_chat_api import HEADERS, PATH, TURN
from .test_intake import DAY, SCOPE, Backend, item, spec

LENGTH = {"specName": "길이", "unit": "mm", "value": 20}


def line(number, name, **values):
    return {
        "purchaseRequestLineId": f"line-{number}",
        "lineNo": number,
        "rawText": f"{name} 사 줘",
        "itemName": name,
        "specs": None,
        "requestedQty": None,
        "requestedUom": None,
        "requestedDeliveryDate": None,
        "missingFields": ["erpItemCode"],
        "needsReconfirm": [],
    } | values


BOLT = line(
    1,
    "육각 볼트",
    specs={"category": [], "specList": [LENGTH]},
    requestedQty="1000.000",
    requestedUom="개",
    requestedDeliveryDate=DAY,
)
GLOVES = line(
    2,
    "장갑",
    missingFields=["specs", "requestedQty", "requestedUom", "requestedDeliveryDate", "erpItemCode"],
)


def draft(*lines, **options):
    return Backend(version=3, lines=lines or (BOLT, GLOVES), **options)


def change(targets, *quotes, name=None, **values):
    return item(name, *quotes) | {"targets": targets, "isRelative": False} | values


def qty(number, unit="개"):
    return {"requestedQty": number, "requestedUom": unit}


@pytest.fixture
def build(tmp_path):
    token = tmp_path / "token"
    token.write_text("t")

    def make(backend, lines, button=False, lookup=role_permissions, seen=None, find=()):
        def reply(messages):
            if seen is not None:
                seen.append(messages[-1].content)
            told = {"lines": lines, "needsButton": button, "findItems": find}
            return AIMessage(json.dumps(told, ensure_ascii=False))

        model = FixedChatModel(reply=reply)
        client = ToolClient("http://backend/tools/v1", token, httpx.MockTransport(backend))
        return Intake(extractor(model, lookup), change_extractor(model, lookup), client)

    return make


@pytest.fixture
def update(build):
    def run(text, lines, backend=None, version=3, **kwargs):
        backend = backend or draft()
        return asyncio.run(build(backend, lines, **kwargs).update(SCOPE, version, text)), backend

    return run


def test_follow_up_changes_only_what_was_said(build, monkeypatch):
    backend, seen = draft(), []
    text = "아까 볼트 20개로 바꿔 줘"
    intake = build(backend, [change([1], "볼트 20개로", name="볼트", **qty("20"))], seen=seen)

    def fixed(answer):
        return FixedChatModel(reply=lambda _: AIMessage(answer))

    execution = RequesterExecution(
        SCOPE,
        AgentGraph(ExecutionHarness(fixed("답변"), lookup_permissions=role_permissions)),
        classifier(fixed('{"intents":["DRAFT_UPDATE"]}')),
        splitter(fixed("null")),
        intake,
    )
    monkeypatch.setitem(app.dependency_overrides, resolve_chat, lambda: execution)
    target = {"purchaseRequestId": "draft-1", "draftVersionNo": 3}
    with TestClient(app) as client:
        body = TURN | {"channel": "REQUESTER", "text": text} | target
        frames = client.post(PATH, headers=HEADERS, json=body).text.rstrip().split("\n\n")
    events = [(e[7:], json.loads(d[6:])) for e, d in (frame.splitlines() for frame in frames)]

    assert backend.saves == [
        {
            "versionNo": 3,
            "lines": [
                {
                    "lineNo": 1,
                    "rawText": "육각 볼트 사 줘",
                    "itemName": None,
                    "specs": None,
                    "requestedQty": "20",
                    "requestedUom": "개",
                    "requestedDeliveryDate": None,
                    "missingFields": [],
                    "purchaseRequestLineId": "line-1",
                }
            ],
        }
    ]
    assert [name for name, _ in events] == [
        "turn.started",
        "intent",
        "message.delta",
        "draft.updated",
        "item.choice",
        "turn.completed",
    ]
    assert events[2][1]["text"] == (
        "말씀하신 내용을 초안에 반영했습니다. 아직 등록되지 않았습니다.\n"
        f"1. 육각 볼트 20개, 길이 20mm, 희망 입고일 {DAY}\n"
        "1번 품목: ERP에서 찾지 못했습니다. 품목명을 바꾼 뒤 품목을 다시 찾아 달라고 말씀해 주세요."
    )
    assert events[3][1] == {"purchaseRequestId": "draft-1", "versionNo": 4}
    asked = json.loads(seen[0])
    assert asked["요청자의 말"] == text
    assert asked["초안"] == [
        {
            "번호": 1,
            "품목명": "육각 볼트",
            "규격": [LENGTH],
            "수량": "1000",
            "단위": "개",
            "희망 입고일": DAY,
        },
        {"번호": 2, "품목명": "장갑", "확인할 항목": ["규격", "수량", "단위", "희망 입고일"]},
    ]


def test_an_answer_fills_the_missing_values_and_asks_for_the_rest(update):
    said = change([2], "L 사이즈 20켤레", specs=[spec("크기", "L")], **qty("20", "켤레"))
    result, backend = update("L 사이즈 20켤레요", [said])
    assert backend.lines[1]["specs"]["specList"] == [{"specName": "크기", "categorical": "L"}]
    assert "2. 장갑 20켤레, 크기 L\n   확인 필요: 희망 입고일" in result.answer
    assert [a.data for a in result.artifacts][1:] == [
        {"purchaseRequestLineId": "line-2", "fields": ["requestedDeliveryDate"]},
        {"purchaseRequestLineId": "line-2", "result": "NONE", "items": []},
    ]


def test_a_new_item_is_added_while_another_is_changed(update):
    lines = [
        change([1], "볼트 20개로", **qty("20")),
        change([], "너트 30개", name="너트", **qty("30")),
    ]
    result, backend = update("볼트 20개로 하고 너트 30개 추가해 줘", lines)
    first, second = backend.saves[0]["lines"]
    assert (first["lineNo"], first["purchaseRequestLineId"]) == (1, "line-1")
    assert (second["lineNo"], second["itemName"], second["requestedQty"]) == (3, "너트", "30")
    assert "1. 육각 볼트 20개" in result.answer and "3. 너트 30개" in result.answer


@pytest.mark.parametrize(("deleted", "number", "tries"), [((3,), 4, 2), ((3, 4, 5), 6, 3)])
def test_the_number_of_a_deleted_item_is_skipped(update, deleted, number, tries):
    nut = change([], "너트 30개", name="너트", missingSpecs=["크기"], **qty("30"))
    result, backend = update("너트 30개 추가해 줘", [nut], draft(deleted=deleted))
    assert backend.lines[-1]["lineNo"] == number and len(backend.saves) == tries
    assert backend.version == 4 and f"{number}. 너트 30개" in result.answer
    assert "규격(크기)" in result.answer


def test_an_edit_is_not_sent_again_for_a_number_problem(update):
    error = (422, "VALIDATION_FAILED", {"field": "lineNo"})
    said = [change([1], "볼트 20개로", **qty("20"))]
    result, backend = update("볼트 20개로", said, draft(save_error=error))
    assert (result.status, result.reason, len(backend.saves)) == ("FAILED", "TOOL_ERROR", 1)


@pytest.mark.parametrize(
    ("text", "lines", "reason", "shown"),
    [
        ("그거 바꿔 줘", [], "CHANGE_REQUIRED", "바꿀 내용을 확인하지 못했습니다"),
        ("볼트 20개로", [change([1], "볼트 30개로", **qty("30"))], "ITEM_UNCLEAR", "읽지 못"),
        ("볼트 20개로", [change([9], "볼트 20개로", **qty("20"))], "ITEM_UNCLEAR", "읽지 못"),
        ("20개 추가", [change([], "20개", **qty("20"))], "ITEM_UNCLEAR", "읽지 못"),
        (
            "20개로",
            [change([1, 2], "20개로", **qty("20"))],
            "TARGET_UNCLEAR",
            f"1. 육각 볼트 1000개, 길이 20mm, 희망 입고일 {DAY}\n2. 장갑\n",
        ),
        (
            "볼트 20개로, 30개로",
            [change([1], "20개로", **qty("20")), change([1], "30개로", **qty("30"))],
            "TARGET_UNCLEAR",
            "번호",
        ),
        ("볼트 20개쯤", [change([1], "볼트 20개쯤", **qty("20"))], "CHANGE_UNCLEAR", "1번 수량."),
        # 모델이 "쯤"을 빼고 옮겨도 저장하지 않는다.
        ("볼트 20개쯤", [change([1], "볼트 20개", **qty("20"))], "ITEM_UNCLEAR", "읽지 못"),
        ("볼트 두 배로", [change([1], "볼트 두 배로")], "CHANGE_UNCLEAR", "1번 품목."),
        (
            "볼트 빨리",
            [change([1], "볼트 빨리", dateQuote="빨리")],
            "CHANGE_UNCLEAR",
            "1번 희망 입고일",
        ),
        (
            "볼트 길이 약 30mm로",
            [change([1], "볼트 길이 약 30mm로", specs=[spec("길이", "30", "mm")])],
            "CHANGE_UNCLEAR",
            "1번 길이",
        ),
    ],
)
def test_nothing_is_saved_when_the_change_is_unclear(update, text, lines, reason, shown):
    result, backend = update(text, lines)
    assert (result.status, result.reason, backend.saves) == ("DONE", reason, [])
    assert shown in result.answer and "저장하지 않았습니다" in result.answer


@pytest.mark.parametrize(
    ("text", "said", "sent"),
    [
        ("볼트 10개 더", qty("10"), None),
        ("볼트 10개만 더 사 줘", qty("10"), None),
        ("볼트 10개 추가해 줘", qty("10"), None),
        ("볼트 추가로 10개", qty("10"), None),
        ("볼트 두 개 더", qty("2"), None),
        ("볼트 10개가 더 있어야 해", qty("10"), None),
        ("볼트 10개 줄여 줘", qty("10"), None),
        ("추가로 볼트 10개 사 줘", qty("10"), None),
        ("볼트 추가 10개", qty("10"), None),
        ("볼트 10개 증가", qty("10"), None),
        ("볼트 10개 감소", qty("10"), None),
        ("볼트 10개 제외해 줘", qty("10"), None),
        ("볼트 10개 또 사 줘", qty("10"), None),
        ("볼트 1,000개 더", qty("1,000"), None),
        # 코드가 모르는 말은 모델의 표시를 따른다.
        ("볼트 10개 모자라", qty("10") | {"isRelative": True}, None),
        ("장갑 빼고 볼트 10개", qty("10"), ("10", "개")),
        ("추가 요청: 볼트 10개로", qty("10"), ("10", "개")),
        ("더블 볼트 10개", qty("10"), ("10", "개")),
        ("볼트 10개, 더 빨리", qty("10"), ("10", "개")),
        ("볼트 10개 빼 줘", qty("10"), None),
        ("볼트 10개로 줄여 줘", qty("10"), ("10", "개")),
        ("볼트 1000개에서 10개로 늘려 줘", qty("10"), ("10", "개")),
        ("볼트 수량은 20으로", qty("20", None), ("20", None)),
        ("볼트 수량 1,500으로 바꿔 줘", qty("1,500", None), ("1500", None)),
        # 모델이 초안의 단위를 옮겨 적어도 말한 수만 쓴다.
        ("볼트 수량 20", qty("20", "개"), ("20", None)),
        ("볼트 수량 20 박스로", qty("20", None), None),
        ("볼트 수량 20, 30개", qty("20", None), None),
        ("볼트 수량 약 20으로", qty("20", None), None),
        ("볼트 수량 0으로", qty("0", None), None),
        ("볼트 길이 20으로", qty("20", None), None),
        ("볼트 20박스로", qty("20", "박스"), ("20", "박스")),
        # 수를 모르는 채 단위만 바꾸면 1000박스가 된다.
        ("볼트 두 박스쯤으로", qty("2", "박스"), None),
        ("볼트 박스로", qty(None, "박스"), None),
        ("볼트 단위는 박스로", qty(None, "박스"), (None, "박스")),
    ],
)
def test_only_an_exact_amount_replaces_the_old_one(update, text, said, sent):
    result, backend = update(text, [change([1], text, **said)])
    if sent is None:
        assert backend.saves == [] and result.reason == "CHANGE_UNCLEAR"
    else:
        [row] = backend.saves[0]["lines"]
        assert (row["requestedQty"], row["requestedUom"]) == sent


def test_an_added_amount_is_used_when_the_draft_has_none(update):
    _, backend = update("장갑 10켤레 추가", [change([2], "장갑 10켤레 추가", **qty("10", "켤레"))])
    assert backend.saves[0]["lines"][0]["requestedQty"] == "10"


def test_clear_values_are_saved_and_the_unclear_ones_are_told(update):
    text = "볼트 20개로, 길이는 약 30mm"
    said = change(
        [1], "볼트 20개로", "길이는 약 30mm", specs=[spec("길이", "30", "mm")], **qty("20")
    )
    result, backend = update(text, [said])
    [row] = backend.saves[0]["lines"]
    # 담긴 규격을 누락으로 적으면 다시 말해도 백엔드에서 누락이 풀리지 않는다.
    assert (row["requestedQty"], row["specs"], row["missingFields"]) == ("20", None, [])
    assert "바꾸지 않은 내용: 1번 길이" in result.answer and "길이 20mm" in result.answer


def test_changing_the_amount_does_not_reopen_confirmed_specs(update):
    said = change([1], "볼트 20개로", missingSpecs=["강도 등급"], **qty("20"))
    _, backend = update("볼트 20개로", [said])
    assert backend.saves[0]["lines"][0]["missingFields"] == []


def test_replacing_the_item_asks_to_check_the_old_values(update):
    said = change([1], "볼트 말고 너트로", name="너트", missingSpecs=["재질"])
    result, backend = update("볼트 말고 너트로 바꿔 줘", [said])
    [row] = backend.saves[0]["lines"]
    assert (row["itemName"], row["missingFields"]) == ("너트", ["specs"])
    assert "확인 필요: 규격(재질)" in result.answer and "바꾸지 않은" not in result.answer
    assert "바뀐 품목에 맞는지 확인 필요: 규격, 수량, 단위" in result.answer
    assert (
        "이전 규격이 필요 없거나 그대로 쓰려면" in result.answer
        and "값(수량, 단위)은" in result.answer
    )
    # 누락과 재확인을 모두 화면에 되묻고, 같은 항목은 한 번만 적는다.
    fields = ["specs", "requestedQty", "requestedUom"]
    assert result.artifacts[1].data["fields"] == fields


def test_only_the_values_left_to_check_are_guided(update):
    said = change([1], "볼트 말고 면장갑 20켤레로", name="면장갑", **qty("20", "켤레"))
    result, _ = update("볼트 말고 면장갑 20켤레로 바꿔 줘", [said])
    assert (
        "이전 규격이 필요 없거나 그대로 쓰려면" in result.answer and "고치기" not in result.answer
    )


SWAP = "볼트 말고 면장갑 20켤레로 바꿔 줘"
GUIDE = "먼저 새 품목으로 추가해 달라고 말씀하신 뒤 기존 품목을 초안에서 삭제"


def test_an_old_spec_the_new_item_does_not_need_can_be_left_behind(update):
    """면장갑에는 볼트의 길이가 필요 없다. 안내대로 새 품목으로 추가하면 재확인이 남지 않는다."""
    said = change([1], "볼트 말고 면장갑 20켤레로", name="면장갑", **qty("20", "켤레"))
    result, backend = update(SWAP, [said], draft(BOLT))
    assert GUIDE in result.answer

    size = change([1], "크기는 L이요", specs=[spec("크기", "L")])
    result, _ = update("크기는 L이요", [size], backend, version=4)
    assert backend.lines[0]["needsReconfirm"] == ["specs"] and GUIDE in result.answer

    text = "면장갑 20켤레, 크기 L을 새 품목으로 추가해 줘"
    new = change([], text, name="면장갑", specs=[spec("크기", "L")], **qty("20", "켤레"))
    result, _ = update(text, [new], backend, version=5)
    added = backend.lines[1]
    assert [one["specName"] for one in added["specs"]["specList"]] == ["크기"]
    assert (added["lineNo"], added["needsReconfirm"]) == (2, []) and GUIDE not in result.answer


def test_a_new_value_for_the_old_spec_needs_no_more_checking(update):
    nut = change([1], "볼트 말고 너트 20봉으로", name="너트", **qty("20", "봉"))
    _, backend = update("볼트 말고 너트 20봉으로 바꿔 줘", [nut], draft(BOLT))
    length = change([1], "길이 5mm로", specs=[spec("길이", "5", "mm")])
    result, _ = update("길이 5mm로", [length], backend, version=4)
    assert backend.lines[0]["needsReconfirm"] == [] and GUIDE not in result.answer


def test_item_code_to_choose_again_is_not_guided_as_an_old_value(update):
    bolt = BOLT | {"needsReconfirm": ["erpItemCode"]}
    result, _ = update("볼트 20개로", [change([1], "볼트 20개로", **qty("20"))], draft(bolt))
    assert "확인" not in result.answer


@pytest.mark.parametrize(
    ("old", "text", "name", "sent"),
    [
        ("육각 볼트", "볼트 20개로", "볼트", None),
        ("육각 볼트", "육각볼트 20개로", "육각볼트", None),
        ("밸브", "밸브 30개 말고 20개로", "밸브", None),
        ("밸브 커버", "밸브 커버 말고 밸브로 바꾸고 20개로", "밸브", "밸브"),
        ("밸브 커버", "밸브 커버 대신 밸브 20개로", "밸브", "밸브"),
        ("밸브 커버", "밸브커버가 아니라 밸브 20개로", "밸브", "밸브"),
        ("밸브 커버", "밸브 커버를 밸브로 바꾸고 20개로", "밸브", "밸브"),
        ("밸브 커버", "밸브 커버를 밸브 커버 20개로", "밸브", None),
        ("육각 볼트", "너트 말고 볼트 20개로", "볼트", None),
        ("육각 볼트", "장갑이 아니라 볼트 20개로 바꿔 줘", "볼트", None),
        ("육각 볼트", "볼트로 20개", "볼트", None),
        ("볼트", "육각 볼트로 바꾸고 20개로", "육각 볼트", "육각 볼트"),
    ],
)
def test_a_name_that_only_points_at_the_item_does_not_replace_it(update, old, text, name, sent):
    backend = draft(BOLT | {"itemName": old})
    _, backend = update(text, [change([1], text, name=name, **qty("20"))], backend)
    [row] = backend.saves[0]["lines"]
    assert (row["itemName"], row["requestedQty"]) == (sent, "20")


@pytest.mark.parametrize(
    "text",
    [
        "밸브로 바꾸고 20개로",
        "밸브 커버 말고 그냥 밸브로 20개",
        "밸브 커버 10개 말고 밸브 20개로",
        "밸브 커버는 말고 밸브로 20개",
    ],
)
def test_an_overlapping_new_name_that_was_not_applied_is_told(update, text):
    backend = draft(BOLT | {"itemName": "밸브 커버"})
    result, backend = update(text, [change([1], text, name="밸브", **qty("20"))], backend)
    assert backend.saves[0]["lines"][0]["itemName"] is None
    assert "바꾸지 않은 내용: 1번 품목명." in result.answer


@pytest.mark.parametrize(
    ("values", "shown"),
    [({"isRelative": True}, "1번 수량(바꾸려면"), ({}, "1번 품목.")],
)
def test_an_item_without_a_value_is_told_when_another_item_is_saved(update, values, shown):
    lines = [
        change([1], "볼트는 두 배로", **values),
        change([2], "장갑은 20켤레로", **qty("20", "켤레")),
    ]
    result, backend = update("볼트는 두 배로, 장갑은 20켤레로", lines)
    assert [row["lineNo"] for row in backend.saves[0]["lines"]] == [2]
    assert f"바꾸지 않은 내용: {shown}" in result.answer


@pytest.mark.parametrize(
    ("text", "number", "relative"),
    [
        (f"볼트 500개도 {DAY}까지 재질 SUS304로 필요해요", "500", True),
        (f"볼트 500개 더, {DAY}까지 재질 SUS304로", "500", False),
        (f"볼트도 더 필요해요, {DAY}까지 재질 SUS304로요", None, True),
        (f"볼트 두 배로 하고 {DAY}까지 재질 SUS304로", None, True),
    ],
)
def test_values_said_for_more_of_an_item_do_not_change_it(update, text, number, relative):
    """더 살 500개의 날짜와 규격을 이미 담긴 1000개에 적으면 안 된다."""
    said = change([1], text, isRelative=relative, specs=[spec("재질", "SUS304")])
    said |= qty(number, number and "개") | {
        "dateQuote": DAY,
        "requestedDeliveryDate": DAY,
        "missingSpecs": ["강도 등급"],
    }
    result, backend = update(text, [said])
    assert backend.saves == [] and result.reason == "CHANGE_UNCLEAR"
    assert "1번 재질, 강도 등급, 수량(바꾸려면" in result.answer and "희망 입고일." in result.answer

    gloves = change([2], "장갑 20켤레", **qty("20", "켤레"))
    _, backend = update(f"{text}, 장갑 20켤레", [said, gloves])
    assert [row["lineNo"] for row in backend.saves[0]["lines"]] == [2]


def test_a_new_name_said_with_a_relative_amount_is_told(update):
    text = "볼트 말고 너트로, 10개 더"
    said = change([1], text, name="너트", isRelative=True, **qty("10"))
    result, backend = update(text, [said])
    assert backend.saves == [] and "1번 품목명, 수량(바꾸려면" in result.answer


@pytest.mark.parametrize("targets", [[1, 2], [9]])
def test_the_button_is_guided_even_when_the_target_is_unclear(update, targets):
    said = change(targets, "20개로", **qty("20"))
    result, backend = update("20개로 하고 하나는 빼 줘", [said], button=True)
    assert backend.saves == [] and BUTTON in result.answer


@pytest.mark.parametrize(
    ("text", "value", "saved"),
    [
        ("볼트 길이 10mm 늘려 줘", "10", False),
        ("볼트 길이 10mm 더 길게", "10", False),
        ("볼트 길이 10mm만큼 길게", "10", False),
        ("볼트 길이를 5mm 줄여 줘", "5", False),
        ("볼트 길이 30mm로 늘려 줘", "30", True),
        ("볼트 길이 30mm, 더 빨리", "30", True),
    ],
)
def test_a_spec_moved_from_the_current_value_is_not_saved(update, text, value, saved):
    said = change([1], text, specs=[spec("길이", value, "mm")])
    result, backend = update(text, [said])
    assert bool(backend.saves) is saved
    assert ("1번 길이." in result.answer) is not saved


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("장갑 사이즈 L 추가해 줘", spec("사이즈", "L")),
        ("장갑 두께 5mm 추가해 줘", spec("두께", "5", "mm")),
    ],
)
def test_a_missing_spec_can_be_added(update, text, said):
    _, backend = update(text, [change([2], text, specs=[said])])
    [row] = backend.saves[0]["lines"]
    assert [one["specName"] for one in row["specs"]["specList"]] == [said["specName"]]


def test_a_date_is_saved_when_another_item_is_postponed(update):
    lines = [
        change([2], "장갑은 1월 21일", dateQuote="1월 21일", requestedDeliveryDate=DAY),
        change([1], "볼트 3일 늦춰 줘", dateQuote="3일"),
    ]
    result, backend = update("장갑은 1월 21일, 볼트 3일 늦춰 줘", lines)
    assert [row["lineNo"] for row in backend.saves[0]["lines"]] == [2]
    assert "바꾸지 않은 내용: 1번 희망 입고일." in result.answer


def test_a_moved_spec_does_not_drop_the_other_spec(update):
    text = "볼트 길이 10mm 늘리고 재질 SUS304로"
    said = change([1], text, specs=[spec("길이", "10", "mm"), spec("재질", "SUS304")])
    result, backend = update(text, [said])
    [row] = backend.saves[0]["lines"]
    assert [one["specName"] for one in row["specs"]["specList"]] == ["재질"]
    assert "바꾸지 않은 내용: 1번 길이." in result.answer


@pytest.mark.parametrize(
    ("text", "quote", "saved"),
    [
        ("볼트 희망 입고일 일주일 늦춰 줘", "일주일", False),
        ("볼트 일주일 앞당겨 줘", "일주일", False),
        ("볼트 일주일 더 미뤄 줘", "일주일 더 미뤄", False),
        ("볼트 일주일 뒤로 미뤄 줘", "일주일 뒤", False),
        ("볼트 일주일 앞으로 당겨 줘", "일주일", False),
        ("볼트 일주일 추가로 늦춰 줘", "일주일", False),
        ("볼트 일주일 연기해 줘", "일주일", False),
        ("볼트 일주일 빨리 받고 싶어", "일주일", False),
        ("볼트 일주일 일찍 받고 싶어", "일주일", False),
        ("볼트 3일 늦춰 줘", "3일", False),
        ("볼트 두 달 후로 미뤄 줘", "두 달", False),
        ("볼트 2주 정도 늦춰 줘", "2주", False),
        ("볼트 5개월만 미뤄 줘", "5개월", False),
        ("볼트 하루만큼 당겨 줘", "하루", False),
        ("볼트 이틀을 앞당겨 줘", "이틀", False),
        ("볼트 나흘 늦게 받을게", "나흘", False),
        ("볼트 1월 21일에서 3일 늦춰 줘", "1월 21일", False),
        ("볼트 다음 달 5일 일찍 받게 해 줘", "다음 달 5일", True),
        ("볼트 이번 달 21일 빨리 받게 해 줘", "이번 달 21일", True),
        ("볼트 내일까지 하루빨리 부탁해", "내일까지", True),
        (f"볼트 {DAY}에 빨리 받고 싶어", DAY, True),
        ("볼트 내일 빨리 받고 싶어", "내일", True),
        ("볼트 다음 주 월요일 오전 일찍이요", "다음 주 월요일", True),
        ("볼트 1월 21일 일찍 받게 해 줘", "1월 21일", True),
        ("볼트 21일로 미뤄 줘", "21일", True),
        (f"볼트 {DAY}일 일찍 받게 해 줘", f"{DAY}일", True),
        (f"볼트 {DAY}로 미뤄 줘", DAY, True),
        (f"볼트 {DAY}로 입고일 앞당겨 줘", DAY, True),
        (f"볼트 {DAY}까지 빨리", DAY, True),
        (f"볼트 {DAY}, 미루지 말고", DAY, True),
    ],
)
def test_a_date_moved_from_the_current_one_is_not_saved(update, text, quote, saved):
    said = change([1], text, dateQuote=quote, requestedDeliveryDate=DAY)
    result, backend = update(text, [said])
    assert bool(backend.saves) is saved
    assert ("1번 희망 입고일." in result.answer) is not saved


def test_an_item_name_that_was_not_said_is_not_reported(update):
    result, _ = update("볼트 20개로 바꿔 줘", [change([1], "볼트 20개로 바꿔 줘", **qty("20"))])
    assert "바꾸지 않은" not in result.answer


def test_required_specs_still_missing_after_an_answer_are_asked(update):
    said = change([2], "L 사이즈요", specs=[spec("크기", "L")], missingSpecs=["재질"])
    result, _ = update("L 사이즈요", [said])
    assert "규격(재질)" in result.answer


def test_an_unclear_new_spec_is_told_even_when_only_another_item_is_saved(update):
    lines = [
        change([1], "볼트 강도는 약 8.8로", specs=[spec("강도", "8.8")]),
        change([2], "장갑 20켤레", **qty("20", "켤레")),
    ]
    result, backend = update("볼트 강도는 약 8.8로, 장갑 20켤레", lines)
    assert [row["lineNo"] for row in backend.saves[0]["lines"]] == [2]
    assert "바꾸지 않은 내용: 1번 강도." in result.answer


def test_an_unclear_new_spec_on_a_saved_item_is_asked_once(update):
    text = "볼트 20개로, 강도는 약 8.8로"
    said = change([1], "볼트 20개로", "강도는 약 8.8로", specs=[spec("강도", "8.8")], **qty("20"))
    result, backend = update(text, [said])
    assert backend.saves[0]["lines"][0]["missingFields"] == ["specs"]
    assert "확인 필요: 규격(강도)" in result.answer and "바꾸지 않은" not in result.answer


def test_the_button_is_guided_even_when_the_change_is_unclear(update):
    said = change([1], "볼트 10개 더", isRelative=True, **qty("10"))
    result, backend = update("장갑은 빼고 볼트 10개 더", [said], button=True)
    assert backend.saves == [] and BUTTON in result.answer and "1번 수량" in result.answer


@pytest.mark.parametrize("also", [True, False])
def test_removal_and_registration_are_left_to_the_buttons(update, also):
    lines = [change([1], "볼트 20개로", **qty("20"))] if also else []
    result, backend = update("장갑은 빼고 볼트 20개로", lines, button=True)
    assert BUTTON in result.answer and len(backend.saves) == also
    assert result.reason == ("DRAFT_SAVED" if also else "BUTTON_REQUIRED")


def test_a_draft_changed_in_the_meantime_is_not_overwritten(update):
    said, seen = [change([1], "볼트 20개로", **qty("20"))], []
    result, backend = update("볼트 20개로", said, version=2, seen=seen)
    assert (result.reason, backend.saves, seen) == ("VERSION_MISMATCH", [], [])


@pytest.mark.parametrize(
    ("error", "status", "reason"),
    [
        ((409, "VERSION_MISMATCH"), "DONE", "VERSION_MISMATCH"),
        ((409, "DRAFT_NOT_EDITABLE"), "DONE", "DRAFT_NOT_EDITABLE"),
        ((422, "VALIDATION_FAILED", {"field": "specs"}), "DONE", "SPEC_CONFLICT"),
        ((403, "FORBIDDEN"), "STOPPED", "PERMISSION_DENIED"),
        ((503, None), "DONE", "SAVE_UNKNOWN"),
        (httpx.ReadTimeout("t"), "DONE", "SAVE_UNKNOWN"),
    ],
)
def test_a_failed_change_is_sent_once_and_not_reported_as_saved(update, error, status, reason):
    said = [
        change([1], "볼트 20개로", **qty("20")),
        change([], "너트 3개", name="너트", **qty("3")),
    ]
    result, backend = update("볼트 20개로, 너트 3개", said, draft(save_error=error))
    assert (result.status, result.reason, len(backend.saves)) == (status, reason, 1)
    assert result.artifacts == () and "반영했습니다" not in (result.answer or "")


def test_nothing_is_changed_when_the_draft_cannot_be_read(update):
    said, seen = [change([1], "볼트 20개로", **qty("20"))], []
    result, backend = update("볼트 20개로", said, draft(read_status=503), seen=seen)
    assert (result.status, result.reason) == ("FAILED", "TOOL_ERROR")
    assert backend.saves == [] and seen == []


def test_the_change_is_reported_even_when_reading_it_back_fails(update):
    backend = draft(read_status=lambda b: 503 if b.saves else 200)
    result, _ = update("볼트 20개로", [change([1], "볼트 20개로", **qty("20"))], backend)
    assert result.reason == "DRAFT_SAVED" and "초안에서 확인해 주세요" in result.answer
    assert [a.tool_id for a in result.artifacts] == ["draft.updated"]


def test_the_draft_is_not_read_without_intake_permission(update):
    async def lookup(scope):
        return None if scope.agent_id == "intake" else await role_permissions(scope)

    backend, said = draft(read_status=500), [change([1], "볼트 20개로", **qty("20"))]
    result, _ = update("볼트 20개로", said, backend, lookup=lookup)
    assert (result.status, result.reason) == ("STOPPED", "PERMISSION_DENIED")
    assert result.calls == () and result.scope == SCOPE
