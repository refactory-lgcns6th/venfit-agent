"""초안 품목을 ERP에서 찾아 후보와 ERP 주문 수량을 보여 주는 경로(T-02, T-27, item.choice)."""

import asyncio
import json

import httpx
import pytest
from langchain_core.messages import AIMessage

from venfit_agent.clients.backend import ToolClient
from venfit_agent.harness.middleware import MAX_TOOL_CALLS
from venfit_agent.harness.permissions import role_permissions
from venfit_agent.intake import (
    BUTTON,
    DRAFT_EVENT,
    DRAFT_MOVED,
    ITEM_EVENT,
    MORE,
    NOT_CONVERTED,
    NOT_FOUND,
    NOT_SEARCHED,
    PREVIEW_LIMIT,
    Intake,
    _is_written,
    change_extractor,
    extractor,
)

from .fakes.chat import FixedChatModel
from .test_draft_changes import BOLT, GLOVES, LENGTH, change, draft, line, qty
from .test_intake import DAY, SCOPE, Backend, item, spec


def erp(code, name="육각 볼트", spec="M8 x 20"):
    return {"itemCode": code, "standardName": name, "spec": spec, "orderUnit": "EA"}


SHORT, LONG = erp("BT-20"), erp("BT-30", spec="M8 x 30")
PICKED = BOLT | {"erpItemCode": "BT-30", "missingFields": [], "lineStatus": "READY"}


@pytest.fixture
def run(tmp_path):
    token = tmp_path / "token"
    token.write_text("t")

    def send(backend, lines=(), find=(), text="볼트 20개로", button=False, new=False):
        told = {"lines": lines} | ({} if new else {"needsButton": button, "findItems": find})

        def reply(messages):
            send.asked = messages[-1].content
            return AIMessage(json.dumps(told, ensure_ascii=False))

        model = FixedChatModel(reply=reply)
        client = ToolClient("http://backend/tools/v1", token, httpx.MockTransport(backend))
        built = Intake(
            extractor(model, role_permissions), change_extractor(model, role_permissions), client
        )
        call = built.save_new if new else built.update
        result = asyncio.run(call(SCOPE, backend.version, text))
        return result, [a.data for a in result.artifacts if a.tool_id == ITEM_EVENT]

    return send


def codes(choice):
    return [row["itemCode"] for row in choice["items"]]


TO_20 = [change([1], "볼트 20개로", **qty("20"))]


def test_only_items_with_the_told_spec_are_shown(run):
    backend = draft(erp=[LONG, SHORT])
    result, [choice] = run(backend, TO_20)
    assert choice == {"purchaseRequestLineId": "line-1", "result": "SINGLE", "items": [SHORT]}
    assert "규격이 적혀 있지 않은 1건은 뺐습니다" in result.answer
    assert backend.searches == [{"name": "육각 볼트"}]
    assert ("T-02", "OK") in [(call.name, call.status) for call in result.calls]


def test_items_are_shown_even_when_no_spec_matches(run):
    """규격 표기만 달라도 후보 없음이라고 하면 있는 품목을 미등록으로 표시하게 된다."""
    result, [choice] = run(draft(erp=[LONG, erp("BT-T", spec="스무 밀리")]), TO_20)
    assert choice["result"] == "MULTIPLE" and codes(choice) == ["BT-30", "BT-T"]
    assert "규격이 적힌 품목은 찾지 못했으니" in result.answer and "뺐습니다" not in result.answer


def test_items_that_match_more_specs_come_first(run):
    specs = [LENGTH, {"specName": "나사 규격", "categorical": "M8"}]
    specs += [{"specName": "재질", "categorical": "SUS304"}]
    bolt = BOLT | {"specs": {"category": [], "specList": specs}}
    _, [choice] = run(draft(bolt, erp=[erp("A", spec="M6"), LONG, SHORT]), TO_20)
    assert codes(choice) == ["BT-20", "BT-30", "A"]


def test_an_item_code_said_as_the_name_is_found(run):
    glove = erp("GLV-NIT-M", "니트릴 장갑", "M, 100매")
    for name, searches in (("GLV-NIT-M", 2), ("고무 장갑", 1)):
        backend = draft(line(1, name, requestedQty="1"), erp=[glove])
        _, [choice] = run(backend, TO_20, text="볼트 20개로")
        assert len(backend.searches) == searches
        assert choice["result"] == ("SINGLE" if searches == 2 else "NONE")


def refuse(status, code=None):
    return lambda _: httpx.Response(status, json={"error": {"code": code}})


def drop(_):
    raise httpx.ConnectError("x")


def answer(result, *items):
    return lambda _: httpx.Response(200, json={"data": {"result": result, "items": items}})


@pytest.mark.parametrize(
    ("reply", "result", "told"),
    [
        (refuse(503, "ERP_UNAVAILABLE"), "LOOKUP_FAILED", "없다는 뜻은 아니니"),
        (refuse(401, "AUTH_REQUIRED"), "LOOKUP_FAILED", "없다는 뜻은 아니니"),
        (drop, "LOOKUP_FAILED", "없다는 뜻은 아니니"),
        # 결과와 후보 수가 어긋난 응답을 후보 없음으로 읽지 않는다.
        (answer("MULTIPLE"), "LOOKUP_FAILED", "없다는 뜻은 아니니"),
        (answer("NONE", SHORT), "LOOKUP_FAILED", "없다는 뜻은 아니니"),
        (answer("SINGLE", {"itemCode": "A"}), "LOOKUP_FAILED", "없다는 뜻은 아니니"),
        (refuse(403, "ERP_FORBIDDEN"), "FORBIDDEN", "권한이 없습니다"),
        (answer("NONE"), "NONE", "찾지 못했습니다"),
    ],
)
def test_a_failed_search_is_not_reported_as_no_item(run, reply, result, told):
    backend = draft(erp=reply)
    ran, [choice] = run(backend, TO_20)
    assert (choice["result"], choice["items"]) == (result, [])
    # 이미 저장한 내용은 그대로 알린다.
    assert ran.reason == "DRAFT_SAVED" and len(backend.saves) == 1
    assert "20개" in ran.answer and told in ran.answer


def test_a_failed_first_search_stops_the_next_one(run):
    backend = draft(line(1, "BT-20", requestedQty="1"), erp=refuse(503))
    _, [choice] = run(backend, TO_20)
    assert choice["result"] == "LOOKUP_FAILED" and len(backend.searches) == 1


GASKET = erp("MAT-2", "가스켓", "φ63") | {"packageRule": {"unit": "박스", "qty": "10.000"}}


def gasket(number="2", unit="박스", **values):
    return line(1, "가스켓", requestedQty=f"{number}.000", requestedUom=unit, **values)


AGAIN = {"find": [1], "text": "가스켓 다시 찾아 줘"}


def test_the_order_quantity_is_shown_before_the_item_is_picked(run):
    backend = draft(gasket(), erp=[GASKET])
    result, [choice] = run(backend, **AGAIN)
    assert "ERP 주문 수량은 20 EA입니다(요청 2박스, 1박스 = 10 EA)." in result.answer
    assert backend.conversions == [("line-1", {"itemCode": "MAT-2"})]
    # 미리 보여 주기만 한다. 저장은 요청자가 품목을 고를 때 백엔드가 한다.
    assert backend.saves == [] and backend.version == 3
    assert choice["items"] == [{k: v for k, v in GASKET.items() if k != "packageRule"}]
    assert ("T-27", "OK") in [(call.name, call.status) for call in result.calls]


def test_the_new_quantity_is_converted_after_it_is_saved(run):
    backend = draft(gasket(erpItemCode="MAT-2", missingFields=[]), erp=[GASKET])
    said = [change([1], "가스켓 3박스로", **qty("3", "박스"))]
    result, _ = run(backend, said, text="가스켓 3박스로")
    assert "ERP 주문 수량은 30 EA입니다(요청 3박스, 1박스 = 10 EA)." in result.answer


def test_nothing_is_added_when_the_unit_is_already_the_order_unit(run):
    result, _ = run(draft(gasket("20", "EA"), erp=[GASKET]), **AGAIN)
    assert result.answer.endswith("맞는 품목을 골라 주세요.")
    # 보여 줄 수량이 없으면 초안을 다시 읽지 않는다.
    assert sent(result) == ["T-38", "T-02", "T-27"]


@pytest.mark.parametrize(("number", "unit"), [("2", "통"), ("1.5", "EA")])
def test_an_unknown_conversion_asks_for_the_order_unit(run, number, unit):
    row = gasket(unit=unit) | {"requestedQty": number}
    result, [choice] = run(draft(row, erp=[GASKET]), **AGAIN)
    assert f"요청하신 수량({number}{unit})을 ERP 주문 단위(EA)로 정확히 바꾸지" in result.answer
    assert "EA 단위까지 붙여" in result.answer and choice["result"] == "SINGLE"


@pytest.mark.parametrize(
    "erp_items,row",
    [
        ([GASKET, GASKET | {"itemCode": "MAT-3"}], gasket()),
        ([], gasket()),
        ([GASKET], gasket() | {"requestedQty": None}),
        ([GASKET], gasket(unit=None)),
    ],
)
def test_conversion_waits_for_one_item_and_an_amount(run, erp_items, row):
    backend = draft(row, erp=erp_items)
    result, _ = run(backend, **AGAIN)
    assert backend.conversions == [] and NOT_CONVERTED not in result.answer


@pytest.mark.parametrize("reply", [refuse(503, "ERP_UNAVAILABLE"), drop, answer("SINGLE")])
def test_a_failed_conversion_does_not_hide_the_item(run, reply):
    backend = draft(gasket(), erp=[GASKET])
    backend.convert = reply
    result, [choice] = run(backend, **AGAIN)
    assert codes(choice) == ["MAT-2"] and result.status == "DONE"
    assert result.answer.endswith(NOT_CONVERTED) and "EA 단위까지" not in result.answer


@pytest.mark.parametrize("reply", [refuse(404, "NOT_FOUND"), refuse(403, "ERP_FORBIDDEN")])
def test_nothing_found_is_shown_after_access_is_denied(run, reply):
    """T-02로 찾은 뒤 권한을 잃으면 앞서 찾은 후보도 보내지 않는다."""
    said = {"lines": [change([1], "가스켓 3박스로", **qty("3", "박스"))], "text": "가스켓 3박스로"}
    for told in (AGAIN, said):
        backend = draft(gasket(), line(2, "장갑", requestedQty="1"), erp=[GASKET])
        backend.convert = reply
        result, _ = run(backend, **told)
        assert (result.status, result.reason) == ("STOPPED", "PERMISSION_DENIED")
        assert result.answer is None and result.artifacts == ()
    backend = Backend(erp=[GASKET])
    backend.convert = reply
    new = [item("가스켓", "가스켓 2박스", **qty("2", "박스"))]
    result, _ = run(backend, new, text="가스켓 2박스", new=True)
    assert (result.reason, result.answer, result.artifacts) == ("PERMISSION_DENIED", None, ())


def test_a_denied_search_hides_the_items_of_other_lines(run):
    def reply(query):
        return refuse(404, "NOT_FOUND")(query) if query["name"] == "장갑" else one(query)

    one = answer("SINGLE", SHORT)
    result, _ = run(draft(erp=reply), find=[1, 2], text="모두 찾아 줘")
    assert (result.reason, result.answer, result.artifacts) == ("PERMISSION_DENIED", None, ())


def test_access_lost_at_the_last_draft_check_hides_the_items(run):
    backend = draft(gasket(), erp=[GASKET], read_status=lambda b: 404 if b.conversions else 200)
    result, _ = run(backend, **AGAIN)
    assert (result.reason, result.answer, result.artifacts) == ("PERMISSION_DENIED", None, ())


@pytest.mark.parametrize("moved", [qty("3.000", "박스"), qty("2.000", "EA"), qty("2.000", "통")])
def test_an_amount_from_a_draft_changed_meanwhile_is_not_shown(run, moved):
    """환산은 부를 때의 초안으로 계산하므로 앞서 읽은 수량과 한 문장에 적으면 틀린다."""
    backend = draft(gasket(), erp=[GASKET])

    def convert(request):
        if not backend.conversions:
            backend.lines[0] |= moved
            backend.version += 1
        return Backend.convert(backend, request)

    backend.convert = convert
    result, [choice] = run(backend, **AGAIN)
    assert result.answer.endswith(DRAFT_MOVED) and codes(choice) == ["MAT-2"]
    assert "EA" not in result.answer and "2박스" not in result.answer


def test_an_amount_is_not_shown_when_the_draft_cannot_be_checked(run):
    backend = draft(gasket(), erp=[GASKET], read_status=lambda b: 503 if b.conversions else 200)
    result, [choice] = run(backend, **AGAIN)
    assert result.answer.endswith(DRAFT_MOVED) and codes(choice) == ["MAT-2"]


def gaskets(count):
    row = {"requestedQty": "2.000", "requestedUom": "박스"}
    names = {n: f"가스켓 {chr(64 + n)}" for n in range(1, count + 1)}
    items = [GASKET | {"itemCode": f"G-{n}", "standardName": name} for n, name in names.items()]
    return draft(*(line(n, name, **row) for n, name in names.items()), erp=items)


def sent(result):
    return [call.name for call in result.calls if call.name.startswith("T-")]


def test_searches_and_conversions_share_the_calls_of_one_turn(run):
    backend = gaskets(7)
    result, choices = run(backend, find=list(range(1, 8)), text="모두 다시 찾아 줘")
    # 품목을 모두 찾은 뒤 남은 횟수로 환산하고, 마지막 한 번은 초안이 그대로인지 확인한다.
    assert sent(result) == ["T-38"] + ["T-02"] * 7 + ["T-27"] * 3 + ["T-38"]
    assert [choice["result"] for choice in choices] == ["SINGLE"] * 7
    assert result.answer.count("20 EA입니다") == 3 and result.answer.count(PREVIEW_LIMIT) == 4


@pytest.mark.parametrize(
    ("lines", "first"),
    [
        ([], ["T-38"]),
        ([change([1], "가스켓 3박스로", **qty("3", "박스"))], ["T-38", "T-03", "T-38"]),
    ],
)
def test_nothing_is_converted_when_searches_used_every_call(run, lines, first):
    """저장과 초안 읽기도 같은 한도에 센다."""
    find, text = list(range(1, 14)), "가스켓 3박스로 하고 모두 다시 찾아 줘"
    result, choices = run(gaskets(13), lines, find=find, text=text)
    searches = MAX_TOOL_CALLS - len(first)
    assert sent(result) == first + ["T-02"] * searches
    assert [c["result"] for c in choices].count("SINGLE") == searches
    assert result.answer.count(PREVIEW_LIMIT) == searches
    assert result.answer.count(NOT_FOUND["LIMIT"]) == 13 - searches


def test_lines_over_the_call_limit_are_told_apart_from_no_item(run):
    rows = [line(n, f"BT-{n}", requestedQty="2", requestedUom="박스") for n in range(1, 14)]
    backend = draft(*rows, erp=[])
    result, choices = run(backend, find=list(range(1, 14)), text="모두 다시 찾아 줘")
    assert len(sent(result)) == MAX_TOOL_CALLS and len(choices) == 13
    for choice, told in zip(choices, result.answer.splitlines(), strict=True):
        assert (choice["result"] == "LOOKUP_FAILED") == (NOT_FOUND["LIMIT"] in told)
    assert choices[-1]["result"] == "LOOKUP_FAILED"


@pytest.mark.parametrize(
    "text",
    [
        "박스당 10개예요",
        "1박스 당 10개",
        "한 박스에 10개예요",
        "한박스에는 10개 들어 있어요",
        "박스마다 10개",
        "네, 한박스당 10개예요",
        "박스별로 10개예요",
        "한 박스가 10개예요",
        "1박스는 10개입니다",
        "1박스 = 10개",
        "박스엔 10개 들어 있어요",
        "한 박스면 10개예요",
        "한 박스이면 10개예요",
        "가스켓은 박스에 10개 들어 있어요",
        "네, 박스에 10개 들어 있어요",
        "네 박스당 10개예요",
        "가스켓 2박스, 박스당 10개예요",
        "M8x20 박스당 10개예요",
    ],
)
def test_the_quantity_in_a_pack_is_not_saved_as_the_total(run, text):
    backend = draft(gasket(), erp=[GASKET])
    result, _ = run(backend, [change([1], text, **qty("10"))], text=text)
    assert backend.saves == [] and MORE in result.answer


@pytest.mark.parametrize(
    ("text", "old", "unit"),
    [
        ("2박스는 10EA예요", "박스", "EA"),
        ("2박스 = 10 EA", "박스", "EA"),
        ("2박스에 10개예요", "박스", "개"),
        ("가스켓2박스에 10개예요", "박스", "개"),
        ("두 박스에 10개예요", "박스", "개"),
        ("12박스에 10개예요", "박스", "개"),
        ("2박스면 10개예요", "박스", "개"),
        ("열한박스는 10개예요", "박스", "개"),
        ("2.1박스에 10개예요", "박스", "개"),
        ("박스당 5개니 10개로", "박스", "개"),
        ("2공장당 10개로", "장", "개"),
        ("공구 세트는 10개로 바꿔 주세요", "세트", "개"),
        ("가스켓은 2공장에 10개로", "박스", "개"),
        ("가스켓 2박스에서 10박스로", "박스", "박스"),
        ("가스켓은 현장에 10개로", "장", "개"),
        ("가스켓은 박스에 담아서 10개로", "박스", "개"),
        ("가스켓 수량 = 10개로", None, "개"),
        ("가스켓 2박스는 10박스로", "박스", "박스"),
    ],
)
def test_a_total_after_a_similar_word_is_still_saved(run, text, old, unit):
    backend = draft(gasket(unit=old), erp=[GASKET])
    run(backend, [change([1], text, **qty("10", unit))], text=text)
    assert backend.saves[0]["lines"][0]["requestedQty"] == "10"


def test_a_draft_with_a_unit_but_no_quantity_can_be_filled(run):
    backend = draft(line(1, "가스켓", requestedUom="박스"), erp=[GASKET])
    run(backend, [change([1], "10개로", **qty("10"))], text="10개로")
    assert backend.saves[0]["lines"][0]["requestedQty"] == "10"


def test_the_quantity_in_the_only_pack_is_the_total(run):
    backend = draft(gasket("1"), erp=[GASKET])
    run(backend, [change([1], "1박스는 10개예요", **qty("10"))], text="1박스는 10개예요")
    assert backend.saves[0]["lines"][0]["requestedQty"] == "10"


def test_a_failed_second_search_is_not_reported_as_no_item(run):
    replies = {"name": answer("NONE"), "code": refuse(503)}
    backend = draft(line(1, "BT-20", requestedQty="1"), erp=lambda q: replies[min(q)](q))
    _, [choice] = run(backend, TO_20)
    assert choice["result"] == "LOOKUP_FAILED" and len(backend.searches) == 2


def test_a_picked_item_is_shown_again_when_only_the_quantity_changes(run):
    backend = draft(PICKED, erp=[SHORT, LONG])
    result, [choice] = run(backend, TO_20)
    assert backend.searches == [{"code": "BT-30"}] and codes(choice) == ["BT-30"]
    assert "고른 뒤에 내용이 바뀌었습니다" in result.answer
    # ERP에서 없어진 품목이면 품목명으로 다시 찾는다.
    backend = draft(PICKED, erp=[SHORT])
    _, [choice] = run(backend, TO_20)
    assert backend.searches == [{"code": "BT-30"}, {"name": "육각 볼트"}]
    assert codes(choice) == ["BT-20"]


def test_an_item_is_not_searched_while_its_name_or_spec_is_left_to_ask(run):
    said = [change([2], "장갑 20개로", **qty("20"))]
    backend = draft(erp=[SHORT])
    _, choices = run(backend, said, text="장갑 20개로")
    assert backend.searches == [] and choices == []
    backend = draft(line(1, None, missingFields=["itemName", "erpItemCode"]), erp=[SHORT])
    _, choices = run(backend, [change([1], "20개로", **qty("20"))], text="20개로")
    assert len(backend.saves) == 1 and backend.searches == [] and choices == []


def test_an_item_is_searched_before_its_quantity_and_date_are_told(run):
    """INT-01: 규격이 부족한 행만 품목 조회를 기다린다."""
    new = [item("볼트", "볼트 20mm", specs=[spec("길이", "20", "mm")])]
    backend = Backend(erp=[SHORT, LONG])
    result, [choice] = run(backend, new, text="볼트 20mm", new=True)
    assert codes(choice) == ["BT-20"] and "확인 필요: 수량, 단위, 희망 입고일" in result.answer
    # 고른 품목은 날짜를 채워도 다시 찾지 않는다.
    picked = PICKED | {"requestedDeliveryDate": None, "missingFields": ["requestedDeliveryDate"]}
    backend = draft(picked, erp=[LONG])
    dated = [change([1], f"볼트는 {DAY}", dateQuote=DAY, requestedDeliveryDate=DAY)]
    _, choices = run(backend, dated, text=f"볼트는 {DAY}까지")
    assert choices == [] and backend.searches == [] and len(backend.saves) == 1


def test_an_unregistered_item_is_searched_only_when_asked(run):
    unregistered = BOLT | {"lineStatus": "ITEM_UNREGISTERED"}
    backend = draft(unregistered, erp=[SHORT])
    assert run(backend, TO_20)[1] == [] and backend.searches == []
    _, [choice] = run(backend, find=[1], text="다시 찾아 줘")
    assert codes(choice) == ["BT-20"]


def test_asking_again_shows_every_item_without_saving(run):
    backend = draft(PICKED, GLOVES, erp=[LONG, SHORT, erp("GLV", "니트릴 장갑", None)])
    result, choices = run(backend, find=[1, 2, 9], text="품목 다시 찾아 줘")
    # 모델이 "BT-30 다시 찾아 줘"의 품목을 알 수 있어야 한다.
    assert '"품목코드": "BT-30"' in run.asked
    # 고른 품목도, 물어볼 것이 남은 품목도 요청하면 찾는다. 초안에 없는 번호는 무시한다.
    assert [codes(choice) for choice in choices] == [["BT-20", "BT-30"], ["GLV"]]
    assert "뺐습니다" not in result.answer and "고른 뒤에" not in result.answer
    assert (result.status, result.reason) == ("DONE", "ITEM_SEARCHED") and backend.saves == []
    # 화면을 새로 고친 뒤에도 어느 초안의 후보인지 알 수 있어야 한다.
    first = result.artifacts[0]
    assert (first.tool_id, first.data) == (
        DRAFT_EVENT,
        {"purchaseRequestId": "draft-1", "versionNo": backend.version},
    )
    result, [choice] = run(backend, find=[2], text="장갑 다시 찾고 등록해 줘", button=True)
    assert result.answer.startswith(BUTTON) and codes(choice) == ["GLV"]


def test_the_model_sees_which_picked_item_must_be_picked_again(run):
    """코드가 남아 있어 이 표시가 없으면 "품목 다시 찾아 줘"의 대상에서 빠진다."""
    backend = draft(PICKED, erp=refuse(503))
    run(backend, text="품목 다시 찾아 줘")
    assert "확인할 항목" not in run.asked
    result, _ = run(backend, TO_20)
    assert NOT_FOUND["LOOKUP_FAILED"] in result.answer
    run(backend, text="품목 다시 찾아 줘")
    assert '"확인할 항목": ["품목코드"]' in run.asked


def test_a_renamed_item_with_a_spec_is_found_as_the_guide_says(run):
    size = {"specName": "크기", "categorical": "M"}
    row = line(
        1,
        "고무 장갑",
        specs={"category": [], "specList": [size]},
        requestedQty="20.000",
        requestedUom="켤레",
    )
    backend = draft(row, erp=[erp("GLV-M", "니트릴 장갑", "M, 100매")])
    result, _ = run(backend, find=[1], text="다시 찾아 줘")
    assert "품목명을 바꾼 뒤 품목을 다시 찾아 달라고" in result.answer
    text = "고무 장갑 말고 니트릴 장갑으로 바꿔 줘"
    _, choices = run(backend, [change([1], text, name="니트릴 장갑")], text=text)
    assert choices == [] and backend.lines[0]["itemName"] == "니트릴 장갑"
    _, [choice] = run(backend, find=[1], text="품목 다시 찾아 줘")
    assert codes(choice) == ["GLV-M"]


def test_changes_and_a_search_can_come_together(run):
    backend = draft(erp=[LONG, SHORT, erp("GLV", "장갑", None)])
    result, choices = run(backend, TO_20, find=[2], text="볼트 20개로 하고 장갑 찾아 줘")
    assert [codes(choice) for choice in choices] == [["BT-20"], ["GLV"]]
    backend = draft(erp=[LONG, SHORT])
    _, [choice] = run(backend, TO_20, find=[1], text="볼트 20개로 하고 다시 찾아 줘")
    assert codes(choice) == ["BT-20", "BT-30"]
    assert result.reason == "DRAFT_SAVED"


def test_nothing_to_search_asks_what_to_change(run):
    backend = draft(line(1, None), erp=[SHORT])
    for find in ([9], [1]):
        result, choices = run(backend, find=find, text="찾아 줘")
        assert result.reason == "CHANGE_REQUIRED" and choices == [] and backend.searches == []


def test_long_results_are_cut_and_told(run):
    backend = draft(erp=[erp(f"BT-{i}") for i in range(21)])
    result, [choice] = run(backend, TO_20)
    assert len(choice["items"]) == 20 and "21건을 찾았습니다" in result.answer
    assert "20건만 보여 드립니다" in result.answer
    result, [choice] = run(draft(erp=[erp(f"BT-{i}") for i in range(20)]), TO_20)
    assert len(choice["items"]) == 20 and "보여 드립니다" not in result.answer


def test_the_requester_is_told_when_items_could_not_be_searched(run):
    backend = draft(read_status=lambda b: 503 if b.saves else 200, erp=[SHORT])
    result, choices = run(backend, TO_20)
    assert result.answer.endswith(NOT_SEARCHED) and choices == [] and backend.searches == []
    new = [item("볼트", "볼트 20개로", **qty("20"))]
    result, choices = run(Backend(read_status=503), new, new=True)
    assert result.answer.endswith(NOT_SEARCHED) and choices == []


def test_searches_do_not_hit_the_erp_all_at_once(run):
    rows = (line(n, f"품목 {n}", requestedQty="2", requestedUom="박스") for n in range(1, 13))
    backend, now, most = draft(*rows), 0, 0

    async def slow(request):
        nonlocal now, most
        if request.url.path.endswith("/draft"):
            return backend(request)
        now += 1
        most = max(most, now)
        await asyncio.sleep(0.01)
        now -= 1
        # 주문 수량 환산(T-27)도 백엔드가 ERP를 조회하므로 같은 제한 안에서 부른다.
        if request.url.path.endswith("/uom-conversion"):
            return refuse(503)(request)
        return answer("SINGLE", SHORT)(request)

    slow.version = 3
    _, choices = run(slow, find=list(range(1, 13)), text="다시 찾아 줘")
    assert [c["purchaseRequestLineId"] for c in choices] == [f"line-{n}" for n in range(1, 13)]
    assert most == 5


@pytest.mark.parametrize(
    ("told", "written", "found"),
    [
        (spec("길이", 20, "mm"), "M8x20", True),
        (spec("길이", 20, "mm"), "M8×20, SUS304", True),
        (spec("길이", 20, "mm"), "M8 x 20mm", True),
        (spec("길이", 20, "mm"), "길이 20 MM", True),
        (spec("길이", 20.0, "mm"), "20mm", True),
        (spec("길이", 20, "mm"), "M8x120", False),
        (spec("길이", 20, "mm"), "M8x20.5", False),
        (spec("길이", 20, "mm"), "20A", False),
        (spec("길이", 5, "mm"), "M8x1.5", False),
        (spec("길이", 20, "mm"), "M20", False),
        (spec("매수", 100, "매"), "M, 100매", True),
        (spec("나사 규격") | {"categorical": "M8"}, "M8x20", True),
        (spec("나사 규격") | {"categorical": "M8"}, "M80", False),
        (spec("재질") | {"categorical": "sus 304"}, "50A, SUS304", True),
        (spec("재질") | {"categorical": "SUS304"}, "50A, SUS 304", True),
        (spec("재질") | {"categorical": "SUS304"}, "50A, SUS304L", False),
        (spec("호칭") | {"categorical": "50", "unit": "A"}, "50A, SUS304", True),
        (spec("크기") | {"categorical": "M"}, "L, 100매", False),
        # ERP는 천 단위에 쉼표를 적기도 한다.
        (spec("길이", 1500, "m"), "폭 450mm x 1,500m", True),
        (spec("길이", 1500, "m"), "450x1,500m", True),
        (spec("길이", 500, "m"), "폭 450mm x 1,500m", False),
        (spec("길이") | {"categorical": "1,500시리즈"}, "1,500시리즈", True),
        (spec("매수", 100, "매"), "M8,100매", True),
        (spec("호칭", 30, "DN"), "DN30, SUS304", True),
        (spec("호칭", 30, "DN"), "DN300", False),
        (spec("길이", 12, "m"), "M12 8핀, 차폐, 5m", False),
        # 품목코드를 규격처럼 말해도 찾는다.
        (spec("품목코드") | {"categorical": "BT-20"}, "M8", True),
        # 범위는 글자로 비교할 수 없어 거르지 않는다.
        (spec("길이", low=10, high=30), "M8x50", True),
        (spec("길이", 20, "mm"), None, False),
    ],
)
def test_told_spec_is_compared_with_the_written_spec(told, written, found):
    assert _is_written(told, erp("BT-20", "볼트", written)) is found
