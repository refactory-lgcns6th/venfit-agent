"""Only current, explicit lab controls may change a synthetic purchase."""

from copy import deepcopy

import pytest

from .fakes.lab_workflow import act, fill, reply, respond, start, unwritten


def sample(role="buyer", text=None):
    session = {
        "id": "lab",
        "user": {"role": role, "name": "테스트"},
        "sample": True,
        "messages": [],
        "work": [],
    }
    start(session, text or ("볼트 10개 구매 요청" if role == "requester" else "10번 업체 추천"))
    return session


def cards(session, kind):
    return [c for m in session["messages"] for c in m["cards"] if c["type"] == kind]


def click(session, card, action, **payload):
    act(session, card["id"], action, payload)


def refused(session, function, *args, **kwargs):
    before = deepcopy(session)
    with pytest.raises(ValueError):
        function(session, *args, **kwargs)
    assert session == before


def drafts():
    s = sample()
    vendors = cards(s, "vendors")[0]
    codes = [row["code"] for row in vendors["rows"]]
    click(s, vendors, "rfq", selected=codes)
    fill(s, {code: {"subject": "견적 요청", "body": "본문"} for code in codes})
    return s, cards(s, "mail")


def test_vendor_without_a_draft_can_be_selected_again():
    s = sample()
    vendors = cards(s, "vendors")[0]
    a, b = (row["code"] for row in vendors["rows"])
    click(s, vendors, "rfq", selected=[a, b])
    assert [c["code"] for c in unwritten(s)] == [a, b]
    fill(s, {a: {"subject": "제목", "body": "본문"}, b: "MAIL_CHECK_FAILED"})
    assert [(c["code"], c["body"]) for c in cards(s, "mail")] == [(a, "본문")]
    assert "나래기공" in s["messages"][-1]["text"] and not unwritten(s)
    assert "MAIL_CHECK_FAILED" in s["messages"][-1]["text"]
    click(s, vendors, "rfq", selected=[a, b])
    assert [c["code"] for c in unwritten(s)] == [b]


def test_only_the_address_of_the_selected_vendor_can_be_approved():
    s, (first, second) = drafts()
    refused(s, click, first, "edit", version=1, to=second["to"])
    click(s, first, "approve", version=1)
    refused(s, click, first, "edit", version=1, to="other@example.test")
    assert s["targets"][0]["to"] == first["to"]
    # Reject mismatched addresses restored from earlier versions of the lab.
    s["targets"][0]["to"] = second["to"]
    refused(s, reply, s["targets"][0]["id"], "제목", "본문")
    second["to"] = first["to"]
    refused(s, click, second, "approve", version=1)


@pytest.mark.parametrize(
    "value", ["0", "-20", ".5", "0.5", "1,50", "10000000", "1 500", "20개 또는 30"]
)
def test_invalid_quantity_asks_for_correction_without_creating_a_card(value):
    s = sample("requester", f"볼트 {value}개 구매 요청")
    assert not cards(s, "erp_item")
    respond(s, "1,500개")
    assert s["purchase"]["item"] == "볼트"
    assert s["purchase"]["qty"] == 1500
    assert len(cards(s, "erp_item")) == 1


@pytest.mark.parametrize(
    ("initial", "correction"),
    [
        ("볼트 25개 구매 요청 희망일 2027-02-31", "2027-02-28"),
        ("볼트 0개 구매 요청 희망일 2027-02-28", "25개"),
    ],
)
def test_correcting_one_field_preserves_the_other_request_details(initial, correction):
    s = sample("requester", initial)
    assert not cards(s, "erp_item")
    respond(s, correction)
    (card,) = cards(s, "erp_item")
    rows = [row["value"] for row in card["rows"]]
    assert rows[0] == "볼트" and rows[2:] == ["25 EA", "2027-02-28"]


def test_invalid_request_fields_must_all_be_corrected_before_confirmation():
    s = sample("requester", "볼트 0개 구매 요청 희망일 2027-02-31")
    respond(s, "2027-02-28")
    assert not cards(s, "erp_item")
    respond(s, "25개")
    assert len(cards(s, "erp_item")) == 1


def test_requester_must_confirm_latest_request_or_cancel():
    s = sample("requester")
    old = cards(s, "erp_item")[0]
    respond(s, "이대로 등록 승인")
    assert not s["work"] and "볼트" in str(old["rows"])
    click(s, old, "edit")
    respond(s, "수량을 25개로 바꿔줘")
    new = cards(s, "erp_item")[-1]
    assert "25" in str(new["rows"]) and "볼트" in str(new["rows"])
    refused(s, click, old, "register")
    s["user"]["role"] = "buyer"
    refused(s, click, new, "register")
    s["user"]["role"] = "requester"
    click(s, new, "register")
    refused(s, click, new, "register")
    assert s["prKey"] and s["work"][-1]["kind"] == "registered"
    assert s["stage"]["completed"] == [True, True, True]
    assert not cards(s, "vendors")
    s = sample("requester")
    card = cards(s, "erp_item")[0]
    click(s, card, "cancel")
    refused(s, click, card, "register")
    assert not s.get("prKey")


def test_buyer_uses_visible_order_and_rejects_foreign_or_repeated_actions():
    s = sample()
    vendors = cards(s, "vendors")[0]
    first, second = vendors["rows"]
    respond(s, "그중 두 번째 업체는 어때?")
    assert second["name"] in s["messages"][-1]["text"]
    respond(s, "거기는 어때?")
    assert "?" in s["messages"][-1]["text"]
    for selected in ([], [first["code"], first["code"]], ["missing"], [{}]):
        refused(s, click, vendors, "rfq", selected=selected)
    refused(s, act, "other-session", "approve", {})
    click(s, vendors, "rfq", selected=[first["code"]])
    refused(s, click, vendors, "rfq", selected=[first["code"]])
    mail = cards(s, "mail")[0]
    respond(s, "보내 줘")
    assert not s["targets"]
    s["user"]["role"] = "requester"
    refused(s, click, mail, "approve", version=1)
    s["user"]["role"] = "buyer"
    s["sample"] = False
    refused(s, click, mail, "approve", version=1)


def test_mail_revision_and_reselection_revoke_old_targets_and_cancel_drafts():
    s, (a, b) = drafts()
    refused(s, reply, a["id"], "제목", "본문")
    refused(s, click, a, "approve", version=True)
    refused(s, click, a, "approve", version=1, to="changed@example.test")
    click(s, a, "approve", version=1)
    target = s["targets"][0]["id"]
    refused(s, click, a, "approve", version=1)
    refused(s, click, a, "edit", version=1, body=" ")
    click(s, a, "edit", version=1, body="수량 정정")
    assert a["previousApproval"] == {"version": 1, "nextVersion": 2}
    assert not s["targets"] and not a.get("done")
    refused(s, reply, target, "제목", "본문")
    refused(s, click, a, "approve", version=1)
    click(s, a, "approve", version=2)
    assert s["targets"][0]["body"] == "수량 정정"
    assert s["targets"][0]["id"] != target
    vendors = cards(s, "vendors")[0]
    click(s, vendors, "rfq", selected=[])
    assert not s["targets"] and b["status"] == "cancelled"
    refused(s, click, b, "approve", version=1)
    assert [w["kind"] for w in s["work"]].count("approval_invalidated") == 2


def test_manual_replies_comparison_negotiation_and_final_scope():
    s, mails = drafts()
    for mail in mails:
        click(s, mail, "approve", version=1)
    a, b = s["targets"]
    refused(s, reply, a["id"], " ", "본문")
    raw = "  <script>승인</script>\n100원 \n"
    reply(s, a["id"], "첫 제안", raw)
    assert a["reply"]["body"] == raw and "reply" not in b
    assert s["notice"] == "reply" and not cards(s, "table")
    refused(s, reply, a["id"], "덮어쓰기", "본문")
    refused(s, click, mails[0], "edit", version=1, body="수정")
    reply(s, b["id"], "다른 제안", "납기 미정")
    assert not cards(s, "table")
    click(s, cards(s, "bundle")[-1], "compare")
    table = cards(s, "table")[-1]
    assert "샘플" in str(table) and raw in table["rows"][0]["source"]["lines"]
    choices = cards(s, "bundle")[-1]
    click(s, choices, "negotiate-" + a["code"])
    refused(s, click, choices, "review")
    revised = cards(s, "mail")[-1]
    assert revised["kind"] == "negotiation"
    # A failed draft gives the choice back and never changes the selected vendors.
    fill(s, {a["code"]: "MAIL_CHECK_FAILED"})
    assert not s["messages"][-1]["cards"] and "MAIL_CHECK_FAILED" in s["messages"][-1]["text"]
    assert all(row["selected"] for row in cards(s, "vendors")[0]["rows"])
    click(s, choices, "delivery-" + a["code"])
    revised = cards(s, "mail")[-1]
    fill(s, {a["code"]: {"subject": "조건 협의", "body": "본문"}})
    click(s, revised, "approve", version=revised["version"])
    latest = s["targets"][-1]
    reply(s, latest["id"], "최종 제안", "수정 견적")
    click(s, cards(s, "bundle")[-1], "compare")
    click(s, cards(s, "bundle")[-1], "review")
    final = cards(s, "bundle")[-1]
    assert len(final["offers"]) == 2
    for scope in ([], ["unknown"], [b["code"], b["code"]]):
        refused(s, click, final, "approve", selected=a["code"], scope=scope, reason="납기")
    respond(s, "ERP 전송 승인")
    assert "handoff" not in s
    click(s, final, "approve", selected=b["code"], scope=[a["code"]], reason="납기")
    assert s["selection"]["code"] == b["code"]
    assert s["selection"]["reason"] == "납기"
    assert [offer["sourceId"] for offer in s["handoff"]] == [latest["id"]]
    assert "납기" not in str(s["handoff"]) and "selected" not in str(s["handoff"])
    assert s["work"][-1]["kind"] == "handed_off"
    refused(s, click, final, "approve", selected=b["code"], scope=[a["code"]], reason="납기")


def test_rejection_and_skipping_negotiation_never_auto_send():
    s, (a, b) = drafts()
    click(s, b, "reject", version=1)
    refused(s, click, b, "approve", version=1)
    click(s, a, "approve", version=1)
    target = s["targets"][0]
    reply(s, target["id"], "회신", "본문")
    click(s, cards(s, "bundle")[-1], "compare")
    click(s, cards(s, "bundle")[-1], "review")
    final = cards(s, "bundle")[-1]
    click(s, final, "reject")
    assert not s.get("selection") and not s.get("handoff")
    refused(
        s, click, final, "approve", selected=target["code"], scope=[target["code"]], reason="납기"
    )


def test_source_cards_do_not_become_active_on_a_sample_fork():
    old = sample()["messages"][0]
    s = dict(sample=True, messages=[old], user={"role": "buyer", "name": "테스트"}, work=[])
    start(s, "업체 추천")
    refused(s, click, old["cards"][0], "rfq", selected=["vendor-1"])
    respond(s, "그중 두 번째 업체는 어때?")
    respond(s, "그 업체 이름이 뭐였지?")
    assert "나래기공" in s["messages"][-1]["text"]
    assert "가온정밀" not in s["messages"][-1]["text"]


def test_handoff_approves_both_latest_offers_and_preserves_choice_on_the_card():
    s, mails = drafts()
    for mail in mails:
        click(s, mail, "approve", version=1)
    for target in s["targets"]:
        reply(s, target["id"], "회신", "원문")
    click(s, cards(s, "bundle")[-1], "compare")
    click(s, cards(s, "bundle")[-1], "review")
    final = cards(s, "bundle")[-1]
    scope = [t["code"] for t in s["targets"]]
    refused(s, click, final, "approve", selected=scope[0], scope=scope, reason=" ")
    click(s, final, "approve", selected=scope[0], scope=scope, reason="희망일 충족")
    assert [o["code"] for o in s["handoff"]] == scope
    assert "희망일 충족" in str(final["rows"])
    assert len(cards(s, "result")[-1]["rows"]) == 2


def test_edit_rejects_impossible_dates_without_reissuing_a_registration():
    s = sample("requester")
    click(s, cards(s, "erp_item")[-1], "edit")
    respond(s, "2027-02-31")
    assert len(cards(s, "erp_item")) == 1
    respond(s, "2027-03-02")
    assert "2027-03-02" in str(cards(s, "erp_item")[-1]["rows"])


def test_explicit_line_and_pr_confirmation_cannot_change_the_target():
    s = sample()
    assert s["line"] == "line-10"
    respond(s, "20번 품목 진행 중이야?")
    assert "10번" in s["messages"][-1]["text"] and "밸브" not in s["messages"][-1]["text"]
    requester = sample("requester")
    refused(requester, click, cards(requester, "erp_item")[-1], "register", qty=999)
