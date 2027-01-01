"""Local sample cards. Only act() processes buttons. No model, tools, timers or transport."""

import re
from datetime import date
from uuid import uuid4

from .lab_store import now
from .lab_turn import LINE_REF, message, other_item
from .tools.seed import fixture


def _card(card_type, title, **fields):
    return dict(id=uuid4().hex, title=title, type=card_type, **fields)


def _button(action, label, kind="secondary"):
    return dict(id=action, label=label, kind=kind)


def _row(label, value):
    return dict(label=label, value=value)


def _cards(s, kind=None):
    # A fork may contain read-only cards copied from the original conversation.
    messages = s["messages"][s.get("sampleStart", len(s["messages"])) :]
    return [c for m in messages for c in m["cards"] if kind is None or c["type"] == kind]


def _say(s, text, *cards, role="assistant"):
    msg = message(role, text, sample=True)
    msg["cards"].extend(cards)
    s["updatedAt"] = msg["at"]
    s["messages"].append(msg)


def _work(s, kind, label, card, **fields):
    s["work"].append(
        dict(
            id=uuid4().hex,
            at=now(),
            kind=kind,
            label=label,
            prKey=s["prKey"],
            cardId=card["id"],
            **fields,
        )
    )


def _stage(s, index):
    steps = (
        ["요청 정리", "등록 확인", "ERP 등록"]
        if s["user"]["role"] == "requester"
        else ["업체 추천", "견적 요청", "업체 회신", "견적 비교", "ERP 전송"]
    )
    s["stage"] = dict(steps=steps, at=index, completed=[i <= index for i in range(len(steps))])
    if index in (0, 4):
        s.pop("notice", None)
        s.pop("noticeText", None)


def _done(s, card, action, label):
    card["done"] = dict(action=action, label=label, by=s["user"]["name"], at=now())


def _check(s, role):
    if not s.get("sample") or s["user"]["role"] != role:
        raise ValueError("현재 계정과 샘플 대화에서 처리할 수 있는지 확인해 주세요.")


def _item(s, text):
    data = fixture("purchasing.json")
    request = s["purchase"]
    items = data["items"]
    matches = [item for item in items if item[0] in text]
    due = re.search(r"\d{4}-\d{2}-\d{2}", text)
    if due:
        text = text.replace(due[0], "")
    quantities = re.findall(r"([+−-]?\s*[.,]?\d[\d.,]*(?:\s+[\d.,]+)*)\s*(?:개|ea)", text, re.I)
    if request.get("editing") and not (matches or quantities or due):
        raise ValueError("수정할 내용을 확인해 주세요.")
    if matches or "item" not in request:
        name, _, spec = max(matches, key=lambda item: len(item[0]), default=items[0])
        request.update(item=name, spec=spec)
    if quantities:
        qty = quantities[0].strip()
        digits = qty.replace(",", "")
        valid = (
            len(quantities) == 1
            and len(digits) <= 7
            and re.fullmatch(r"[1-9]\d{0,6}|[1-9]\d{0,2}(?:,\d{3}){1,2}", qty)
        )
        request["qty"] = int(digits) if valid else None
    if due:
        try:
            request["due"] = date.fromisoformat(due[0]).isoformat()
        except ValueError:
            request["due"] = None
    # A supplied but invalid field must be corrected, never replaced by a sample default.
    request.setdefault("qty", 10)
    request.setdefault("due", data["requestedDeliveryDate"])
    if request["qty"] is None or request["due"] is None:
        raise ValueError("수량과 희망 입고일을 확인해 주세요.")
    s["title"] = f"샘플 · {request['item']} {request['qty']}개"
    return data


def _request(s, text):
    p = s["purchase"]
    try:
        _item(s, text)
    except ValueError:
        p["editing"] = True
        return _say(
            s, "품목명, 1~9,999,999 사이의 정수 수량 또는 올바른 날짜(YYYY-MM-DD)를 입력해 주세요."
        )
    p["editing"] = False
    _stage(s, 1)
    card = _card(
        "erp_item",
        "구매요청 확인",
        meta="샘플 · 1개 품목행",
        rows=[
            _row("품목", p["item"]),
            _row("규격", p["spec"]),
            _row("수량", f"{p['qty']} EA"),
            _row("희망 입고일", p["due"]),
        ],
        actions=[
            _button("register", "모의 ERP 등록", "primary"),
            _button("edit", "고치기"),
            _button("cancel", "취소"),
        ],
    )
    _say(s, "샘플 값으로 채운 항목을 확인하고 등록해 주세요.", card)


def start(session: dict, text: str):
    s = session
    role = s["user"]["role"]
    _check(s, "requester" if role == "requester" else "buyer")
    if "purchase" in s:
        raise ValueError("이미 시작한 샘플이에요.")
    s.update(purchase={}, targets=[], sampleStart=len(s["messages"]))
    if role == "requester":
        return _request(s, text)

    # The buyer sample starts with the registered line, never arbitrary chat-supplied terms.
    s["line"] = "line-10"
    data = _item(s, "밸브")
    p = s["purchase"]
    s["prKey"] = s.get("prKey") or "PR-0001"
    s["recommendation"] = dict(status="ready", count=2)
    _stage(s, 0)
    item = f"{p['item']} · {p['spec']} · {p['qty']} EA"
    card = _card(
        "vendors",
        "추천 업체",
        meta=f"{s['prKey']} · 10행 · {item}",
        columns=["규격", "근거"],
        rows=[
            dict(
                code=f"vendor-{i}",
                name=name,
                verdict="ok",
                selectable=True,
                selected=True,
                cells=[p["spec"], "샘플 공급 이력"],
                evidence=[
                    dict(title="품목 일치", verdict="ok", quote=item, source="합성 구매 자료")
                ],
            )
            for i, name in enumerate(data["vendors"][:2], 1)
        ],
        actions=[_button("rfq", "견적요청 메일 작성", "primary")],
    )
    _work(s, "registered", "샘플 ERP 등록 완료", card)
    _work(s, "recommended", "업체 2곳 추천", card)
    _say(s, "모의 ERP에 등록된 요청이에요. 견적을 받을 업체를 고른 뒤 메일을 작성해 주세요.", card)


def reply_counts(s):
    received = sum("reply" in item for item in s["targets"])
    return f"회신 {received}건 · 대기 {len(s['targets']) - received}건"


def respond(session: dict, text: str):
    s = session
    if s["user"]["role"] == "requester":
        _check(s, "requester")
        if s["purchase"].get("editing"):
            return _request(s, text)
        if s.get("prKey"):
            return _say(s, f"{s['prKey']} 모의 등록을 마쳤어요. 구매 담당자에게 전달할 단계예요.")
        if _cards(s, "erp_item")[-1].get("done"):
            return _say(s, "취소한 요청이에요. 다시 요청하려면 새 샘플을 시작해 주세요.")
        return _say(s, "등록하려면 구매요청 확인 카드에서 모의 ERP 등록을 눌러 주세요.")

    _check(s, "buyer")
    if other_item(text) or any((a or b) != "10" for a, b in LINE_REF.findall(text)):
        return _say(s, "이 샘플은 10번 품목만 지원해요. 품목행을 확인해 주세요.")
    rows = _cards(s, "vendors")[-1]["rows"]
    matches = [
        r
        for r, ordinal in zip(rows, (r"첫|1", r"두|둘|2"), strict=True)
        if r["name"] in text or re.search(rf"(?<!\d)({ordinal})\s*(?:번째|번|째)", text)
    ]
    if not matches and "그업체" in text.replace(" ", ""):
        matches = [r for r in rows if r["code"] == s["purchase"].get("focus")]
    if len(matches) == 1:
        vendor = matches[0]
        s["purchase"]["focus"] = vendor["code"]
        return _say(
            s,
            f"{vendor['name']} · {s['purchase']['item']} 공급 이력이 있는 샘플 업체예요. 추천 카드의 근거를 확인해 주세요.",
        )
    if s["targets"] and any(word in text for word in ("회신", "응답", "답장")):
        return _say(
            s,
            reply_counts(s)
            + "\n"
            + "\n".join(
                t["vendor"] + (" · 회신 도착" if "reply" in t else " · 대기") for t in s["targets"]
            ),
        )
    if "handoff" in s:
        return _say(s, "모의 ERP 전송을 마쳤어요. 아래 업무 기록에서 전송 결과를 확인해 주세요.")
    if not s["targets"] and not _cards(s, "mail"):
        names = ", ".join(r["name"] for r in rows)
        return _say(s, f"{names} 중 어느 업체를 확인할까요? 추천 카드에서 업체를 선택해 주세요.")
    if any(c["status"] == "draft" for c in _cards(s, "mail")):
        return _say(
            s, "메일을 보내려면 수신자와 내용을 확인하고 각 초안의 승인 버튼을 눌러 주세요."
        )
    if any("reply" not in t for t in s["targets"]):
        return _say(s, "실험실에서 발송한 업체를 선택하고 회신을 직접 등록해 주세요.")
    _say(s, "진행하려면 가장 최근 카드에서 다음 작업을 선택해 주세요.")


def _draft(code, vendor, kind="rfq", purpose="견적 요청", **fields):
    return _card(
        "mail",
        f"{vendor} · {purpose} v1",
        vendor=vendor,
        code=code,
        kind=kind,
        to=f"{code}@example.test",
        subject="",  # fill() adds the text.
        body="",
        version=1,
        status="draft",
        actions=[
            _button("approve", "승인 후 모의 발송", "primary"),
            _button("edit", "고치기"),
            _button("reject", "발송 취소"),
        ],
        **fields,
    )


def _codes(values, allowed):
    if (
        not isinstance(values, list)
        or any(v not in allowed for v in values)
        or len(values) != len(set(values))
    ):
        raise ValueError("목록에서 업체를 중복 없이 골라 주세요.")
    return values


def _invalidate(s, mail, next_version=None):
    s["targets"] = [t for t in s["targets"] if t["cardId"] != mail["id"]]
    if not s["targets"]:
        _stage(s, 0)
    else:
        s["noticeText"] = reply_counts(s)
    mail["previousApproval"] = dict(version=mail["version"])
    if next_version:
        mail["previousApproval"]["nextVersion"] = next_version
    _work(s, "approval_invalidated", f"{mail['vendor']} v{mail['version']} 승인 무효", mail)


def _vendors(s, card, payload):
    rows = card["rows"]
    previous = [r["code"] for r in rows if r["selected"]] if card.get("done") else []
    selected = _codes(payload.get("selected"), [r["code"] for r in rows if r["selectable"]])
    if set(previous) == set(selected):
        raise ValueError("변경할 업체를 선택해 주세요.")
    for mail in _cards(s, "mail"):
        if mail["code"] in selected or not mail["actions"]:
            continue
        if mail["status"] == "sent":
            _invalidate(s, mail)
        else:
            _done(s, mail, "cancel", "취소됨")
            _work(s, "draft_cancelled", f"{mail['vendor']} 초안 취소", mail)
            mail["status"] = "cancelled"
        mail["actions"] = []
    drafts = []
    for row in rows:
        row["selected"] = row["code"] in selected
        if row["selected"] and row["code"] not in previous:
            drafts.append(_draft(row["code"], row["name"]))
    _done(s, card, "rfq", "업체 선택함")
    _say(s, "업체별 메일 초안을 확인해 주세요." if drafts else "업체 선택을 변경했어요.", *drafts)


def unwritten(session):
    return [c for c in session["messages"][-1]["cards"] if c["type"] == "mail" and not c["body"]]


def fill(session, mails):
    """Add the written text per vendor code. A reason instead of a mail gives the choice back."""
    msg = session["messages"][-1]
    failed = {}
    negotiation = False
    for card in unwritten(session):
        negotiation = card["kind"] == "negotiation"
        mail = mails[card["code"]]
        if isinstance(mail, dict):
            card.update(mail)
        else:
            failed[card["code"]] = f"{card['vendor']} 초안을 만들지 못했어요. ({mail})"
    if failed:
        msg["cards"] = [c for c in msg["cards"] if c.get("code") not in failed]
        if negotiation:
            del _cards(session, "bundle")[-1]["done"]
            retry = "다음 단계 카드에서 다시 만들 수 있어요."
        else:
            for row in _cards(session, "vendors")[-1]["rows"]:
                row["selected"] = row["selected"] and row["code"] not in failed
            retry = (
                "회신을 등록하기 전에는 추천 업체 카드의 업체 선택 변경에서 다시 만들 수 있어요."
            )
        msg["text"] = "\n".join([*([msg["text"]] if msg["cards"] else []), *failed.values(), retry])


def _require_text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("빈 항목을 채워 주세요.")
    return value


def _check_recipient(mail):
    if mail["to"] != f"{mail['code']}@example.test":
        raise ValueError("선택한 업체의 모의 주소로만 발송하고 회신을 받을 수 있어요.")


def _mail(s, card, action, payload):
    version = card["version"]
    if type(payload.get("version")) is not int or payload["version"] != version:
        raise ValueError("최신 메일 버전을 다시 확인해 주세요.")
    vendor = card["vendor"]
    if action == "edit":
        if payload.keys() - {"version", "subject", "body"}:
            raise ValueError("받는 사람을 변경하려면 업체를 다시 선택해 주세요.")
        fields = {k: _require_text(payload.get(k, card[k])) for k in ("subject", "body")}
        if card["status"] == "sent":
            _invalidate(s, card, version + 1)
        elif card.get("previousApproval"):
            card["previousApproval"]["nextVersion"] = version + 1
        card.pop("done", None)
        card.update(
            **fields,
            status="draft",
            version=version + 1,
            title=card["title"].rsplit(" ", 1)[0] + f" v{version + 1}",
        )
        return _say(
            s, f"{vendor} v{version + 1} 저장 · 발송하려면 다시 승인해 주세요.", role="event"
        )

    if payload.keys() != {"version"}:
        raise ValueError("변경할 내용은 먼저 초안에 저장해 주세요.")
    if action == "reject":
        card.update(status="rejected", actions=[])
        _done(s, card, action, "발송 취소함")
        _work(s, "draft_cancelled", f"{vendor} 발송 취소", card)
        _say(s, f"{vendor} 메일을 취소했어요.", role="event")
    else:
        _check_recipient(card)
        card["status"] = "sent"
        _done(s, card, action, "승인함")
        target = {
            k: card[k] for k in ("code", "vendor", "kind", "version", "to", "subject", "body")
        }
        target.update(id=uuid4().hex, cardId=card["id"], sentAt=now())
        target["quoteVersion"] = 2 if card["kind"] == "negotiation" else 1
        s["targets"].append(target)
        _work(s, "approved", f"{vendor} v{version} 승인 · {s['user']['name']}", card)
        _work(s, "sent", f"{vendor} v{version} 모의 발송", card, sourceId=target["id"])
        _stage(s, 1)
        s.update(notice="wait", noticeText=reply_counts(s))
        _say(s, f"{vendor} 모의 발송 완료 · 실험실에서 회신을 등록해 주세요.", role="event")
    _ready(s)


def _ready(s):
    targets = s["targets"]
    if (
        not targets
        or any("reply" not in t for t in targets)
        or any(c["status"] == "draft" for c in _cards(s, "mail"))
    ):
        return
    _stage(s, 2)
    _say(
        s,
        "회신 원문을 비교할 수 있어요. 견적 항목은 자동으로 추출하지 않아요.",
        _card(
            "bundle",
            "수동 회신 확인",
            rows=[_row("회신", f"{len(targets)}건")],
            actions=[_button("compare", "샘플 비교표 보기", "primary")],
        ),
    )


def reply(session: dict, target_id: str, subject: str, body: str):
    s = session
    _check(s, "buyer")
    target = next((t for t in s["targets"] if t["id"] == target_id), None)
    if not target or "reply" in target:
        raise ValueError("회신을 기다리는 발송 건을 선택해 주세요.")
    _check_recipient(target)
    target["reply"] = dict(subject=_require_text(subject), body=_require_text(body), at=now())
    card = next(c for c in _cards(s, "mail") if c["id"] == target["cardId"])
    card["actions"] = []
    _cards(s, "vendors")[-1]["actions"] = []
    s.update(notice="reply", noticeText=reply_counts(s))
    _work(s, "replied", f"{target['vendor']} 회신 도착", card, sourceId=target_id)
    s["canSample"] = True
    _say(
        s,
        f"{target['vendor']} 회신 원문을 등록했어요. 견적 추출은 도구 연결 전입니다.",
        role="event",
    )
    _ready(s)


def sample_quotes(s):
    """An explicit fork can supply example amounts. Never parse or replace any reply."""
    _check(s, "buyer")
    prices = fixture("purchasing.json")["offerUnitPrices"]
    added = []
    for target in s["targets"]:
        if "reply" not in target or "sampleQuote" in target:
            continue
        idx = (
            2 if target["kind"] == "negotiation" else ("vendor-1", "vendor-2").index(target["code"])
        )
        target["sampleQuote"] = dict(unitPrice=prices[idx])
        added.append(_row(target["vendor"], f"{prices[idx]:,}원"))
    if not added:
        raise ValueError("샘플을 만들 수 있는 회신이 없어요.")
    _say(
        s,
        "합성 자료에서 예시 단가를 불러왔어요. 원문과 다를 수 있어요.",
        _card("kv", "샘플 견적", meta="합성 단가 · 추출 전", rows=added),
    )


def _compare(s, latest):
    s["canSample"] = False
    with_quotes = any("sampleQuote" in t for t in latest.values())
    rows = []
    actions = []
    for code, t in latest.items():
        source = t["reply"]
        kind = "협상" if t["kind"] == "negotiation" else "최초"
        cells = [t["vendor"], kind, source["subject"], source["body"][:80]]
        if with_quotes:
            quote = t.get("sampleQuote")
            cells.append(f"{quote['unitPrice']:,}원" if quote else "추출 전")
        rows.append(
            dict(
                cells=cells,
                source=dict(title=t["vendor"], lines=[source["subject"], source["body"]]),
            )
        )
        if t["kind"] == "rfq":
            actions.append(_button(f"negotiate-{code}", f"{t['vendor']} 금액·납기 협상"))
            actions.append(_button(f"delivery-{code}", f"{t['vendor']} 납기만 협상"))
    table = _card(
        "table",
        "견적 비교 · 샘플",
        columns=["업체", "구분", "제목", "본문 일부"] + (["샘플 단가"] if with_quotes else []),
        rows=rows,
        notes=[
            "샘플 단가는 합성 자료에서 가져왔어요. 원문과 다를 수 있어요."
            if with_quotes
            else "직접 입력한 회신이에요. 원본에서 단가와 납기를 확인하고 유효한 견적만 선택해 주세요."
        ],
    )
    choice = _card(
        "bundle",
        "다음 단계",
        rows=[_row("비교 대상", f"{len(rows)}곳")],
        actions=[*actions, _button("review", "최종 검토", "primary")],
    )
    _work(s, "compared", table["title"], table)
    _stage(s, 3)
    s.update(notice="check", noticeText="검토 대기")
    _say(s, "업체별로 가장 최근에 등록한 회신을 모았어요.", table, choice)


def _bundle(s, card, action, payload):
    latest = {t["code"]: t for t in s["targets"] if "reply" in t}
    if action == "approve":
        selected = payload.get("selected")
        scope = _codes(payload.get("scope"), list(latest))
        reason = _require_text(payload.get("reason"))
        if selected not in list(latest) or not scope:
            raise ValueError("최종 업체 한 곳과 전송 대상 한 곳 이상을 선택해 주세요.")
        s["selection"] = dict(code=selected, reason=reason, sourceId=latest[selected]["id"])
        card["rows"].extend(
            [
                _row("선정 업체", latest[selected]["vendor"]),
                _row("선정 사유", reason),
                _row("ERP 전송", ", ".join(latest[code]["vendor"] for code in scope)),
            ]
        )
        s["handoff"] = [
            dict(
                code=code,
                sourceId=latest[code]["id"],
                prKey=s["prKey"],
                line=s["line"],
                version=latest[code]["quoteVersion"],
            )
            for code in scope
        ]
        _done(s, card, action, "선정 및 전송 승인함")
        _work(s, "approved", "업체 선정 및 전송 승인", card)
        _work(s, "handed_off", f"모의 ERP 전송 · {len(scope)}건", card)
        _stage(s, 4)
        result = _card(
            "result",
            "ERP 전송 결과",
            tone="ok",
            rows=[
                _row(latest[code]["vendor"], f"{s['prKey']} · 10행 · 모의 접수") for code in scope
            ],
            note="선정 업체와 사유는 벤핏 샘플에만 저장했어요.",
        )
        return _say(s, "승인한 업체별 최종 견적만 모의 ERP에 접수했어요.", result)

    label = next(button["label"] for button in card["actions"] if button["id"] == action)
    _done(s, card, action, label)
    if action == "compare":
        return _compare(s, latest)
    if action == "review":
        offers = [
            dict(code=code, name=t["vendor"], version=t["quoteVersion"])
            for code, t in latest.items()
        ]
        final = _card(
            "bundle",
            "최종 업체 선정 및 ERP 전송",
            offers=offers,
            rows=[_row(offer["name"], f"회신 v{offer['version']}") for offer in offers],
            actions=[
                _button("approve", "선정 및 모의 전송 승인", "primary"),
                _button("reject", "취소"),
            ],
        )
        return _say(s, "선정할 업체 한 곳과 ERP로 전송할 견적을 각각 확인해 주세요.", final)
    if action == "reject":
        _say(s, "선정과 전송을 취소했어요.", role="event")
        return _ready(s)
    scope, code = action.split("-", 1)
    # The lab has no target approval, so synthetic values stand in for an approved target.
    p = s["purchase"]
    target = dict(
        amount=fixture("purchasing.json")["historyPrice"] * p["qty"],
        due=p["due"],
        amountMet=scope == "delivery",
    )
    purpose = "납기 협상" if target["amountMet"] else "금액·납기 협상"
    mail = _draft(code, latest[code]["vendor"], "negotiation", purpose, target=target)
    met = " 현재 견적이 목표 금액을 이미 만족한다고 가정해요." if target["amountMet"] else ""
    _say(
        s,
        f"합성 목표는 금액 {target['amount']:,}원, 납기 {target['due']}예요.{met}\n"
        "협상 메일을 검토하고 승인해 주세요.",
        mail,
    )


def act(session: dict, card_id: str, action: str, payload: dict):
    s = session
    card = next((c for c in _cards(s) if c["id"] == card_id), None)
    if (
        not card
        or not isinstance(payload, dict)
        or not any(b["id"] == action for b in card.get("actions", []))
    ):
        raise ValueError("최신 카드에서 가능한 작업을 선택해 주세요.")
    kind = card["type"]
    _check(s, "requester" if kind == "erp_item" else "buyer")
    editing_sent = kind == "mail" and card["status"] == "sent" and action == "edit"
    if card.get("done") and kind != "vendors" and not editing_sent:
        raise ValueError("이미 처리한 카드예요.")
    if s.get("hold"):
        raise ValueError("보류 중인 업무예요.")
    if kind == "vendors":
        return _vendors(s, card, payload)
    if kind == "mail":
        return _mail(s, card, action, payload)
    if kind == "bundle":
        return _bundle(s, card, action, payload)
    if kind != "erp_item" or payload:
        raise ValueError("지원하지 않는 샘플 카드예요.")
    _done(s, card, action, {"register": "등록함", "edit": "수정 요청", "cancel": "취소함"}[action])
    if action == "edit":
        s["purchase"]["editing"] = True
        return _say(s, "새 품목명, 수량 또는 희망 입고일(YYYY-MM-DD)을 입력해 주세요.")
    if action == "cancel":
        return _say(s, "구매요청을 취소했어요. 등록된 내역은 없어요.", role="event")
    s["prKey"] = f"PR-{uuid4().hex[:8].upper()}"
    _work(s, "registered", f"{s['prKey']} 모의 ERP 등록", card)
    _stage(s, 2)
    _say(
        s,
        "모의 등록을 마쳤어요.",
        _card(
            "result",
            "구매요청 접수",
            tone="ok",
            rows=[_row("접수번호", s["prKey"]), _row("품목", s["purchase"]["item"])],
        ),
    )
