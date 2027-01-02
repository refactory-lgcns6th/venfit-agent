"""Supply kind, material and application: what is reserved, believed and saved for each item."""

import json
import time
from dataclasses import replace
from itertools import product
from uuid import UUID

import httpx
import pytest

from venfit_agent.clients import backend as client_module
from venfit_agent.tools import web_evidence

from .test_web_evidence import (
    GAON,
    MATERIAL,
    PAGE,
    PRESSURE,
    SEARCH,
    URL,
    Backend,
    answer,
    fail,
    plan,
    run,  # noqa: F401
    use,
)

ITEMS = ("product_spec", "supply_kind", "product_material", "product_application")
ALL = replace(GAON, items=ITEMS)
ROWS = "적용 분야: 반도체, 식품\n제조사: (주)가온정밀\n총판: 가온정밀\n"
FULL = f"{PAGE}\n{ROWS}"
OTHER = "https://shop.example/vv-100"


def fact(item, value, snippet, url=URL):
    return {"item": item, "value": value, "url": url, "snippet": snippet}


FACTS = [
    fact("소재", "SUS304L", "재질: SUS304L"),
    fact("적용 분야", "반도체, 식품", "적용 분야: 반도체, 식품"),
    fact("공급 형태", "(주)가온정밀", "제조사: (주)가온정밀"),
    fact("공급 형태", "가온정밀", "총판: 가온정밀"),
]


class Items(Backend):
    """Keeps what is saved by item. refused holds the items T-30 fails to save."""

    refused = ()

    def answer(self, path, headers, body):
        if not path.endswith("/observations"):
            return super().answer(path, headers, body)
        item = body["metaCode"]
        assert item not in self.saved, "한 항목은 한 번만 저장한다"
        if item in self.refused:
            return fail(503)
        self.saved[item] = body
        return {"data": {"vendorMetaId": "m", "evidenceId": "e" if "value" in body else None}}


def told(*facts, specs=(), urls=(URL,)):
    reads = [use("T-12", url=url) for url in urls]
    return plan(SEARCH, *reads, answer(*specs) | {"items": facts})


def found(run, item, page, *facts, listing=GAON):  # noqa: F811
    """What is saved for one item: the value, or the reason there is none."""
    pages = page if isinstance(page, dict) else {URL: page}
    backend = Items(pages)
    run(backend, told(*facts, urls=pages), replace(listing, items=(item,)))
    [(code, body)] = backend.saved.items()
    assert code == item
    return body.get("value") or body["unresolvedReason"]


def test_items_of_a_listing_share_one_call_and_are_saved_apart(run):  # noqa: F811
    backend = Items({URL: FULL})
    collected = run(backend, told(*FACTS, specs=[MATERIAL, PRESSURE]), ALL)
    [reserved] = backend.sent("/metadata/collect")
    assert [target["metaCodes"] for target in reserved["targets"]] == [list(ITEMS)]
    assert [result.item for result in collected.results] == list(ITEMS)
    assert all(result.saved for result in collected.results)
    assert {item: (body["metaVersion"], body["value"]) for item, body in backend.saved.items()} == {
        "product_spec": (
            3,
            [{"name": "재질", "value": "SUS304L"}, {"name": "압력", "value": "10 MPa"}],
        ),
        "supply_kind": (2, ["제조", "유통"]),
        "product_material": (2, ["SUS304L"]),
        "product_application": (2, ["반도체", "식품"]),
    }
    assert backend.saved["supply_kind"]["snippet"] == "제조사: (주)가온정밀\n총판: 가온정밀"
    assert backend.saved["product_material"]["snippet"] == "재질: SUS304L"
    assert len(backend.sent("/web/search")) == 1
    keys = [h["Idempotency-Key"] for p, h, _ in backend.requests if p.endswith("/observations")]
    assert len({str(UUID(key)) for key in keys}) == len(ITEMS)


def test_model_is_asked_only_for_the_reserved_items(run):  # noqa: F811
    asked, steps = [], told(*FACTS, specs=[MATERIAL])

    def reply(messages):
        asked.append(json.loads(messages[1].text))
        return steps(messages)

    target = {"vendorId": "101", "productModelRef": "listing_item:1"}
    backend = Items({URL: FULL}, targets=[target | {"metaCodes": ["product_material"]}])
    collected = run(backend, reply, ALL)
    assert asked[0] == {
        "업체": "(주)가온정밀",
        "상품": "볼 밸브 VV-100",
        "찾을 항목": ["소재"],
    }
    assert backend.saved.keys() == {"product_material"}
    assert [result.item for result in collected.results] == ["product_material"]

    with pytest.raises(ValueError, match="요청하지 않은 대상"):
        run(Items(targets=[target | {"metaCodes": ["product_material"]}]), reply, GAON)


def test_waiting_items_are_told(run):  # noqa: F811
    target = {"vendorId": "101", "productModelRef": "listing_item:1"}
    backend = Items(
        {URL: FULL},
        targets=[target | {"metaCodes": ["product_material"]}],
        waitingTargets=[target | {"metaCodes": ["supply_kind"]}],
    )
    assert run(backend, told(*FACTS), ALL).waiting == [replace(GAON, items=("supply_kind",))]


def test_missing_or_unsaved_item_does_not_stop_the_others(run, monkeypatch):  # noqa: F811
    monkeypatch.setattr(client_module, "FINISH_RETRY_DELAYS", (0,))
    backend = Items({URL: FULL})
    backend.refused = ("product_application",)
    collected = run(backend, told(*FACTS[:2], specs=[MATERIAL]), ALL)
    assert {result.item: (result.saved, result.reason) for result in collected.results} == {
        "product_spec": (True, None),
        "supply_kind": (True, "NO_RESULT"),
        "product_material": (True, None),
        "product_application": (False, None),
    }
    assert backend.saved["supply_kind"]["unresolvedReason"] == "NO_RESULT"
    assert "metaVersion" not in backend.saved["supply_kind"]


@pytest.mark.parametrize("lost", ["503", "timeout"])
def test_lost_save_answer_is_asked_again_with_the_same_key(run, monkeypatch, lost):  # noqa: F811
    monkeypatch.setattr(client_module, "FINISH_RETRY_DELAYS", (0,))
    backend, sent = Items({URL: FULL}), {}
    real = backend.answer

    def answer_late(path, headers, body):
        if not path.endswith("/observations"):
            return real(path, headers, body)
        tries = sent.setdefault(body["metaCode"], [])
        tries.append((headers["Idempotency-Key"], body))
        if len(tries) > 1:
            return {"data": {"vendorMetaId": "m", "evidenceId": "first"}}
        real(path, headers, body)  # Saved, but the answer does not arrive.
        if lost == "timeout":
            raise httpx.ReadTimeout("")
        return fail(503)

    backend.answer = answer_late
    results = run(backend, told(*FACTS, specs=[MATERIAL]), ALL).results
    assert all(result.saved and result.evidence_id == "first" for result in results)
    assert sent.keys() == set(ITEMS)
    assert all(len(tries) == 2 and tries[0] == tries[1] for tries in sent.values())
    assert len({tries[0][0] for tries in sent.values()}) == len(ITEMS)


def test_refused_save_is_not_sent_again(run):  # noqa: F811
    backend, real = Items({URL: FULL}), Items.answer
    backend.answer = lambda path, *rest: (
        fail(409, "ACTION_NOT_ALLOWED")
        if path.endswith("/observations")
        else real(backend, path, *rest)
    )
    [result] = run(backend, told(*FACTS), replace(GAON, items=("supply_kind",))).results
    assert not result.saved and len(backend.sent("/vendors/101/observations")) == 1


def test_used_up_reservations_are_a_reason_for_every_item(run):  # noqa: F811
    backend = Items()
    backend.answer = lambda *_: fail(429, "METADATA_LIMIT_REACHED")
    results = run(backend, told(), ALL).results
    assert [(result.item, result.reason) for result in results] == [
        (item, "LIMIT_REACHED") for item in ITEMS
    ]


def test_listing_that_stays_ambiguous_has_no_item(run):  # noqa: F811
    backend = Items({URL: FULL})
    run(backend, plan(SEARCH, use("T-12", url=URL), answer(ambiguous=True)), ALL)
    assert {body["unresolvedReason"] for body in backend.saved.values()} == {"AMBIGUOUS"}
    assert backend.saved.keys() == set(ITEMS)


LAYOUTS = ["{}: {}", "{}\t{}", "{}\n{}", "1. {} : {}", "비고\t없음\t{}\t{}", "{}:\t{}"]
NAMES = {
    "product_material": ("소재", ["소재", "재질", "재료", "Material", "MATERIAL", "소 재"]),
    "product_application": (
        "적용 분야",
        ["적용 분야", "적용분야", "응용 분야", "사용 분야", "용도", "Application"],
    ),
}


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    ("item", "name"), [(item, name) for item, (_, names) in NAMES.items() for name in names]
)
def test_item_is_found_under_each_of_its_names(run, item, name, layout):  # noqa: F811
    row = layout.format(name, "스테인리스강")
    page = f"가온정밀 VV-100\n{row}\n"
    assert found(run, item, page, fact(NAMES[item][0], "스테인리스강", row)) == ["스테인리스강"]


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    ("item", "name"),
    [
        ("product_material", "코팅 소재"),
        ("product_material", "소재(옵션)"),
        ("product_material", "소재 등급"),
        ("product_material", "적용 분야"),
        ("product_application", "적용 분야 외"),
        ("product_application", "금지 용도"),
        ("product_application", "소재"),
    ],
)
def test_item_is_not_taken_from_another_name(run, item, name, layout):  # noqa: F811
    row = layout.format(name, "스테인리스강")
    page = f"가온정밀 VV-100\n{row}\n"
    claim = fact(NAMES[item][0], "스테인리스강", row)
    assert found(run, item, page, claim) == "NO_RESULT"


@pytest.mark.parametrize(
    ("value", "saved"),
    [
        ("SUS304", ["SUS304"]),
        ("SUS304, 황동,PTFE", ["SUS304", "황동", "PTFE"]),
        ("SUS304， 황동、PTFE", ["SUS304", "황동", "PTFE"]),
        ("SUS304, 황동, SUS304", ["SUS304", "황동"]),
        # These stand inside the name of one material.
        ("SUS304/SUS316", ["SUS304/SUS316"]),
        ("스테인리스(SUS304, SUS316), 황동", ["스테인리스(SUS304, SUS316)", "황동"]),
        ("AL6061,6063 합금", ["AL6061,6063 합금"]),
        ("스테인리스（SUS304, SUS316）， 황동", ["스테인리스（SUS304, SUS316）", "황동"]),
        ("스테인리스[SUS304, SUS316], 황동", ["스테인리스[SUS304, SUS316]", "황동"]),
        ("합금(AL6061, 강(SS400), PTFE), 황동", ["합금(AL6061, 강(SS400), PTFE)", "황동"]),
    ],
)
def test_listed_values_are_saved_one_by_one(run, value, saved):  # noqa: F811
    page = f"가온정밀 VV-100\n소재: {value}\n"
    assert found(run, "product_material", page, fact("소재", value, f"소재: {value}")) == saved


@pytest.mark.parametrize(
    ("item", "value", "saved"),
    [
        ("소재", "SUS304 용도 배관용", "NO_RESULT"),
        ("소재", "SUS304 압력 10 MPa", "NO_RESULT"),
        ("소재", "본체: SUS304", "NO_RESULT"),
        ("적용 분야", "배관 제조사 가온정밀", "NO_RESULT"),
        # Only says where to look.
        ("소재", "상세페이지 참조", "NO_RESULT"),
        ("적용 분야", "상품 상세설명 참고", "NO_RESULT"),
        ("소재", "상세페이지참조하세요", "NO_RESULT"),
        ("소재", "상세페이지 참조해 주세요", "NO_RESULT"),
        ("소재", "(상세설명 참조)", "NO_RESULT"),
        ("소재", "참조은합금", ["참조은합금"]),
        # The same words are also part of a value.
        ("적용 분야", "반도체 소재", ["반도체 소재"]),
        ("적용 분야", "배관, 압력 용기", ["배관", "압력 용기"]),
    ],
)
def test_value_with_another_item_is_not_taken(run, item, value, saved):  # noqa: F811
    page = f"가온정밀 VV-100\n{item}: {value}\n"
    code = {name: code for code, (name, _) in NAMES.items()}[item]
    assert found(run, code, page, fact(item, value, f"{item}: {value}")) == saved


def test_page_must_be_read_and_the_vendors(run):  # noqa: F811
    page, row = "VV-100\n소재: SUS304L\n", "소재: SUS304L"
    assert found(run, "product_material", page, fact("소재", "SUS304L", row)) == "NO_RESULT"
    page = f"가온정밀 {page}"
    unread = fact("소재", "SUS304L", row, OTHER)
    assert found(run, "product_material", page, unread) == "NO_RESULT"


def test_part_of_a_list_is_not_the_value(run):  # noqa: F811
    claim = fact("적용 분야", "반도체", "적용 분야: 반도체, 식품")
    assert found(run, "product_application", FULL, claim) == "NO_RESULT"


@pytest.mark.parametrize(
    ("title", "item_name", "saved"),
    [
        ("VV-100", "볼 밸브 VV-100", True),
        ("vv-100은 배관용", "볼 밸브 VV-100", True),
        ("ＶＶ－100", "볼 밸브 VV-100", True),
        ("[VV-100]", "볼 밸브(VV-100)", True),
        ("VV-1000", "볼 밸브 VV-100", False),
        ("VV-100-A", "볼 밸브 VV-100", False),
        ("AVV-100", "볼 밸브 VV-100", False),
        ("X-VV-100", "볼 밸브 VV-100", False),
        ("VV-100", "볼 밸브 VV-100 25A", False),
        ("VV-100 25A", "볼 밸브 VV-100 25A", True),
        ("볼 밸브", "볼밸브", True),
        ("게이트 밸브", "볼 밸브", False),
        # A size, a grade or a phase is no model, so the whole name has to stand alone.
        *[
            (title, name, title.replace(" ", "") == name.replace(" ", ""))
            for size in (
                "M10",
                "25A",
                "3상",
                "SUS304",
                "DN-25",
                "M10-1.5",
                "M10 x 30",
                "Class-150",
                "KSD-3507",
                "SUS-304",
                "SUS-F304",
                "KS-D3507",
                "JIS-B2220",
                "ASTM-A105",
                "ASTM-SA105",
                "ANSI-B16.5",
                "ASME-B16.5",
                "API-6D",
                "PF-1/2",
                "Rc-1/4",
                "UNC-1/4",
                "DC-24V",
                "AC-220V",
            )
            for name in (f"육각볼트 {size}", f"{size} 육각볼트")
            for title in (
                name,
                name.replace("육각볼트", "육각 볼트"),
                name.replace("육각볼트", "육각너트"),
                f"{name} 커버",
                f"스테인리스 {name}",
                size,
            )
        ],
        ("밸브 커버", "밸브", False),
        ("볼 밸브", "밸브", False),
        ("육각볼트(M10)", "육각볼트 M10", True),
        ("육각볼트 M10 | 공식몰", "육각볼트 M10", True),
        ("육각볼트 M10 - 공식몰", "육각볼트 M10", True),
        ("\n상품명: 육각볼트 M10", "육각볼트 M10", True),
        ("\n품명\t육각볼트 M10", "육각볼트 M10", True),
        ("\n관련 상품: 육각볼트 M10 외", "육각볼트 M10", False),
    ],
)
def test_page_must_name_the_product(run, title, item_name, saved):  # noqa: F811
    page = f"가온정밀 {title}\n소재: SUS304L\n"
    listing = replace(GAON, item_name=item_name)
    claim = fact("소재", "SUS304L", "소재: SUS304L")
    told_value = found(run, "product_material", page, claim, listing=listing)
    assert told_value == (["SUS304L"] if saved else "NO_RESULT")


@pytest.mark.parametrize(
    ("rows", "saved"),
    [
        ("VV-200\n소재: 황동", "CONFLICT"),
        ("재질\t황동", "CONFLICT"),
        ("Material\n황동", "CONFLICT"),
        ("소재(%): 황동", "CONFLICT"),
        ("2) 재질(%)\t황동", "CONFLICT"),
        ("재질: sus304l", ["SUS304L"]),
        ("재질: SUS304L.", ["SUS304L"]),
        ("코팅 소재: 황동", ["SUS304L"]),
        ("소재", ["SUS304L"]),
    ],
)
def test_page_with_two_values_is_a_conflict(run, rows, saved):  # noqa: F811
    page = f"가온정밀 VV-100\n소재: SUS304L\n{rows}\n"
    claim = fact("소재", "SUS304L", "소재: SUS304L")
    assert found(run, "product_material", page, claim) == saved


@pytest.mark.parametrize(("other", "saved"), [("탄소강", "CONFLICT"), ("sus304l", ["SUS304L"])])
def test_sources_with_two_values_are_a_conflict(run, other, saved):  # noqa: F811
    pages = {url: f"가온정밀 VV-100\n소재: {v}\n" for url, v in ((URL, "SUS304L"), (OTHER, other))}
    facts = [fact("소재", "SUS304L", "소재: SUS304L"), fact("소재", other, f"소재: {other}", OTHER)]
    assert found(run, "product_material", pages, *facts) == saved


# What the model told of one page and did not of the other, because it may leave that out.
@pytest.mark.parametrize("quoted", [0, 1])
@pytest.mark.parametrize(
    ("item", "row", "other", "value", "saved"),
    [
        ("공급 형태", "제조사: 가온정밀", "VV-100\n제조사: 나래기공", "가온정밀", "CONFLICT"),
        ("공급 형태", "제조사: 가온정밀", "VV-100\n제조원\t나래기공", "가온정밀", "CONFLICT"),
        ("공급 형태", "공급 형태: 제조", "VV-100\n제조사: 나래기공", "제조", "CONFLICT"),
        ("공급 형태", "공급 형태: 제조", "VV-100\n공급 형태: 유통", "제조", "CONFLICT"),
        ("공급 형태", "제조사: 가온정밀", "VV-100\n총판: 나래기공", "가온정밀", ["제조"]),
        ("공급 형태", "총판: 가온정밀", "VV-100\n제조사: 나래기공", "가온정밀", ["유통"]),
        ("소재", "소재: SUS304L", "VV-100\n재질: 탄소강", "SUS304L", "CONFLICT"),
        ("소재", "소재: SUS304L", "VV-100\n재질: sus304l", "SUS304L", ["SUS304L"]),
        ("적용 분야", "용도: 반도체용", "VV-100\n적용 분야: 식품", "반도체용", "CONFLICT"),
        # The vendor itself has another role there.
        ("공급 형태", "제조사: 가온정밀", "VV-100\n공급 형태: 유통", "가온정밀", "CONFLICT"),
        (
            "공급 형태",
            "제조사: 가온정밀",
            "VV-100\n공급 형태: 제조 및 유통",
            "가온정밀",
            "CONFLICT",
        ),
        ("공급 형태", "제조사: 가온정밀", "VV-100\n공급 형태: 총판", "가온정밀", "CONFLICT"),
        ("공급 형태", "제조사: 가온정밀", "VV-100\n총판: (주)가온정밀", "가온정밀", "CONFLICT"),
        ("공급 형태", "총판: 가온정밀", "VV-100\n제조사: 가온정밀", "가온정밀", "CONFLICT"),
        ("공급 형태", "총판: 가온정밀", "VV-100\n공급 형태: 제조", "가온정밀", "CONFLICT"),
        ("공급 형태", "공급 형태: 제조", "VV-100\n대리점\t가온정밀", "제조", "CONFLICT"),
        ("공급 형태", "공급 형태: 유통", "VV-100\n제조원: 가온정밀", "유통", "CONFLICT"),
        ("공급 형태", "공급 형태: 제조", "VV-100\n제조원: 가온정밀", "제조", ["제조"]),
        ("공급 형태", "제조사: 가온정밀", "VV-100\n공급 형태: 제조", "가온정밀", ["제조"]),
        ("공급 형태", "총판: 가온정밀", "VV-100\n공급 형태: 유통", "가온정밀", ["유통"]),
        ("공급 형태", "총판: 가온정밀", "VV-100\n대리점: 나래기공", "가온정밀", ["유통"]),
        # Words that only point to another place are no value.
        *[
            ("소재", "소재: SUS304L", f"VV-100\n재질: {words}", "SUS304L", ["SUS304L"])
            for words in (
                "상세페이지 참조",
                "(상세 설명 참고)",
                "상품상세참조",
                "상세페이지를 참조해 주세요.",
                "제품 이미지 참고 바랍니다",
            )
        ],
        # A value next to such words still counts.
        *[
            ("소재", "소재: SUS304L", f"VV-100\n재질: {words}", "SUS304L", "CONFLICT")
            for words in (
                "황동 (상세페이지 참조)",
                "황동, 상세페이지 참조",
                "상세페이지 참조 (황동)",
                "상세페이지 참조, 황동",
            )
        ],
        (
            "공급 형태",
            "제조사: 가온정밀",
            "VV-100\n제조사: 나래기공 (상세페이지 참조)",
            "가온정밀",
            "CONFLICT",
        ),
        # Other words next to the name of the vendor.
        *[
            ("공급 형태", f"{told}: 가온정밀", f"VV-100\n{left}: {name}", "가온정밀", "CONFLICT")
            for told, left in (("총판", "제조사"), ("제조사", "총판"))
            for name in ("가온정밀 (대한민국)", "(주)가온정밀/한국", "나래기공, 가온정밀")
        ],
        # These pages are about another product.
        ("공급 형태", "제조사: 가온정밀", "VV-200\n제조사: 나래기공", "가온정밀", ["제조"]),
        ("소재", "소재: SUS304L", "VV-200\n재질: 탄소강", "SUS304L", ["SUS304L"]),
    ],
)
def test_every_page_that_was_read_has_to_agree(run, item, row, other, value, saved, quoted):  # noqa: F811
    texts = [f"가온정밀 VV-100\n{row}\n", f"가온정밀 {other}\n"]
    pages = dict(zip([URL, OTHER], texts[::-1] if quoted else texts, strict=True))
    claim = fact(item, value, f"VV-100\n{row}", [URL, OTHER][quoted])
    assert found(run, web_evidence.ITEMS[item], pages, claim) == saved


def test_page_of_another_vendor_is_no_conflict(run):  # noqa: F811
    pages = {URL: "가온정밀 VV-100\n소재: SUS304L\n", OTHER: "나래기공 VV-100\n소재: 탄소강\n"}
    claim = fact("소재", "SUS304L", "소재: SUS304L")
    assert found(run, "product_material", pages, claim) == ["SUS304L"]


TABLES = [
    # One column for each model.
    (["모델\tVV-200\tVV-100", "{}\t{}\t탄소강"], False),
    (["모델\tVV-300\tVV-200\tVV-100", "{}\t{}\t탄소강\t황동"], False),
    (["{}\t{}\t탄소강\t황동", "압력\t10\t20\t30"], False),
    (["VV-300\tVV-200\tVV-100", "{}\t{}\t탄소강\t황동"], False),
    (["모델\tVV-200\tVV-100", "{}\t{}\t"], False),
    (["모델\tA형\tB형\tVV-100\tD형", "{}\t{}\t탄소강\t황동\t주철"], False),
    # Names and values in pairs.
    (["{}\t{}"], True),
    (["{}\t{}\t원산지\t한국"], True),
    (["모델명\tVV-100\t규격\t25A", "{}\t{}\t원산지\t한국"], True),
    (["규격\t25A\t{}\t{}"], True),
    (["규격\t25A\t{}\t{}\t원산지\t한국"], True),
    (["모델\tVV-200\tVV-100", "", "{}\t{}\t원산지\t한국"], True),
]


# One page says "told", and the other has the "head" over a column with "below" in one of its rows.
COLUMNS = [
    ("소재", "소재", "SUS304L", "재질", "황동"),
    ("소재", "소재", "SUS304L", "소재:", "SUS304L/PTFE"),
    ("소재", "소재", "SUS304L", "1. 소재(%)", "황동"),
    ("적용 분야", "용도", "반도체용", "용도", "식품용"),
    ("공급 형태", "제조사", "가온정밀", "제조사", "나래기공"),
    ("공급 형태", "제조사", "가온정밀", "총판", "가온정밀"),
    ("공급 형태", "제조사", "가온정밀", "공급 형태", "유통"),
    ("공급 형태", "제조사", "가온정밀", "공급 형태", "총판"),
    ("공급 형태", "총판", "가온정밀", "제조사", "가온정밀"),
    ("공급 형태", "총판", "가온정밀", "공급 형태", "제조, 유통"),
    ("공급 형태", "공급 형태", "유통", "제조원", "(주)가온정밀"),
]


def tables(head, below):
    """The column in each place of a table with 2 to 6 columns, with and without merged cells."""
    columns = [
        ("구분", "밸브"),
        ("모델", "VV-100"),
        ("압력", "10"),
        ("제조국", "한국"),
        ("비고", "-"),
    ]
    for size, turn in product(range(1, 6), (1, -1)):
        others = columns[:size][::turn]
        for place in range(size + 1):
            heads, cells = zip(*others[:place], (head, below), *others[place:], strict=True)
            # A cell merged over rows or columns stands only in the first of them.
            shapes = [(heads, cells[n:]) for n in range(place + 1)]
            shapes += [(heads[n:], cells) for n in range(1, place + 1)]
            shapes += [(heads, cells[: n + 1]) for n in range(place, size)]
            for top, row in shapes:
                if len(row) == 1:
                    continue  # A line of its own, which looks like any other text.
                for rows in ((top, row), (top, ["다산"] * (size + 1), row)):
                    yield "\n".join(map("\t".join, rows))
                    if len(top) > 1:  # Else it looks like a name with an empty value.
                        yield "".join("\t".join(cells) + "\t\n" for cells in rows)


@pytest.mark.parametrize(("item", "name", "value", "head", "below"), COLUMNS)
def test_column_of_any_table_is_a_conflict(item, name, value, head, below):
    code, row = web_evidence.ITEMS[item], f"{name}: {value}"
    listing = replace(GAON, items=(code,))
    claim = web_evidence.Fact(**fact(item, value, f"VV-100\n{row}"))
    missed = []
    for table in tables(head, below):
        texts = {URL: f"가온정밀 VV-100\n{row}\n", OTHER: f"가온정밀 VV-100\n{table}\n"}
        read = {u: {"url": u, "storageRef": "s", "text": text} for u, text in texts.items()}
        proofs = web_evidence.check_item(claim, listing, read, None)
        assert isinstance(proofs, list)
        if not web_evidence.disputed(code, proofs, listing, read, None):
            missed.append(table)
    assert missed == []


@pytest.mark.parametrize(
    ("row", "table", "saved"),
    [
        ("제조사: 가온정밀", "제조사\t가온정밀\n제조국\t한국", ["제조"]),
        ("제조사: 가온정밀", "공급 형태\t제조\n제조사\t가온정밀", ["제조"]),
        ("제조사: 가온정밀", "공급 형태\t제조\n제조국\t한국", ["제조"]),
        ("제조사: 가온정밀", "구분\t제조사\t가온정밀\n원산지\t한국", ["제조"]),
        ("제조사: 가온정밀", "규격\t25A\t제조사\t가온정밀\n원산지\t한국\t압력\t10", ["제조"]),
        ("제조사: 가온정밀", "제조사\t가온정밀\n총판\t나래기공", ["제조"]),
        ("총판: 가온정밀", "제조사\t나래기공\n총판\t가온정밀", ["유통"]),
        ("총판: 가온정밀", "제조사\t나래기공\t총판\t가온정밀\n원산지\t한국\t압력\t10", ["유통"]),
        ("제조사: 가온정밀", "공급 형태\t수입", "CONFLICT"),
        # The vendor is also in another column, in a row above.
        ("총판: 가온정밀", "제조사\t비고\n다산\t가온정밀 취급\n가온정밀\t-", "CONFLICT"),
        (
            "총판: 가온정밀",
            "구분\t제조사\t비고\n밸브\t다산\t가온정밀 취급\n밸브\t가온정밀",
            "CONFLICT",
        ),
        (
            "총판: 가온정밀",
            "제조사\t비고\n밸브\t다산\t가온정밀 취급\n밸브\t가온정밀\t-",
            "CONFLICT",
        ),
        ("총판: 가온정밀", "제조사\t비고\n가온정밀 (대한민국)\t-", "CONFLICT"),
        # The vendor is beside the name and also in a row below.
        (
            "제조사: 가온정밀",
            "제조국\t한국\t제조사\t가온정밀\nA/S 책임자\t가온정밀\t전화\t02-000-0000",
            ["제조"],
        ),
        (
            "제조사: 가온정밀",
            "제조사\t(주)가온정밀\nA/S 책임자\t가온정밀\t전화\t02-000-0000",
            ["제조"],
        ),
    ],
)
def test_role_with_its_value_beside_it_is_read(run, row, table, saved):  # noqa: F811
    pages = {URL: f"가온정밀 VV-100\n{row}\n", OTHER: f"가온정밀 VV-100\n{table}\n"}
    claim = fact("공급 형태", "가온정밀", f"VV-100\n{row}")
    assert found(run, "supply_kind", pages, claim) == saved


@pytest.mark.parametrize(
    "rows",
    [
        "재질\t\n압력\t10",
        "규격\t25A\t재질\tSUS304L\n원산지\t한국\t압력\t10",
        "기본 정보\t재질\tSUS304L\n압력\t10",
    ],
)
def test_name_with_its_value_beside_it_is_no_head(run, rows):  # noqa: F811
    page = f"가온정밀 VV-100\n소재: SUS304L\n\n{rows}\n"
    claim = fact("소재", "SUS304L", "소재: SUS304L")
    assert found(run, "product_material", page, claim) == ["SUS304L"]


@pytest.mark.parametrize(("rows", "paired"), TABLES)
@pytest.mark.parametrize(
    ("item", "name", "value", "saved"),
    [
        ("소재", "재질", "SUS304L", ["SUS304L"]),
        ("적용 분야", "용도", "반도체용", ["반도체용"]),
        ("공급 형태", "제조사", "가온정밀", ["제조"]),
        ("공급 형태", "공급 형태", "제조", ["제조"]),
    ],
)
def test_table_with_a_column_for_each_model(run, rows, paired, item, name, value, saved):  # noqa: F811
    table = "\n".join(rows).format(name, value)
    claim = fact(item, value, next(row for row in table.split("\n") if name in row))
    told_value = found(run, web_evidence.ITEMS[item], f"가온정밀 VV-100\n\n{table}\n", claim)
    assert told_value == (saved if paired else "CONFLICT")


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    ("name", "value", "saved"),
    [
        ("제조사", "(주)가온정밀", ["제조"]),
        ("제조원", "가온정밀", ["제조"]),
        ("제조업체", "주식회사 가온정밀", ["제조"]),
        ("Manufacturer", "가온정밀㈜", ["제조"]),
        ("유통사", "가온정밀", ["유통"]),
        ("유통원", "가온정밀", ["유통"]),
        ("총판", "가온정밀", ["유통"]),
        ("대리점", "가온정밀", ["유통"]),
        ("수입원", "가온정밀", ["유통"]),
        ("공급 형태", "제조", ["제조"]),
        ("공급 형태", "제조/유통", ["제조", "유통"]),
        ("공급 형태", "제조, 유통", ["제조", "유통"]),
        # Another company, a maker's own shop, and words that name no role.
        ("제조사", "나래기공", "NO_RESULT"),
        ("제조사", "가온정밀화학", "NO_RESULT"),
        ("판매원", "가온정밀", "NO_RESULT"),
        ("공급사", "가온정밀", "NO_RESULT"),
        ("업체명", "가온정밀", "NO_RESULT"),
        ("공급 형태", "주문제작", "NO_RESULT"),
        ("공급 형태", "제조, 임대", "NO_RESULT"),
        ("업종", "제조", "NO_RESULT"),
    ],
)
def test_supply_kind_needs_the_role_of_the_vendor(run, name, value, saved, layout):  # noqa: F811
    row = layout.format(name, value)
    # A short row is quoted with the line above, because T-30 takes no shorter snippet.
    page = f"가온정밀 볼 밸브 VV-100\n{row}\n"
    claim = fact("공급 형태", value, page.strip())
    assert found(run, "supply_kind", page, claim) == saved


@pytest.mark.parametrize(
    "line", ["가온정밀은 밸브 제조업체입니다", "가온정밀 제조사", "VV-100 제조 및 유통"]
)
def test_introduction_of_the_company_is_no_supply_kind(run, line):  # noqa: F811
    page = f"가온정밀 VV-100\n{line}\n"
    for value in ("가온정밀", "제조", "제조업체"):
        assert found(run, "supply_kind", page, fact("공급 형태", value, line)) == "NO_RESULT"


def test_one_quote_can_prove_both_roles(run):  # noqa: F811
    rows = "제조사: 가온정밀\n총판: 가온정밀"
    page = f"VV-100\n{rows}\n"
    assert found(run, "supply_kind", page, fact("공급 형태", "가온정밀", rows)) == ["제조", "유통"]


def test_each_role_keeps_its_own_words(run):  # noqa: F811
    """The model quotes only the name of the vendor, which stands in both rows."""
    claim = fact("공급 형태", "가온정밀", "가온정밀")
    for between, saved in (
        ("원산지: 한국\n", ["제조", "유통"]),
        ("배관용 밸브\n" * 200, "CONFLICT"),
    ):
        page = f"VV-100\n제조사: 가온정밀\n{between}총판: 가온정밀\n"
        backend = Items({URL: page})
        run(backend, told(claim), replace(GAON, items=("supply_kind",)))
        body = backend.saved["supply_kind"]
        assert (body.get("value") or body["unresolvedReason"]) == saved
        if "value" in body:
            assert body["snippet"] == page.removeprefix("VV-100\n").strip()


def test_first_column_under_a_name_with_a_unit_is_not_taken(run):  # noqa: F811
    page = "가온정밀 VV-100\n모델\tVV-200\tVV-100\n소재(%)\t면 60, 폴리 40\t면 100\n"
    claim = fact("소재", "면 60, 폴리 40", "소재(%)\t면 60, 폴리 40\t면 100")
    assert found(run, "product_material", page, claim) == "CONFLICT"


@pytest.mark.parametrize(
    ("rows", "saved"),
    [
        ("VV-200 제조사: 나래기공", ["제조"]),
        ("제조사: 나래기공", "CONFLICT"),
        ("제조원\t나래기공", "CONFLICT"),
        ("제조원: (주)가온정밀", ["제조"]),
        # A maker can sell through others.
        ("총판: 나래기공", ["제조"]),
        # The model left out a role of the vendor.
        ("총판: 가온정밀", "CONFLICT"),
        ("공급 형태: 유통", "CONFLICT"),
    ],
)
def test_page_with_two_makers_is_a_conflict(run, rows, saved):  # noqa: F811
    page = f"가온정밀 VV-100\n제조사: 가온정밀\n{rows}\n"
    claim = fact("공급 형태", "가온정밀", "제조사: 가온정밀")
    assert found(run, "supply_kind", page, claim) == saved


def test_stated_kind_must_agree_with_the_maker(run):  # noqa: F811
    page = "가온정밀 VV-100\n공급 형태: 제조\n제조사: 나래기공\n"
    claim = fact("공급 형태", "제조", "공급 형태: 제조")
    assert found(run, "supply_kind", page, claim) == "CONFLICT"
    page = "가온정밀 VV-100\n공급 형태: 제조\nVV-200\n공급 형태: 유통\n"
    assert found(run, "supply_kind", page, claim) == "CONFLICT"
    other = fact("공급 형태", "유통", "공급 형태: 유통")
    assert found(run, "supply_kind", page, claim, other) == "CONFLICT"


def test_roles_proven_on_different_pages_are_not_joined(run):  # noqa: F811
    maker, seller = "제조사: 가온정밀", "총판: 가온정밀"
    facts = [fact("공급 형태", "가온정밀", maker), fact("공급 형태", "가온정밀", seller, OTHER)]
    pages = {URL: f"VV-100\n{maker}\n", OTHER: f"VV-100\n{seller}\n"}
    assert found(run, "supply_kind", pages, *facts) == "CONFLICT"
    # One of the pages proves both.
    pages[OTHER] = f"VV-100\n{maker}\n{seller}\n"
    facts.append(fact("공급 형태", "가온정밀", maker, OTHER))
    assert sorted(found(run, "supply_kind", pages, *facts)) == ["유통", "제조"]


def test_problem_with_an_item_is_told_once_more(run):  # noqa: F811
    page = "가온정밀 VV-100\n소재: 황동\n"
    short, asked = fact("소재", "황동", "소재: 황동"), []
    first, second = told(short), plan(answer() | {"items": [short | {"snippet": page.strip()}]})

    def reply(messages):
        asked.append(json.loads(messages[1].text))
        return (second if "다시 찾는 이유" in asked[-1] else first)(messages)

    backend = Items({URL: page})
    run(backend, reply, replace(GAON, items=("product_material",)))
    [problem] = asked[-1]["다시 찾는 이유"]
    assert problem["항목"] == "소재" and "앞 줄" in problem["이유"]
    assert backend.saved["product_material"]["value"] == ["황동"]


def test_item_not_asked_for_is_ignored(run):  # noqa: F811
    backend = Items({URL: FULL})
    run(backend, told(*FACTS, specs=[MATERIAL]), replace(GAON, items=("supply_kind",)))
    assert backend.saved.keys() == {"supply_kind"}


def test_spec_named_like_an_item_is_kept_apart(run):  # noqa: F811
    page = "가온정밀 VV-100\n소재: SUS304L\n"
    claim = {"specName": "소재", "value": "SUS304L", "url": URL, "snippet": "소재: SUS304L"}
    backend = Items({URL: page})
    listing = replace(GAON, spec_names=("소재",), items=("product_spec", "product_material"))
    run(backend, told(specs=[claim]), listing)
    assert backend.saved["product_spec"]["value"] == [{"name": "소재", "value": "SUS304L"}]
    assert backend.saved["product_material"]["unresolvedReason"] == "NO_RESULT"


@pytest.mark.parametrize(
    "repeated",
    [
        "소재\t",
        "소재:",
        "소재\n",
        "VV-100\t",
        "1, ",
        "x\t소재\n",
        "소재\nx\ty\n",
        "소재: 상세 참조" + " " * 50_000 + "x\n",
    ],
)
def test_large_page_does_not_stop_the_server(repeated):
    page = {"url": URL, "storageRef": "s", "text": "가온정밀 VV-100\n소재: SUS304L\n"}
    page["text"] += repeated * (100_000 // len(repeated)) + "\n"
    claim = web_evidence.Fact(**fact("소재", "SUS304L", "소재: SUS304L"))
    listing = replace(GAON, items=("product_material",))
    started = time.perf_counter()
    proofs = web_evidence.check_item(claim, listing, {URL: page}, None)
    web_evidence.disputed("product_material", proofs, listing, {URL: page}, None)
    assert time.perf_counter() - started < 3
