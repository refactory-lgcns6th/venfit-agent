"""Synthetic replies, comparisons, draft-only negotiation and ERP preparation."""

import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from .fakes.tools.core import Session
from .fakes.tools.server import create_app, headers

LINE = "/purchase-request-lines/line-10"
COMPARE = LINE + "/comparisons"
VENDOR = "/rfq-vendors/rfq-vendor-1"
SECOND = {"line": "line-30", "pr": "pr-2"}


@pytest.fixture
def api(tmp_path):
    with TestClient(create_app(tmp_path / "demo.sqlite")) as client:

        def request(agent, path, body=None, *, status=200, **scope):
            response = client.request(
                "GET" if body is None else "POST",
                "/tools/v1" + path,
                json=body,
                headers=headers(agent, **scope),
            )
            assert response.status_code == status, response.text
            return response.json()["data" if status == 200 else "error"]

        yield request


def test_mail_and_extraction_require_the_same_line_and_source(api):
    replies = api(
        "quotation", "/rfqs/rfq-1/replies?rfqVendorId=rfq-vendor-1&since=2026-12-21T12:00:00Z"
    )
    assert [row["mailMessageId"] for row in replies] == ["mail-2"]
    assert replies[0]["safeText"]
    assert api("event", "/received-messages/mail-2/classify", {})["replyType"] == "REVISED_QUOTE"
    path = "/quotes/quote-2/extract"
    source = {"mailMessageId": "mail-2", "mdStorageRef": "synthetic/quote-2"}
    quote = api("quotation", path, source)
    assert quote["finalAmount"] == 90000 and quote["quotedQty"] == "10.000"
    assert quote["sourceLocations"]["finalAmount"] and not quote["mismatches"]
    api("quotation", path, dict(source, mailMessageId="mail-1"), status=404)
    api("event", "/received-messages/mail-5/classify", {}, status=404)
    conflict = api(
        "event",
        "/quotes/quote-5/extract",
        {"mailMessageId": "mail-5", "mdStorageRef": "synthetic/quote-5"},
        **SECOND,
    )
    assert conflict["mismatches"][0]["name"] == "finalAmount"
    assert conflict["finalAmount"] is None


def test_comparison_versions_are_immutable_and_role_scoped(api):
    api("handoff", COMPARE, status=404)
    api("erp", COMPARE, status=403)
    assert api("handoff", LINE + "/recommendation") == api("buyer", LINE + "/recommendation")
    api("erp", LINE + "/recommendation", status=403)
    api("negotiation", COMPARE, {}, status=403)
    first = api("quotation", COMPARE, {})
    assert [row["quoteId"] for row in first["rows"]] == ["quote-2", "quote-3"]
    assert all(row["inclusion"] == "INCLUDED" for row in first["rows"])
    assert first == api("quotation", COMPARE, {}) == api("handoff", COMPARE)
    assert first == api("quotation", COMPARE)
    latest = api("quotation", COMPARE, {"assumedOrderDate": "2027-01-02"})
    assert latest["versionNo"] == first["versionNo"] + 1
    assert api("negotiation", COMPARE) == latest
    api(
        "negotiation",
        VENDOR + "/negotiation-target-range",
        {"quoteComparisonId": first["quoteComparisonId"]},
        status=409,
    )
    assert (
        api("quotation", COMPARE.replace("line-10", "line-20"), {}, line="line-20", status=409)[
            "code"
        ]
        == "NO_VALID_QUOTE"
    )


def test_target_has_cost_evidence_without_granting_approval(api, tmp_path):
    basis = {"quoteComparisonId": api("quotation", COMPARE, {})["quoteComparisonId"]}
    estimate = api("negotiation", VENDOR + "/negotiation-target-range", basis)
    assert estimate["targetRange"] == {"minAmount": 85000, "maxAmount": 90000}
    assert {item["type"] for item in estimate["basis"]} >= {"PAST_PRICE", "MIN_QUOTE", "AVG_QUOTE"}
    proposal = dict(basis, basis=estimate["basis"], targetAmount=85000)
    path = VENDOR + "/negotiation-targets"
    api(
        "negotiation",
        path,
        dict(proposal, basis=[{"type": "PAST_PRICE", "value": 1, "source": "other"}]),
        status=422,
    )
    api("negotiation", path.replace("vendor-1", "vendor-3"), proposal, status=404)
    first = api("negotiation", path, proposal)
    second = api("negotiation", path, dict(proposal, targetLeadDays=14))
    assert second["versionNo"] == first["versionNo"] + 1
    with closing(sqlite3.connect(tmp_path / "demo.sqlite")) as db:
        original = Session(db).require("target_version", first["draftVersionId"])
        assert original["status"] == "CONDITION_WAIT" and original["missingInputs"] == [
            "targetDeliveryDate"
        ]
        assert (
            Session(db).require("target_version", second["draftVersionId"])["status"]
            == "APPROVAL_WAIT"
        )
    api("negotiation", "/mail-drafts", MAIL, status=409)
    api(
        "negotiation",
        "/mail-drafts",
        dict(MAIL, basisDraftVersionId=second["draftVersionId"]),
        status=409,
    )


MAIL = {
    "kind": "NEGOTIATION_MAIL",
    "rfqVendorId": "rfq-vendor-1",
    "subject": "견적 검토",
    "body": "단가 조정 요청",
    "attachments": [],
    "basisDraftVersionId": "approved-target-1",
}


def test_legal_review_requires_matching_version_and_known_citations(api):
    api("negotiation", "/mail-drafts", dict(MAIL, recipient="external@example.invalid"), status=422)
    draft = api("negotiation", "/mail-drafts", MAIL)
    path = f"/mail-drafts/{draft['draftId']}/legal-reviews"
    query = {"query": "단가 인하", "facts": {}}
    clause = api("negotiation", "/legal/search", query)["clauses"][0]
    assert not api("negotiation", "/legal/search", dict(query, query="무관한 사례"))["clauses"]
    review = {
        "versionNo": draft["versionNo"],
        "payloadHash": draft["payloadHash"],
        "reviewRating": "RISK",
        "reasonText": "검토 필요",
        "missingInfo": [],
        "legalRefs": [],
    }
    assert api("negotiation", path, review, status=422)["code"] == "EVIDENCE_REQUIRED"
    api("negotiation", path, dict(review, payloadHash="stale"), status=409)
    api("negotiation", path, dict(review, legalRefs=[{"legalChunkId": "other"}]), status=422)
    api("negotiation", path, review, status=404, **SECOND)
    assert api("negotiation", path, dict(review, legalRefs=[clause]))["requiresRiskAck"]
    api("negotiation", "/mail-drafts", dict(MAIL, body="단가 인하 조건 확인"))
    api("negotiation", path, dict(review, legalRefs=[clause]), status=409)


def test_review_cannot_inject_numbers_and_transfer_excludes_selection_details(api):
    comparison = api("quotation", COMPARE, {})
    path = LINE + "/final-reviews"
    explanation = {
        "rfqVendorId": "rfq-vendor-1",
        "text": "최종 금액 90,000원",
        "evidenceIds": ["quote-2"],
    }
    review = {
        "basisQuoteComparisonId": comparison["quoteComparisonId"],
        "explanations": [explanation],
    }
    api(
        "handoff",
        path,
        dict(review, explanations=[dict(explanation, text="금액 30,000원")]),
        status=422,
    )
    api(
        "handoff",
        path,
        dict(review, explanations=[dict(explanation, evidenceIds=["quote-1"])]),
        status=422,
    )
    result = api("handoff", path, review)
    assert result == api("handoff", path, review)
    api(
        "handoff",
        path,
        dict(review, explanations=[dict(explanation, text="납기 2027-01-21")]),
        status=422,
    )
    draft = api("handoff", LINE + "/erp-transfer-drafts", {})
    assert [row["quoteId"] for row in draft["targets"]] == ["quote-2", "quote-3"]
    assert all("reason" not in row and "selection" not in row for row in draft["targets"])
    assert explanation["text"] not in str(draft)
    api("handoff", LINE + "/erp-transfer-drafts", {"approve": True}, status=422)
    api("quotation", COMPARE, {"assumedOrderDate": "2027-01-03"})
    api("handoff", LINE + "/erp-transfer-drafts", {}, status=409)


def test_incomplete_revision_and_unregistered_supplier_stay_out_of_erp(api):
    line = "/purchase-request-lines/line-30"
    c = api("quotation", line + "/comparisons", {}, **SECOND)
    assert c["rows"][0]["inclusion"] == "REFERENCE_ONLY"
    api(
        "handoff",
        line + "/final-reviews",
        {"basisQuoteComparisonId": c["quoteComparisonId"], "explanations": []},
        **SECOND,
    )
    draft = api("handoff", line + "/erp-transfer-drafts", {}, **SECOND)
    assert not draft["targets"]
    assert any(row["reason"] == "ERP_UNREGISTERED" for row in draft["excluded"])
