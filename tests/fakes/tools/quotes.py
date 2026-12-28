"""Synthetic mail and quotation tools. Only drafts can be written."""

import hashlib
import json
import re
from datetime import date, datetime
from decimal import Decimal
from typing import Annotated, Literal

from fastapi import APIRouter, Path, Query
from pydantic import AwareDatetime, BaseModel, Field
from pydantic.alias_generators import to_camel

from .core import AS_OF, Context, fail

router = APIRouter()
LINE = "/purchase-request-lines/{purchaseRequestLineId}"
VENDOR = "/rfq-vendors/{rfqVendorId}"
Line = Annotated[str, Path(alias="purchaseRequestLineId")]
RfqVendor = Annotated[str, Path(alias="rfqVendorId")]
Text = Annotated[str, Field(min_length=1)]


class Input(BaseModel, extra="forbid", alias_generator=to_camel, str_strip_whitespace=True):
    pass


def payload_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def scoped(ctx, kind, key):
    data = ctx.require(kind, key)
    if data["purchaseRequestLineId"] != ctx.line:
        fail(404, "NOT_FOUND")
    return data


def quotes(ctx):
    return sorted(
        (q for q in ctx.all("quote") if q["purchaseRequestLineId"] == ctx.line),
        key=lambda q: q["receivedAt"],
    )


def latest(ctx):
    # Fixture revisions are ordered by verified receipt time.
    # Keep an incomplete offer as reference only if this vendor has no valid offer.
    result = {}
    for quote in quotes(ctx):
        key = quote["rfqVendorId"]
        if quote["valid"] or not result.get(key, {}).get("valid"):
            result[key] = quote
    return result


class Mail(Input):
    kind: Literal["RFQ_MAIL", "REMINDER_MAIL", "REINQUIRY_MAIL", "NEGOTIATION_MAIL", "NOTICE_MAIL"]
    rfq_vendor_id: Text
    basis_draft_version_id: Text | None = None
    subject: Text
    body: Text
    attachments: list[str | dict]


@router.post("/mail-drafts", name="T-14")
def draft_mail(ctx: Context, body: Mail):
    quote = latest(ctx).get(body.rfq_vendor_id)
    if not quote:
        fail(404, "NOT_FOUND")
    if (body.kind == "NEGOTIATION_MAIL") != (ctx.agent == "negotiation"):
        fail(403, "ACTION_NOT_ALLOWED")
    if body.kind == "NEGOTIATION_MAIL" and (
        not body.basis_draft_version_id
        or body.basis_draft_version_id != quote.get("approvedDraftVersionId")
        or ctx.get("target", body.rfq_vendor_id)
    ):
        fail(409, "TARGET_NOT_APPROVED")
    vendor = ctx.require("vendor", quote["vendorId"])
    payload = dict(body.model_dump(by_alias=True), recipient=vendor.get("recipient"))
    draft_id = f"{body.kind}-{body.rfq_vendor_id}"
    version = ctx.get("mail", draft_id, {}).get("versionNo", 0) + 1
    result = {"draftId": draft_id, "versionNo": version, "payloadHash": payload_hash(payload)}
    ctx.put("mail", draft_id, dict(result, purchaseRequestLineId=ctx.line, payload=payload))
    return result


@router.get("/rfqs/{rfqId}/replies", name="T-15")
def replies(
    ctx: Context,
    rfq_id: Annotated[str, Path(alias="rfqId")],
    rfq_vendor_id: Annotated[str, Query(alias="rfqVendorId")],
    since: AwareDatetime,
):
    rows = [q for q in quotes(ctx) if q["rfqId"] == rfq_id and q["rfqVendorId"] == rfq_vendor_id]
    if not rows:
        fail(404, "NOT_FOUND")
    return [
        {
            "mailMessageId": q["mailMessageId"],
            "replyType": q["replyType"],
            "receivedAt": q["receivedAt"],
            "safeText": f"<data>{q['rawItemText']} 견적 회신</data>",
        }
        for q in rows
        if datetime.fromisoformat(q["receivedAt"]) >= since
    ]


@router.post("/received-messages/{mailMessageId}/classify", name="T-31")
def classify(
    ctx: Context, mail_message_id: Annotated[str, Path(alias="mailMessageId")], body: Input
):
    for q in quotes(ctx):
        if q["mailMessageId"] == mail_message_id:
            return {"mailMessageId": mail_message_id, "replyType": q["replyType"]}
    fail(404, "NOT_FOUND")


class Source(Input):
    md_storage_ref: Text
    mail_message_id: Text


def extract(q):
    result = {
        key: q[key]
        for key in ("rawItemText", "uom", "unitPrice", "finalAmount", "deliveryDate", "validUntil")
    }
    result.update(quotedQty=f"{Decimal(str(q['quotedQty'])):.3f}", itemMatch="MATCH")
    locations = {key: f"{q['mdStorageRef']}#{key}" for key in result}
    status = {k: "VERIFIED" if v is not None else "UNKNOWN" for k, v in result.items()}
    mismatches = []
    for key in ("finalAmount", "deliveryDate"):
        mail = q.get("mail" + key[0].upper() + key[1:])
        if mail is not None and mail != q[key]:
            mismatches.append(
                {
                    "name": key,
                    "mailValue": mail,
                    "mailLocation": q["mailMessageId"],
                    "pdfValue": q[key],
                    "pdfLocation": locations[key],
                }
            )
            status[key] = "MISMATCH"
            result[key] = None
    return dict(result, sourceLocations=locations, fieldStatus=status, mismatches=mismatches)


@router.post("/quotes/{quoteId}/extract", name="T-16")
def quote_extract(ctx: Context, quote_id: Annotated[str, Path(alias="quoteId")], body: Source):
    q = scoped(ctx, "quote", quote_id)
    if q["mdStorageRef"] != body.md_storage_ref or q["mailMessageId"] != body.mail_message_id:
        fail(404, "NOT_FOUND")
    return extract(q)


def comparison_row(ctx, line, q, comparison_id):
    vendor = ctx.require("vendor", q["vendorId"])
    source = extract(q)
    same_qty = (
        Decimal(source["quotedQty"]) == Decimal(str(line["requestedQty"]))
        and q["uom"] == line["requestedUom"]
    )
    amount = source["finalAmount"] if same_qty else None
    arrival = source["deliveryDate"]
    included = q["valid"] and amount is not None and bool(arrival)
    return {
        "quoteComparisonRowId": f"{comparison_id}-{q['quoteId']}",
        "rfqVendorId": q["rfqVendorId"],
        "vendorName": vendor["vendorName"],
        "quoteId": q["quoteId"],
        "rawItemText": q["rawItemText"],
        "itemMatch": source["itemMatch"],
        "inclusion": "INCLUDED" if included else "REFERENCE_ONLY",
        "inclusionReason": None if included else "수량·금액·납기 확인 필요",
        "finalAmount": amount,
        "unitPrice": q["unitPrice"],
        "validUntil": q["validUntil"],
        "leadTimeKind": "DELIVERY_DATE" if arrival else "UNKNOWN",
        "expectedArrivalDate": arrival,
        "arrivalBasis": source["sourceLocations"]["deliveryDate"],
        "meetsRequestedDate": bool(arrival and arrival <= line["requestedDeliveryDate"]),
    }


class Compare(Input):
    assumed_order_date: date | None = None


@router.post(LINE + "/comparisons", name="T-17")
def compare(ctx: Context, line_id: Line, body: Compare):
    line = ctx.require("line", line_id)
    vendors = latest(ctx)
    if not vendors:
        fail(409, "NO_VALID_QUOTE")
    # Local 'today' is pinned to the snapshot date for repeated experiments.
    order_date = body.assumed_order_date.isoformat() if body.assumed_order_date else AS_OF[:10]
    key = payload_hash([line, order_date, sorted(q["quoteId"] for q in vendors.values())])
    if previous := ctx.get("comparison", key):
        return previous
    version = ctx.get("current_comparison", line_id, {}).get("versionNo", 0) + 1
    comparison_id = f"compare-{line_id}-{version}"
    result = {
        "quoteComparisonId": comparison_id,
        "versionNo": version,
        "item": {
            "erpItemCode": line["itemCode"],
            "itemName": line["itemName"],
            "specs": line.get("specs", {}),
        },
        "basisQty": f"{Decimal(str(line['requestedQty'])):.3f}",
        "basisUom": line["requestedUom"],
        "requestedDeliveryDate": line["requestedDeliveryDate"],
        "assumedOrderDate": order_date,
        "calendarKey": "DEMO",
        "status": "READY",
        "rows": [comparison_row(ctx, line, q, comparison_id) for q in vendors.values()],
        "createdAt": AS_OF,
    }
    ctx.put("comparison", key, result)
    ctx.put("comparison_line", line_id, line)
    ctx.put("current_comparison", line_id, result)
    return result


@router.get(LINE + "/comparisons", name="T-17")
def latest_comparison(ctx: Context, line_id: Line):
    return ctx.require("current_comparison", line_id)


def current(ctx, comparison_id):
    comparison = ctx.require("current_comparison", ctx.line)
    if comparison["quoteComparisonId"] != comparison_id or ctx.get(
        "comparison_line", ctx.line
    ) != ctx.require("line", ctx.line):
        fail(409, "SUPERSEDED")
    return comparison


def negotiable(ctx, comparison_id, vendor):
    comparison = current(ctx, comparison_id)
    rows = [row for row in comparison["rows"] if row["inclusion"] == "INCLUDED"]
    for row in rows:
        if row["rfqVendorId"] == vendor:
            return comparison, rows, row
    fail(404, "NOT_FOUND")


class Basis(Input):
    quote_comparison_id: Text


@router.post(VENDOR + "/negotiation-target-range", name="T-29")
def target_range(ctx: Context, rfq_vendor_id: RfqVendor, body: Basis):
    comparison, rows, row = negotiable(ctx, body.quote_comparison_id, rfq_vendor_id)
    q = ctx.require("quote", row["quoteId"])
    trade = ctx.get("trade", q["vendorId"])
    amounts = [Decimal(str(r["finalAmount"])) for r in rows]
    minimum = min(amounts)
    average = (sum(amounts) / len(amounts)).quantize(Decimal(".01"))
    basis = [
        {"type": "MIN_QUOTE", "value": minimum, "source": body.quote_comparison_id},
        {"type": "AVG_QUOTE", "value": average, "source": body.quote_comparison_id},
    ]
    if trade and trade["itemCode"] == comparison["item"]["erpItemCode"] and trade.get("unitPrice"):
        price = Decimal(str(trade["unitPrice"]))
        minimum = min(minimum, price * Decimal(comparison["basisQty"]))
        basis.append({"type": "PAST_PRICE", "value": price, "source": trade["vendorId"]})
    elif len(rows) == 1:
        return {"basis": []}
    return {
        "targetRange": {
            "minAmount": minimum,
            "maxAmount": min(average, Decimal(str(row["finalAmount"]))),
        },
        "basis": basis,
    }


class Target(Basis):
    target_amount: Decimal | None = Field(None, gt=0, max_digits=18, decimal_places=2)
    target_delivery_date: date | None = None
    target_lead_days: int | None = Field(None, ge=0)
    basis: list[dict]


@router.post(VENDOR + "/negotiation-targets", name="T-18")
def propose(ctx: Context, rfq_vendor_id: RfqVendor, body: Target):
    estimate = target_range(ctx, rfq_vendor_id, body)
    if any(entry not in estimate["basis"] for entry in body.basis):
        fail(422, "EVIDENCE_REQUIRED")
    missing = []
    if body.target_amount is None:
        missing.append("targetAmount")
    if body.target_delivery_date is None and body.target_lead_days is None:
        missing.append("targetDeliveryDate")
    if not body.basis and len(missing) < 2:
        fail(422, "EVIDENCE_REQUIRED")
    version = ctx.get("target", rfq_vendor_id, 0) + 1
    ctx.put("target", rfq_vendor_id, version)
    result = {"draftVersionId": f"target-{rfq_vendor_id}-{version}", "versionNo": version}
    ctx.put(
        "target_version",
        result["draftVersionId"],
        dict(
            result,
            status="CONDITION_WAIT" if missing else "APPROVAL_WAIT",
            missingInputs=missing,
            payload=body.model_dump(mode="json", by_alias=True),
        ),
    )
    return result


class Search(Input):
    query: Text
    facts: dict


CLAUSE = {
    "legalChunkId": "demo-clause-1",
    "articleNo": "예시 1",
    "docTitle": "합성 검토 자료",
    "docVersion": "1",
    "excerpt": "단가 인하 요청 사유와 합의 과정을 확인하는 연습 사례입니다.",
    "effectiveDate": "2026-12-01",
}


@router.post("/legal/search", name="T-19")
def search(ctx: Context, body: Search):
    query = body.query + " " + json.dumps(body.facts, ensure_ascii=False)
    return {"clauses": [CLAUSE] if "단가" in query or "인하" in query else []}


class Review(Input):
    version_no: int
    payload_hash: Text
    review_rating: Literal["OK", "CAUTION", "RISK", "UNDETERMINED"]
    reason_text: Text
    revision_suggestion: str | None = None
    missing_info: list[str]
    legal_refs: list[str | dict]


@router.post("/mail-drafts/{draftId}/legal-reviews", name="T-20")
def legal_review(ctx: Context, draft_id: Annotated[str, Path(alias="draftId")], body: Review):
    draft = scoped(ctx, "mail", draft_id)
    if draft["payload"]["kind"] != "NEGOTIATION_MAIL":
        fail(403, "ACTION_NOT_ALLOWED")
    if draft["versionNo"] != body.version_no or draft["payloadHash"] != body.payload_hash:
        fail(409, "VERSION_MISMATCH")
    if not body.legal_refs and body.review_rating != "UNDETERMINED":
        fail(422, "EVIDENCE_REQUIRED")
    for ref in body.legal_refs:
        if isinstance(ref, str):
            ref = {"legalChunkId": ref}
        if ref.get("legalChunkId") != CLAUSE["legalChunkId"] or not ref.items() <= CLAUSE.items():
            fail(422, "EVIDENCE_REQUIRED")
    version_id = f"{draft_id}-{body.version_no}"
    ack = body.review_rating in {"RISK", "UNDETERMINED"}
    ctx.put("review", version_id, dict(body.model_dump(by_alias=True), requiresRiskAck=ack))
    return {"draftVersionId": version_id, "requiresRiskAck": ack}


class Explanation(Input):
    rfq_vendor_id: Text
    text: Text
    evidence_ids: list[str]


class Final(Input):
    basis_quote_comparison_id: Text
    explanations: list[Explanation]


def check_explanation(row, explanation):
    evidence = {row["quoteId"], row["quoteComparisonRowId"]}
    if not explanation.evidence_ids or not set(explanation.evidence_ids) <= evidence:
        fail(422, "EVIDENCE_REQUIRED")
    numbers = re.findall(r"-?\d{4}-\d{2}-\d{2}|-?\d+(?:\.\d+)?", explanation.text.replace(",", ""))
    for token in numbers:
        if token == row["expectedArrivalDate"]:
            continue
        if "-" in token or Decimal(token) not in {row["finalAmount"], row["unitPrice"]}:
            fail(422, "VALIDATION_FAILED")


@router.post(LINE + "/final-reviews", name="T-21")
def final_review(ctx: Context, line_id: Line, body: Final):
    comparison = current(ctx, body.basis_quote_comparison_id)
    rows = [r for r in comparison["rows"] if r["inclusion"] == "INCLUDED"]
    rows.sort(
        key=lambda r: (not r["meetsRequestedDate"], r["finalAmount"], r["expectedArrivalDate"])
    )
    by_vendor = {r["rfqVendorId"]: r for r in rows}
    for reason in body.explanations:
        if reason.rfq_vendor_id not in by_vendor:
            fail(404, "NOT_FOUND")
        check_explanation(by_vendor[reason.rfq_vendor_id], reason)
    result = {
        "quoteComparisonId": body.basis_quote_comparison_id,
        "versionNo": comparison["versionNo"],
    }
    ctx.put(
        "final_review",
        line_id,
        dict(
            result,
            rankingBasis="BASE",
            order=list(by_vendor),
            explanations=body.model_dump(by_alias=True)["explanations"],
        ),
    )
    return result


@router.post(LINE + "/erp-transfer-drafts", name="T-22")
def transfer(ctx: Context, line_id: Line, body: Input):
    review = ctx.require("final_review", line_id)
    comparison = current(ctx, review["quoteComparisonId"])
    targets = []
    excluded = []
    for row in comparison["rows"]:
        q = ctx.require("quote", row["quoteId"])
        vendor = ctx.require("vendor", q["vendorId"])
        common = {key: row[key] for key in ("rfqVendorId", "vendorName", "quoteId")}
        if row["inclusion"] != "INCLUDED":
            excluded.append(dict(common, reason=row["inclusionReason"]))
        elif not q["registered"] or not vendor.get("erpSupplierCode"):
            excluded.append(dict(common, reason="ERP_UNREGISTERED"))
        else:
            targets.append(
                dict(
                    common,
                    vendorId=q["vendorId"],
                    erpVendorCode=vendor["erpSupplierCode"],
                    finalAmount=row["finalAmount"],
                    deliveryDate=row["expectedArrivalDate"],
                    leadTimeDays=None,
                    validUntil=row["validUntil"],
                )
            )
    draft = {
        "draftId": f"transfer-{line_id}",
        "versionNo": review["versionNo"],
        "payloadHash": payload_hash(targets),
        "targets": targets,
        "excluded": excluded,
    }
    ctx.put("erp_draft", line_id, draft)
    return draft
