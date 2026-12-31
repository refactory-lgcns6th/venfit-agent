"""Purchasing lookups and draft edits against one synthetic tenant."""

from datetime import date
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Header, Path, Request
from pydantic import BaseModel, Field
from pydantic.alias_generators import to_camel

from .core import AS_OF, Context, fail
from .vendors import check_grant

router = APIRouter()
PR = "/purchase-requests/{purchaseRequestId}"
LINE = "/purchase-request-lines/{purchaseRequestLineId}"
PrId = Annotated[str, Path(alias="purchaseRequestId")]
LineId = Annotated[str, Path(alias="purchaseRequestLineId")]


def page(request, rows):
    q = request.query_params
    try:
        limit = int(q.get("limit", "20"))
        offset = int(q.get("cursor", "0"))
    except ValueError:
        fail(400, "INVALID_QUERY")
    if not 1 <= limit <= 100 or offset < 0:
        fail(400, "INVALID_QUERY")
    end = offset + limit
    return {"data": rows[offset:end], "meta": {"nextCursor": str(end) if end < len(rows) else None}}


def date_range(request):
    try:
        start = date.fromisoformat(request.query_params.get("from", "0001-01-01"))
        end = date.fromisoformat(request.query_params.get("to", "9999-12-31"))
    except ValueError:
        fail(400, "INVALID_QUERY")
    if start > end:
        fail(400, "INVALID_QUERY")
    return start.isoformat(), end.isoformat()


def visible(ctx):
    for pr in ctx.all("pr"):
        if ctx.agent != "requester" or pr["own"]:
            yield pr, [ctx.require("line", key) for key in pr["lines"]]


@router.get("/briefing", name="T-06")
def briefing(ctx: Context):
    return ctx.require("briefing", ctx.scenario)


@router.get(LINE + "/work-records", name="T-26")
def records(ctx: Context, line_id: LineId, request: Request, kind: str | None = None):
    line = ctx.require("line", line_id)
    records = [
        row
        for row in ctx.all("record")
        if row["targetId"] in {ctx.pr, line_id} and (not kind or row["kind"] == kind)
    ]
    data = page(request, records)
    return {
        "data": {"stage": line["stage"], "onHold": False, "records": data["data"]},
        "meta": data["meta"],
    }


@router.get(PR + "/status", name="T-05")
def status(ctx: Context, pr_id: PrId, request: Request):
    q = request.query_params
    if "itemName" in q or "erpPrNo" in q:
        # 등록한 본인 요청에서만 찾는다. 경로의 구매요청은 바뀌지 않는다.
        matches = [
            (pr, lines)
            for pr, lines in visible(ctx)
            if pr["erpPrNo"]
            and pr["erpPrNo"] == q.get("erpPrNo", pr["erpPrNo"])
            and any(q.get("itemName", "") in line["itemName"] for line in lines)
        ]
        if len(matches) != 1:
            return {
                "candidates": [
                    {
                        "purchaseRequestId": pr["purchaseRequestId"],
                        "erpPrNo": pr["erpPrNo"],
                        "itemNames": [line["itemName"] for line in lines],
                    }
                    for pr, lines in matches
                ]
            }
        [(pr, lines)] = matches
    else:
        pr = ctx.require("pr", pr_id)
        lines = [ctx.require("line", key) for key in pr["lines"]]
    return {
        "status": {
            "purchaseRequestId": pr["purchaseRequestId"],
            "erpPrNo": pr["erpPrNo"],
            "stage": pr.get("stage", "IN_PROGRESS"),
            "lines": [
                {"erpItemCode" if k == "itemCode" else k: v for k, v in line.items()}
                for line in lines
            ],
            "asOf": AS_OF,
        }
    }


@router.get("/sessions", name="T-23")
def sessions(ctx: Context, request: Request):
    start, end = date_range(request)
    q = request.query_params
    results = []
    for pr, lines in visible(ctx):
        if not start <= AS_OF[:10] <= end or pr["erpPrNo"] != q.get("prNo", pr["erpPrNo"]):
            continue
        if not any(
            line["itemCode"] == q.get("itemCode", line["itemCode"])
            and q.get("itemName", "") in line["itemName"]
            for line in lines
        ):
            continue
        results.append(
            dict(
                conversationId="chat-" + pr["purchaseRequestId"],
                lastActiveAt=AS_OF,
                isReadOnly=False,
                linkStatus="LINKED",
                prNos=[pr["erpPrNo"]],
                hasActiveWork=True,
                items=[
                    dict(itemName=line["itemName"], itemCode=line["itemCode"]) for line in lines
                ],
            )
        )
    return page(request, sorted(results, key=lambda r: r["conversationId"]))


@router.get("/erp/suppliers/{businessRegNo}/transactions", name="T-08")
def transactions(
    ctx: Context, request: Request, number: Annotated[str, Path(alias="businessRegNo")]
):
    start, end = date_range(request)
    vendor = next((v for v in ctx.all("vendor") if v["businessRegNo"] == number), None)
    check_grant(ctx, vendor["vendorId"] if vendor else "")
    if not vendor or not vendor["registered"]:
        return dict(tradingStatus="UNREGISTERED", status="NONE", records=[])
    if vendor["bizStatus"] != "ACTIVE":
        return dict(tradingStatus="RESTRICTED", status="RESTRICTED", records=[])
    trade = ctx.get("trade", vendor["vendorId"])
    found = (
        trade
        and start <= trade["orderedAt"] <= end
        and request.query_params.get("itemCode", trade["itemCode"]) == trade["itemCode"]
    )
    return dict(
        tradingStatus="TRADABLE",
        status="FOUND" if found else "NONE",
        records=[
            dict(
                date=trade["orderedAt"],
                itemCode=trade["itemCode"],
                itemName=vendor["itemName"],
                qty=trade["qty"],
                unitPrice=trade["unitPrice"],
                leadTimeDays=14,
                appliedAt=AS_OF,
            )
        ]
        if found
        else [],
    )


@router.get("/erp/items", name="T-02")
def items(ctx: Context, name: str = "", spec: str = "", model: str = "", code: str = ""):
    matches = [
        item
        for item in ctx.all("item")
        if name in item["itemName"]
        and spec in item["spec"]
        and (not model or model == item["model"])
        and (not code or code == item["itemCode"])
    ]
    return {
        "result": "MULTIPLE" if len(matches) > 1 else "SINGLE" if matches else "NONE",
        "items": [
            dict(
                itemCode=item["itemCode"],
                standardName=item["itemName"],
                spec=item["spec"],
                orderUnit=item["unit"],
                packageRule=None,
            )
            for item in matches
        ],
    }


class Input(
    BaseModel, extra="forbid", alias_generator=to_camel, str_strip_whitespace=True, str_min_length=1
):
    pass


class Conversion(Input):
    item_code: str


@router.post(LINE + "/uom-conversion", name="T-27")
def convert(ctx: Context, line_id: LineId, body: Conversion):
    line = ctx.require("line", line_id)
    item = ctx.require("item", body.item_code)
    if line["itemCode"] != body.item_code or line["requestedUom"] != item["unit"]:
        fail(422, "CONVERSION_UNKNOWN")
    return {
        "erpQty": format(Decimal(str(line["requestedQty"])), ".3f"),
        "erpUom": item["unit"],
        "conversionEvidence": {"itemCode": body.item_code, "factor": 1},
    }


class DraftLine(Input):
    purchase_request_line_id: str | None = None
    line_no: int = Field(gt=0)
    raw_text: str
    item_name: str
    requested_qty: Decimal = Field(gt=0, max_digits=15, decimal_places=3)
    requested_uom: str
    requested_delivery_date: date
    missing_fields: list[str]
    specs: dict | None = None
    term_id: str | None = None


class Draft(Input):
    version_no: int = Field(gt=0)
    lines: list[DraftLine] = Field(min_length=1)


@router.put(PR + "/draft", name="T-03")
def draft(ctx: Context, pr_id: PrId, body: Draft, if_match: Annotated[str, Header()]):
    pr = ctx.require("pr", pr_id)
    version = pr["versionNo"]
    if version != body.version_no or if_match not in (str(version), f'"{version}"'):
        fail(409, "VERSION_MISMATCH")
    numbers = {ctx.require("line", key)["lineNo"]: key for key in pr["lines"]}
    if len({line.line_no for line in body.lines}) != len(body.lines):
        fail(422, "VALIDATION_FAILED")
    edited = {e.purchase_request_line_id or numbers.get(e.line_no) for e in body.lines} - {None}
    if edited and not ctx.line:
        fail(422, "VALIDATION_FAILED")
    if ctx.line and ctx.line not in edited:
        fail(404, "NOT_FOUND")
    for edit in body.lines:
        key = edit.purchase_request_line_id or numbers.get(edit.line_no)
        if key:
            if key != numbers.get(edit.line_no):
                fail(404, "NOT_FOUND")
            original = ctx.require("line", key)
        else:
            key = f"{pr_id}-draft-{edit.line_no}"
            pr["lines"].append(key)
            original = dict(
                purchaseRequestId=pr_id, purchaseRequestLineId=key, itemCode=None, stage="DRAFT"
            )
        changes = edit.model_dump(mode="json", by_alias=True, exclude_none=True)
        if any(
            changes.get(k, original[k]) != original[k] for k in original.get("confirmedFields", [])
        ):
            fail(409, "VERSION_MISMATCH")
        ctx.put("line", key, original | changes)
    pr["versionNo"] += 1
    ctx.put("pr", pr_id, pr)
    return dict(purchaseRequestId=pr_id, versionNo=pr["versionNo"])
