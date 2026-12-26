"""Expand a small, versioned catalog into linked, deterministic synthetic documents."""

import json
from pathlib import Path

from .core import AS_OF, Session

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


def fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def seed(ctx: Session):
    data = fixture("purchasing.json")
    ctx.put("config", "version", data["version"])
    for scenario, name in (
        ("partial", "briefing"),
        ("complete", "briefing_complete"),
        ("empty", "briefing_empty"),
    ):
        briefing = fixture(name + ".json")
        for group in briefing["groups"].values():
            for task in group:
                if task.get("purchaseRequestLineId") in {"line-11", "line-12"}:
                    task["purchaseRequestLineId"] = "line-20"
        ctx.put("briefing", scenario, briefing)
    for index, (name, kind, spec) in enumerate(data["items"], 1):
        code = f"ITEM-{index:03}"
        ctx.put(
            "item",
            code,
            dict(
                itemCode=code,
                itemName=name,
                unit="EA",
                specType=kind,
                spec=spec,
                model=f"{kind}-{index:03}",
            ),
        )
    items = ctx.all("item")
    names = data["vendors"]
    for n in range(1, data["vendorCount"] + 1):
        vid = f"vendor-{n}"
        group = (n - 1) // len(names)
        item = items[((n - 1) // 2) % len(items)]
        registered = n % 7 != 0 and n != 4
        ctx.put(
            "vendor",
            vid,
            dict(
                vendorId=vid,
                vendorName=names[(n - 1) % len(names)] + (f" 제{group + 1}공장" if group else ""),
                businessRegNo=f"{n:010}",
                bizStatus="ACTIVE" if n % 13 else "CLOSED",
                registered=registered,
                erpSupplierCode=f"S-{n:03}" if registered else None,
                itemCode=item["itemCode"],
                itemName=item["itemName"],
            ),
        )
        if registered and n % 5:
            ctx.put(
                "trade",
                vid,
                dict(
                    vendorId=vid,
                    itemCode=item["itemCode"],
                    unitPrice=data["historyPrice"] + ((n - 1) % 8) * 100,
                    orderedAt="2026-11-01",
                    qty="10.000",
                ),
            )
    for n in range(1, data["requests"] + 1):
        pr = "pr-demo" if n == 1 else f"pr-{n}"
        lines = []
        for offset in range(2):
            number = (2 * n - 1 + offset) * 10
            key = f"line-{number}"
            item = items[n % len(items)] if offset else items[(n - 1) % (data["vendorCount"] // 2)]
            lines.append(key)
            ctx.put(
                "line",
                key,
                dict(
                    purchaseRequestLineId=key,
                    purchaseRequestId=pr,
                    lineNo=number,
                    itemCode=item["itemCode"],
                    itemName=item["itemName"],
                    rawText=item["itemName"] + " " + item["spec"],
                    requestedQty=10 if n <= 2 else n * 5,
                    requestedUom="EA",
                    requestedDeliveryDate=data["requestedDeliveryDate"],
                    missingFields=[],
                    confirmedFields=["itemName", "requestedUom"],
                    stage="QUOTATION" if not offset else "WAITING",
                ),
            )
            ctx.put("grant", "run-demo" if number == 10 else "run-" + key, dict(pr=pr, line=key))
        ctx.put(
            "pr",
            pr,
            dict(
                purchaseRequestId=pr, erpPrNo=f"PR-{n:04}", own=n % 2 == 1, versionNo=1, lines=lines
            ),
        )
        seed_quotes(ctx, n, ctx.require("line", lines[0]), data)
    ctx.put("grant", "chat-demo", dict(pr="pr-demo", line="line-10"))
    for i, (key, target, detail) in enumerate(data["records"]):
        ctx.put(
            "record",
            i,
            dict(
                createdAt=AS_OF,
                kind="STATUS",
                actorKind="SYSTEM",
                actor="데모",
                targetType=target,
                targetId=key,
                detail=detail,
            ),
        )


def seed_quotes(ctx, n, line, data):
    for i, price in enumerate(data["offerUnitPrices"]):
        num = 3 * (n - 1) + i + 1
        pair = 2 * n - 1 + int(i == 2)
        vid = f"vendor-{(pair - 1) % data['vendorCount'] + 1}"
        vendor = ctx.require("vendor", vid)
        unit_price = price + max(0, n - 2) * 500
        qty = line["requestedQty"]
        quote = dict(
            quoteId=f"quote-{num}",
            purchaseRequestLineId=line["purchaseRequestLineId"],
            rfqId=f"rfq-{n}",
            rfqVendorId=f"rfq-vendor-{pair}",
            vendorId=vid,
            mailMessageId=f"mail-{num}",
            mdStorageRef=f"synthetic/quote-{num}",
            rawItemText=line["itemName"],
            quotedQty=qty,
            uom="EA",
            unitPrice=unit_price,
            finalAmount=unit_price * qty,
            deliveryDate="2027-01-20",
            receivedAt=f"2026-12-2{1 + i}T01:00:00Z",
            validUntil="2027-01-31",
            valid=num not in {4, 5},
            replyType="REVISED_QUOTE" if i == 1 else "QUOTE",
            registered=vendor["registered"],
        )
        if num == 2:
            quote["approvedDraftVersionId"] = "approved-target-1"
        if num == 5:
            quote["mailFinalAmount"] = 91000
        ctx.put("quote", quote["quoteId"], quote)
