"""Local catalog, evaluation and evidence. No network or Cypher execution."""

import re
from collections import Counter
from datetime import date
from typing import Annotated, Literal
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from fastapi import APIRouter, Header, Path, Query
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from pydantic.alias_generators import to_camel

from .core import AS_OF, Context, fail
from .seed import fixture

router = APIRouter()
MODEL = "amazon.titan-embed-text-v2:0"
MAX_SEARCHES = 20  # Per run.
Text = Annotated[str, Field(min_length=1)]
Vendor = Annotated[str, Path(alias="vendorId")]


class Body(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, extra="forbid", str_strip_whitespace=True)


def demo_id(name):
    return str(uuid5(NAMESPACE_URL, "https://venfit.invalid/" + name))


def evaluation_id(ctx):
    return demo_id(f"eval/{ctx.run}/{ctx.line}")


def granted(ctx, vendor_id):
    return ctx.get("vendor_grant", evaluation_id(ctx) + "/" + vendor_id, [])


def check_grant(ctx, vendor_id, codes=None):
    if ctx.agent == "metadata":
        allowed = granted(ctx, vendor_id)
        if not allowed or not set(codes or ()).issubset(allowed):
            fail(404, "NOT_FOUND")


INITIAL_RANKING = ("vendor-1", "vendor-2")


def seed(ctx):
    for vendor in ctx.all("vendor"):
        key = vendor["vendorId"]
        ctx.put(
            "source",
            key,
            {
                "vendorId": key,
                "url": f"https://{key}.example.invalid/cert",
                "title": vendor["vendorName"],
                "text": f"{vendor['vendorName']} {vendor['itemName']} 품질 인증 ISO 9001",
                "trustLevel": "UNTRUSTED",
            },
        )
        evidence = demo_id(f"base/{key}")
        ctx.put(
            "observation",
            evidence,
            dict(
                vendorId=key,
                metaCode="QUALITY_CERT",
                metaVersion=1,
                result="FOUND",
                value="ISO 9001",
                validUntil="2027-01-31",
                collectionOrigin="BASE",
                evidenceRefs=[evidence],
            ),
        )
    for page in fixture("web_pages.json"):
        ctx.put("source", page["vendorId"] + "/product", page)
    run_id = demo_id("eval/demo")
    ctx.put(
        "evaluation", run_id, {"line": ctx.line, "taskRunId": ctx.run, "trigger": "PR_REGISTERED"}
    )
    ctx.put("latest", "line-10", run_id)
    for rank, key in enumerate(INITIAL_RANKING, 1):
        vendor = ctx.require("vendor", key)
        ctx.put(
            "candidate",
            run_id + "/" + key,
            dict(
                evalCandidateId=demo_id("candidate/demo/" + key),
                evalRunId=run_id,
                vendorId=key,
                vendorName=vendor["vendorName"],
                isExistingSupplier=True,
                erpTradingStatus="TRADABLE",
                status="RECOMMENDABLE",
                rank=rank,
                reason="밸브 취급과 품질 인증을 확인했습니다.",
                specMatch="VERIFIED",
                shownRound=1,
                matchedSpecCount=1,
                totalSpecCount=1,
                judgments=[],
            ),
        )


class Resolve(Body):
    text: Text
    context: str | None = None
    expression_type: str | None = None
    limit: int = Field(default=10, ge=1)


@router.post("/terms/resolve", name="T-01")
def resolve(ctx: Context, body: Resolve):
    candidates = [
        dict(
            termId=demo_id(item["itemCode"]),
            rawText=item["itemName"],
            expressionType="ITEM",
            definition=item["spec"],
            score=1 if item["itemName"] == body.text else 0.8,
        )
        for item in ctx.all("item")
        if body.expression_type in (None, "ITEM")
        and (body.text in item["itemName"] or item["itemName"] in body.text)
    ]
    candidates.sort(key=lambda item: -item["score"])
    return {"bundleVersion": 1, "candidates": candidates[: body.limit]}


class Term(Body):
    text: Text
    embedding: list[FiniteFloat]


class Specs(Body):
    category: list[str]
    spec_list: list[dict]


class Search(Body):
    purchase_request_line_id: Text
    specs: Specs
    terms: list[Term]
    embedding_model_id: Text


@router.post("/vendors/candidates", name="T-07")
def candidates(ctx: Context, body: Search):
    if body.purchase_request_line_id != ctx.line:
        fail(404, "NOT_FOUND")
    if body.embedding_model_id != MODEL or any(len(term.embedding) != 1024 for term in body.terms):
        fail(422, "EMBEDDING_MODEL_MISMATCH")
    # shortcut: catalog text matching only. Ranking quality needs the real search backend.
    names = [term.text for term in body.terms] or body.specs.category
    results = []
    for v in ctx.all("vendor"):
        if not any(name and (name in v["itemName"] or v["itemName"] in name) for name in names):
            continue
        item = dict(
            itemId=v["vendorId"] + "/" + v["itemCode"],
            rawName=v["itemName"],
            termId=demo_id(v["itemCode"]),
        )
        results.append(
            dict(
                vendorId=v["vendorId"],
                businessRegNo=v["businessRegNo"],
                bizStatus=v["bizStatus"],
                bizStatusAsOf=AS_OF,
                matchedItems=[item],
                textScore=1.0,
            )
        )
    return {"candidates": results, "distributionVersion": 1}


class Target(Body):
    vendor_id: Text
    meta_codes: list[Text] = Field(min_length=1)
    product_model_ref: Text | None = None
    site_ref: Text | None = None


class Collection(Body):
    purchase_request_line_id: Text
    targets: list[Target] = Field(min_length=1)
    trigger_kind: Literal["AUTO", "BUYER_REQUEST"]


def collected(ctx, run_id, vendor_id, model, site):
    """Codes this evaluation already has a valid result for, in the same scope."""
    return {
        row["metaCode"]
        for row in current(ctx, vendor_id)
        if (row.get("evalRunId"), row.get("productModelRef"), row.get("siteRef"))
        == (run_id, model, site)
    }


@router.post("/metadata/collect", name="T-10", status_code=202)
def collect(ctx: Context, body: Collection, idempotency_key: Annotated[UUID, Header()]):
    if body.purchase_request_line_id != ctx.line:
        fail(404, "NOT_FOUND")
    key = str(idempotency_key)
    request = {"run": ctx.run, "body": body.model_dump()}
    saved = ctx.get("reservation", key)
    if saved:
        if saved["request"] != request:
            fail(409, "IDEMPOTENCY_CONFLICT")
        return saved["result"]
    run_id = evaluation_id(ctx)
    targets = []
    for target in body.targets:
        ctx.require("vendor", target.vendor_id)
        if any(
            code.lower().replace("_", "") in {"bizstatus", "businessstatus"}
            for code in target.meta_codes
        ):
            fail(422, "VALIDATION_FAILED")
        done = collected(ctx, run_id, target.vendor_id, target.product_model_ref, target.site_ref)
        codes = [code for code in target.meta_codes if code not in done]
        if codes:
            row = target.model_dump(by_alias=True, exclude_none=True)
            targets.append(row | {"metaCodes": codes})
    used = ctx.get("metadata_count", ctx.line, 0)
    # shortcut: no vendor is ever being refreshed by another call, so nothing has to wait.
    result = dict(evalRunId=run_id, callsRemaining=3 - used, targets=targets, waitingTargets=[])
    if not targets:
        return result | {"callNo": None}
    if used >= 3:
        fail(429, "METADATA_LIMIT_REACHED")
    for vendor_id in {row["vendorId"] for row in targets}:
        codes = [c for row in targets if row["vendorId"] == vendor_id for c in row["metaCodes"]]
        ctx.put("vendor_grant", run_id + "/" + vendor_id, codes)
    ctx.put("collect_call", f"{run_id}/{used + 1}", targets)
    ctx.put(
        "evaluation",
        run_id,
        {"line": ctx.line, "taskRunId": ctx.run, "trigger": "EVIDENCE_REQUEST"},
    )
    ctx.put("metadata_count", ctx.line, used + 1)
    result |= dict(callNo=used + 1, callsRemaining=2 - used)
    ctx.put("reservation", key, {"request": request, "result": result})
    return result


def sources(ctx):
    return [page for page in ctx.all("source") if granted(ctx, page["vendorId"])]


class WebSearch(Body):
    query: Text = Field(max_length=200)
    domain_hints: list[str] = []


@router.post("/web/search", name="T-11")
def search(ctx: Context, body: WebSearch):
    used = ctx.get("search_count", ctx.run, 0)
    if used >= MAX_SEARCHES:
        fail(429, "SEARCH_LIMIT_REACHED")
    ctx.put("search_count", ctx.run, used + 1)
    words = body.query.split()
    found = []
    for page in sources(ctx):
        score = sum(word in page["title"] + page["text"] for word in words)
        if score and (not body.domain_hints or page["url"].split("/")[2] in body.domain_hints):
            snippet = " ".join(page["text"].split())
            found.append((score, dict(url=page["url"], title=page["title"], snippet=snippet)))
    found.sort(key=lambda pair: -pair[0])
    return {"results": [result for _, result in found[:5]]}


def storage_ref(page):
    return "synthetic/" + page["url"].split("/", 2)[2]


class WebPage(Body):
    url: Text


@router.post("/web/fetch", name="T-12")
def fetch(ctx: Context, body: WebPage):
    for page in sources(ctx):
        if body.url == page["url"]:
            return dict(
                storageRef=storage_ref(page),
                text=f"<data>\n{page['text']}\n</data>",
                fetchedAt=AS_OF,
                trustLevel=page["trustLevel"],
            )
    fail(404, "NOT_FOUND")


class Observation(Body):
    eval_run_id: UUID
    call_no: int = Field(ge=1, le=3)
    meta_code: Text
    meta_version: int | None = Field(None, ge=1)
    product_model_ref: Text | None = None
    site_ref: Text | None = None
    valid_until: date | None = None
    result: Literal["FOUND", "UNRESOLVED"]
    value: object = None
    reference_date: date | None = None
    source_url: Text | None = None
    storage_ref: Text | None = None
    snippet: Text | None = None
    unresolved_reason: (
        Literal[
            "NOT_TRIED",
            "NO_RESULT",
            "ACCESS_BLOCKED",
            "AMBIGUOUS",
            "SEARCH_ERROR",
            "CONFLICT",
            "LIMIT_REACHED",
        ]
        | None
    ) = None


@router.post("/vendors/{vendorId}/observations", name="T-30")
def observe(
    ctx: Context, vendor_id: Vendor, body: Observation, idempotency_key: Annotated[UUID, Header()]
):
    key = str(idempotency_key)
    request = {"run": ctx.run, "vendor": vendor_id, "body": body.model_dump(mode="json")}
    if saved := ctx.get("observe_key", key):
        if saved["request"] != request:
            fail(409, "IDEMPOTENCY_CONFLICT")
        return saved["result"]
    run_id = evaluation_id(ctx)
    if str(body.eval_run_id) != run_id or not any(
        target["vendorId"] == vendor_id
        and body.meta_code in target["metaCodes"]
        and target.get("productModelRef") == body.product_model_ref
        and target.get("siteRef") == body.site_ref
        for target in ctx.get("collect_call", f"{run_id}/{body.call_no}", [])
    ):
        fail(404, "NOT_FOUND")
    data = body.model_dump(mode="json", by_alias=True)
    result = {"vendorMetaId": str(uuid4())}
    if body.result == "FOUND":
        if not body.meta_version:
            fail(422, "VALIDATION_FAILED")
        if not (
            body.value
            and body.snippet
            and (body.source_url or body.storage_ref)
            and any(
                body.snippet in page["text"]
                and body.source_url in (None, page["url"])
                and body.storage_ref in (None, storage_ref(page))
                for page in sources(ctx)
                if page["vendorId"] == vendor_id
            )
        ):
            fail(422, "EVIDENCE_REQUIRED")
        result["evidenceId"] = str(uuid4())
        data["evidenceRefs"] = [result["evidenceId"]]
    elif not body.unresolved_reason:
        fail(422, "VALIDATION_FAILED")
    data.update(vendorId=vendor_id, collectionOrigin="CUSTOMER")
    ctx.put("observation", result["vendorMetaId"], data)
    ctx.put("observe_key", key, {"request": request, "result": result})
    return result


def current(ctx, vendor):
    return [
        value
        for value in ctx.all("observation")
        if value["vendorId"] == vendor
        and value["result"] == "FOUND"
        and (value.get("validUntil") or AS_OF) >= AS_OF[:10]
    ]


@router.get("/vendors/{vendorId}/meta", name="T-09")
def metadata(
    ctx: Context,
    vendor_id: Vendor,
    meta_codes: Annotated[list[Text], Query(alias="metaCodes")],
    model: Annotated[str | None, Query(alias="productModelRef")] = None,
    site: Annotated[str | None, Query(alias="siteRef")] = None,
):
    ctx.require("vendor", vendor_id)
    check_grant(ctx, vendor_id, meta_codes)
    values = []
    for row in current(ctx, vendor_id):
        if (
            row["metaCode"] not in meta_codes
            or model != row.get("productModelRef")
            or site != row.get("siteRef")
        ):
            continue
        value = {
            k: row[k]
            for k in ("metaCode", "metaVersion", "value", "collectionOrigin", "evidenceRefs")
        }
        refs = {k: row[k] for k in ("productModelRef", "siteRef") if row.get(k)}
        known = refs or row["collectionOrigin"] == "BASE"
        until = row.get("validUntil")
        values.append(
            value
            | refs
            | {
                "status": "CONFIRMED" if known else "SCOPE_UNKNOWN",
                "validUntil": until and until + "T23:59:59Z",
            }
        )
    return {"values": values}


class ItemMatch(Body):
    matched_spec_count: int = Field(ge=0)
    total_spec_count: int = Field(ge=0)
    matches: list[dict]


class Judgment(Body):
    criterion_key: Text
    round: int = Field(ge=1)
    is_required: bool
    verdict: Literal["MET", "UNMET", "UNKNOWN"]
    judged_by: Text
    reason: Text
    unknown_reason: Text | None = None
    applies_to: dict | None = None
    evidence_ids: list[Text]


class Evaluation(Body):
    status: Literal["RECOMMENDABLE", "NOT_RECOMMENDED", "EXCLUDED", "CANDIDATE", "ELIGIBLE"]
    exclusion_reason: Text | None = None
    erp_trading_status: Literal["TRADABLE", "UNREGISTERED", "RESTRICTED", "LOOKUP_FAILED"]
    business_reg_no: Text | None = None
    biz_status: Text
    rank: int | None = Field(default=None, ge=1)
    reason: Text
    reason_evidence_ids: list[Text]
    spec_match: Literal["VERIFIED", "PARTIAL", "NOT_MATCHED", "PENDING"]
    item_match: ItemMatch
    judgments: list[Judgment]


def check_evidence(ctx, vendor, body):
    evidence = {ref: obs for obs in current(ctx, vendor) for ref in obs["evidenceRefs"]}
    if not body.reason_evidence_ids or not evidence.keys() >= set(body.reason_evidence_ids):
        fail(422, "EVIDENCE_REQUIRED")
    for judgment in body.judgments:
        if not judgment.evidence_ids and judgment.verdict != "UNKNOWN":
            fail(422, "EVIDENCE_REQUIRED")
        for ref in judgment.evidence_ids:
            scope = judgment.applies_to or {}
            if ref not in evidence or any(
                scope.get(key) != evidence[ref].get(key) for key in ("siteRef", "productModelRef")
            ):
                fail(422, "EVIDENCE_REQUIRED")


def exclusion(vendor, line, body):
    if vendor["itemCode"] != line["itemCode"] or body.spec_match == "NOT_MATCHED":
        return "ITEM_NOT_HANDLED"
    if vendor["bizStatus"] != "ACTIVE":
        return (
            vendor["bizStatus"]
            if vendor["bizStatus"] in {"SUSPENDED", "CLOSED"}
            else "STATUS_UNKNOWN"
        )
    if body.erp_trading_status in ("LOOKUP_FAILED", "RESTRICTED"):
        return "ERP_" + body.erp_trading_status
    for j in body.judgments:
        if j.is_required and j.verdict != "MET":
            return "REQUIRED_" + j.verdict
    return body.exclusion_reason


@router.put("/eval-runs/{evalRunId}/vendors/{vendorId}", name="T-13")
def save(
    ctx: Context,
    eval_run_id: Annotated[str, Path(alias="evalRunId")],
    vendor_id: Vendor,
    body: Evaluation,
):
    run = ctx.require("evaluation", eval_run_id)
    if run["line"] != ctx.line or run["taskRunId"] != ctx.run:
        fail(404, "NOT_FOUND")
    vendor = ctx.require("vendor", vendor_id)
    if (
        body.business_reg_no not in (None, vendor["businessRegNo"])
        or body.biz_status != vendor["bizStatus"]
    ):
        fail(422, "VALIDATION_FAILED")
    if body.item_match.matched_spec_count > body.item_match.total_spec_count:
        fail(422, "VALIDATION_FAILED")
    check_evidence(ctx, vendor_id, body)
    reason = exclusion(vendor, ctx.require("line", ctx.line), body)
    if body.status == "RECOMMENDABLE" and (reason or not body.rank):
        fail(422, "VALIDATION_FAILED")
    key = eval_run_id + "/" + vendor_id
    # Same-vendor replacement is not yet agreed with the backend. Keep the first snapshot.
    # Local-only code, absent from the API spec. Agents must not branch on it.
    if ctx.get("candidate", key) or (
        run["trigger"] == "PR_REGISTERED" and ctx.get("latest", ctx.line) != eval_run_id
    ):
        fail(409, "LOCAL_SNAPSHOT_EXISTS")
    candidate_id = str(uuid4())
    record = body.model_dump(by_alias=True, exclude_none=True)
    record.update(
        evalRunId=eval_run_id,
        evalCandidateId=candidate_id,
        vendorId=vendor_id,
        vendorName=vendor["vendorName"],
        businessRegNo=vendor["businessRegNo"],
        bizStatusAsOf=AS_OF,
        isExistingSupplier=vendor["registered"],
        shownRound=1,
        exclusionReason=reason,
    )
    ctx.put("candidate", key, record)
    ctx.put("latest", ctx.line, eval_run_id)
    return {"evalCandidateId": candidate_id}


def summary(row):
    result = {
        key: row[key]
        for key in (
            "evalCandidateId",
            "vendorId",
            "vendorName",
            "isExistingSupplier",
            "erpTradingStatus",
            "status",
            "rank",
            "shownRound",
            "reason",
            "specMatch",
        )
    }
    counts = row.get("itemMatch", row)
    result.update({k: counts[k] for k in ("matchedSpecCount", "totalSpecCount")})
    result["judgments"] = [
        {
            **{k: v for k, v in j.items() if k not in {"round", "judgedBy", "evidenceIds"}},
            "criterionSource": "BASE",
        }
        for j in row["judgments"]
    ]
    return result


@router.get("/purchase-request-lines/{purchaseRequestLineId}/recommendation", name="T-28")
def recommendation(
    ctx: Context,
    line_id: Annotated[str, Path(alias="purchaseRequestLineId")],
    requested: Annotated[str | None, Query(alias="evalRunId")] = None,
):
    run_id = requested or ctx.require("latest", line_id)
    run = ctx.require("evaluation", run_id)
    if run["line"] != ctx.line:
        fail(404, "NOT_FOUND")
    rows = [row for row in ctx.all("candidate") if row["evalRunId"] == run_id]
    recommended = [summary(row) for row in rows if row["status"] == "RECOMMENDABLE"]
    recommended.sort(key=lambda v: v["rank"])
    reasons = Counter()
    criteria = {}
    for row in rows:
        reason = row.get("exclusionReason")
        for j in row["judgments"]:
            key = j["criterionKey"]
            criteria[key] = dict(
                criterionKey=key, criterionSource="BASE", isRequired=j["isRequired"]
            )
            if (
                reason == "REQUIRED_UNKNOWN"
                and j["isRequired"]
                and j.get("unknownReason") == "GRAPH_UNAVAILABLE"
            ):
                reason = "SPEC_PENDING"
        if reason:
            reasons[reason] += 1
    info = dict(
        evalRunId=run_id,
        trigger=run["trigger"],
        status="DONE" if rows else "COLLECTING",
        criteria=list(criteria.values()),
        exclusions=[dict(reason=r, count=c) for r, c in reasons.items()],
        shownRounds=int(bool(recommended)),
        hasMore=len(recommended) > 5,
        isFallbackModel=False,
        vendors=recommended[:5],
    )
    if recommended:
        info["result"] = "RECOMMENDED"
    elif rows:
        info.update(
            result="NONE",
            noneReason="REQUIRED_UNKNOWN"
            if reasons["SPEC_PENDING"] or reasons["REQUIRED_UNKNOWN"]
            else "ELIGIBILITY_UNMET",
        )
    return {"runs": [info], "selectedVendorIds": [], "mirrorVersion": 1}


@router.get("/specs/{specType}/schema", name="T-32")
def schema(ctx: Context, spec_type: Annotated[str, Path(alias="specType")]):
    if not any(i["specType"] == spec_type for i in ctx.all("item")):
        fail(404, "NOT_FOUND")
    return dict(
        graphSchemaVersionId="demo-1",
        specType=spec_type,
        nodes=[dict(label="Item", description="합성 취급 품목")],
        relations=[],
        properties=[
            dict(owner="Item", name=k, dataType="string")
            for k in ("itemCode", "itemName", "spec", "model")
        ],
        units=[dict(canonicalUnit="EA", aliases=["개"])],
    )


class Graph(Body):
    query: Text
    parameters: dict


# Only match a single fixture node. Never execute input, even when the graph is available.
READ = re.compile(
    r"(?:OPTIONAL\s+)?MATCH\s*\((\w+)(?::Item)?\)"
    r"(?:\s+WHERE\s+\1\.(itemCode|itemName|spec|model)\s*=\s*\$(\w+))?"
    r"\s+RETURN\s+\1(?:\.(itemCode|itemName|spec|model))?(?:\s+LIMIT\s+(\d{1,3}))?",
    re.I,
)


@router.post("/graph/query", name="T-25")
def graph(ctx: Context, body: Graph):
    match = READ.fullmatch(body.query)
    if not match:
        fail(422, "GRAPH_QUERY_REJECTED")
    node, key, param, field, limit = match.groups()
    limit = int(limit or 100)
    if limit > 100 or (param and param not in body.parameters):
        fail(422, "GRAPH_QUERY_REJECTED")
    if ctx.scenario == "graph-offline":
        return dict(verification="PENDING", rows=[], rowCount=0)
    rows = []
    for item in ctx.all("item"):
        if key and item.get(key) != body.parameters[param]:
            continue
        rows.append({node + "." + field: item.get(field)} if field else {node: item})
    rows = rows[:limit]
    return dict(verification="DONE", rows=rows, rowCount=len(rows))
