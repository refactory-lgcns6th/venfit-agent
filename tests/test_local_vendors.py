"""Exercise candidate lookup, handed-off evidence and saved recommendations over HTTP."""

from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from tests.fakes.tools.server import create_app, headers

API = "/tools/v1"
COLLECT = API + "/metadata/collect"
META = API + "/vendors/vendor-1/meta"
OBSERVE = API + "/vendors/vendor-1/observations"
SAVED = API + "/purchase-request-lines/line-10/recommendation"
TARGETS = {
    "purchaseRequestLineId": "line-10",
    "targets": [{"vendorId": "vendor-1", "metaCodes": ["QUALITY_CERT"]}],
    "triggerKind": "AUTO",
}


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "demo.sqlite")) as http:
        yield http


def collect(client, key, payload=TARGETS):
    h = headers("recommendation") | {"Idempotency-Key": key}
    return client.post(COLLECT, headers=h, json=payload)


def observe(client, body, h, key=None):
    return client.post(OBSERVE, json=body, headers=h | {"Idempotency-Key": key or str(uuid4())})


def test_candidates_are_scoped_and_search_does_not_assign_eligibility(client):
    response = client.post(
        API + "/terms/resolve", json={"text": "밸브", "limit": 1}, headers=headers("quotation")
    )
    term = response.json()["data"]["candidates"][0]
    assert term["rawText"] == "밸브"
    payload = {
        "purchaseRequestLineId": "line-10",
        "specs": {"category": ["밸브"], "specList": []},
        "terms": [{"text": "밸브", "embedding": [0.0] * 1024}],
        "embeddingModelId": "amazon.titan-embed-text-v2:0",
    }
    url = API + "/vendors/candidates"
    assert client.post(url, json=payload, headers=headers("intake")).status_code == 403
    h = headers("recommendation")
    result = client.post(url, json=payload, headers=h).json()["data"]
    first = next(v for v in result["candidates"] if v["vendorId"] == "vendor-1")
    assert first["matchedItems"][0]["termId"] == term["termId"]
    assert "rank" not in first
    assert (
        client.post(url, headers=h, json=payload | {"purchaseRequestLineId": "other"}).status_code
        == 404
    )
    invalid = client.post(url, headers=h, json=payload | {"embeddingModelId": "other"})
    assert invalid.json()["error"]["code"] == "EMBEDDING_MODEL_MISMATCH"


def test_collect_race_retry_conflict_and_cap(client):
    key = str(uuid4())
    with ThreadPoolExecutor(2) as pool:
        first, second = list(pool.map(lambda k: collect(client, k), [key, key]))
    assert first.status_code == second.status_code == 202
    assert first.json()["data"] == second.json()["data"]
    assert first.json()["data"]["callsRemaining"] == 2
    manual = TARGETS | {"triggerKind": "BUYER_REQUEST"}
    conflict = collect(client, key, manual)
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"
    assert collect(client, str(uuid4()), manual).json()["data"]["callNo"] == 2
    assert collect(client, str(uuid4())).json()["data"]["callsRemaining"] == 0
    rejected = collect(client, str(uuid4()))
    assert rejected.status_code == 429
    assert rejected.json()["error"]["code"] == "METADATA_LIMIT_REACHED"
    assert collect(client, key).json()["data"] == first.json()["data"]


def test_scoped_observation_checks_source_and_expiry(client):
    h = headers("metadata")
    query = {"metaCodes": "QUALITY_CERT", "siteRef": "plant-1"}

    def values():
        return client.get(META, params=query, headers=headers("buyer")).json()["data"]["values"]

    plant = TARGETS | {"targets": [TARGETS["targets"][0] | {"siteRef": "plant-1"}]}
    reserved = collect(client, str(uuid4()), plant).json()["data"]
    found = client.post(
        API + "/web/search", headers=h, json={"query": "가온정밀", "domainHints": []}
    ).json()["data"]["results"][0]
    source = client.post(API + "/web/fetch", headers=h, json={"url": found["url"]}).json()["data"]
    assert found["snippet"] in source["text"]
    assert (
        client.post(
            API + "/web/fetch", headers=h, json={"url": "http://169.254.169.254/"}
        ).status_code
        >= 400
    )
    body = {
        "evalRunId": reserved["evalRunId"],
        "callNo": reserved["callNo"],
        "metaCode": "QUALITY_CERT",
        "metaVersion": 1,
        "siteRef": "plant-1",
        "result": "FOUND",
        "value": "ISO 9001",
        "sourceUrl": found["url"],
        "storageRef": source["storageRef"],
        "snippet": found["snippet"],
        "validUntil": "2027-02-28",
    }
    wrong = observe(client, body | {"snippet": "위조된 발췌"}, h)
    assert wrong.json()["error"]["code"] == "EVIDENCE_REQUIRED"
    assert observe(client, body | {"metaCode": "business_status"}, h).status_code >= 400
    assert observe(client, body | {"validUntil": "2020-01-01"}, h).is_success
    assert not values()
    evidence = observe(client, body, h).json()["data"]["evidenceId"]
    assert values()[0]["evidenceRefs"] == [evidence]
    assert values()[0]["collectionOrigin"] == "CUSTOMER"
    query["siteRef"] = "plant-2"
    assert not values()


def test_spec_research_is_limited_to_the_reserved_product(client):
    h = headers("metadata")
    search = lambda **body: client.post(API + "/web/search", headers=h, json=body)  # noqa: E731
    target = {"vendorId": "vendor-1", "metaCodes": ["product_spec"]}
    target |= {"productModelRef": "listing_item:1"}
    reserved = collect(client, str(uuid4()), TARGETS | {"targets": [target]}).json()["data"]
    assert (reserved["targets"], reserved["waitingTargets"]) == ([target], [])

    first, *_ = search(query="가온정밀 VV-100 재질").json()["data"]["results"]
    assert first["url"].endswith("/products/vv-100")
    elsewhere = search(query="가온정밀", domainHints=["other.example.invalid"])
    assert elsewhere.json()["data"]["results"] == []
    # Vendors that were not reserved stay out of reach.
    assert search(query="나래기공").json()["data"]["results"] == []
    assert search(query="가" * 201).status_code == 422

    page = client.post(API + "/web/fetch", headers=h, json={"url": first["url"]}).json()["data"]
    assert page["trustLevel"] == "UNTRUSTED"
    body = {
        "evalRunId": reserved["evalRunId"],
        "callNo": reserved["callNo"],
        "metaCode": "product_spec",
        "metaVersion": 3,
        "productModelRef": "listing_item:1",
        "result": "FOUND",
        "value": [{"name": "재질", "value": "SUS304"}],
        "sourceUrl": first["url"],
        "storageRef": page["storageRef"],
        "snippet": "재질: SUS304",
    }
    for change in ({"productModelRef": "listing_item:2"}, {"callNo": 2}):
        assert observe(client, body | change, h).status_code == 404
    for bad in ({"result": "UNRESOLVED", "unresolvedReason": "UNKNOWN"}, {"metaVersion": None}):
        assert observe(client, body | bad, h).status_code == 422
    key = str(uuid4())
    saved = observe(client, body, h, key)
    assert saved.is_success
    assert observe(client, body, h, key).json()["data"] == saved.json()["data"]
    changed = observe(client, body | {"snippet": "재질"}, h, key)
    assert changed.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"
    assert client.post(OBSERVE, json=body, headers=h).status_code == 422

    query = {"metaCodes": "product_spec", "productModelRef": "listing_item:1"}
    [fact] = client.get(META, params=query, headers=headers("recommendation")).json()["data"][
        "values"
    ]
    assert (fact["status"], fact["value"], fact["validUntil"]) == (
        "CONFIRMED",
        body["value"],
        None,
    )
    # Nothing is left to research, so no call is used up.
    again = collect(client, str(uuid4()), TARGETS | {"targets": [target]}).json()["data"]
    assert (again["callNo"], again["callsRemaining"], again["targets"]) == (None, 2, [])


def test_searches_are_limited_per_run(client):
    collect(client, str(uuid4()))
    h = headers("metadata")
    codes = [
        client.post(API + "/web/search", headers=h, json={"query": "밸브"}).status_code
        for _ in range(21)
    ]
    assert codes == [200] * 20 + [429]


def test_persist_recommendation_only_with_matching_evidence(client, tmp_path):
    buyer = headers("buyer")
    original = client.get(SAVED, headers=buyer).json()["data"]["runs"][0]
    assert original["vendors"][0]["vendorId"] == "vendor-1"
    h = headers("recommendation")
    run = collect(client, str(uuid4())).json()["data"]["evalRunId"]
    url = API + f"/eval-runs/{run}/vendors/vendor-1"
    ids = client.get(META, params={"metaCodes": "QUALITY_CERT"}, headers=h).json()["data"][
        "values"
    ][0]["evidenceRefs"]
    payload = {
        "status": "RECOMMENDABLE",
        "erpTradingStatus": "TRADABLE",
        "bizStatus": "ACTIVE",
        "rank": 1,
        "reason": "동일 품목 인증 확인",
        "reasonEvidenceIds": ids,
        "specMatch": "VERIFIED",
        "itemMatch": {"matchedSpecCount": 1, "totalSpecCount": 1, "matches": []},
        "judgments": [
            {
                "criterionKey": "QUALITY_CERT",
                "round": 1,
                "isRequired": True,
                "verdict": "MET",
                "judgedBy": "RULE",
                "reason": "인증 확인",
                "evidenceIds": ids,
            }
        ],
    }
    assert client.put(url, headers=buyer, json=payload).status_code == 403
    for invalid in ([], ["invented"]):
        bad = client.put(url, headers=h, json=payload | {"reasonEvidenceIds": invalid})
        assert bad.status_code == 422
        assert bad.json()["error"]["code"] == "EVIDENCE_REQUIRED"
    candidate = client.put(url, headers=h, json=payload).json()["data"]["evalCandidateId"]
    with TestClient(create_app(tmp_path / "demo.sqlite")) as reopened:
        record = reopened.get(SAVED, headers=buyer).json()["data"]["runs"][0]
        assert record["evalRunId"] == run
        vendor = record["vendors"][0]
        assert vendor["evalCandidateId"] == candidate
        assert (vendor["rank"], vendor["reason"]) == (1, payload["reason"])
        old = reopened.get(SAVED, headers=buyer, params={"evalRunId": original["evalRunId"]})
        assert old.json()["data"]["runs"] == [original]


def test_graph_is_only_a_bounded_read_of_fixtures(client):
    h = headers("recommendation")
    assert client.get(API + "/specs/VALVE/schema", headers=h).json()["data"]["specType"] == "VALVE"
    assert client.get(API + "/specs/UNKNOWN/schema", headers=h).status_code == 404

    def post(q):
        body = {"query": q, "parameters": {"code": "ITEM-001"}}
        return client.post(API + "/graph/query", headers=h, json=body)

    ok = post("MATCH (n:Item) WHERE n.itemCode = $code RETURN n LIMIT 5")
    assert ok.json()["data"]["rowCount"] == 1
    for query in (
        "MATCH (n) DELETE n RETURN n",
        "MATCH (n) RETURN n; MATCH (m) RETURN m",
        "MATCH (n) WHERE n.itemCode='ITEM-001' RETURN n",
        "MATCH (n) RETURN n LIMIT 101",
    ):
        rejected = post(query)
        assert rejected.status_code == 422
        assert rejected.json()["error"]["code"] == "GRAPH_QUERY_REJECTED"


def test_handoff_permits_only_reserved_vendor_and_codes_without_partial_writes(client):
    h = headers("metadata")
    requested = {"metaCodes": "QUALITY_CERT"}
    assert client.get(META, params=requested, headers=h).status_code == 404
    malformed = {"vendorId": "vendor-2", "metaCodes": ["business_status"]}
    rejected = TARGETS | {"targets": [*TARGETS["targets"], malformed]}
    assert collect(client, str(uuid4()), rejected).status_code == 422
    assert client.get(META, params=requested, headers=h).status_code == 404
    assert collect(client, str(uuid4())).json()["data"]["callNo"] == 1
    assert client.get(META, params=requested, headers=h).is_success
    assert client.get(META, params={"metaCodes": "WRONG"}, headers=h).status_code == 404
    assert (
        client.get(META.replace("vendor-1", "vendor-2"), params=requested, headers=h).status_code
        == 404
    )


def test_missing_graph_does_not_become_verified_or_an_empty_result(client):
    h = headers("recommendation")
    graph = {"query": "MATCH (n) RETURN n", "parameters": {}}
    pending = client.post(
        API + "/graph/query", json=graph, headers=h | {"X-Demo-Scenario": "graph-offline"}
    )
    assert pending.json()["data"] == {"verification": "PENDING", "rows": [], "rowCount": 0}
    run = collect(client, str(uuid4())).json()["data"]["evalRunId"]
    data = client.get(META, params={"metaCodes": "QUALITY_CERT"}, headers=h).json()["data"]
    body = dict(
        status="EXCLUDED",
        erpTradingStatus="TRADABLE",
        bizStatus="ACTIVE",
        reason="스펙 확인 보류",
        reasonEvidenceIds=data["values"][0]["evidenceRefs"],
        specMatch="PENDING",
        itemMatch=dict(matchedSpecCount=0, totalSpecCount=1, matches=[]),
        judgments=[
            dict(
                criterionKey="SPEC",
                round=1,
                isRequired=True,
                verdict="UNKNOWN",
                judgedBy="CODE",
                reason="그래프 조회 실패",
                unknownReason="GRAPH_UNAVAILABLE",
                evidenceIds=[],
            )
        ],
    )
    url = API + f"/eval-runs/{run}/vendors/vendor-1"
    assert (
        client.put(url, headers=h, json=body | {"status": "RECOMMENDABLE", "rank": 1}).status_code
        == 422
    )
    assert client.put(url, headers=h, json=body).is_success
    saved = client.get(SAVED, headers=h).json()["data"]["runs"][0]
    assert saved["exclusions"] == [{"reason": "SPEC_PENDING", "count": 1}]
    assert saved["vendors"] == [] and saved["result"] == "NONE"
    assert (
        client.get(
            SAVED.replace("line-10", "line-20"),
            headers=headers("buyer", line="line-20"),
            params={"evalRunId": run},
        ).status_code
        == 404
    )


def test_evaluation_can_use_existing_evidence_without_a_new_collection(tmp_path, monkeypatch):
    # Start before the second vendor is ranked. Saved snapshots cannot be overwritten.
    monkeypatch.setattr("tests.fakes.tools.vendors.INITIAL_RANKING", ("vendor-1",))
    client = TestClient(create_app(tmp_path / "unranked.sqlite"))
    h = headers("recommendation")
    run = client.get(SAVED, headers=h).json()["data"]["runs"][0]["evalRunId"]
    url = API + f"/eval-runs/{run}/vendors/vendor-2"
    query = {"metaCodes": "QUALITY_CERT"}

    def evidence(path):
        return client.get(path, headers=h, params=query).json()["data"]["values"][0]["evidenceRefs"]

    body = dict(
        status="RECOMMENDABLE",
        erpTradingStatus="TRADABLE",
        bizStatus="ACTIVE",
        rank=2,
        reason="취급 품목과 품질 인증 확인",
        reasonEvidenceIds=evidence(META),
        specMatch="VERIFIED",
        itemMatch=dict(matchedSpecCount=1, totalSpecCount=1, matches=[]),
        judgments=[],
    )
    assert client.put(url, json=body, headers=h).json()["error"]["code"] == "EVIDENCE_REQUIRED"
    body["reasonEvidenceIds"] = evidence(META.replace("vendor-1", "vendor-2"))
    assert client.put(url, json=body, headers=h).is_success
    saved = client.get(SAVED, headers=h).json()["data"]["runs"][0]
    assert [v["vendorId"] for v in saved["vendors"]] == ["vendor-1", "vendor-2"]
    assert collect(client, str(uuid4())).json()["data"]["callNo"] == 1
