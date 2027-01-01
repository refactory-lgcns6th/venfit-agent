"""From T-28 to T-13. The backend refuses what the real T-13 refuses, and the data is made up."""

import asyncio
import json
import re
from collections import Counter
from uuid import uuid4

import httpx
import pytest
from langchain_core.messages import AIMessage

from venfit_agent.clients.backend import ToolClient
from venfit_agent.harness import RunContext
from venfit_agent.harness.state import ToolError
from venfit_agent.tools import spec_compare
from venfit_agent.tools.recommendation import RecommendationFailed, Steps, recommend

from .fakes.chat import FixedChatModel

RUN = uuid4()
SCOPE = RunContext(
    task_run_id=str(uuid4()),
    trace_id="ab" * 16,
    agent_id="recommendation",
    stage="RECOMMEND",
    purchase_request_id=str(uuid4()),
    purchase_request_line_id=str(uuid4()),
)
PRESSURE = {"specName": "압력", "unit": "MPa", "minValue": 1}
MATERIAL = {"specName": "재질", "categorical": "SUS304"}


def vendor(listings, *, status="계속사업자", trading=("TRADABLE",), products=None, mirror=True):
    """listings maps a listing ID to (name, {spec name: what code says}).

    products links a listing to a common product. Without mirror, T-09 has no spec evidence.
    """
    return dict(
        listings=listings,
        status=status,
        trading=list(trading),
        products=products or {},
        mirror=mirror,
    )


def evidence_of(listing, spec):
    return listing * 10 + ["압력", "재질", "정격 압력"].index(spec)


class Backend:
    def __init__(self, tmp_path, vendors, specs=(PRESSURE,), same="볼 밸브"):
        self.vendors, self.same = vendors, same
        # T-28 sorts by key as text, so SPEC_10 comes before SPEC_2.
        self.criteria = sorted(
            [
                {
                    "criterionKey": f"SPEC_{n}",
                    "isRequired": True,
                    "value": spec,
                    "metaCode": "product_spec",
                }
                for n, spec in enumerate(specs, 1)
            ]
            + [{"criterionKey": "CAPABILITY", "isRequired": False, "value": None}],
            key=lambda c: c["criterionKey"],
        )
        self.calls, self.saved, self.sent = Counter(), {}, {}
        self.held, self.fail, self.items = False, None, []
        (tmp_path / "token").write_text("t")
        transport = httpx.MockTransport(self.answer)
        self.tools = ToolClient("http://tools/tools/v1", tmp_path / "token", transport)

        async def embed(texts):
            return [[1.0] * 1024 for _ in texts]

        self.steps = Steps.build(FixedChatModel(reply=self.reply), embed)

    def reply(self, messages):
        asked = json.loads(messages[1].text)
        if "item" in asked:
            self.items.append(asked["item"])
        if "listings" in asked:
            verdicts = [
                {"number": x["number"], "answer": "SAME" if self.same in x["text"] else "DIFFERENT"}
                for x in asked["listings"]
            ]
            answer = {"verdicts": verdicts}
        elif "candidates" in asked:  # A spec of another name is one the model is not sure of.
            answer = {
                "verdicts": [
                    {
                        "number": c["number"],
                        "answer": "UNSURE"
                        if asked["request"]["spec_name"] in c["spec_name"]
                        else "DIFFERENT",
                    }
                    for c in asked["candidates"]
                ]
            }
        elif "values" in asked:
            verdicts = [{"number": v["number"], "answer": "MET"} for v in asked["values"]]
            answer = {"verdicts": verdicts}
        else:
            answer = {"definition": "d"} if "spec_name" in asked else {"terms": []}
        return AIMessage(content=json.dumps(answer))

    def answer(self, request):
        path = request.url.path.removeprefix("/tools/v1")
        kind = (
            "T-28"
            if path.endswith("/recommendation")
            else "T-07"
            if path == "/vendors/candidates"
            else "T-08"
            if path.startswith("/erp/")
            else "T-09"
            if path.endswith("/meta")
            else "T-25"
            if path == "/graph/query"
            else "T-13"
        )
        self.calls[kind] += 1
        if kind == self.fail:
            return httpx.Response(500, json={"error": {"code": "INTERNAL"}})
        try:
            found = getattr(self, kind.replace("-", "").lower())(request, path)
        except AssertionError as refused:
            return httpx.Response(422, json={"error": {"code": str(refused).split("\n")[0]}})
        return httpx.Response(200, json={"data": found})

    def t28(self, request, path):
        return {"runs": [{"evalRunId": str(RUN), "criteria": self.criteria}]}

    def t07(self, request, path):
        return {
            "candidates": [
                {
                    "vendorId": v,
                    "businessRegNo": self.number(v),
                    "bizStatus": given["status"],
                    # Already the next day in Korea.
                    "bizStatusAsOf": given["status"] and "2026-12-30T16:00:00Z",
                    "matchedItems": [
                        {"itemId": i, "rawName": name} for i, (name, _) in given["listings"].items()
                    ],
                    "textScore": 1.0,
                }
                for v, given in self.vendors.items()
            ]
        }

    def number(self, v):
        # A vendor with several numbers has neither a number nor a status.
        return f"{v:010}" if self.vendors[v]["status"] else None

    def t08(self, request, path):
        trading = self.vendors[int(path.split("/")[3])]["trading"]
        status = trading.pop(0) if trading[1:] else trading[0]
        if status == "SLOW":
            raise httpx.ReadTimeout("")
        return {"tradingStatus": status, "status": "NONE", "records": []}

    def ref(self, v, listing):
        product = self.vendors[v]["products"].get(listing)
        return f"product:{product}" if product else f"listing_item:{listing}"

    def facts(self, v):
        """(code, evidence ID, model) of everything the mirror has on a vendor."""
        for listing, (_, specs) in self.vendors[v]["listings"].items():
            yield "supply_kind", str(listing * 10 + 9), self.ref(v, listing)
            for spec in specs if self.vendors[v]["mirror"] else ():
                yield "product_spec", str(evidence_of(listing, spec)), self.ref(v, listing)

    def t09(self, request, path):
        v, params = int(path.split("/")[2]), request.url.params
        asked = params["productModelRef"]
        wanted = {asked, self.ref(v, int(asked.split(":")[1]))}
        facts = [
            (code, number, ref, "CONFIRMED", "BASE", "BASE")
            for code, number, ref in self.facts(v)
            if code in params.get_list("metaCodes") and ref in wanted
        ]
        # None of these can carry a judgment.
        other = [
            ("product_spec", "990", "product:99", "CONFIRMED", "CUSTOMER", "CUSTOMER"),
            ("product_spec", "991", None, "SCOPE_UNKNOWN", "BASE", "BASE"),
            ("product_spec", "992", "product:98", "SCOPE_UNKNOWN", "BASE", "BASE"),
        ]
        return {
            "values": [
                {
                    "metaCode": code,
                    "metaVersion": None,
                    "value": "x",
                    "status": status,
                    "productModelRef": ref,
                    "siteRef": None,
                    "validUntil": None,
                    "collectionOrigin": origin,
                    "evidenceRefs": [{"origin": kind, "id": number}],
                }
                for code, number, ref, status, origin, kind in other + facts
            ]
        }

    def t25(self, request, path):
        if self.held:
            return {"verification": "PENDING", "rows": []}
        body = json.loads(request.content)
        given, rows = body["parameters"], []
        specs = {i: s for v in self.vendors.values() for i, (_, s) in v["listings"].items()}
        for i in given["listingItemIds"]:
            if body["query"] == spec_compare.READ_SPECS:
                found = [
                    {"specName": n, "specType": "수치", "definition": None, "rawValues": ["2 MPa"]}
                    for n in specs[i]
                ]
                rows += [{"listingItemId": i, "specs": found}] if found else []
            elif given["specName"] in specs[i]:
                name = given["specName"]
                value = {
                    "productSpecId": i + 5000,
                    "evidenceId": evidence_of(i, name),
                    "rawValue": "2 MPa",
                    "status": "읽음",
                    "met": specs[i][name],
                }
                rows.append({"listingItemId": i, "values": [value]})
        return {"verification": "DONE", "rows": rows}

    def t13(self, request, path):
        """The checks of the real T-13, and the status it would save."""
        assert request.method == "PUT"
        _, _, run, _, v = path.split("/")
        v, body = int(v), json.loads(request.content)
        assert run == str(RUN)
        mirror = list(self.facts(v))
        keys = {c["criterionKey"]: c for c in self.criteria}
        judged = {j["criterionKey"]: j for j in body["judgments"]}
        recommended = body["status"] == "RECOMMENDABLE"
        assert body["reason"] and body["businessRegNo"] == self.number(v)
        assert body["erpTradingStatus"] and body["specMatch"]
        assert body["itemMatch"]["matchedSpecCount"] <= body["itemMatch"]["totalSpecCount"]
        assert recommended == (body["rank"] is not None) and body["rank"] != 0
        assert set(judged) <= set(keys) and len(judged) == len(body["judgments"])
        reasons = {number for _, number, _ in mirror}
        assert reasons.issuperset(body["reasonEvidenceIds"]), "EVIDENCE_REQUIRED"
        assert body["reasonEvidenceIds"] or not recommended, "EVIDENCE_REQUIRED"
        for key, j in judged.items():
            assert j["isRequired"] is keys[key]["isRequired"] and j["reason"]
            assert j["round"] == {"CODE": "CODE", "LLM": "FIRST"}[j["judgedBy"]]
            assert (j["verdict"] == "UNKNOWN") == (j["unknownReason"] is not None)
            assert j["evidenceIds"] or j["verdict"] == "UNKNOWN", "EVIDENCE_REQUIRED"
            if j["appliesTo"] is not None:
                assert re.fullmatch(
                    r"(product|listing_item):\d+", j["appliesTo"]["productModelRef"]
                )
            for number in j["evidenceIds"]:
                fact = ("product_spec", number, j["appliesTo"]["productModelRef"])
                assert fact in mirror, "EVIDENCE_REQUIRED"
        required = [judged.get(k, {}).get("verdict") for k, c in keys.items() if c["isRequired"]]
        status = self.vendors[v]["status"]
        exclusion = (
            "ITEM_NOT_HANDLED"
            if body["specMatch"] == "NOT_MATCHED"
            else "STATUS_UNKNOWN"
            if status is None
            else "CLOSED"
            if status == "폐업자"
            else "ERP_" + body["erpTradingStatus"].removeprefix("ERP_")
            if body["erpTradingStatus"] in ("RESTRICTED", "LOOKUP_FAILED")
            else "REQUIRED_UNMET"
            if "UNMET" in required
            else "REQUIRED_UNKNOWN"
            if {"UNKNOWN", None} & set(required)
            else None
        )
        assert exclusion or body["status"] != "EXCLUDED"
        saved = self.saved | {v: exclusion or body["rank"]}
        assert sum(rank in range(1, 6) for rank in saved.values()) <= 5, "VALIDATION_FAILED"
        self.saved[v], self.sent[v] = saved[v], body
        return {"evalCandidateId": str(uuid4())}

    def run(self):
        asyncio.run(recommend(self.steps, self.tools, SCOPE, RUN, "볼 밸브"))
        return self.saved


@pytest.fixture
def backend(tmp_path, monkeypatch):
    monkeypatch.setenv("TERM_EMBEDDING_MODEL_ID", "test-embedding")
    return lambda *args, **kwargs: Backend(tmp_path, *args, **kwargs)


def ball(number, **specs):
    return {number: ("볼 밸브 50A", specs)}


def test_every_vendor_found_is_saved_with_its_result(backend):
    """A rank for the recommended ones, and the reason the backend gives for the others."""
    both = {"압력": True, "재질": True}
    run = backend(
        {
            1: vendor(ball(11, **both)),
            2: vendor(ball(21, 압력=True, 재질=False)),
            3: vendor(ball(31, 압력=True)),
            4: vendor(ball(41)),
            5: vendor({51: ("게이트 밸브", both)}),
            6: vendor(ball(61, **both), status="폐업자"),
            7: vendor(ball(71, **both), status=None),
            8: vendor(ball(81, **both), trading=["RESTRICTED"]),
            9: vendor(ball(91, **both), trading=["LOOKUP_FAILED"]),
            10: vendor(ball(101, **both), trading=["UNREGISTERED"]),
        },
        (PRESSURE, MATERIAL),
    )
    assert run.run() == {
        1: 1,
        2: "REQUIRED_UNMET",
        3: "REQUIRED_UNKNOWN",
        4: "REQUIRED_UNKNOWN",
        5: "ITEM_NOT_HANDLED",
        6: "CLOSED",
        7: "STATUS_UNKNOWN",
        8: "ERP_RESTRICTED",
        9: "ERP_LOOKUP_FAILED",
        10: 2,
    }
    matches = {v: body["specMatch"] for v, body in run.sent.items()}
    assert matches == {
        **dict.fromkeys((1, 10), "VERIFIED"),
        **dict.fromkeys((2, 3, 4), "PARTIAL"),
        5: "NOT_MATCHED",
        **dict.fromkeys((6, 7, 8, 9), "PENDING"),
    }
    # Vendors the ERP was not asked about are never saved as ones we can trade with.
    assert {run.sent[v]["erpTradingStatus"] for v in (5, 6, 7)} == {"LOOKUP_FAILED"}
    # Only active vendors of the item are asked about, and vendor 9 once more.
    assert (run.calls["T-08"], run.calls["T-09"]) == (8, 5)
    assert set(run.items) == {"볼 밸브"}


def test_what_is_saved_for_a_recommended_vendor(backend):
    run = backend({1: vendor(ball(11, 압력=True, 재질=None))}, (PRESSURE, MATERIAL))
    run.run()
    spec = {"isRequired": True, "verdict": "MET", "unknownReason": None}
    scope = {"appliesTo": {"productModelRef": "listing_item:11"}}
    assert run.sent[1] == {
        "status": "RECOMMENDABLE",
        "erpTradingStatus": "TRADABLE",
        "businessRegNo": "0000000001",
        "bizStatus": "계속사업자",
        "rank": 1,
        "reason": "볼 밸브 50A: 요청 규격 2개 중 2개가 맞음. "
        "계속사업자(2026-12-31 기준), ERP 거래 가능",
        "reasonEvidenceIds": ["110", "111"],
        "specMatch": "VERIFIED",
        "itemMatch": {
            "matchedSpecCount": 2,
            "totalSpecCount": 2,
            "matches": [{"itemId": 11, "rawName": "볼 밸브 50A"}],
        },
        "judgments": [
            {
                "criterionKey": "CAPABILITY",
                "round": "CODE",
                "isRequired": False,
                "verdict": "UNKNOWN",
                "judgedBy": "CODE",
                "reason": "아직 확인하지 않음",
                "unknownReason": "NOT_TRIED",
                "appliesTo": None,
                "evidenceIds": [],
            },
            {
                "criterionKey": "SPEC_1",
                "round": "CODE",
                "judgedBy": "CODE",
                "reason": "요청에 맞음: 압력 2 MPa",
                "evidenceIds": ["110"],
            }
            | spec
            | scope,
            {
                "criterionKey": "SPEC_2",
                "round": "FIRST",
                "judgedBy": "LLM",
                "reason": "요청에 맞음: 재질 2 MPa",
                "evidenceIds": ["111"],
            }
            | spec
            | scope,
        ],
    }


def test_listing_of_a_common_product_is_saved_under_the_product(backend):
    run = backend({1: vendor(ball(11, 압력=True), products={11: 7})})
    assert run.run() == {1: 1}
    assert run.sent[1]["judgments"][1]["appliesTo"] == {"productModelRef": "product:7"}


def test_each_judgment_keeps_its_own_criterion_past_nine_specs(backend):
    """SPEC_10 comes second, and it is the only one that is not met."""
    specs = [PRESSURE] * 9 + [MATERIAL]
    run = backend({1: vendor(ball(11, 압력=True, 재질=False))}, specs)
    assert run.run() == {1: "REQUIRED_UNMET"}
    unmet = [j["criterionKey"] for j in run.sent[1]["judgments"] if j["verdict"] == "UNMET"]
    assert unmet == ["SPEC_10"]


def test_request_without_specs_recommends_by_what_the_vendor_supplies(backend):
    run = backend({1: vendor(ball(11))}, ())
    assert run.run() == {1: 1}
    assert run.sent[1]["reasonEvidenceIds"] == ["119"]
    assert "확인할 규격 없음" in run.sent[1]["reason"]
    assert run.calls["T-25"] == 0


def test_evidence_missing_from_the_mirror_is_no_evidence(backend):
    run = backend({1: vendor(ball(11, 압력=True), mirror=False), 2: vendor(ball(21, 압력=True))})
    assert run.run() == {1: "REQUIRED_UNKNOWN", 2: 1}
    judged = run.sent[1]["judgments"][1]
    assert (judged["unknownReason"], judged["evidenceIds"]) == ("NO_RESULT", [])
    assert (run.sent[1]["specMatch"], run.sent[1]["itemMatch"]["matchedSpecCount"]) == (
        "PARTIAL",
        0,
    )


def test_stopped_graph_leaves_the_vendor_pending(backend):
    run = backend({1: vendor(ball(11, 압력=True))})
    run.held = True
    assert run.run() == {1: "REQUIRED_UNKNOWN"}
    assert run.sent[1]["specMatch"] == "PENDING"
    assert run.sent[1]["judgments"][1]["unknownReason"] == "GRAPH_UNAVAILABLE"


@pytest.mark.parametrize(
    ("trading", "saved"),
    [
        (["LOOKUP_FAILED", "TRADABLE"], 1),
        (["SLOW", "UNREGISTERED"], 1),
        (["SLOW", "RESTRICTED"], "ERP_RESTRICTED"),
        (["SLOW"], "ERP_LOOKUP_FAILED"),
    ],
)
def test_erp_that_does_not_answer_is_asked_once_more(backend, trading, saved):
    other = vendor(ball(21, 압력=True))
    run = backend({1: vendor(ball(11, 압력=True), trading=trading), 2: other})
    assert run.run() == {1: saved, 2: 2 if saved == 1 else 1}
    assert run.calls["T-08"] == 3


def test_rank_puts_certain_spec_names_first_then_the_search_order(backend):
    unsure, sure = {"정격 압력": True}, {"압력": True}
    vendors = {v: vendor(ball(v * 10 + 1, **(unsure if v < 3 else sure))) for v in range(1, 8)}
    assert backend(vendors).run() == {3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 1: 6, 2: 7}


def test_run_again_replaces_the_ranks_an_interrupted_run_left(backend):
    """Vendors 1 to 5 were on top. Now 1 is out, and 6 to 8 come before the rest."""
    unsure, sure = {"정격 압력": True}, {"압력": True}
    vendors = {v: vendor(ball(v * 10 + 1, **(unsure if v < 6 else sure))) for v in range(1, 9)}
    vendors[1]["trading"] = ["RESTRICTED"]
    for order in (vendors, dict(reversed(vendors.items()))):
        run = backend(order)
        run.saved = {v: v for v in range(1, 6)}
        saved = run.run()
        assert saved.pop(1) == "ERP_RESTRICTED"
        assert {v for v, rank in saved.items() if rank <= 3} == {6, 7, 8}
        assert sorted(saved.values()) == list(range(1, 8))


def test_vendor_with_several_listings_is_saved_by_the_one_that_fits(backend):
    names = {11: ("볼 밸브 50A", {"압력": False}), 12: ("볼 밸브 80A", {"압력": True})}
    run = backend({1: vendor(names, products={12: 7})})
    assert run.run() == {1: 1}
    saved = run.sent[1]
    assert saved["reason"].startswith("볼 밸브 80A: ")
    assert saved["itemMatch"]["matches"] == [{"itemId": 12, "rawName": "볼 밸브 80A"}]
    judged = saved["judgments"][1]
    assert judged["appliesTo"] == {"productModelRef": "product:7"}
    assert judged["evidenceIds"] == saved["reasonEvidenceIds"] == ["120"]


def test_no_listing_of_the_item_saves_every_vendor_as_not_handling_it(backend):
    run = backend({1: vendor({11: ("게이트 밸브", {})}), 2: vendor({21: ("글로브 밸브", {})})})
    assert run.run() == dict.fromkeys((1, 2), "ITEM_NOT_HANDLED")
    assert not run.calls["T-08"] + run.calls["T-25"] + run.calls["T-09"]


@pytest.mark.parametrize("fail", ["T-08", "T-25", "T-09"])
def test_failed_lookup_saves_no_vendor(backend, fail):
    run = backend({1: vendor(ball(11, 압력=True)), 2: vendor({21: ("게이트 밸브", {})})})
    run.fail = fail
    with pytest.raises(ToolError):
        run.run()
    assert run.saved == {}


def test_refused_save_fails_the_recommendation(backend):
    run = backend({1: vendor(ball(11, 압력=True))})
    run.fail = "T-13"
    with pytest.raises(ToolError):
        run.run()


def test_model_that_fails_while_linking_saves_no_vendor(backend):
    run = backend({1: vendor(ball(11, **{"정격 압력": True}))})
    reply = run.reply

    def broken(messages):
        if "candidates" in json.loads(messages[1].text):
            raise RuntimeError("볼 밸브")
        return reply(messages)

    run.steps = Steps.build(FixedChatModel(reply=broken), run.steps.linker.embed)
    with pytest.raises(RecommendationFailed, match="^MODEL_ERROR$"):
        run.run()
    assert run.saved == {}
