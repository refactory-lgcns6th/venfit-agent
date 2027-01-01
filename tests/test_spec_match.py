"""Judging vendors by their listings. The model and T-25 are fixed, and the data is made up."""

import asyncio
import json
from uuid import uuid4

import httpx
import pytest
from langchain_core.messages import AIMessage

from venfit_agent.clients.backend import ToolClient
from venfit_agent.harness import RunContext
from venfit_agent.tools import item_search, spec_compare
from venfit_agent.tools.item_search import SearchFailed
from venfit_agent.tools.rfq_mail import Spec
from venfit_agent.tools.spec_link import SpecLinker
from venfit_agent.tools.spec_match import GRAPH_CALLS, ValueJudge, match_vendors

from .fakes.chat import FixedChatModel

SCOPE = RunContext(
    task_run_id=str(uuid4()),
    trace_id="ab" * 16,
    agent_id="recommendation",
    stage="RECOMMEND",
    purchase_request_id=str(uuid4()),
    purchase_request_line_id=str(uuid4()),
)
PRESSURE = Spec(specName="압력", unit="MPa", minValue=1)
MATERIAL = Spec(specName="재질", categorical="SUS304")


class Match:
    """Runs match_vendors.

    listings maps a listing to {spec name: values}. A value is its text, or (text, what code says).
    links maps a catalog name, or (requested name, catalog name), to the model's link.
    answers maps a value text to the model's verdict.
    """

    def __init__(self, tmp_path, listings, links=None, answers=None, model=FixedChatModel):
        self.listings, self.links, self.answers = listings, links or {}, answers or {}
        self.asked, self.calls = [], []
        self.held = lambda body: False
        token = tmp_path / "token"
        token.write_text("t")
        transport = httpx.MockTransport(self.graph)
        self.tools = ToolClient("http://tools/tools/v1", token, transport)
        chat = model(reply=self.reply)
        self.linker, self.judge = SpecLinker(chat, None), ValueJudge(chat)

    async def graph(self, request):
        body = json.loads(request.content)
        self.calls.append((dict(request.headers), body))
        if self.held(body):
            return httpx.Response(200, json={"data": {"verification": "PENDING", "rows": []}})
        given = body["parameters"]
        rows = []
        for listing in given["listingItemIds"]:
            specs = self.listings.get(listing, {})
            if body["query"] == spec_compare.READ_SPECS:
                if specs:
                    found = [self.written(name, values) for name, values in specs.items()]
                    rows.append({"listingItemId": listing, "specs": found})
            elif given["specName"] in specs:
                values = self.compared(listing, given["specName"])
                rows.append({"listingItemId": listing, "values": values})
        return httpx.Response(200, json={"data": {"verification": "DONE", "rows": rows}})

    @staticmethod
    def written(name, values):
        raw = [value if isinstance(value, str) else value[0] for value in values]
        return {"specName": name, "specType": "수치", "definition": None, "rawValues": raw}

    def compared(self, listing, name):
        found = []
        for n, value in enumerate(self.listings[listing][name]):
            text, met = (value, None) if isinstance(value, str) else value
            # Every value has its own evidence: listing 12, spec 3 of it, value 1 is 1231.
            number = listing * 100 + list(self.listings[listing]).index(name) * 10 + n
            found.append(
                dict(
                    productSpecId=number + 5000,
                    evidenceId=number,
                    rawValue=text,
                    status="읽음",
                    met=met,
                )
            )
        return found

    def reply(self, messages):
        asked = json.loads(messages[1].text)
        self.asked.append(asked)
        if "values" in asked:
            verdicts = [
                {"number": v["number"], "answer": self.answers[v["value"]]}
                for v in asked["values"]
                if v["value"] in self.answers
            ]
            return AIMessage(content=json.dumps({"verdicts": verdicts}))
        if "candidates" not in asked:
            return AIMessage(content=json.dumps({"definition": "definition"}))
        verdicts = [
            {"number": c["number"], "answer": self.link(asked["request"], c["spec_name"])}
            for c in asked["candidates"]
        ]
        return AIMessage(content=json.dumps({"verdicts": verdicts}))

    def link(self, request, name):
        by_request = self.links.get((request["spec_name"], name))
        return by_request or self.links.get(name, "DIFFERENT")

    def run(self, chosen, asked=(PRESSURE,)):
        return asyncio.run(
            match_vendors(
                self.linker, self.judge, self.tools, SCOPE, "볼 밸브", list(asked), chosen
            )
        )

    def one(self, *asked):
        """The result of vendor 7, whose only listing is 1."""
        return self.run({7: [1]}, asked or (PRESSURE,))[7]

    def judged(self):
        return [[v["value"] for v in asked["values"]] for asked in self.asked if "values" in asked]


@pytest.fixture
def match(tmp_path):
    return lambda *args, **kwargs: Match(tmp_path, *args, **kwargs)


@pytest.mark.parametrize(
    ("pressure", "material", "outcome"),
    [
        (True, True, "맞음"),
        (True, None, "애매"),
        (None, None, "없음"),
        (True, False, "다름"),
        (None, False, "다름"),
    ],
)
def test_outcome_of_a_listing_with_two_requested_specs(match, pressure, material, outcome):
    found = match({1: {"압력": [("a", pressure)], "재질": [("b", material)]}})
    vendor = found.one(PRESSURE, MATERIAL)
    codes = {True: "MET", False: "UNMET", None: "UNKNOWN"}
    assert (vendor.outcome, vendor.listing_item_id) == (outcome, 1)
    assert [r.verdict for r in vendor.results] == [codes[pressure], codes[material]]


def test_each_judgment_carries_who_judged_why_and_the_evidence(match):
    listing = {
        "압력": [("2  MPa", True)],
        "재질": ["스테인리스"],
        "두께": ["문의"],
        "길이": [("1 m", True), ("2 m", False), "3 m"],
    }
    run = match({1: listing}, answers={"스테인리스": "UNMET", "문의": "UNKNOWN"})
    names = ("압력", "재질", "두께", "길이", "무게")
    vendor = run.one(*(Spec(specName=name, value="1") for name in names))
    assert [
        (r.verdict, r.judged_by, r.unknown_reason, r.evidence_ids, r.reason) for r in vendor.results
    ] == [
        ("MET", "CODE", None, (100,), "요청에 맞음: 압력 2 MPa"),
        ("UNMET", "LLM", None, (110,), "요청과 다름: 재질 스테인리스"),
        ("UNKNOWN", "LLM", "AMBIGUOUS", (120,), "적힌 값으로 정할 수 없음: 두께 문의"),
        (
            "UNKNOWN",
            "CODE",
            "CONFLICT",
            (130, 131),
            "상품에 적힌 값끼리 판정이 다름: 길이 1 m, 길이 2 m",
        ),
        ("UNKNOWN", "CODE", "NO_RESULT", (), "상품에서 이 규격을 찾지 못함"),
    ]
    assert all(r.sure for r in vendor.results)


@pytest.mark.parametrize("met", [True, False])
def test_model_cannot_undo_what_code_settled(match, met):
    # The unknown value next to a settled one is not asked about, in the same or another spec.
    listings = {1: {"압력": [("a", met), "b"], "정격 압력": ["c"], "사용 압력": [("d", not met)]}}
    links = {"정격 압력": "SAME", "사용 압력": "UNSURE"}
    other = "UNMET" if met else "MET"
    run = match(listings, links, answers=dict.fromkeys("abcd", other))
    result = run.one().results[0]
    assert (result.verdict, result.judged_by) == ("MET" if met else "UNMET", "CODE")
    assert (result.evidence_ids, result.sure) == ((100,), True)
    assert run.judged() == []


def test_unsure_links_count_only_while_nothing_is_settled(match):
    links = {"정격 압력": "UNSURE", "크기": "DIFFERENT"}
    listing = {"압력": ["a"], "정격 압력": [("b", True)], "크기": [("c", False)]}
    result = match({1: listing}, links, {"a": "UNKNOWN"}).one().results[0]
    assert (result.verdict, result.judged_by, result.sure) == ("MET", "CODE", False)
    assert result.reason == "요청에 맞음: 정격 압력 b (규격 이름이 확실하지 않음)"
    assert result.evidence_ids == (110,)
    # The model settles the sure spec, so the unsure one no longer counts.
    result = match({1: listing}, links, {"a": "UNMET"}).one().results[0]
    assert (result.verdict, result.judged_by, result.sure) == ("UNMET", "LLM", True)
    # Two answers for the sure spec are a conflict the unsure one cannot settle.
    split = listing | {"압력": ["a", "d"]}
    result = match({1: split}, links, {"a": "MET", "d": "UNMET"}).one().results[0]
    assert (result.unknown_reason, result.judged_by) == ("CONFLICT", "LLM")


def test_unsure_values_the_model_cannot_judge_keep_the_doubt(match):
    result = match({1: {"정격 압력": ["a"]}}, {"정격 압력": "UNSURE"}).one().results[0]
    assert (result.unknown_reason, result.sure) == ("AMBIGUOUS", False)
    assert result.reason == "적힌 값으로 정할 수 없음: 정격 압력 a (규격 이름이 확실하지 않음)"


def test_specs_of_two_listings_are_never_joined(match):
    listings = {
        1: {"압력": [("a", True)], "재질": [("b", False)]},
        2: {"압력": [("a", False)], "재질": [("b", True)]},
        3: {"압력": [("a", True)]},
    }
    asked = (PRESSURE, MATERIAL)
    assert match(listings).run({7: [1, 2]}, asked)[7].outcome == "다름"
    found = match(listings).run({7: [1, 2, 3], 8: [2]}, asked)
    assert {v: (m.outcome, m.listing_item_id) for v, m in found.items()} == {
        7: ("애매", 3),
        8: ("다름", 2),
    }


def test_best_listing_of_a_vendor(match):
    thick = Spec(specName="두께", value="1")
    yes, no = [("a", True)], [("a", False)]
    listings = {
        1: {"재질": no, "압력": yes, "두께": yes},
        2: {"크기": yes},
        3: {"압력": yes},
        4: {"압력": yes, "두께": yes},
        5: {"압력": yes, "두께": yes, "재질": yes},
        6: {"정격 압력": yes, "두께": yes, "재질": yes},
        8: {"정격 압력": yes, "두께": yes},
        9: {"압력": yes, "두께": yes, "재질": yes},
    }

    def best(*ids):
        run = match(listings, {("압력", "정격 압력"): "UNSURE"})
        return run.run({7: list(ids)}, (PRESSURE, MATERIAL, thick))[7].listing_item_id

    assert best(1, 2) == 2  # Nothing known is better than a value that differs.
    assert best(2, 3) == 3
    assert best(3, 4) == 4  # More specs met.
    assert best(3, 8) == 8  # Even when one of the names is unsure.
    assert best(4, 6) == 6
    assert best(6, 9) == 9  # A sure name is better than an unsure one.
    assert best(9, 5) == 5


@pytest.mark.parametrize("step", ["read", "compare"])
def test_unanswered_query_holds_back_only_its_own_listings(match, step):
    """150 listings make two batches. The graph does not answer for the first one."""
    run = match({n: {"압력": ["a"]} for n in range(1, 151)}, answers={"a": "MET"})

    def held(body):
        reading = body["query"] == spec_compare.READ_SPECS
        return reading == (step == "read") and 1 in body["parameters"]["listingItemIds"]

    run.held = held
    found = run.run({7: [1], 8: [150], 9: [1, 150], 10: [*range(2, 150)]})
    assert found[7].outcome == "보류"
    assert found[7].results[0].unknown_reason == "GRAPH_UNAVAILABLE"
    assert (found[8].outcome, found[9].outcome, found[10].outcome) == ("맞음", "맞음", "맞음")
    assert found[10].listing_item_id == 101


def test_spec_partly_on_hold_is_not_sent_to_the_model(match):
    run = match({1: {"압력": ["a"], "정격 압력": ["b"]}}, {"정격 압력": "SAME"}, {"a": "MET"})
    run.held = lambda body: body["parameters"].get("specName") == "정격 압력"
    assert run.one().outcome == "보류"
    assert run.judged() == []


def test_listing_on_hold_ranks_between_met_and_partly_met(match):
    yes, no = [("a", True)], [("a", False)]
    listings = {
        1: {"압력": yes, "두께": yes},
        2: {"압력": yes},
        3: {"압력": no, "두께": yes},
        4: {"압력": yes, "재질": yes},
    }
    asked = (PRESSURE, MATERIAL)

    def best(*ids):
        run = match(listings, {("재질", "두께"): "SAME"})
        # 두께 is linked to the material only, and the graph never answers for it.
        run.held = lambda body: body["parameters"].get("specName") == "두께"
        return run.run({7: list(ids)}, asked)[7]

    assert (best(1, 2).outcome, best(1, 2).listing_item_id) == ("보류", 1)
    assert best(1, 4).listing_item_id == 4
    # A value that differs already settles the listing.
    assert best(3).outcome == "다름"


def test_model_sees_only_the_request_and_the_values_code_left_open(match):
    listings = {
        1: {"압력": ["b", "a  a"]},
        2: {"압력": ["a a"]},
        3: {"압력": [("c", True)]},
    }
    run = match(listings, answers={"b": "MET"})
    found = run.run({701: [1], 702: [2], 703: [3]})
    assert [asked for asked in run.asked if "values" in asked] == [
        {
            "request": {"spec_name": "압력", "value": "1 MPa 이상"},
            "spec_name": "압력",
            "values": [{"number": 1, "value": "b"}, {"number": 2, "value": "a a"}],
        }
    ]
    assert [found[v].outcome for v in (701, 702, 703)] == ["맞음", "없음", "맞음"]


def test_model_sees_the_spec_name_of_the_listing(match):
    # Only that name may hold the unit of the value.
    run = match({1: {"정격 압력(MPa)": ["4"]}}, {"정격 압력(MPa)": "SAME"}, {"4": "MET"})
    assert run.one().outcome == "맞음"
    question = next(asked for asked in run.asked if "values" in asked)
    assert question["request"]["spec_name"] == "압력"
    assert question["spec_name"] == "정격 압력(MPa)"


def test_unsure_values_are_not_asked_once_code_settled_the_sure_ones(match):
    run = match({1: {"압력": [("a", True)], "정격 압력": ["b"]}}, {"정격 압력": "UNSURE"})
    assert run.one().outcome == "맞음"
    assert run.judged() == []


def test_same_text_is_judged_for_each_requested_spec_apart(match):
    asked = (PRESSURE, Spec(specName="정격 압력", value="9 MPa"))
    run = match({1: {"압력": ["a"], "정격 압력": ["a"]}})
    replies = {"1 MPa 이상": "MET", "9 MPa": "UNMET"}

    def reply(messages):
        question = json.loads(messages[1].text)
        if "values" not in question:
            return Match.reply(run, messages)
        verdict = {"number": 1, "answer": replies[question["request"]["value"]]}
        return AIMessage(content=json.dumps({"verdicts": [verdict]}))

    chat = FixedChatModel(reply=reply)
    run.linker, run.judge = SpecLinker(chat, None), ValueJudge(chat)
    assert [r.verdict for r in run.one(*asked).results] == ["MET", "UNMET"]


def test_values_are_asked_sixty_at_a_time(match):
    values = [f"v{n}" for n in range(130)]
    run = match({1: {"압력": values}}, answers={"v129": "MET"})
    assert run.one().outcome == "맞음"
    assert sorted(map(len, run.judged())) == [10, 60, 60]


@pytest.mark.parametrize("answers", [["maybe"], [], ["MET", "UNMET"]])
def test_unclear_answer_leaves_the_value_unknown(match, answers):
    run = match({1: {"압력": ["a"]}})

    def reply(messages):
        if "values" not in json.loads(messages[1].text):
            return run.reply(messages)
        verdicts = [{"number": 1, "answer": answer} for answer in answers]
        return AIMessage(content=json.dumps({"verdicts": verdicts}))

    run.judge = ValueJudge(FixedChatModel(reply=reply))
    assert run.one().results[0].unknown_reason == "AMBIGUOUS"


def test_failed_model_is_not_an_unknown_value(match, monkeypatch):
    class Slow(FixedChatModel):
        async def _agenerate(self, *args, **kwargs):
            await asyncio.sleep(5)

    monkeypatch.setattr(item_search, "TIMEOUT", 0.05)
    run = match({1: {"압력": ["a"]}})
    run.judge = ValueJudge(Slow(reply=run.reply))
    with pytest.raises(SearchFailed, match="TIME_LIMIT"):
        run.one()


def test_request_without_specs_needs_no_graph_and_no_model(match):
    run = match({1: {"압력": ["a"]}})
    vendor = run.run({7: [3, 1]}, asked=())[7]
    assert (vendor.outcome, vendor.listing_item_id, vendor.results) == ("맞음", 1, [])
    assert (run.calls, run.asked) == ([], [])


def test_listings_without_any_spec(match):
    run = match({})
    vendor = run.run({7: [1]})[7]
    assert (vendor.outcome, vendor.results[0].unknown_reason) == ("없음", "NO_RESULT")
    assert run.asked == []
    assert match({}).run({}) == {}


def test_queries_carry_the_run_scope_and_only_listings_with_the_spec(match):
    run = match({1: {"압력": ["a"]}, 2: {"재질": ["b"]}})
    run.run({7: [1, 2]})
    assert [body["parameters"]["listingItemIds"] for _, body in run.calls] == [[1, 2], [1]]
    for headers, _ in run.calls:
        assert headers["x-agent-id"] == "recommendation" and headers["x-stage"] == "RECOMMEND"
        assert headers["x-run-id"] == SCOPE.task_run_id
        assert headers["x-pr-id"] == SCOPE.purchase_request_id
        assert headers["x-pr-line-id"] == SCOPE.purchase_request_line_id


def test_each_requested_spec_is_compared_with_its_own_value(match):
    asked = (PRESSURE, Spec(specName="정격 압력", unit="MPa", minValue=9))
    run = match({1: {"압력": ["a"], "정격 압력": ["b"]}})
    run.one(*asked)
    sent = [body["parameters"] for _, body in run.calls if "specName" in body["parameters"]]
    low = {parameters["specName"]: parameters["low"] for parameters in sent}
    assert low["정격 압력"] == pytest.approx(9 * low["압력"])


def test_graph_is_asked_a_few_queries_at_a_time(match):
    names = [f"압력 {n}" for n in range(9)]
    run = match({1: {name: ["a"] for name in names}}, dict.fromkeys(names, "SAME"))
    answer, busy, most = run.graph, [], []

    async def slow(request):
        busy.append(1)
        most.append(len(busy))
        await asyncio.sleep(0.01)
        busy.pop()
        return await answer(request)

    run.tools = ToolClient(run.tools.url, run.tools.token_file, httpx.MockTransport(slow))
    run.one()
    assert max(most) == GRAPH_CALLS
