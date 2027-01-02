"""Evidence rules and failures of the metadata research. The backend's rules are imitated here."""

import asyncio
import json
import re
import time
from dataclasses import replace
from uuid import uuid4

import httpx
import pytest
from langchain_core.messages import AIMessage

from venfit_agent.clients import backend as client_module
from venfit_agent.clients.backend import ToolClient, ToolError
from venfit_agent.harness import RunContext
from venfit_agent.harness.model import chat_model
from venfit_agent.harness.permissions import PermissionDeniedError, ToolGrant, role_permissions
from venfit_agent.tools import web_evidence
from venfit_agent.tools.web_evidence import Listing, collect, is_whole, researcher, spans

from .fakes.chat import FixedChatModel
from .fakes.converse import call_tool, text
from .test_bedrock import aws, settings  # noqa: F401

SCOPE = RunContext(
    agent_id="recommendation",
    stage="RECOMMEND",
    task_run_id="run-1",
    trace_id="t",
    purchase_request_id="pr-7",
    purchase_request_line_id="line-7",
)
GAON = Listing("101", "(주)가온정밀", "볼 밸브 VV-100", "listing_item:1", ("재질", "압력"))
NARAE = Listing("102", "나래기공", "볼 밸브 NV-20", "listing_item:2", ("재질",))
URL = "https://gaon.example/vv-100"
PAGE = "가온정밀 볼 밸브 VV-100\n재질: SUS304L\n호칭: DN25\n압력: 10 MPa\n문의 환영"
NARAE_URL = "https://narae.example/nv-20"
MATERIAL = {"specName": "재질", "value": "SUS304L", "url": URL, "snippet": "재질: SUS304L"}
PRESSURE = {"specName": "압력", "value": "10 MPa", "url": URL, "snippet": "압력: 10 MPa"}


def fail(status, code=None):
    return httpx.Response(status, json={"error": {"code": code}} if code else {})


class Backend:
    """Reserves every target. pages maps a URL to its text, or to a response to fail with."""

    def __init__(self, pages=None, search=None, **reservation):
        self.pages = {URL: PAGE} if pages is None else pages
        self.search, self.reservation = search, reservation
        self.homepage, self.trust = None, "UNTRUSTED"
        self.requests, self.saved, self.save_error = [], {}, {}

    def sent(self, path):
        return [body for p, _, body in self.requests if p == path]

    def __call__(self, request):
        path = request.url.path.removeprefix("/tools/v1")
        body = json.loads(request.content) if request.content else None
        headers = request.headers
        self.requests.append((path, headers, body))
        assert (headers["X-Pr-Id"], headers["X-Pr-Line-Id"]) == ("pr-7", "line-7")
        role = "metadata" if path.startswith("/web") or "observ" in path else "recommendation"
        assert headers["X-Agent-Id"] == role
        answer = self.answer(path, headers, body)
        return answer if isinstance(answer, httpx.Response) else httpx.Response(200, json=answer)

    def answer(self, path, headers, body):
        if path == "/metadata/collect":
            assert headers["Idempotency-Key"]
            rows = {"targets": body["targets"], "waitingTargets": [], "callNo": 2}
            run = {"evalRunId": "11111111-1111-4111-8111-111111111111", "callsRemaining": 1}
            return {"data": run | rows | self.reservation}
        if path.endswith("/meta"):
            fact = {"metaCode": "official_homepage", "value": self.homepage}
            return {"data": {"values": [fact] if self.homepage else []}}
        if path == "/web/search":
            if self.search is not None:
                return self.search
            hits = [{"url": u, "title": "제목", "snippet": "요약"} for u in self.pages]
            return {"data": {"results": hits}}
        if path == "/web/fetch":
            page = self.pages.get(body["url"], fail(404, "NOT_FOUND"))
            if isinstance(page, httpx.Response):
                return page
            wrapped = f"안내\n[외부 자료 시작 x1]\n{page}\n[외부 자료 끝 x1]"
            data = {"storageRef": "web-" + body["url"], "text": wrapped, "fetchedAt": "-"}
            return {"data": data | {"trustLevel": self.trust}}
        vendor = re.fullmatch(r"/vendors/(\d+)/observations", path)[1]
        if vendor in self.save_error:
            return self.save_error[vendor]
        assert vendor not in self.saved, "한 대상은 한 번만 저장한다"
        self.saved[vendor] = body
        return {"data": {"vendorMetaId": "m", "evidenceId": "e" if "value" in body else None}}


def use(name, **args):
    return {"name": name, "args": args, "id": uuid4().hex}


def answer(*claims, ambiguous=False):
    return {"specs": claims, "items": [], "ambiguous": ambiguous}


def plan(*steps):
    """A model that takes the steps in order, then repeats the last one."""

    def reply(messages):
        taken = sum(isinstance(m, AIMessage) for m in messages)
        step = steps[min(taken, len(steps) - 1)]
        if isinstance(step, dict) and "specs" not in step:
            return AIMessage("", tool_calls=[step | {"id": uuid4().hex}])
        return AIMessage(json.dumps(step, ensure_ascii=False))

    return reply


def by_url(*claims, url=URL):
    return plan(use("T-11", query="가온정밀 VV-100"), use("T-12", url=url), answer(*claims))


@pytest.fixture
def run(tmp_path):
    (tmp_path / "token").write_text("t")

    def start(backend, reply, *listings, lookup=role_permissions, model=None):
        client = ToolClient("http://b/tools/v1", tmp_path / "token", httpx.MockTransport(backend))
        harness = researcher(model or FixedChatModel(reply=reply), client, lookup)
        return asyncio.run(collect(harness, client, SCOPE, listings or [GAON]))

    return start


def test_reserves_reads_and_saves_what_the_page_says(run):
    backend = Backend()
    found = run(backend, by_url(MATERIAL, PRESSURE))
    [result] = found.results
    assert (found.call_no, found.calls_remaining, result.saved) == (2, 1, True)
    assert result.evidence_id == "e"
    [reserved] = backend.sent("/metadata/collect")
    assert reserved == {
        "purchaseRequestLineId": "line-7",
        "targets": [
            {"vendorId": "101", "metaCodes": ["product_spec"], "productModelRef": "listing_item:1"}
        ],
        "triggerKind": "AUTO",
    }
    assert backend.saved["101"] == {
        "evalRunId": "11111111-1111-4111-8111-111111111111",
        "callNo": 2,
        "metaCode": "product_spec",
        "metaVersion": 3,
        "productModelRef": "listing_item:1",
        "result": "FOUND",
        "value": [{"name": "재질", "value": "SUS304L"}, {"name": "압력", "value": "10 MPa"}],
        "sourceUrl": URL,
        "storageRef": "web-" + URL,
        # Whole lines from the first proof to the last, as the page spells them.
        "snippet": "재질: SUS304L\n호칭: DN25\n압력: 10 MPa",
    }
    names = [call.name for call in found.calls]
    assert names == ["T-10", "T-09", "model", "T-11", "model", "T-12", "model", "T-30"]


def test_model_gets_no_company_data(run):
    asked = []

    def reply(messages):
        asked.append(messages[1].text)
        return AIMessage(json.dumps(answer()))

    run(Backend(), reply)
    assert json.loads(asked[0]) == {
        "업체": "(주)가온정밀",
        "상품": "볼 밸브 VV-100",
        "찾을 규격": ["재질", "압력"],
    }


def test_nothing_starts_without_a_call_number(run):
    def never(_):
        pytest.fail("조사를 시작함")

    backend = Backend(callNo=None, targets=[], waitingTargets=[])
    backend.reservation["waitingTargets"] = [
        {"vendorId": "101", "metaCodes": ["product_spec"], "productModelRef": "listing_item:1"}
    ]
    found = run(backend, never)
    assert (found.call_no, found.results, found.waiting) == (None, [], [GAON])
    assert [path for path, *_ in backend.requests] == ["/metadata/collect"]


def test_targets_without_a_call_number_are_not_researched(run):
    backend = Backend(callNo=None)
    assert not run(backend, by_url(MATERIAL)).results
    assert not backend.sent("/web/search") and not backend.saved


def test_only_reserved_listings_are_researched(run):
    target = {
        "vendorId": "102",
        "metaCodes": ["product_spec"],
        "productModelRef": "listing_item:2",
    }
    found = run(Backend(targets=[target]), plan(answer()), GAON, NARAE)
    assert [result.listing for result in found.results] == [NARAE]
    with pytest.raises(ValueError, match="요청하지 않은 대상"):
        run(Backend(targets=[target]), plan(answer()), GAON)


def test_reserved_vendor_id_may_be_a_number(run):
    backend = Backend(
        targets=[
            {"vendorId": 101, "metaCodes": ["product_spec"], "productModelRef": "listing_item:1"}
        ]
    )
    assert run(backend, by_url(MATERIAL)).results[0].saved
    assert backend.saved["101"]["result"] == "FOUND"


def test_used_up_reservations_are_a_reason_and_other_refusals_an_error(run, monkeypatch):
    backend = Backend()
    backend.answer = lambda *_: fail(429, "METADATA_LIMIT_REACHED")
    found = run(backend, plan(answer()))
    assert (found.call_no, found.results[0].reason) == (None, "LIMIT_REACHED")
    assert not found.results[0].saved and len(backend.requests) == 1

    backend = Backend()
    backend.answer = lambda *_: fail(409, "IDEMPOTENCY_CONFLICT")
    with pytest.raises(ToolError):
        run(backend, plan(answer()))
    assert len(backend.requests) == 1


def test_lost_reservation_answer_is_asked_again_with_the_same_key(run, monkeypatch):
    monkeypatch.setattr(client_module, "FINISH_RETRY_DELAYS", (0,))
    backend, real = Backend(), Backend.answer

    def answer_late(path, headers, body):
        if path == "/metadata/collect" and len(backend.sent(path)) == 1:
            return fail(503)
        return real(backend, path, headers, body)

    backend.answer = answer_late
    assert run(backend, by_url(MATERIAL)).results[0].saved
    keys = [h["Idempotency-Key"] for p, h, _ in backend.requests if p == "/metadata/collect"]
    assert len(keys) == 2 and keys[0] == keys[1]


@pytest.mark.parametrize(
    "claim",
    [
        MATERIAL | {"snippet": "재질: SUS316L", "value": "SUS316L"},
        MATERIAL | {"value": "SUS304"},
        PRESSURE | {"value": "10"},
        PRESSURE | {"value": "0 MPa"},
        PRESSURE | {"value": "DN25"},
        MATERIAL | {"specName": "두께"},
        MATERIAL | {"url": "https://gaon.example/other"},
        MATERIAL | {"snippet": "", "value": ""},
        # The lines around the page are the backend's, not the vendor's.
        MATERIAL | {"snippet": "[외부 자료 시작 x1]", "value": "x1"},
    ],
)
def test_claims_the_page_does_not_prove_are_never_saved(run, claim):
    backend, asked = Backend(), []
    steps = by_url(claim)

    def reply(messages):
        asked.append(json.loads(messages[1].text))
        return steps(messages)

    assert run(backend, reply).results[0].reason == "NO_RESULT"
    assert backend.saved["101"]["unresolvedReason"] == "NO_RESULT"
    assert "value" not in backend.saved["101"]
    # Told what was wrong once, and the page is not fetched again for the second look.
    questions = {json.dumps(q, ensure_ascii=False) for q in asked}
    assert len(questions) == 2 and "다시 찾는 이유" in asked[-1]
    assert len(backend.sent("/web/fetch")) == 1


def test_second_look_can_correct_a_claim(run):
    def reply(messages):
        again = "다시 찾는 이유" in messages[1].text
        return by_url(MATERIAL if again else MATERIAL | {"value": "SUS304"})(messages)

    assert run(Backend(), reply).results[0].evidence.values == {"재질": "SUS304L"}


def test_page_must_be_the_vendors(run):
    page = PAGE.replace("가온정밀", "다른상사")
    assert run(Backend({URL: page}), by_url(MATERIAL)).results[0].reason == "NO_RESULT"
    backend = Backend({URL: page})
    backend.homepage = "https://gaon.example/"
    assert run(backend, by_url(MATERIAL)).results[0].evidence
    # The homepage of one host says nothing about another.
    backend = Backend({URL: page})
    backend.homepage = "https://elsewhere.example/"
    assert run(backend, by_url(MATERIAL)).results[0].reason == "NO_RESULT"
    # A homepage on a shared host covers only its own part of it.
    backend = Backend({URL: page})
    backend.homepage = "https://gaon.example/vv"
    assert run(backend, by_url(MATERIAL)).results[0].reason == "NO_RESULT"


def test_homepage_is_readable_without_a_search_and_other_addresses_are_not(run):
    backend = Backend()
    backend.homepage = URL
    assert run(backend, plan(use("T-12", url=URL), answer(MATERIAL))).results[0].evidence
    assert not backend.sent("/web/search")

    backend = Backend()
    steps = plan(use("T-12", url="https://elsewhere.example/"), answer(MATERIAL))
    assert run(backend, steps).results[0].evidence is None
    assert not backend.sent("/web/fetch")


def test_suspicious_page_is_no_evidence_and_stays_from_the_model(run):
    seen = []
    steps = by_url(MATERIAL)

    def reply(messages):
        seen.extend(m.text for m in messages)
        return steps(messages)

    backend = Backend()
    backend.trust = "SUSPICIOUS"
    assert run(backend, reply).results[0].evidence is None
    assert not any("SUS304L" in text for text in seen)


def test_different_values_are_a_conflict(run):
    other = "https://shop.example/vv-100"
    pages = {URL: PAGE, other: "가온정밀 VV-100\n재질: SUS316\n"}
    claim = MATERIAL | {"url": other, "snippet": "재질: SUS316", "value": "SUS316"}

    def both(*claims):
        reads = [use("T-12", url=url) for url in pages]
        return plan(use("T-11", query="가온정밀"), *reads, answer(*claims))

    assert run(Backend(pages), both(MATERIAL, claim)).results[0].reason == "CONFLICT"
    # The same value in other signs is no conflict.
    ranges = {URL: "가온정밀\n재질: 1~2 mm\n", other: "가온정밀\n재질: 1 ∼ 2 mm\n"}
    told = [
        {"specName": "재질", "value": t[9:-1], "url": u, "snippet": t[5:]}
        for u, t in ranges.items()
    ]
    assert run(Backend(ranges), both(*told)).results[0].evidence
    # A spec without a conflict is still saved.
    kept = run(Backend(pages), both(MATERIAL, claim, PRESSURE)).results[0]
    assert kept.evidence.values == {"압력": "10 MPa"}


def test_one_source_with_the_most_specs_is_saved(run):
    other = "https://shop.example/vv-100"
    pages = {other: "가온정밀 VV-100\n재질: SUS304L\n", URL: PAGE}
    first = MATERIAL | {"url": other}
    reads = [use("T-12", url=url) for url in pages]
    steps = plan(use("T-11", query="가온정밀"), *reads, answer(first, MATERIAL, PRESSURE))
    evidence = run(Backend(pages), steps).results[0].evidence
    assert evidence.url == URL and evidence.values.keys() == {"재질", "압력"}


SEARCH = use("T-11", query="가온정밀 VV-100")


@pytest.mark.parametrize(
    ("backend", "steps", "reason", "searches"),
    [
        (Backend({}), [SEARCH, answer()], "NO_RESULT", 1),
        (Backend(search=fail(503, "SEARCH_UNAVAILABLE")), [SEARCH, answer()], "SEARCH_ERROR", 2),
        (
            Backend(search=fail(429, "SEARCH_LIMIT_REACHED")),
            [SEARCH, answer()],
            "LIMIT_REACHED",
            1,
        ),
        (
            Backend({URL: fail(422, "URL_NOT_ALLOWED")}),
            [SEARCH, use("T-12", url=URL), answer()],
            "ACCESS_BLOCKED",
            1,
        ),
        (Backend(), [SEARCH, answer(ambiguous=True)], "AMBIGUOUS", 1),
        (Backend(), [answer()], "NOT_TRIED", 0),
        (Backend(), [SEARCH], "LIMIT_REACHED", 3),
        (Backend(), [use("T-99")], "NOT_TRIED", 0),
    ],
)
def test_reasons_are_told_apart(run, backend, steps, reason, searches):
    backend.requests.clear()
    backend.saved.clear()
    [result] = run(backend, plan(*steps)).results
    assert (result.reason, result.saved, result.evidence) == (reason, True, None)
    assert backend.saved["101"]["unresolvedReason"] == reason
    assert len(backend.sent("/web/search")) == searches


@pytest.mark.parametrize("query", [" ", "가" * (web_evidence.MAX_QUERY + 1)])
def test_query_of_a_wrong_length_is_not_sent(run, query):
    backend = Backend()
    assert run(backend, plan(use("T-11", query=query), answer())).results[0].evidence is None
    assert not backend.sent("/web/search")


def test_search_results_left_out_are_a_limit(run):
    hits = [{"url": f"{URL}/{n}", "title": "제목" * 50, "snippet": "요약"} for n in range(200)]
    steps = plan(use("T-11", query="가온정밀"), answer())
    result = run(Backend(search={"data": {"results": hits}}), steps).results[0]
    assert result.reason == "LIMIT_REACHED"


def test_snippet_with_too_few_letters_is_not_saved(run):
    claim = {"specName": "L", "value": "5", "url": URL, "snippet": "L: 5"}
    listing = replace(GAON, spec_names=("L",))
    result = run(Backend({URL: "가온정밀\nL: 5\n"}), by_url(claim), listing).results[0]
    assert (result.evidence, result.reason) == (None, "NO_RESULT")


def test_listing_found_ambiguous_on_the_second_look_is_not_saved(run):
    """What was proven first may belong to another product of the same name."""
    wrong = PRESSURE | {"value": "1 MPa"}
    first, second = by_url(MATERIAL, wrong), plan(answer(ambiguous=True))

    def reply(messages):
        return (second if "다시 찾는 이유" in messages[1].text else first)(messages)

    result = run(Backend(), reply).results[0]
    assert (result.evidence, result.reason) == (None, "AMBIGUOUS")


def test_lookups_stop_before_the_harness_ends_the_run(run):
    backend = Backend()
    steps = [use("T-11", query=f"검색 {n}") for n in range(10)]
    [result] = run(backend, plan(*steps, use("T-12", url=URL), answer())).results
    assert result.reason == "LIMIT_REACHED"
    assert len(backend.sent("/web/search")) == web_evidence.MAX_LOOKUPS


def together(*calls):
    return AIMessage("", tool_calls=calls)


def test_lookups_asked_together_run_up_to_the_limit(run):
    backend = Backend({f"https://gaon.example/{n}": "가온정밀" for n in range(5)})
    searches = together(*(use("T-11", query=f"검색 {n}") for n in range(4)))
    reads = together(*(use("T-12", url=url) for url in backend.pages))
    steps = iter([searches, reads])
    run(backend, lambda _: next(steps, AIMessage(json.dumps(answer()))))
    # Which of the pages is left out depends on the order they start in.
    assert len(backend.sent("/web/fetch")) == web_evidence.MAX_LOOKUPS - 4


def test_second_look_shares_the_lookup_limit(run):
    """Six lookups, a wrong claim, then searches until the tool says to stop."""
    first = [use("T-11", query=f"검색 {n}") for n in range(5)] + [use("T-12", url=URL)]

    def reply(messages):
        if "다시 찾는 이유" not in messages[1].text:
            return plan(*first, answer(MATERIAL | {"value": "SUS304"}))(messages)
        if "더 찾을 수 없다" in messages[-1].text:
            return AIMessage(json.dumps(answer(MATERIAL)))
        return together(use("T-11", query=f"다시 {len(messages)}"))

    backend = Backend()
    assert run(backend, reply).results[0].evidence
    assert len(backend.sent("/web/search")) + 1 == web_evidence.MAX_LOOKUPS


def test_search_result_without_a_title_is_used(run):
    found = httpx.Response(200, json={"data": {"results": [{"url": URL, "snippet": "요약"}]}})
    assert run(Backend(search=found), by_url(MATERIAL)).results[0].evidence


@pytest.mark.parametrize("at_once", [False, True])
def test_text_given_to_the_model_is_limited(run, at_once):
    urls = [f"https://gaon.example/{n}" for n in range(6)]
    backend, sizes = Backend(dict.fromkeys(urls, "가온정밀 " + "가" * 20_000)), []
    reads = [use("T-12", url=url) for url in urls]
    steps = [SEARCH, *([together(*reads)] if at_once else reads), answer()]

    def reply(messages):
        sizes.append(sum(len(m.text) for m in messages if m.type == "tool"))
        step = steps[min(len(sizes), len(steps)) - 1]
        return step if isinstance(step, AIMessage) else plan(step)([])

    # The value may stand in the part that was left out, so this is not NO_RESULT.
    assert run(backend, reply).results[0].reason == "LIMIT_REACHED"
    assert 5_000 < max(sizes) <= web_evidence.TEXT_CHARS + 200


def test_search_results_leave_room_for_pages(run):
    hits = [{"url": URL + str(n), "snippet": "가" * 1_900} for n in range(4)]
    hits.append({"url": URL, "snippet": "요약"})
    found = httpx.Response(200, json={"data": {"results": hits}})
    steps, seen = by_url(MATERIAL), []

    def reply(messages):
        seen.append(messages[-1].text)
        return steps(messages)

    page = PAGE + "\n" + "설명 " * 5_000
    assert run(Backend({URL: page}, search=found), reply).results[0].evidence
    assert len(seen[-1]) == web_evidence.PAGE_CHARS


def test_too_many_search_results_are_dropped_from_the_end(run):
    hits = [{"url": URL, "title": "1", "snippet": "요약"}]
    hits += [{"url": URL + str(n), "title": "2", "snippet": "가" * 300} for n in range(40)]
    backend = Backend(search=httpx.Response(200, json={"data": {"results": hits}}))
    assert run(backend, by_url(MATERIAL)).results[0].evidence
    backend = Backend(search=backend.search)
    assert run(backend, by_url(MATERIAL, url=URL + "39")).results[0].evidence is None
    assert not backend.sent("/web/fetch")


@pytest.mark.parametrize("limit", ["TIMEOUT", "DEADLINE"])
def test_slow_research_keeps_what_was_proven(run, monkeypatch, limit):
    monkeypatch.setattr(web_evidence, limit, 30)

    class Slow(FixedChatModel):
        async def _agenerate(self, messages, *args, **kwargs):
            if "다시 찾는 이유" in messages[1].text:
                # Past our limit but not past the model's own 60 seconds, without a real wait.
                loop = asyncio.get_running_loop()
                now = loop.time
                loop.time = lambda: now() + 40
                await asyncio.sleep(15)
            return self._generate(messages)

    wrong = PRESSURE | {"value": "99 MPa"}
    model = Slow(reply=by_url(MATERIAL, wrong))
    assert run(Backend(), None, model=model).results[0].evidence.values == {"재질": "SUS304L"}
    model = Slow(reply=by_url(wrong))
    assert run(Backend(), None, model=model).results[0].reason == "LIMIT_REACHED"


def test_one_failed_listing_does_not_stop_the_others(run, monkeypatch):
    monkeypatch.setattr(client_module, "FINISH_RETRY_DELAYS", (0,))

    def reply(messages):
        if "나래기공" in messages[1].text:
            raise TimeoutError
        return by_url(MATERIAL)(messages)

    backend = Backend()
    first, second = run(backend, reply, NARAE, GAON).results
    assert (first.reason, first.saved) == ("NOT_TRIED", True)
    assert second.evidence and second.saved

    backend = Backend()
    backend.save_error["102"] = fail(503)
    first, second = run(backend, by_url(MATERIAL), NARAE, GAON).results
    assert not first.saved and second.saved
    assert len(backend.sent("/vendors/102/observations")) == 2


def test_lost_permission_stops_the_collection(run):
    async def revoked(scope):
        return ToolGrant(scope=scope, running=False, tools=frozenset())

    backend = Backend()
    with pytest.raises(PermissionDeniedError):
        run(backend, by_url(MATERIAL), lookup=revoked)
    assert not backend.saved
    with pytest.raises(PermissionDeniedError):
        run(backend := Backend(search=fail(403, "FORBIDDEN")), by_url(MATERIAL))
    assert not backend.saved
    with pytest.raises(PermissionDeniedError):
        run(backend := Backend({URL: fail(403, "FORBIDDEN")}), by_url(MATERIAL))
    assert not backend.saved


@pytest.mark.parametrize("status", [401, 429])
def test_refused_page_requests_end_the_research(run, status):
    backend = Backend({URL: fail(status)})
    steps = plan(SEARCH, use("T-12", url=URL), SEARCH, answer())
    assert run(backend, steps).results[0].reason == "NOT_TRIED"
    assert len(backend.sent("/web/search")) == 1


def test_research_goes_on_without_the_homepage(run):
    backend, real = Backend(), Backend.answer
    backend.answer = lambda path, *rest: (
        fail(503) if path.endswith("/meta") else real(backend, path, *rest)
    )
    assert run(backend, by_url(MATERIAL)).results[0].evidence


def test_saved_snippet_is_short_enough(run):
    words = "설명 " * 400
    # A claim cannot quote that much, and a long line is not added around a short quote.
    row = MATERIAL | {"snippet": "재질\tSUS304L"}
    page = f"가온정밀 {words}\t재질\tSUS304L\n"
    quoted = row | {"snippet": f"{words}\t재질\tSUS304L"}
    steps, asked = by_url(quoted), []

    def reply(messages):
        asked.append(messages[1].text)
        return steps(messages)

    assert run(Backend({URL: page}), reply).results[0].evidence is None
    assert "snippet이 1000자를 넘는다" in asked[-1]
    evidence = run(Backend({URL: page}), by_url(row)).results[0].evidence
    assert evidence.snippet == row["snippet"]
    # Specs too far apart are not put into one snippet.
    page = f"가온정밀\n재질: SUS304L\n{words}\n압력: 10 MPa\n"
    evidence = run(Backend({URL: page}), by_url(MATERIAL, PRESSURE)).results[0].evidence
    assert evidence.values == {"재질": "SUS304L"}


@pytest.mark.parametrize("title", ["", "볼 밸브 | ", "\n 볼 밸브 | 가온정밀\n "])
@pytest.mark.parametrize("body", [PAGE, PAGE.replace(":", "")])
def test_page_joined_into_one_line_never_gives_a_wrong_value(run, title, body):
    """A page can have no line breaks of its own, so nothing shows where a value ends."""
    page = title + body.replace("\n", " ")
    rest = page[page.index("SUS304L") :]
    page += " | 이용약관\n"
    for value in ("SUS304L", rest, rest.removesuffix(" 문의 환영"), f"{rest} | 이용약관"):
        claim = MATERIAL | {"value": value, "snippet": page}
        result = run(Backend({URL: page}), by_url(claim)).results[0]
        assert (result.evidence, result.reason) == (None, "NO_RESULT"), value


def test_value_with_another_spec_to_find_is_not_taken(run):
    line = "재질: SUS304L, 압력 10 MPa"
    claim = MATERIAL | {"value": line.removeprefix("재질: "), "snippet": line}
    result = run(Backend({URL: f"가온정밀\n{line}\n"}), by_url(claim)).results[0]
    assert (result.evidence, result.reason) == (None, "NO_RESULT")


@pytest.mark.parametrize(
    ("names", "line"),
    [
        (("D(mm)",), "D(mm): 20"),
        (("압력（MPa）",), "압력 (MPa) : 10"),
        (("재질(본체)",), "재질(본체)\tSUS304L"),
        (("압력",), "압력(MPa): 10"),
        # Short names in Latin letters are also part of values.
        (("재질", "L"), "재질: SUS304L"),
        (("호칭", "D", "DN"), "호칭: DN25"),
        (("유량", "L"), "유량: 10 L/분"),
    ],
)
def test_names_with_units_and_letters_are_found(run, names, line):
    value = re.split(r": |\t", line)[1]
    listing = replace(GAON, spec_names=names)
    claim = {"specName": names[0], "value": value, "url": URL, "snippet": line}
    result = run(Backend({URL: f"가온정밀\n{line}\n"}), by_url(claim), listing).results[0]
    assert result.evidence and result.evidence.values == {names[0]: value}


FULL_WIDTH = {code: code + 0xFEE0 for code in range(0x21, 0x7F)}


@pytest.mark.parametrize("layout", ["{}: 30", "{} : 30", "{}\t30", "{}\n30"])
@pytest.mark.parametrize("unit", ["", "(mm)", " (mm)"])
@pytest.mark.parametrize(
    "before", ["", "- ", "■", "1. ", "(2) ", "1-2.\u3000 ", "① ", "Ⅱ. ", "가. "]
)
@pytest.mark.parametrize("name", ["재질", "사용 압력", "D", "DN", "Material", "Working Pressure"])
def test_name_is_found_however_the_page_writes_it(name, before, unit, layout):
    for written in {name, name.replace(" ", ""), name.upper(), name.translate(FULL_WIDTH)}:
        page = layout.format(before + written + unit)
        assert taken("30", page, name) and taken("30", page, name.translate(FULL_WIDTH))


@pytest.mark.parametrize("layout", ["{}: 30", "{}\t30", "{}\n30"])
@pytest.mark.parametrize(
    ("other", "name"),
    [
        ("OD", "D"),
        ("PID", "ID"),
        ("2D", "D"),
        ("외경 D", "D"),
        ("Test Pressure", "Pressure"),
        ("코팅 두께", "두께"),
        ("최소 사용 온도", "사용 온도"),
        ("비사용 압력", "사용 압력"),
        ("재질 등급", "재질"),
        # Only a unit in parentheses leaves the name as it is.
        ("재질(옵션)", "재질"),
        ("재질 (Seat)", "재질"),
        ("압력(MPa)(시험)", "압력"),
        ("압력", "압력(MPa)"),
    ],
)
def test_another_name_is_not_the_name(other, name, layout):
    for page in (layout.format(other), layout.format(other.translate(FULL_WIDTH))):
        assert not taken("30", page, name)
        assert not taken("30", page, name.translate(FULL_WIDTH))


@pytest.mark.parametrize(
    ("name", "lines", "found"),
    [
        # W is watts after 전력, but the width when the page also gives L and H.
        ("전력", ["전력(W): 200"], True),
        ("치수", ["치수(L): 300", "치수(W): 200", "치수(H): 100"], False),
        ("치수", ["1. 치수 (W)\t200", "2. 치수 (폭)\t100"], False),
        ("치수", ["치수(H): 200", "치수(h): 100"], False),
        ("치수", ["치수: 200", "치수(W): 100", "치수(H): 50"], True),
        ("두께", ["두께(mm): 200", "코팅 두께(μm): 20", "두께 (mm): 200"], True),
        ("1-재질", ["1-재질: 200"], True),
    ],
)
def test_parts_of_a_spec_are_not_the_spec(run, name, lines, found):
    line = next(line for line in lines if "200" in line)
    claim = {"specName": name, "value": "200", "url": URL, "snippet": line}
    page = "\n".join(["가온정밀", *lines, ""])
    listing = replace(GAON, spec_names=(name,))
    evidence = run(Backend({URL: page}), by_url(claim), listing).results[0].evidence
    assert (evidence and evidence.values) == ({name: "200"} if found else None)


def test_value_far_down_the_page_is_saved_as_written(run):
    page = "가온정밀\n" + "설명\n" * 1_000 + "재질: SUS304L\n호칭: DN25\n"
    evidence = run(Backend({URL: page}), by_url(MATERIAL)).results[0].evidence
    assert (evidence.values, evidence.snippet) == ({"재질": "SUS304L"}, "재질: SUS304L")
    claim = MATERIAL | {"snippet": "호칭: DN25"}
    assert run(Backend({URL: page}), by_url(claim)).results[0].evidence is None


def test_value_of_a_longer_name_is_not_saved(run):
    claim = MATERIAL | {"snippet": "시트 재질: SUS304L"}
    result = run(Backend({URL: f"가온정밀\n{claim['snippet']}\n"}), by_url(claim)).results[0]
    assert (result.evidence, result.reason) == (None, "NO_RESULT")


def test_long_blanks_do_not_stop_the_server():
    blanks = "\u3000" * 3_000
    started = time.perf_counter()
    assert taken("SUS304L", f"가온정밀{blanks}\n{blanks}재질{blanks}: SUS304L{blanks}", "재질")
    assert not taken("SUS304L", f"재질: SUS304L{blanks}끝", "재질")
    assert time.perf_counter() - started < 1


@pytest.mark.parametrize("repeated", ["1\t", "재질\t1\t", "재질: 1 |"])
def test_value_repeated_all_over_the_page_does_not_stop_the_server(run, repeated):
    page = f"가온정밀\n{repeated * (100_000 // len(repeated))}끝\n재질: 1\n"
    claim = MATERIAL | {"value": "1", "snippet": (repeated * 3).strip()}
    started = time.perf_counter()
    run(Backend({URL: page}), by_url(claim))
    assert time.perf_counter() - started < 1


def taken(value, page, name):
    page = page.translate(web_evidence.SAME_SIGN) + "\n"  # The end of a page ends no value.
    return any(is_whole(page, *span, name, False) for span in spans(value, page))


@pytest.mark.parametrize(
    ("page", "value"),
    [
        ("재질: SUS304L", "SUS304L"),
        ("재질 : SUS304L", "SUS304L"),
        ("재질\nSUS304L\n압력", "SUS304L"),
        ("재질\tSUS304L\t비고", "SUS304L"),
        ("재질\t호칭\n재질:\tSUS304L", "SUS304L"),
        ("재질：SUS304L", "SUS304L"),
        ("재질: SUS304L.", "SUS304L"),
        ("전압: 220 V (단상)", "220 V (단상)"),
        ("두께: 10\u00a0 mm", "10 mm"),
        ("압력(MPa): 10", "10"),
        ("압력 (MPa)\t10", "10"),
        ("사용압력: 1.0 MPa", "1.0 MPa"),
        ("압력: <= 10 MPa", "<= 10 MPa"),
        ("온도: -20℃ ~ +80℃", "-20℃ ~ +80℃"),
        ("압력: 0.5∼1.0 MPa", "0.5~1.0 MPa"),
        ("압력: 10 MPa 이하", "10 MPa 이하"),
        ("호칭: 1 1/2 inch", "1 1/2 inch"),
        ("압력: 1,000 kgf/㎠", "1,000 kgf/㎠"),
    ],
)
def test_value_that_fills_its_place_is_taken(page, value):
    for name in ("재질", "전압", "두께", "사용 압력", "압력", "온도", "호칭"):
        if name.replace(" ", "") in page.replace(" ", ""):
            assert taken(value, page, name)
            break
    else:
        pytest.fail("규격 이름이 없는 사례")


@pytest.mark.parametrize(
    ("page", "cuts"),
    [
        ("재질: SUS304L", ("SUS304", "304L")),
        # A row of a table is neither the name nor the value of the line next to it.
        ("재질\n본체\tSUS304L", ("본체",)),
        ("\t재질\nSUS304L", ("SUS304L",)),
        ("재질: SUS304 또는 SUS316", ("SUS304", "SUS316")),
        ("재질: SUS304, 황동", ("SUS304", "황동")),
        ("재질: SUS304 / SUS316", ("SUS304", "SUS316")),
        ("호칭: 1 1/2 inch", ("1", "1/2", "1/2 inch", "2 inch", "/2 inch")),
        ("호칭: DN15 ~ DN50", ("DN15", "DN50", "15")),
        ("압력: 0.5 ~ 1.0 MPa", ("0.5", "0.5 ~", "~ 1.0 MPa", "1.0 MPa", "0.5 ~ 1.0")),
        ("압력: 0.5～1.0 MPa", ("0.5", "1.0 MPa")),
        ("압력: 0.5 ~\n1.0 MPa", ("0.5", "1.0 MPa")),
        ("압력: 0.5\n~ 1.0 MPa", ("0.5", "1.0 MPa")),
        ("압력: 10 MPa 이하", ("10", "10 MPa")),
        ("압력: 10 MPa max", ("10 MPa",)),
        ("압력: 최대 10 MPa", ("10 MPa",)),
        ("압력: (10) MPa", ("10", "10) MPa")),
        ("압력: 10 (MPa)", ("10",)),
        ("압력: 1,000 kgf/㎠", ("1", "000 kgf/㎠", "1,000", "1,000 kgf")),
        ("온도: -20℃ ~ +80℃", ("-20℃", "20℃", "80℃", "+80℃")),
        ("온도 - 5 ℃", ("5 ℃",)),
        ("크기: 10㎛×20㎛", ("10㎛", "20㎛")),
        ("크기: 10인치 x 20인치", ("10인치", "20인치")),
        ("크기: 10, 20, 30 mm", ("10", "20", "30 mm")),
        ("두께: 10 ± 0.5 mm", ("10", "0.5 mm")),
        ("비율: 1 : 2", ("1", "2")),
        ("수명: 10만 회", ("10", "10만")),
        ("유량: 10 L/분", ("10 L",)),
        ("재질: SUS304L 호칭: DN25", ("SUS304L", "SUS304L 호칭: DN25")),
        ("재질: SUS304, SUS316 유량: 10 L", ("SUS304",)),
        ("유량: 10 L/분 강도: 500 N", ("10 L",)),
        ("강도: 500 N/mm² 압력: 1 MPa", ("500 N",)),
        ("압력 <= 10 MPa", ("10 MPa",)),
        ("재질: SUS304 | SUS316", ("SUS304", "SUS316")),
        ("전압: 220 V (단상)", ("220 V",)),
        ("재질: SUS304,\nSUS316", ("SUS304", "SUS304,")),
        # Right or not, nothing shows where these values start or end.
        ("재질 SUS304L 호칭 DN25", ("SUS304L", "SUS304L 호칭 DN25")),
        ("재질 : SUS304L, 압력: 1 MPa", ("SUS304L", "SUS304L, 압력: 1 MPa")),
        ("재질은 다음과 같음 (SUS304L)", ("SUS304L",)),
        ("재질: SUS304L\n호칭 DN25", ("SUS304L 호칭 DN25",)),
        ("재질\tSUS304L\t단조", ("SUS304L 단조",)),
        ("재질\n호칭: DN25", ("호칭: DN25",)),
        # The name above a cell is the name of its column only by luck.
        ("재질\t호칭\nSUS304L\tDN25", ("SUS304L",)),
        ("호칭\t재질\nDN25\tSUS304L", ("DN25", "SUS304L")),
        ("면적: 10 mm²", ("10 mm",)),
        ("토크: 5 N·m", ("5 N",)),
    ],
)
def test_part_of_a_value_is_not_taken(page, cuts):
    for name in re.findall("[가-힣]+", page):
        for cut in cuts:
            assert not taken(cut, page, name), (name, cut)


@pytest.mark.parametrize(
    "line", ["압력: {}", "압력:{}", "압력\t{}\t비고", "압력\n{}\n비고", "비고\t압력(MPa) : {}"]
)
def test_no_part_of_a_value_is_ever_taken(line):
    values = """-20℃ ~ +80℃|-29 ~ +180℃|10 kgf/㎠|10㎛×20㎛|10인치×20인치|1-1/2"|0.5～1.0 MPa
5 to 10 MPa|10 MPa 이내|약 10만 회|SUS304 또는 SUS316|SUS304, SUS316L|AC 220V, 60Hz|M8×1.25
10 ± 0.5 mm|1,000.5 kPa|≤ 10 MPa|5 N·m|12:1|0.1…0.5 mm|100–240 VAC|ISO 9001:2015"""
    for value in re.split(r"[|\n]", values):
        value = value.translate(web_evidence.SAME_SIGN)
        text = line.format(value) + "\n"
        first, size = text.index(value), len(value)
        assert is_whole(text, first, first + size, "압력", False), value
        for start in range(size):
            for end in range(start + 1, size + 1):
                part = value[start:end]
                if part not in (value, value.strip()) and part == part.strip():
                    assert not is_whole(text, first + start, first + end, "압력", False), (
                        value,
                        part,
                    )


def test_failures_are_logged_without_queries_or_page_text(run, caplog):
    run(Backend(search=fail(503, "SEARCH_UNAVAILABLE")), plan(SEARCH, answer()))
    assert "web search failed: SEARCH_UNAVAILABLE" in caplog.text
    assert "가온정밀" not in caplog.text


def test_tools_and_answer_format_work_together_on_bedrock(run, aws):  # noqa: F811
    """Converse without AWS. Whether the real model keeps to the format is not checked here."""

    def reply(body):
        turn = len(body["messages"])
        assert body["toolConfig"]["tools"] and body["outputConfig"]
        if turn == 1:
            blocks = call_tool("T-11", {"query": "가온정밀 VV-100"})
        elif turn == 3:
            blocks = call_tool("T-12", {"url": URL})
        else:
            return text(answer(MATERIAL))
        blocks[-1]["toolUse"]["toolUseId"] = f"call-{turn}"
        return blocks

    aws(reply)
    assert run(Backend(), None, model=chat_model()).results[0].evidence.values == {
        "재질": "SUS304L"
    }
