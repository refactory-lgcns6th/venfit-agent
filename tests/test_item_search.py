"""Search terms, T-07, and the model's pick of the listings that are the requested item."""

import asyncio
import json
from uuid import uuid4

import httpx
import pytest
from langchain_core.messages import AIMessage

from venfit_agent.clients.backend import ToolClient
from venfit_agent.harness import RunContext
from venfit_agent.harness.state import ToolError
from venfit_agent.tools import item_search
from venfit_agent.tools.item_search import ItemSearch, SearchFailed, find_items, search_terms

from .fakes.chat import FixedChatModel

SCOPE = RunContext(
    task_run_id=str(uuid4()),
    trace_id="ab" * 16,
    agent_id="recommendation",
    stage="RECOMMEND",
    purchase_request_id=str(uuid4()),
    purchase_request_line_id=str(uuid4()),
)


async def embed(texts):
    return [[0.0] * 1024 for _ in texts]


def vendor(number, *listings, status="계속사업자"):
    """Vendor 1 sells listings 100, 101, ... and vendor 2 sells 200, 201, ..."""
    return {
        "vendorId": number,
        "businessRegNo": f"사업자번호-{number}",
        "bizStatus": status,
        "bizStatusAsOf": "2026-12-30T00:00:00Z",
        "matchedItems": [
            {"itemId": number * 100 + n, "rawName": text} for n, text in enumerate(listings)
        ],
        "textScore": 1.0,
    }


class Search:
    """Runs find_items on synthetic listings. answers maps a listing to the model's answer."""

    def __init__(self, tmp_path, vendors, answers=None, terms=(), status=200, model=FixedChatModel):
        self.asked, self.sent, self.status = [], [], status
        self.vendors, self.answers, self.new_terms = vendors, answers or {}, list(terms)
        self.search = ItemSearch(model(reply=self.reply), embed)
        token = tmp_path / "token"
        token.write_text("tool-token")
        self.tools = ToolClient(
            "http://tools.test/tools/v1", token, httpx.MockTransport(self.backend)
        )

    def backend(self, request):
        self.sent.append(json.loads(request.content))
        return httpx.Response(self.status, json={"data": {"candidates": self.vendors}})

    def reply(self, messages):
        asked = json.loads(messages[1].text)
        self.asked.append(asked)
        if "listings" not in asked:
            return AIMessage(content=json.dumps({"terms": self.new_terms}))
        return AIMessage(content=json.dumps({"verdicts": self.verdicts(asked["listings"])}))

    def verdicts(self, listings):
        return [
            {"number": x["number"], "answer": self.answers[x["text"]]}
            for x in listings
            if x["text"] in self.answers
        ]

    def run(self, item="볼 밸브"):
        found = find_items(self.search, self.tools, SCOPE, item, [], "test-embedding")
        return asyncio.run(found)

    def listings(self):
        return [x["text"] for asked in self.asked for x in asked.get("listings", [])]


@pytest.mark.parametrize(
    ("item", "extra", "terms"),
    [
        ("볼 밸브", [], ["볼 밸브"]),
        ("볼 밸브", ["Ball  Valve", "볼 밸브", " ", "ball valve"], ["볼 밸브", "Ball Valve"]),
        ("2포트 솔레노이드밸브", ["sol vv"], ["2포트 솔레노이드밸브", "SOL VV"]),
        ("스위칭 파워 서플라이", [], ["스위칭 파워 서플라이", "SMPS"]),
        ("무정전 전원장치", ["UPS 전원"], ["무정전 전원장치", "UPS", "UPS 전원"]),
        ("파워 서플라이", [], ["파워 서플라이"]),
    ],
)
def test_terms_start_with_the_item_name_and_its_abbreviation(item, extra, terms):
    assert search_terms(item, extra) == terms


def test_only_the_last_terms_of_the_model_are_cut():
    terms = search_terms("솔레노이드 밸브", [f"term {n}" for n in range(6)])
    assert terms == ["솔레노이드 밸브", "SOL VV", *(f"term {n}" for n in range(5))]


def test_only_the_same_item_is_kept_for_each_vendor(tmp_path):
    vendors = [
        vendor(1, "볼 밸브 50A", "볼 밸브 손잡이"),
        vendor(2, "게이트 밸브"),
        vendor(3, "Ball Valve", "볼 밸브 50A", status="휴업자"),
    ]
    answers = {
        "볼 밸브 50A": "SAME",
        "볼 밸브 손잡이": "DIFFERENT",
        "게이트 밸브": "DIFFERENT",
        "Ball Valve": "SAME",
    }
    run = Search(tmp_path, vendors, answers, terms=["ball valve"])
    found, chosen = run.run()
    assert [v.vendor_id for v in found] == [1, 2, 3]
    assert chosen == {1: [100], 3: [300, 301]}
    assert [term["text"] for term in run.sent[0]["terms"]] == ["볼 밸브", "ball valve"]
    assert run.listings().count("볼 밸브 50A") == 1


def test_ids_are_numbers_even_when_they_arrive_as_text(tmp_path):
    item = {"itemId": "100", "rawName": "볼 밸브"}
    listed = vendor(1) | {"vendorId": "1", "matchedItems": [item]}
    assert Search(tmp_path, [listed], {"볼 밸브": "SAME"}).run()[1] == {1: [100]}


def test_names_that_differ_only_in_spacing_are_asked_about_once(tmp_path):
    run = Search(tmp_path, [vendor(1, "볼  밸브", " 볼 밸브 ")], {"볼 밸브": "SAME"})
    assert run.run()[1] == {1: [100, 101]}
    assert run.listings() == ["볼 밸브"]


def test_a_missing_embedding_is_an_error_before_the_lookup(tmp_path):
    async def one_short(texts):
        return [[0.0] * 1024 for _ in texts[1:]]

    run = Search(tmp_path, [vendor(1, "볼 밸브")])
    run.search.embed = one_short
    with pytest.raises(ValueError):
        run.run()
    assert not run.sent


def test_the_time_limit_leaves_out_the_wait_for_a_model(tmp_path, monkeypatch):
    class SlowModel(FixedChatModel):
        async def _agenerate(self, messages, *args, **kwargs):
            await asyncio.sleep(0.4)
            return await super()._agenerate(messages, *args, **kwargs)

    # Three of the six batches wait for the first three, so the last ones end after 0.8 seconds.
    names = [f"상품 {n}" for n in range(6 * item_search.BATCH)]
    monkeypatch.setattr(item_search, "TIMEOUT", 0.7)
    run = Search(tmp_path, [vendor(1, *names)], dict.fromkeys(names, "SAME"), model=SlowModel)
    assert len(run.run()[1][1]) == len(names)


def test_the_model_sees_only_the_item_and_listing_names(tmp_path):
    run = Search(tmp_path, [vendor(7, "볼 밸브", status="폐업자")])
    run.run()
    assert run.asked == [
        {"item": "볼 밸브"},
        {"item": "볼 밸브", "listings": [{"number": 1, "text": "볼 밸브"}]},
    ]


def test_listings_without_one_clear_answer_are_left_out(tmp_path):
    names = ["알 수 없음", "빠뜨림", "형식 어김", "두 가지 답", "같은 품목"]
    run = Search(tmp_path, [vendor(1, *names)])
    run.verdicts = lambda _: [
        {"number": 1, "answer": "UNKNOWN"},
        {"number": 3, "answer": "same item"},
        {"number": 4, "answer": "SAME"},
        {"number": 4, "answer": "DIFFERENT"},
        {"number": 5, "answer": "SAME"},
        {"number": 99, "answer": "SAME"},
    ]
    assert run.run()[1] == {1: [104]}


def test_every_listing_is_asked_about_and_answers_stay_with_their_listing(tmp_path):
    names = [f"상품 {n}" for n in range(150)]
    answers = {name: "SAME" if n % 7 == 0 else "DIFFERENT" for n, name in enumerate(names)}
    run = Search(tmp_path, [vendor(1, *names)], answers)
    assert run.run()[1] == {1: list(range(100, 250, 7))}
    assert sorted(run.listings()) == sorted(names)
    assert sorted(len(asked["listings"]) for asked in run.asked[1:]) == [30, 60, 60]


def test_long_names_that_differ_only_at_the_end_get_their_own_answers(tmp_path):
    valve, handle = "볼 밸브 " + "가" * 150, "볼 밸브 " + "가" * 150 + " 손잡이"
    run = Search(tmp_path, [vendor(1, valve, handle)], {valve: "SAME", handle: "DIFFERENT"})
    assert run.run()[1] == {1: [100]}


def test_one_failed_batch_stops_the_others(tmp_path):
    asked = []

    class OneFailure(FixedChatModel):
        async def _agenerate(self, messages, *args, **kwargs):
            listings = json.loads(messages[1].text).get("listings")
            if listings:
                asked.append(listings)
                if len(asked) == 1:
                    raise RuntimeError("synthetic")
                await asyncio.sleep(0.05)
            return await super()._agenerate(messages, *args, **kwargs)

    async def search():
        run = Search(tmp_path, [vendor(1, *map(str, range(600)))], model=OneFailure)
        with pytest.raises(SearchFailed, match="MODEL_ERROR"):
            await find_items(run.search, run.tools, SCOPE, "볼 밸브", [], "test-embedding")
        await asyncio.sleep(0.2)

    asyncio.run(search())
    assert len(asked) <= 3


def test_nothing_found_asks_the_model_nothing_more(tmp_path):
    run = Search(tmp_path, [])
    assert run.run() == ([], {})
    assert len(run.asked) == 1


def test_a_failed_lookup_is_not_an_empty_result(tmp_path):
    with pytest.raises(ToolError):
        Search(tmp_path, [], status=503).run()


@pytest.mark.parametrize("step", ["terms", "listings"])
def test_a_model_that_never_answers_is_not_an_empty_result(tmp_path, monkeypatch, step):
    class SilentModel(FixedChatModel):
        async def _agenerate(self, messages, *args, **kwargs):
            if ("listings" in json.loads(messages[1].text)) == (step == "listings"):
                await asyncio.Event().wait()
            return await super()._agenerate(messages, *args, **kwargs)

    monkeypatch.setattr(item_search, "TIMEOUT", 0.2)
    with pytest.raises(SearchFailed, match="TIME_LIMIT"):
        Search(tmp_path, [vendor(1, "볼 밸브")], model=SilentModel).run()


def test_an_answer_in_the_wrong_format_is_not_an_empty_result(tmp_path):
    run = Search(tmp_path, [vendor(1, "볼 밸브")])
    run.verdicts = lambda _: None
    with pytest.raises(SearchFailed):
        run.run()
