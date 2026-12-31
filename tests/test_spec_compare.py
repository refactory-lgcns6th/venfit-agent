"""Spec comparison through T-25. The graph data is made up.

The graph tests run the real queries only when NEO4J_TEST_URL points at an empty Neo4j 5.26:
  docker run --rm -p 127.0.0.1:57474:7474 -e NEO4J_AUTH=none neo4j:5.26.35-community
  NEO4J_TEST_URL=http://127.0.0.1:57474 python -m pytest tests/test_spec_compare.py
"""

import asyncio
import json
import os
import re

import httpx
import pytest
from pydantic import ValidationError

from venfit_agent.clients.backend import ToolClient
from venfit_agent.tools import spec_compare
from venfit_agent.tools.rfq_mail import Spec
from venfit_agent.tools.spec_compare import SpecCheckPending, compare_spec, read_item_specs
from venfit_agent.tools.spec_values import Numbers, Requested

NEO4J = os.getenv("NEO4J_TEST_URL")
DATABASE = httpx.Client(base_url=NEO4J, timeout=30, trust_env=False) if NEO4J else None
CALLER = dict(agent_id="recommendation", run_id="r", pr_id="p", line_id="l", stage="RECOMMEND")
QUERIES = [
    spec_compare.READ_SPECS,
    spec_compare.RANGE,
    spec_compare.WITHIN,
    *spec_compare.ONE_NUMBER.values(),
    *spec_compare.SIZES.values(),
    spec_compare.TEXT,
]


@pytest.fixture
def client(tmp_path):
    token = tmp_path / "token"
    token.write_text("t")

    def make(answer):
        def handle(request):
            assert (request.method, request.url.path) == ("POST", "/tools/v1/graph/query")
            return httpx.Response(200, json={"data": answer(json.loads(request.content))})

        return ToolClient("http://tools/tools/v1", token, httpx.MockTransport(handle))

    return make


def done(rows):
    return {"verification": "DONE", "rows": rows, "rowCount": len(rows)}


def row(item, met=None):
    value = dict(productSpecId=item, evidenceId=item, rawValue="6", status="읽음", met=met)
    return {"listingItemId": item, "values": [value]}


PRESSURE = Spec(specName="압력", unit="MPa", minValue=1)


@pytest.mark.parametrize("query", QUERIES)
def test_query_follows_the_tool_rules(query):
    assert query.startswith("MATCH ") and query.endswith("LIMIT 100")
    assert ";" not in query
    banned = r"\b(CREATE|MERGE|SET|DELETE|REMOVE|DROP|CALL|LOAD)\b"
    assert not re.search(banned, query, re.I)


def test_request_values_travel_only_as_parameters(client):
    sent = []
    tools = client(lambda body: sent.append(body) or done([]))
    asked = Spec(specName="재질", categorical="x'}) DETACH DELETE s //")
    asyncio.run(compare_spec(tools, CALLER, asked, "재질' OR 1=1", "범주", [1]))
    assert sent[0]["query"] == spec_compare.TEXT
    assert sent[0]["parameters"] == {"specName": "재질' OR 1=1", "listingItemIds": [1]}


def test_reply_that_is_neither_done_nor_pending_is_an_error(client):
    tools = client(lambda body: done([]) | {"verification": "FAILED"})
    with pytest.raises(ValueError):
        asyncio.run(compare_spec(tools, CALLER, PRESSURE, "압력", "수치", [1]))


def test_items_are_asked_a_hundred_at_a_time(client):
    sizes = []

    def answer(body):
        ids = body["parameters"]["listingItemIds"]
        sizes.append(len(ids))
        return done([row(i, True) for i in ids])

    found = asyncio.run(
        compare_spec(client(answer), CALLER, PRESSURE, "압력", "수치", [*range(250), 1])
    )
    assert (sizes, len(found)) == ([100, 100, 50], 250)


def test_nominal_size_is_asked_only_for_unknown_items(client):
    sent = []

    def answer(body):
        given = body["parameters"]
        sent.append((given["quantity"], given["listingItemIds"]))
        first = given["quantity"] == "current"
        met = {1: True, 2: False, 3: None, 4: True} if first else {3: True}
        rows = [row(i, met.get(i)) for i in given["listingItemIds"]]
        for found in rows:
            if found["listingItemId"] == 4:  # One of two values is known.
                found["values"] += row(5)["values"]
        return done(rows)

    asked = Spec(specName="배관 구경", value="65A")
    found = asyncio.run(compare_spec(client(answer), CALLER, asked, "Size", "수치", [1, 2, 3, 4]))
    assert sent == [("current", [1, 2, 3, 4]), ("nominal_pipe", [3])]
    assert [found[i][0].met for i in (1, 2, 3)] == [True, False, True]


def test_nominal_only_request_is_asked_once(client):
    sent = []
    tools = client(lambda body: sent.append(body["parameters"]["quantity"]) or done([row(1)]))
    asked = Spec(specName="토출 구경", value="DN100")
    asyncio.run(compare_spec(tools, CALLER, asked, "출구 크기", "수치", [1]))
    assert sent == ["nominal_pipe"]


@pytest.mark.parametrize("read", [False, True])
def test_pending_graph_is_not_an_unknown_value(client, read):
    tools = client(lambda body: {"verification": "PENDING", "rows": [], "rowCount": 0})
    with pytest.raises(SpecCheckPending):
        if read:
            asyncio.run(read_item_specs(tools, CALLER, [1]))
        else:
            asyncio.run(compare_spec(tools, CALLER, PRESSURE, "압력", "수치", [1]))


def test_broken_reply_is_an_error(client):
    tools = client(lambda body: done([{"listingItemId": 1, "values": []}]))
    with pytest.raises(ValidationError):
        asyncio.run(compare_spec(tools, CALLER, PRESSURE, "압력", "수치", [1]))


# Below: the real queries on a real graph.


def cypher(statement, parameters=None, mode="WRITE"):
    body = {"statement": statement, "parameters": parameters or {}, "accessMode": mode}
    reply = DATABASE.post("/db/neo4j/query/v2", json=body)
    assert reply.is_success, reply.text
    data = reply.json()["data"]
    return [dict(zip(data["fields"], values, strict=True)) for values in data["values"]]


@pytest.fixture
def graph(client):
    """Returns (tools, load). load takes items as {item: [(spec name, value), ...]}."""
    if not NEO4J:
        pytest.skip("NEO4J_TEST_URL이 없어 실제 그래프 시험을 건너뜁니다.")
    if cypher("MATCH (n) RETURN count(n) AS n")[0]["n"]:
        pytest.fail("빈 Neo4j에서만 실행합니다.")
    ids = iter(range(1, 10_000))

    def load(items):
        for item, specs in items.items():
            for name, value in specs:
                key = next(ids)
                numbers = value.pop("numbers", [])
                cypher(
                    """MERGE (i:ListingItem {listingItemId: $item})
MERGE (s:Spec {specName: $name}) SET s.definition = $name + '의 뜻'
MERGE (i)-[:HAS_SPEC]->(s)
CREATE (s)-[:HAS_VALUE]->(v:SpecValue) SET v = $value
WITH v UNWIND $numbers AS n CREATE (v)-[:HAS_NUMBER]->(x:SpecNumber) SET x = n""",
                    {
                        "item": item,
                        "name": name,
                        "numbers": numbers,
                        "value": {"productSpecId": key, "evidenceId": key + 5000}
                        | {"listingItemId": item}
                        | value,
                    },
                )

    tools = client(lambda body: done(cypher(body["query"], body["parameters"], "READ")))
    yield tools, load
    cypher("MATCH (n) DETACH DELETE n")


def numeric(raw, *numbers, quantity="length", layout="하나", status="읽음"):
    rows = []
    for order, number in enumerate(numbers):
        low, high, bound = number if isinstance(number, tuple) else (number, number, "")
        rows.append(
            dict(quantity=quantity, minValue=float(low), maxValue=float(high), bound=bound)
            | dict(order=order, role="기본값", context="")
        )
    return dict(rawValue=raw, status=status, layout=layout, specType="수치", numbers=rows)


def text(raw):
    return dict(rawValue=raw, status="글자", layout="", specType="범주")


def number_case(op, spans, numbers, met, layout="하나", quantity="length", asks=None):
    spans = tuple((float(s[0]), float(s[1])) if isinstance(s, tuple) else (s, s) for s in spans)
    asked = Numbers(quantity if asks is None else asks, spans)
    return op, asked, numeric("값", *numbers, quantity=quantity, layout=layout), met


NUMBER_CASES = [
    number_case("이상", [5], [6], True),
    number_case("이상", [5], [4], False),
    number_case("이하", [5], [5], True),
    number_case("이하", [5], [6], False),
    number_case("같음", [5], [5.000001], True),
    number_case("같음", [5], [5.004], False),
    number_case("같음", [5], [(4, 20, "")], True),
    number_case("이상", [25], [(4, 20, "")], False),
    number_case("이상", [15], [(4, 20, "")], None),
    number_case("이상", [4], [(4, 20, "")], True),
    number_case("이하", [3], [(4, 20, "")], False),
    number_case("이하", [15], [(4, 20, "")], None),
    number_case("이하", [20], [(4, 20, "")], True),
    number_case("같음", [(0, 50)], [(-10, 60, "")], True),
    number_case("같음", [(0, 50)], [(10, 60, "")], None),
    number_case("같음", [(10, 20)], [(12, 18, "")], None),
    number_case("같음", [(10, 20)], [(30, 40, "")], False),
    number_case("같음", [(10, 20)], [(1, 5, "")], False),
    number_case("같음", [(10, 20)], [(30, 40, ""), (1, 5, "")], False, "선택지"),
    number_case("같음", [(-40, 50)], [(60, 60, "max")], None, quantity="temperature"),
    number_case("같음", [(70, 80)], [(60, 60, "max")], False, quantity="temperature"),
    number_case("같음", [(-10, 300)], [(-20, -20, "min")], None, quantity="temperature"),
    number_case("이상", [400], [220, (380, 440, "")], None, "선택지"),
    number_case("이상", [15], [(10, 20, ""), 25], None, "조건별"),
    number_case("이하", [5], [8, (4, 10, "")], None, "선택지"),
    number_case("같음", [40], [30, (45, 45, "max")], None, "선택지"),
    number_case("이하", [10], [(5, 5, "min")], None, quantity="mass"),
    number_case("이상", [200], [(220, 220, "max")], True, quantity="mass"),  # Known limit.
    number_case("이상", [30, 40], [(40, 40, "max"), (50, 50, "max")], None, "치수"),
    number_case("이하", [45, 30], [(40, 50, ""), 30], None, "치수"),
    number_case("같음", [(0, 50)], [20], None),
    number_case("같음", [(1, 10)], [(0.1, 1, ""), (0.5, 5, "")], None, "선택지"),
    number_case("같음", [(1, 10)], [3, (2, 5, "")], None, "조건별"),
    number_case("같음", [(1, 10)], [(0.1, 1, ""), (1, 10, "")], True, "선택지"),
    number_case("같음", [180], [(220, 220, "max")], True, quantity="temperature"),
    number_case("같음", [230], [(220, 220, "max")], False, quantity="temperature"),
    number_case("이상", [200], [(220, 220, "max")], True, quantity="pressure"),
    number_case("같음", [180], [(220, 220, "max")], None, quantity="mass"),
    number_case("같음", [230], [(220, 220, "max")], False, quantity="mass"),
    number_case("같음", [230], [(220, 220, "min")], None, quantity="mass"),
    number_case("같음", [180], [(220, 220, "min")], False, quantity="mass"),
    number_case("이상", [230], [(220, 220, "max")], False, quantity="mass"),
    number_case("이하", [180], [(220, 220, "max")], False, quantity="mass"),
    number_case("이하", [(-5, 5)], [(-3, 3, "max")], True, quantity="temperature"),
    number_case("이하", [(-5, 5)], [(-3, 3, "min")], None, quantity="temperature"),
    number_case("이하", [(-5, 5)], [(-3, 3, "min")], None, quantity="ratio"),
    number_case("이하", [(-5, 5)], [(-6, 6, "min")], False, quantity="ratio"),
    number_case("같음", [5], [(8, 8, "max")], True, quantity="pressure"),
    number_case("같음", [(10, 20)], [30], None),
    number_case("이하", [45], [(45, 45, "max")], True, quantity="current"),
    number_case("같음", [220], [220, 380], True, "선택지"),
    number_case("같음", [110], [220, 380], False, "선택지"),
    number_case("이상", [10], [16, 11, 8], None, "조건별 값"),
    number_case("이상", [5], [16, 11, 8], True, "조건별 값"),
    number_case("같음", [4, 5], [4, 5], True, "치수"),
    number_case("같음", [5, 4], [4, 5], None, "치수"),
    number_case("같음", [5, 5], [4, 5], False, "치수"),
    number_case("같음", [4, 4, 5], [4, 5, 5], False, "치수"),
    number_case("같음", [4, 5], [4, 5, 6], None, "치수"),
    number_case("같음", [4, 5], [7, 8, 9], None, "치수"),
    number_case("같음", [4], [4, 4], None, "치수"),
    number_case("같음", [4, 4], [4], None),
    number_case("이상", [4, 5], [5, 5], True, "치수"),
    number_case("이상", [4, 5], [5, 4], None, "치수"),
    number_case("이상", [4, 5], [4, 4], False, "치수"),
    number_case("이하", [4, 5], [5, 3], None, "치수"),
    number_case("이하", [4, 5], [5, 5], False, "치수"),
    number_case("이상", [300], [(200, 200, "min")], None, quantity="temperature"),
    number_case("이상", [300], [(200, 200, "min")], None, quantity="mass"),
    number_case("이하", [4, 5], [3, 5], True, "치수"),
    number_case("같음", [4], [4, 5], None, "치수"),
    number_case("같음", [4, 5], [4, 5], None, "선택지"),
    number_case("이상", [5], [6], None, quantity="mass", asks="length"),
    number_case("이하", [(-0.5, 0.5)], [(-0.3, 0.3, "")], True, quantity="ratio"),
    number_case("이하", [-6], [-7.3], True),
    number_case("이하", [-6], [-5], False),
    number_case("같음", [0], [0], True),
]


def test_number_rules_on_the_graph(graph, monkeypatch):
    tools, load = graph
    load({i: [("규격", case[2])] for i, case in enumerate(NUMBER_CASES, 1)})
    wrong = []
    for i, (op, numbers, _, met) in enumerate(NUMBER_CASES, 1):
        monkeypatch.setattr(
            spec_compare,
            "read_request",
            lambda spec, op=op, numbers=numbers: Requested("", op, set(), numbers, None),
        )
        found = asyncio.run(compare_spec(tools, CALLER, PRESSURE, "규격", "수치", [i]))
        assert list(found) == [i]
        if found[i][0].met is not met:
            wrong.append((i, op, numbers, met, found[i][0].met))
    assert not wrong


TEXT_CASES = [
    ("SUS 304", "sus304", True),
    ("A형", "A 형", True),
    ("5~10mm", "5 ~ 10 mm", True),
    ("브레이크 없음", "브레이크 없음", True),
    # Code never says that a text differs. These wait for a reader.
    ("SUS 304", "SUS 304 L", None),
    ("황동", "Brass (황동)", None),
    ("브레이크", "브레이크 없음", None),
    ("4입력 2출력", "2입력 4출력", None),
    ("DC24V", "AC220V / DC24V", None),
    ("5-10mm", "7mm", None),
    ("~10mm", "7mm", None),
    ("10mm 이상", "10mm 이상", True),
    ("10mm 이상", "10 mm", True),
    ("10mm 이상", "10mm 이하", None),
    ("10mm 이상", "5mm", None),
    ("10mm 이상", "최대 10mm", None),
    ("10'", '10"', None),
    ("100MΩ", "100mΩ", None),
    ("4-20mA", "420mA", None),
    ("A형", "B형", None),
]


def test_text_is_met_only_when_the_writing_is_the_same(graph):
    tools, load = graph
    load({i: [("규격", text(raw))] for i, (_, raw, _) in enumerate(TEXT_CASES, 1)})
    wrong = []
    for i, (value, raw, met) in enumerate(TEXT_CASES, 1):
        asked = Spec(specName="규격", categorical=value)
        found = asyncio.run(compare_spec(tools, CALLER, asked, "규격", "범주", [i]))
        assert list(found) == [i]
        if found[i][0].met is not met:
            wrong.append((value, raw, met, found[i][0].met))
    assert not wrong


# (request, graph value, met)
VALUE_CASES = [
    ("±0.5% 이하", numeric("±1%", (-1, 1, ""), quantity="ratio"), False),
    ("±0.5% 이하", numeric("±0.3%", (-0.3, 0.3, ""), quantity="ratio"), True),
    ("0.5% 이하", numeric("±1%", (-1, 1, ""), quantity="ratio"), None),
    ("0.5% 이하", numeric("0.3%", 0.3, quantity="ratio"), True),
    ("±0.5%", numeric("±0.5%", (-0.5, 0.5, ""), quantity="ratio"), None),
    ("5 GPM 이상", numeric("3 GPM", 3, quantity="", status="단위 모름"), None),
    ("5 이상", numeric("6", 6, quantity="", status="단위 모름"), None),
    ("40x40 mm", numeric("50 mm", 0.05), None),
    ("40x40 mm", numeric("50x50 mm", 0.05, 0.05, layout="치수"), False),
    ("4인치", numeric("100 mm", 0.1), None),
    ("4인치", numeric("3 inch", 0.0762), False),
    ("DC24V", numeric("24 VAC", 24, quantity="voltage"), None),
    ("DC24V", numeric("24V", 24, quantity="voltage"), True),  # Known limit.
    ("24VDC", numeric("24 VAC", 24, quantity="voltage"), None),
    ("DC-24V 이상", numeric("DC12V", 12, quantity="voltage"), None),
    ("50x40 mm", numeric("40x50 mm", 0.04, 0.05, layout="치수"), None),
    ("DC 5A", numeric("AC 5A", 5, quantity="current"), None),
    ("AC 24V", numeric("AC220V/DC24V", 220, 24, quantity="voltage", layout="선택지"), None),
    ("65A", numeric("65A", 65, quantity="nominal_pipe"), True),
    ("65A", numeric("50A", 50, quantity="nominal_pipe"), False),
    ("65A", numeric("65A", 65, quantity="current"), True),
]


def test_requests_on_the_graph(graph):
    tools, load = graph
    load({i: [("규격", value)] for i, (_, value, _) in enumerate(VALUE_CASES, 1)})
    wrong = []
    for i, (asked, value, met) in enumerate(VALUE_CASES, 1):
        spec = Spec(specName="규격", value=asked)
        found = asyncio.run(compare_spec(tools, CALLER, spec, "규격", "수치", [i]))
        if found[i][0].met is not met:
            wrong.append((asked, value["rawValue"], met, found[i][0].met))
    assert not wrong


def test_reference_numbers_are_not_compared(graph):
    tools, load = graph
    weight = numeric("7 (최대 9)", 7, 9, quantity="mass")
    weight["numbers"][1]["role"] = "참고값"
    load({1: [("무게", weight)]})
    asked = Spec(specName="무게", minValue=8, unit="kg")
    found = asyncio.run(compare_spec(tools, CALLER, asked, "무게", "수치", [1]))
    assert found[1][0].met is False


def test_number_and_text_values_of_one_name_stay_apart(graph):
    tools, load = graph
    load({1: [("두께", numeric("5 mm", 0.005)), ("두께", text("5mm"))]})
    asked = Spec(specName="두께", value="5mm")
    for spec_type, raw in (("수치", "5 mm"), ("범주", "5mm")):
        found = asyncio.run(compare_spec(tools, CALLER, asked, "두께", spec_type, [1]))
        assert [(v.raw_value, v.met) for v in found[1]] == [(raw, True)]


def test_graph_keeps_items_and_evidence_apart(graph):
    tools, load = graph
    load(
        {
            1: [
                ("압력", numeric("2 MPa", 2e6, quantity="pressure")),
                ("압력", numeric("0.5 MPa", 5e5, quantity="pressure")),
                ("재질", text("SUS304")),
            ],
            2: [("압력", numeric("0.5 MPa", 5e5, quantity="pressure"))],
            3: [("압력", numeric("약간 높음", status="못 읽음", layout=""))],
            4: [("압력", numeric("7", 7, quantity="", status="단위 모름"))],
            5: [("재질", text("황동"))],
        }
    )
    asked = compare_spec(tools, CALLER, PRESSURE, "압력", "수치", [1, 2, 3, 4, 5])
    found = asyncio.run(asked)
    assert {i: [v.met for v in values] for i, values in found.items()} == {
        1: [True, False],
        2: [False],
        3: [None],
        4: [None],
    }
    assert [(v.product_spec_id, v.evidence_id, v.raw_value) for v in found[1]] == [
        (1, 5001, "2 MPa"),
        (2, 5002, "0.5 MPa"),
    ]
    unreadable = Spec(specName="압력", value="높음")
    judged = asyncio.run(compare_spec(tools, CALLER, unreadable, "압력", "수치", [1, 2]))
    assert [v.met for values in judged.values() for v in values] == [None, None, None]

    specs = asyncio.run(read_item_specs(tools, CALLER, [1, 5]))
    assert [(s.spec_name, s.spec_type, sorted(s.raw_values)) for s in specs[1]] == [
        ("압력", "수치", ["0.5 MPa", "2 MPa"]),
        ("재질", "범주", ["SUS304"]),
    ]
    assert specs[1][0].definition == "압력의 뜻"
    assert [s.raw_values for s in specs[5]] == [["황동"]]


@pytest.mark.skipif(not NEO4J, reason="NEO4J_TEST_URL이 없어 실제 그래프 시험을 건너뜁니다.")
@pytest.mark.parametrize("query", QUERIES)
def test_graph_accepts_the_query_as_read_only(query):
    names = set(re.findall(r"\$(\w+)", query))
    parameters = {name: [] if name.endswith("s") else None for name in names}
    body = {"statement": "EXPLAIN " + query, "parameters": parameters, "accessMode": "READ"}
    reply = DATABASE.post("/db/neo4j/query/v2", json=body)
    assert reply.is_success, reply.text
