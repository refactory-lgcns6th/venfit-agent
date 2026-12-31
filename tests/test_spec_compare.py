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
from venfit_agent.tools.spec_values import Numbers, Requested, normalize_text, read_text

NEO4J = os.getenv("NEO4J_TEST_URL")
DATABASE = httpx.Client(base_url=NEO4J, timeout=30, trust_env=False) if NEO4J else None
CALLER = dict(agent_id="recommendation", run_id="r", pr_id="p", line_id="l", stage="RECOMMEND")
QUERIES = [
    spec_compare.READ_SPECS,
    spec_compare.RANGE,
    spec_compare.WITHIN,
    *spec_compare.ONE_NUMBER.values(),
    *spec_compare.SIZES.values(),
    *spec_compare.TEXT.values(),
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
    assert sent[0]["query"] == spec_compare.TEXT["같음"]
    assert sent[0]["parameters"]["specName"] == "재질' OR 1=1"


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
        first = given["quantity"] == "length"
        met = {1: True, 2: False, 3: None} if first else {3: True}
        return done([row(i, met.get(i)) for i in given["listingItemIds"]])

    asked = Spec(specName="배관 구경", value="2인치")
    found = asyncio.run(compare_spec(client(answer), CALLER, asked, "Size", "수치", [1, 2, 3]))
    assert sent == [("length", [1, 2, 3]), ("nominal_pipe", [3])]
    assert [found[i][0].met for i in (1, 2, 3)] == [True, False, True]


def test_nominal_only_request_is_asked_once(client):
    sent = []
    tools = client(lambda body: sent.append(body["parameters"]["quantity"]) or done([row(1)]))
    asked = Spec(specName="토출 구경", value="100A")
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


def text(name, raw):
    numbers, words = read_text(name, raw)
    size = any(n.position is not None for n in numbers)
    return dict(
        rawValue=raw,
        status="글자",
        layout="치수" if size else "",
        specType="범주",
        words=words,
        norm=normalize_text(raw),
        numbers=[
            dict(quantity=n.quantity, minValue=n.low, maxValue=n.high, order=i, role="기본값")
            for i, n in enumerate(numbers)
        ],
    )


def number_case(
    op, spans, numbers, met, layout="하나", quantity="length", asks=None, unit="", name="규격"
):
    spans = tuple((float(s[0]), float(s[1])) if isinstance(s, tuple) else (s, s) for s in spans)
    asked = Numbers(quantity if asks is None else asks, spans, unit)
    return op, asked, numeric("값", *numbers, quantity=quantity, layout=layout), met, name


INERTIA = "Inertia (kg/㎡)"
NUMBER_CASES = [
    number_case("이상", [5], [6], True),
    number_case("이상", [5], [4], False),
    number_case("이하", [5], [5], True),
    number_case("이하", [5], [6], False),
    number_case("같음", [5], [5.004], True),
    number_case("같음", [5], [5.02], False),
    number_case("같음", [5], [(4, 20, "")], True),
    number_case("이상", [25], [(4, 20, "")], False),
    number_case("이상", [15], [(4, 20, "")], True),
    number_case("이하", [3], [(4, 20, "")], False),
    number_case("같음", [(0, 50)], [(-10, 60, "")], True),
    number_case("같음", [(0, 50)], [(10, 60, "")], False),
    number_case("같음", [(0, 50)], [20], None),
    number_case("같음", [180], [(220, 220, "max")], True, quantity="temperature"),
    number_case("같음", [230], [(220, 220, "max")], False, quantity="temperature"),
    number_case("이상", [200], [(220, 220, "max")], True, quantity="pressure"),
    number_case("같음", [180], [(220, 220, "max")], False, quantity="mass"),
    number_case("이하", [45], [(45, 45, "max")], True, quantity="current"),
    number_case("같음", [220], [220, 380], True, "선택지"),
    number_case("같음", [110], [220, 380], False, "선택지"),
    number_case("이상", [10], [16, 11, 8], None, "조건별 값"),
    number_case("이상", [5], [16, 11, 8], True, "조건별 값"),
    number_case("같음", [4, 5], [4, 5], True, "치수"),
    number_case("같음", [5, 4], [4, 5], False, "치수"),
    number_case("같음", [4, 5], [4, 5, 6], False, "치수"),
    number_case("같음", [4, 7], [4, 5, 6], False, "치수"),
    number_case("같음", [4, 4], [4], False),
    number_case("이상", [4, 5], [5, 5], True, "치수"),
    number_case("이상", [4, 5], [5, 4], False, "치수"),
    number_case("이상", [300], [(200, 200, "min")], True, quantity="temperature"),
    number_case("이상", [300], [(200, 200, "min")], False, quantity="mass"),
    number_case("이하", [4, 5], [3, 5], True, "치수"),
    number_case("같음", [4], [4, 5], None, "치수"),
    number_case("이상", [5], [6], True, quantity="", unit="kg/㎡", name=INERTIA),
    number_case("이상", [5], [6], None, quantity="", unit="mm", name=INERTIA),
    number_case("이상", [5], [6], None, quantity="mass", asks="length"),
    number_case("이상", [5], [6], True, quantity="", name="ID"),
    number_case("이상", [5], [6], None, quantity="", name=INERTIA),
    number_case("이하", [(-0.5, 0.5)], [(-0.3, 0.3, "")], True, quantity="ratio"),
    number_case("이하", [-6], [-7.3], True),
    number_case("이하", [-6], [-5], False),
    number_case("같음", [0], [0], True),
]


def test_number_rules_on_the_graph(graph, monkeypatch):
    tools, load = graph
    load({i: [(case[4], case[2])] for i, case in enumerate(NUMBER_CASES, 1)})
    wrong = []
    for i, (op, numbers, _, met, name) in enumerate(NUMBER_CASES, 1):
        monkeypatch.setattr(
            spec_compare,
            "read_request",
            lambda spec, op=op, numbers=numbers: Requested("", "", op, numbers, None),
        )
        found = asyncio.run(compare_spec(tools, CALLER, PRESSURE, name, "수치", [i]))
        assert list(found) == [i]
        if found[i][0].met is not met:
            wrong.append((i, op, numbers, met, found[i][0].met))
    assert not wrong


TEXT_CASES = [
    ("저항", "100 MΩ", "100 M Ω", True),
    ("두께", "10mm 이하 (공차 포함)", "5mm", None),
    ("두께", "5mm 이상 10mm 이하", "7mm", None),
    ("두께", "10mm 이하로", "5mm", None),
    ("두께", "10mm 까지", "5mm", None),
    ("두께", "up to 10mm", "5mm", None),
    ("구성", "4입력 2출력", "4입력 2출력", True),
    ("두께", "5mm", "10mm 까지", None),
    ("두께", "20mm", "at least 10mm", None),
    ("두께", "10mm", "below 10mm", None),
    ("구성", "브레이크", "브레이크 -", None),
    ("전원", "DC24V", "DC24V 지원 안 함", None),
    ("두께", "<10mm", ">10mm", None),
    ("두께", "10mm", "<10mm", None),
    ("두께", "<10mm", "< 10 mm", True),
    ("비율", "1:10", "110", None),
    ("비율", "1:10", "10:1", None),
    ("비율", "1:10", "감속비 1:10", None),
    ("온도", "180℃", "최대 220℃", None),
    ("온도", "180℃", "220℃ 이하", None),
    ("두께", "20mm", "10mm 이상", None),
    ("두께", "10mm 이상", "10mm 미만", None),
    ("두께", "10mm 이상", "10mm 이상", None),
    ("값", "-10", "10", None),
    ("압력", "-1 bar", "1 bar", None),
    ("이득", "-10dB", "10dB", None),
    ("정밀도", "±1%", "1%", None),
    ("구성", "브레이크", "브레이크 불포함", None),
    ("구성", "브레이크", "브레이크 미장착", None),
    ("구성", "브레이크", "브레이크: 해당없음", None),
    ("구성", "brake", "No brake", None),
    ("구성", "brake", "brake n/a", None),
    ("구성", "브레이크", "(브레이크)", True),
    ("전원", "DC24V", "DC24V 불가", None),
    ("정밀도", "±0.5mm", "±1mm", None),
    ("정밀도", "±0.5mm", "±0.5 mm", True),
    ("정밀도", "±0.5mm 이하", "±0.3mm", None),
    ("정밀도", "±0.5mm 이하", "±1mm", None),
    ("정밀도", "0.5mm 이하", "±1mm", None),
    ("크기", "96x48mm", "96x48x112mm", None),
    ("전원", "AC 380V", "AC 110/220V", False),
    ("사용 온도", "20℃", "-10~50℃", None),
    ("사용 온도", "-20℃", "-10~50℃", None),
    ("사용 온도", "-10℃", "10℃", None),
    ("속도", "1000rpm 이상", "최대 1,500rpm", None),
    ("속도", "2,000rpm 이상", "최대 1,500rpm", None),
    ("폭", "96mm", "96x48mm", False),
    ("두께", "1mm", "0.4 - 1.2mm", None),
    ("두께", "2mm", "0.4mm - 1.2mm", None),
    ("폭", "96x48mm", "96 x 48 mm", True),
    ("기호", "Δ", "-", None),
    ("구성", "브레이크", "브레이크 없음", None),
    ("구성", "브레이크 없음", "브레이크 없음", True),
    ("길이", "10mm 미만", "5mm", None),
    ("재질", "sus 304", "SUS304", True),
    ("재질", "스테인리스", "SUS304", None),
    ("보호 등급", "IP54 이상", "IP65", True),
    ("보호 등급", "IP56 이상", "IP65", False),
    ("보호 등급", "IP65", "IP54", False),
    ("전원", "DC24V", "DC 12-24V", True),
    ("전원", "AC24V", "DC24V", None),
    ("크기", "96x48x112", "96(W) × 48(H) × 112(D)", True),
    ("크기", "48x96x112", "96(W) × 48(H) × 112(D)", False),
    ("크기", "96mm", "96(W) × 48(H) × 112(D)", None),
    ("접속 구경", '2"', "50A NPT", True),
    ("접속 구경", '3" NPT', "50A NPT", False),
    ("접속 구경", '2" NPT', "50A NPT", True),
    ("출력", "10W", "10W/m", None),
    ("무게", "10kg", "10kg/m", None),
    ("종류", "A타입 DC24V", "B타입 DC24V", None),
    ("크기", "10x20x30mm", "10x20x30 inch", None),
    ("크기", "10x20x30mm", "10m x 20m x 30m", None),
    ("두께", "1~3mm", "2mm", None),
    ("두께", "1~3mm", "0.5~4mm", None),
    ("두께", "1~3mm", "2~4mm", None),
    ("두께", "1~3mm", "1-3 mm", True),
    ("회전수", "1000rpm 이상", "1,500rpm", True),
    ("무게", "500kg", "2,500kg", False),
    ("형식", "A형", "B형", None),
    ("형식", "A형", "A 형", True),
    ("전류", "100μA", "100A", None),
    ("용량", "10μF", "10F", None),
    ("면적", "10mm", "10mm²", None),
]
# Known limits of the rules checked in the experiment: the code decides, but a person would not agree.
# Kept so that a change of behaviour is noticed. They are to be fixed with the evaluation data.
KNOWN_LIMITS = [
    ("전원", "AC 24V", "AC220V / DC24V", True),
    ("소비전력", "입력 10W 출력 5W", "입력 5W 출력 10W", True),
    ("구성", "4입력 2출력", "2입력 4출력", True),
    ("구성", "2단 3열", "3단 2열", True),
    ("저항", "100MΩ", "100mΩ", True),
    ("출력", "5MW", "5mW", True),
    ("구성", "브레이크", "브레이크 X", True),
    ("재질", "SUS 304", "SUS 304 L", True),
    ("출력", "4-20mA", "420mA", True),
    ("두께", "5mm", "5, 60 mm", False),
    ("두께", "4mm", "10mm, 5-3mm", False),
    ("전원", "AC 110V", "AC 110/220V", False),
    ("주파수", "55Hz", "50~60Hz", False),
    ("전압", "5V", "3...32V DC", False),
    ("길이", "5mm", "~10mm", False),
    ("길이", "15mm", "10mm~", False),
    ("두께", '0.05"', '0.02" ~ 0.08"', False),
    ("두께", "7mm", "5, 7, 9 mm", False),
    ("극수", "1P 16A 이상", "1P 20A", False),
]


@pytest.mark.parametrize("cases", [TEXT_CASES, KNOWN_LIMITS], ids=["rules", "known_limits"])
def test_text_rules_on_the_graph(graph, cases):
    tools, load = graph
    load({i: [(name, text(name, raw))] for i, (name, _, raw, _) in enumerate(cases, 1)})
    wrong = []
    for i, (name, value, raw, met) in enumerate(cases, 1):
        asked = Spec(specName=name, categorical=value)
        found = asyncio.run(compare_spec(tools, CALLER, asked, name, "범주", [i]))
        assert list(found) == [i]
        if found[i][0].met is not met:
            wrong.append((value, raw, met, found[i][0].met))
    assert not wrong


def test_tolerance_unknown_unit_and_unlisted_pipe_size(graph):
    tools, load = graph
    other_role = numeric("7 (최대 9)", 7, 9, quantity="mass", layout="하나")
    other_role["numbers"][1]["role"] = "참고값"
    load(
        {
            1: [("정확도", numeric("±1%", (-1, 1, ""), quantity="ratio"))],
            2: [("정확도", numeric("±0.3%", (-0.3, 0.3, ""), quantity="ratio"))],
            3: [("정확도", numeric("±0.5%", (-0.5, 0.5, ""), quantity="ratio"))],
            4: [("유량", numeric("3 GPM", 3, quantity="", status="단위 모름"))],
            5: [("Bore", numeric("750 mm", 0.75))],
            6: [("무게", other_role)],
        }
    )

    def judge(asked, name, items):
        found = asyncio.run(compare_spec(tools, CALLER, asked, name, "수치", items))
        return [found[i][0].met for i in items]

    accuracy = Spec(specName="정확도", value="±0.5", unit="%")
    assert judge(accuracy, "정확도", [1, 2, 3]) == [True, False, True]
    accuracy = Spec(specName="정확도", value="±0.5% 이하")
    assert judge(accuracy, "정확도", [1, 2, 3]) == [False, True, True]
    # Known limit: only a request written with ± is compared with both sides.
    assert judge(Spec(specName="정확도", maxValue=0.5, unit="%"), "정확도", [1]) == [True]
    # A unit that is not in the unit table is compared only with the same spelling.
    assert judge(Spec(specName="유량", minValue=5), "유량", [4]) == [None]
    assert judge(Spec(specName="유량", minValue=5, unit="GPM"), "유량", [4]) == [False]
    assert judge(Spec(specName="유량", minValue=5, unit="CFH"), "유량", [4]) == [None]
    assert judge(Spec(specName="배관 구경", value="30인치"), "Bore", [5]) == [False]
    assert judge(Spec(specName="무게", minValue=8, unit="kg"), "무게", [6]) == [False]


def test_mixed_current_conditions_and_possible_pipe_sizes(graph):
    tools, load = graph
    volts = numeric("AC220V / DC24V", 220, 24, quantity="voltage", layout="선택지")
    accuracy = numeric(
        "±0.5% (20℃), ±1% (0~50℃)", (-0.5, 0.5, ""), (-1, 1, ""), quantity="ratio", layout="조건별"
    )
    load(
        {
            1: [("전원", volts)],
            2: [("정확도", accuracy)],
            3: [("사이즈", numeric("100 mm", 0.1))],
            4: [("유량(최대)", numeric("3 GPM", 3, quantity="", status="단위 모름"))],
            5: [("크기", numeric("50 mm", 0.05))],
            6: [
                (
                    "정확도",
                    numeric("0.3%, ±1%", 0.3, (-1, 1, ""), quantity="ratio", layout="조건별"),
                )
            ],
            7: [("크기", numeric("50x50 mm", 0.05, 0.05, layout="치수"))],
        }
    )

    def judge(asked, name, item):
        found = asyncio.run(compare_spec(tools, CALLER, asked, name, "수치", [item]))
        return found[item][0].met

    assert judge(Spec(specName="전원", value="AC 24V"), "전원", 1) is True  # Known limit.
    assert judge(Spec(specName="정확도", value="±0.5%"), "정확도", 2) is True
    assert judge(Spec(specName="사이즈", value="4인치"), "사이즈", 3) is False  # Known limit.
    assert judge(Spec(specName="유량(최대)", minValue=5), "유량(최대)", 4) is None
    assert judge(Spec(specName="크기", value="40x40 mm"), "크기", 5) is False
    assert judge(Spec(specName="크기", value="40x40 mm"), "크기", 7) is False
    assert judge(Spec(specName="정확도", maxValue=0.5, unit="%"), "정확도", 6) is True


def test_known_limits_of_voltage_kind_and_pipe_length(graph):
    tools, load = graph
    load(
        {
            1: [("전압", numeric("24 VAC", 24, quantity="voltage"))],
            2: [("전압", numeric("24V", 24, quantity="voltage"))],
            3: [("Bore", numeric("100 mm", 0.1))],
        }
    )
    volts = Spec(specName="전압", value="DC24V")
    found = asyncio.run(compare_spec(tools, CALLER, volts, "전압", "수치", [1, 2]))
    assert [found[i][0].met for i in (1, 2)] == [True, True]  # 24 VAC is not DC24V.
    pipe = Spec(specName="배관 구경", value="4인치")
    found = asyncio.run(compare_spec(tools, CALLER, pipe, "Bore", "수치", [3]))
    assert found[3][0].met is False  # 4 in may be the 100A pipe.


def test_range_request_on_a_text_spec_needs_the_same_writing(graph):
    tools, load = graph
    raws = ["7mm", "10mm", "5~10 mm", "510mm"]
    load({i: [("두께", text("두께", raw))] for i, raw in enumerate(raws, 1)})
    asked = Spec(specName="두께", minValue=5, maxValue=10, unit="mm")
    found = asyncio.run(compare_spec(tools, CALLER, asked, "두께", "범주", [1, 2, 3, 4]))
    assert [found[i][0].met for i in (1, 2, 3, 4)] == [None, None, True, None]


def test_graph_keeps_items_and_evidence_apart(graph):
    tools, load = graph
    load(
        {
            1: [
                ("압력", numeric("2 MPa", 2e6, quantity="pressure")),
                ("압력", numeric("0.5 MPa", 5e5, quantity="pressure")),
                ("재질", text("재질", "SUS304")),
            ],
            2: [("압력", numeric("0.5 MPa", 5e5, quantity="pressure"))],
            3: [("압력", numeric("약간 높음", status="못 읽음", layout=""))],
            4: [("압력", numeric("7", 7, quantity="", status="단위 모름"))],
            5: [("재질", text("재질", "황동"))],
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
