"""Linking requested specs to catalog specs. The model and the embeddings are fixed."""

import asyncio
import json
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage

from venfit_agent.harness import RunContext
from venfit_agent.tools import item_search
from venfit_agent.tools.item_search import SearchFailed
from venfit_agent.tools.rfq_mail import Spec
from venfit_agent.tools.spec_compare import ItemSpec
from venfit_agent.tools.spec_link import CANDIDATES, SpecLinker, catalog_specs, link_specs

from .fakes.chat import FixedChatModel

SCOPE = RunContext(
    task_run_id=str(uuid4()),
    trace_id="ab" * 16,
    agent_id="recommendation",
    stage="RECOMMEND",
    purchase_request_id=str(uuid4()),
    purchase_request_line_id=str(uuid4()),
)
PRESSURE = Spec(specName="사용 압력", unit="MPa", minValue=1)


def listed(name, *values, kind="수치", definition=None):
    return ItemSpec(
        specName=name, specType=kind, definition=definition, rawValues=list(values or ["1 MPa"])
    )


def step(asked):
    if "candidates" not in asked:
        return "define"
    return "retry" if "item" in asked else "pick"


class Link:
    """Runs link_specs. first and again map a catalog name to the model's answer in each round."""

    def __init__(self, first=None, again=None, model=FixedChatModel):
        self.answers = {"pick": first or {}, "retry": again or {}}
        self.asked, self.embedded, self.near = [], [], {}
        self.definition = "definition of {}"
        self.linker = SpecLinker(model(reply=self.reply), self.embed)

    async def embed(self, texts):
        """Texts in near point the same way as the definitions, the others away from them."""
        self.embedded.append(texts)
        return [[1.0, self.near.get(t, 0.0 if t.startswith("definition") else 9.0)] for t in texts]

    def reply(self, messages):
        asked = json.loads(messages[1].text)
        self.asked.append(asked)
        if step(asked) == "define":
            answer = {"definition": self.definition.format(asked["spec_name"])}
        else:
            answer = {"verdicts": self.verdicts(step(asked), asked["candidates"])}
        return AIMessage(content=json.dumps(answer))

    def verdicts(self, name, candidates):
        answers = self.answers[name]
        return [
            {"number": c["number"], "answer": answers[c["spec_name"]]}
            for c in candidates
            if c["spec_name"] in answers
        ]

    def run(self, *items, asked=(PRESSURE,), item="볼 밸브"):
        return asyncio.run(link_specs(self.linker, SCOPE, item, list(asked), items))

    def names(self, name):
        return [
            [c["spec_name"] for c in asked["candidates"]]
            for asked in self.asked
            if step(asked) == name
        ]


def test_specs_of_all_listings_are_joined_by_name_and_type():
    items = [
        [listed("압력", "2 MPa", "1 MPa"), listed("압력", "고압", kind="범주")],
        [listed("압력", "4  MPa", "3 MPa", "1 MPa", definition="working pressure")],
        [listed("재질", "SUS304", kind="범주"), listed("압력", "4 MPa"), listed("압력", "4 MPa")],
    ]
    found = [(c.name, c.type, c.definition, c.examples) for c in catalog_specs(items)]
    assert found == [
        ("압력", "범주", None, ["고압"]),
        ("압력", "수치", "working pressure", ["4 MPa", "1 MPa", "2 MPa"]),
        ("재질", "범주", None, ["SUS304"]),
    ]


def test_code_links_names_that_differ_only_in_spacing_and_letter_case():
    run = Link({"Max Pressure": "DIFFERENT"})
    asked = [
        Spec(specName="사용압력", value="1 MPa"),
        Spec(specName="max  pressure", value="1 MPa"),
    ]
    items = [listed("사용 압력"), listed("사용 압력", "고압", kind="범주"), listed("Max Pressure")]
    assert run.run(items, asked=asked) == [
        {("사용 압력", "수치"): "SAME", ("사용 압력", "범주"): "SAME"},
        {("Max Pressure", "수치"): "SAME"},
    ]
    # The model is asked only about the names the code did not link.
    assert sorted(run.names("pick")) == [["Max Pressure"], ["사용 압력", "사용 압력"]]
    assert not run.names("retry")


@pytest.mark.parametrize(
    ("asked", "name", "same"),
    [
        ("RPM", "rpm", True),
        ("ID", "id", True),
        ("3Phase", "3 phase", True),
        ("Flow Rate(LPM)", "flow rate (lpm)", True),
        ("ＯＤ", "od", True),
        ("d1", "d 1", True),
        ("지름 D", "지름D", True),
        ("ØD", "øD", True),
        ("T max", "Tmax", True),
        ("O-Ring Size", "O - ring size", True),
        ("I D", "ID", True),
        # A lone letter in the other case is often another dimension, so the model decides.
        ("T", "t", False),
        ("D1", "d1", False),
        ("지름 D", "지름 d", False),
        ("ØD", "Ød", False),
        ("D(mm)", "d(mm)", False),
        ("Size D", "size d", False),
        ("Tmax", "t max", False),
        ("t max", "Tmax", False),
        ("압력", "압력 범위", False),
    ],
)
def test_names_in_another_letter_case(asked, name, same):
    links = Link().run([listed(name)], asked=[Spec(specName=asked, value="3 mm")])
    assert links == [{(name, "수치"): "SAME"} if same else {}]


def test_same_and_unsure_are_kept_apart_and_different_is_dropped():
    run = Link({"Pressure": "SAME", "압력 범위": "UNSURE", "무게": "DIFFERENT"})
    items = [listed("Pressure"), listed("압력 범위"), listed("무게", "3 kg")]
    links = {("Pressure", "수치"): "SAME", ("압력 범위", "수치"): "UNSURE"}
    assert run.run(items) == [links]
    assert not run.names("retry")


def test_answers_that_are_not_clear_link_nothing():
    run = Link()
    run.verdicts = lambda name, _: [
        {"number": 1, "answer": "same"},
        {"number": 2, "answer": "SAME"},
        {"number": 2, "answer": "UNSURE"},
        {"number": 4, "answer": "SAME"},
        {"number": 0, "answer": "SAME"},
        {"number": 99, "answer": "SAME"},
    ]
    items = [listed(name) for name in ("가", "나", "다", "라")]
    assert run.run(items) == [{("라", "수치"): "SAME"}]


def test_a_small_catalog_needs_no_embedding():
    run = Link({"규격 3": "SAME"})
    names = [f"규격 {n}" for n in range(CANDIDATES)]
    assert run.run([listed(name) for name in names]) == [{("규격 3", "수치"): "SAME"}]
    assert run.names("pick") == [names] and not run.embedded


def test_only_the_closest_specs_are_asked_about():
    names = [f"규격 {n:02}" for n in range(30)]
    items = [listed(name, definition=f"뜻 {name}") for name in names] + [listed("이름뿐")]
    run = Link({"규격 25": "SAME"})
    run.near = {f"뜻 규격 {n}": 1 - n / 100 for n in range(20, 29)} | {"이름뿐": 0.1}
    assert run.run(items) == [{("규격 25", "수치"): "SAME"}]
    # Closest first: the name without a definition, then 28 down to 20.
    assert run.names("pick") == [["이름뿐", *(f"규격 {n}" for n in range(28, 19, -1))]]


def test_each_requested_spec_gets_its_own_candidates_and_links():
    names = [f"규격 {n:02}" for n in range(12)]
    run = Link({"규격 01": "SAME", "규격 02": "UNSURE"})
    asked = [PRESSURE, Spec(specName="규격 01", value="2 mm"), Spec(specName="무게", value="3 kg")]
    links = run.run([listed(name) for name in names], asked=asked)
    both = {("규격 01", "수치"): "SAME", ("규격 02", "수치"): "UNSURE"}
    assert links == [both, both, both]
    assert len(run.embedded) == 1
    assert ["규격 01" in found for found in run.names("pick")].count(False) == 1


def test_an_empty_definition_is_replaced_by_the_name():
    run = Link()
    run.definition = " "
    run.run([listed(f"규격 {n}") for n in range(11)])
    assert run.embedded[0][0] == "사용 압력"


def test_only_specs_without_a_link_are_asked_about_again():
    run = Link({"Pressure": "DIFFERENT", "Size": "DIFFERENT", "무게": "SAME"}, {"Size": "UNSURE"})
    asked = [Spec(specName="구경", value="50A"), Spec(specName="중량", value="3 kg")]
    items = [listed("Pressure"), listed("Size", "50A")]
    assert run.run(items, asked=asked[:1]) == [{("Size", "수치"): "UNSURE"}]
    assert run.names("retry") == run.names("pick") == [["Pressure", "Size"]]
    run.asked.clear()
    assert run.run([*items, listed("무게")], asked=asked) == [{("무게", "수치"): "SAME"}] * 2
    assert not run.names("retry")


def test_the_second_question_keeps_the_closest_candidates():
    run = Link()
    run.near = {"규격 11": 0.0}
    assert run.run([listed(f"규격 {n:02}") for n in range(12)]) == [{}]
    assert run.names("retry") == run.names("pick")
    assert len(run.names("retry")[0]) == CANDIDATES


def test_nothing_linked_after_the_second_question_is_an_empty_result():
    run = Link()
    assert run.run([listed("무게", "3 kg")]) == [{}]
    assert len(run.names("retry")) == 1


@pytest.mark.parametrize(
    ("items", "asked"),
    [([], [PRESSURE]), ([listed("무게")], []), ([listed("사용압력")], [PRESSURE])],
)
def test_the_model_is_not_called_when_nothing_is_open(items, asked):
    run = Link()
    run.run(items, asked=asked)
    assert not run.asked and not run.embedded


def test_the_model_sees_only_the_item_and_specs():
    run = Link()
    run.run([listed("Pressure", "1 MPa", definition="working pressure")])
    request = {"spec_name": "사용 압력", "value": "1 MPa 이상"}
    candidate = {"number": 1, "spec_name": "Pressure", "example_values": ["1 MPa"]}
    assert run.asked == [
        {"item": "볼 밸브", **request},
        {
            "request": request | {"definition": "definition of 사용 압력"},
            "candidates": [candidate | {"definition": "working pressure"}],
        },
        {"item": "볼 밸브", "request": request, "candidates": [candidate]},
    ]


@pytest.mark.parametrize("failing", ["define", "pick", "retry"])
def test_a_failed_step_is_not_an_empty_result(failing):
    class Failing(FixedChatModel):
        def _generate(self, messages, *args, **kwargs):
            if step(json.loads(messages[1].text)) == failing:
                raise RuntimeError("synthetic")
            return super()._generate(messages, *args, **kwargs)

    with pytest.raises(SearchFailed, match="MODEL_ERROR"):
        Link(model=Failing).run([listed("Pressure")])


@pytest.mark.parametrize("fault", ["slow", "short"])
def test_a_failed_embedding_is_not_an_empty_result(monkeypatch, fault):
    async def embed(texts):
        if fault == "slow":
            await asyncio.Event().wait()
        return [[1.0]] * (len(texts) - 1)

    # Only the embedding step runs into this limit, the fixed model answers at once.
    monkeypatch.setattr(item_search, "TIMEOUT", 1)
    run = Link()
    run.linker.embed = embed
    with pytest.raises(SearchFailed if fault == "slow" else ValueError):
        run.run([listed(f"규격 {n}") for n in range(11)])
    assert not run.names("pick")


def test_no_more_than_three_models_run_at_once():
    running, most = 0, 0

    class Counting(FixedChatModel):
        async def _agenerate(self, messages, *args, **kwargs):
            nonlocal running, most
            running += 1
            most = max(most, running)
            await asyncio.sleep(0.01)
            running -= 1
            return await super()._agenerate(messages, *args, **kwargs)

    asked = [Spec(specName=f"요청 {n}", value="1 mm") for n in range(8)]
    Link(model=Counting).run([listed("Pressure")], asked=asked)
    assert most == 3
