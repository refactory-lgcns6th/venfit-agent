"""Swagger must be enough to call every tool. Each documented example is really sent."""

import inspect
import json
import re

import pytest
from fastapi.testclient import TestClient

from .fakes.tools import budget, core, purchasing, quotes, vendors
from .fakes.tools.docs import TOOLS
from .fakes.tools.server import create_app

UUID = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")


@pytest.fixture(scope="module")
def schema(tmp_path_factory):
    with TestClient(create_app(tmp_path_factory.mktemp("docs") / "demo.sqlite")) as api:
        assert api.get("/docs").status_code == 200
        api.get("/openapi.json")
        return api.get("/openapi.json").json()


@pytest.fixture(scope="module")
def operations(schema):
    return {
        op["operationId"]: (method, path, op)
        for path, methods in schema["paths"].items()
        for method, op in methods.items()
        if path.startswith("/tools/v1")
    }


def success(op):
    return next((int(code), r) for code, r in op["responses"].items() if code[0] == "2")


def send(api, method, path, op):
    """Send exactly what Swagger's Execute button would send with the prefilled values."""
    sent = {"path": {}, "query": {}, "header": {}}
    for p in op["parameters"]:
        if "example" in p:
            sent[p["in"]][p["name"]] = p["example"]
    sent["header"]["Authorization"] = "Bearer local-only-" + sent["header"]["X-Agent-Id"]
    body = op.get("requestBody", {}).get("content", {}).get("application/json", {}).get("example")
    return api.request(
        method,
        path.format(**sent["path"]),
        params=sent["query"],
        headers=sent["header"],
        json=body,
    )


def test_every_tool_is_documented(schema, operations):
    assert operations.keys() == TOOLS.keys()
    assert len(operations) == 34
    steps = {tag["name"] for tag in schema["tags"]}
    for name, (_, _, op) in operations.items():
        assert set(op["tags"]) <= steps and op["description"], name
        assert re.match(r"T-\d\d [a-z.-]+ · .*[가-힣]", op["summary"]), name
        assert op["security"] and {"401", "403", "404", "503"} <= op["responses"].keys(), name
        assert all(p.get("description") for p in op["parameters"]), name
        for status, response in op["responses"].items():
            content = response["content"]["application/json"]
            assert "HTTPValidationError" not in json.dumps(content), name
            if status[0] != "2":
                codes = {e["value"]["error"]["code"] for e in content["examples"].values()}
                assert codes and all(code in response["description"] for code in codes), name


def test_every_field_is_described(schema, operations):
    def missing(node, where):
        for key, value in node.get("properties", {}).items():
            if not value.get("description"):
                yield f"{where}.{key}"
            yield from missing(value, f"{where}.{key}")
        if "items" in node:
            yield from missing(node["items"], where + "[]")

    models = {k: v for k, v in schema["components"]["schemas"].items() if "Validation" not in k}
    gaps = [gap for name, model in models.items() for gap in missing(model, name)]
    for name, (_, _, op) in operations.items():
        gaps += missing(success(op)[1]["content"]["application/json"]["schema"], name)
    assert not gaps


def source(function, seen):
    """Source of a route and of every local tool function it calls."""
    if function in seen:
        return ""
    seen.add(function)
    text = inspect.getsource(function)
    module = inspect.getmodule(function)
    called = [getattr(module, name, None) for name in re.findall(r"\b(\w+)\(", text)]
    return text + "".join(
        source(f, seen)
        for f in called
        if inspect.isfunction(f) and f.__module__.startswith(module.__package__)
    )


def test_each_tool_documents_its_own_codes_and_queries(operations):
    routes = [r for m in (budget, purchasing, quotes, vendors) for r in m.router.routes]
    assert len(routes) == len(operations)
    # Runs before every tool as a FastAPI dependency.
    shared = inspect.getsource(core.Session) + inspect.getsource(core.session)
    for route in routes:
        name = f"{route.name}_{route.endpoint.__name__}"
        op = operations[name][2]
        text = shared + source(route.endpoint, set())
        for status, code in re.findall(r'fail\((\d+), "([A-Z_]+)"\)', text):
            assert f"`{code}`" in op["responses"].get(status, {}).get("description", ""), (
                name,
                code,
            )
        query = {p["name"]: p.get("required") for p in op["parameters"] if p["in"] == "query"}
        assert set(re.findall(r'(?:\bq|query_params)\.get\("(\w+)"[,)]', text)) <= query.keys(), (
            name
        )
        if "requestBody" in op or any(query.values()):
            assert "422" in op["responses"], name


def test_token_table_matches_tools(schema, operations):
    row = r"\| `local-only-(\w+)` \| [^|]+ \| ([^|]+) \| ([^|]+) \|"
    table = {
        (agent, tool): as_is
        for agent, example, other in re.findall(row, schema["info"]["description"])
        for as_is, cell in ((True, example), (False, other))
        for tool in cell.split(", ")
        if tool != "-"
    }
    expected = {}
    for name, (method, _, op) in operations.items():
        tool = name.split("_")[0] + (f"({method.upper()})" if name.startswith("T-17") else "")
        header = next(p for p in op["parameters"] if p["name"] == "X-Agent-Id")
        for agent in header["schema"]["enum"]:
            expected[agent, tool] = agent == header["example"]
    assert table == expected


@pytest.mark.parametrize("name", TOOLS)
def test_example_runs_as_documented(operations, tmp_path, name):
    with TestClient(create_app(tmp_path / "demo.sqlite")) as api:
        for step in (*TOOLS[name].after, name):
            method, path, op = operations[step]
            response = send(api, method, path, op)
            status, documented = success(op)
            assert response.status_code == status, (step, response.text)
    expected = documented["content"]["application/json"]["example"]
    # Random IDs differ on every run.
    assert UUID.sub("id", response.text) == UUID.sub(
        "id", json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
    )
