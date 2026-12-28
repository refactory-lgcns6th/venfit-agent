"""Swagger must be enough to call every tool. Each documented example is really sent."""

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from .fakes.tools.docs import TOOLS
from .fakes.tools.server import create_app

SOURCES = "".join(
    (Path(__file__).parent / "fakes" / "tools" / name).read_text(encoding="utf-8")
    for name in ("budget.py", "core.py", "purchasing.py", "quotes.py", "vendors.py")
)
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


def test_docs_cover_codes_and_queries_in_source(operations):
    documented = json.dumps([op for _, _, op in operations.values()], ensure_ascii=False)
    assert all(code in documented for code in re.findall(r'fail\(\d+, "([A-Z_]+)"\)', SOURCES))
    queries = {p["name"] for _, _, op in operations.values() for p in op["parameters"]}
    assert set(re.findall(r'(?:\bq|query_params)\.get\("(\w+)"[,)]', SOURCES)) <= queries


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
