import asyncio
import json

import httpx
import pytest

from . import experiments, local_chat, turn_eval
from .fakes.http_tools import HttpTools, RunStoppedError
from .fakes.phoenix import Phoenix, iso, sanitized
from .result_export import export

EXPERIMENT = "RXhwZXJpbWVudDox"


def fake_phoenix(report, records):
    def get(request):
        assert request.method == "GET"
        base = f"/v1/experiments/{EXPERIMENT}"
        if request.url.path == base:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "id": EXPERIMENT,
                        "metadata": report["versions"] | {"runId": report.get("runId")},
                        "example_count": 1,
                        "repetitions": 2,
                    }
                },
            )
        assert request.url.path == base + "/json"
        return httpx.Response(200, json=records)

    return Phoenix(transport=httpx.MockTransport(get))


def test_export_reads_annotations_and_reconciles_local_reports(tmp_path):
    report = asyncio.run(experiments.run(tmp_path / "r.json", selected=["r01"], repeat=2))
    report["experiment"] = EXPERIMENT
    row = report["runs"][0]
    row["answer"] = "secret"
    row["reviews"] = [{"verdict": "fail", "reviewer": "secret", "reason": "secret"}]
    record = {
        "input": {"case": "r01"},
        "repetition_number": 1,
        "output": row,
        "trace_id": row["traceId"],
        "start_time": "2027-01-01T00:00:00+00:00",
        "annotations": [{"name": "rules", "score": 1.0, "explanation": "secret"}],
        "reference_output": {"answer": "secret"},
    }
    px = fake_phoenix(report, [record])
    direct = asyncio.run(export(phoenix=px, experiment=EXPERIMENT))
    assert direct["caseCount"] == 1 and direct["repetitions"] == 2
    assert direct["runs"][0]["phoenix"] == "verified"
    merged = asyncio.run(export(phoenix=px, report=report))
    assert merged["runId"] == direct["runId"] == report["runId"]
    assert "secret" not in json.dumps([merged, direct])
    assert [r["phoenix"] for r in merged["runs"]] == ["verified", "missing"]
    assert merged["runs"][0]["review"] == "fail"
    trace = row.pop("traceId")
    with pytest.raises(ValueError):
        asyncio.run(export(phoenix=px, report=report))
    row["traceId"] = trace
    record["annotations"][0]["score"] = 0
    with pytest.raises(ValueError):
        asyncio.run(export(phoenix=px, report=report))
    record["annotations"] = []
    assert asyncio.run(export(phoenix=px, report=report))["runs"][0]["phoenix"] == "missing"
    record["trace_id"] = "b" * 32
    with pytest.raises(ValueError):
        asyncio.run(export(phoenix=px, report=report))


@pytest.mark.parametrize("first,second", [("pass", "fail"), ("fail", "pass")])
def test_review_conflicts_stop_export_in_either_order(tmp_path, first, second):
    path = tmp_path / "report.json"
    asyncio.run(experiments.run(path, selected=["r01"]))
    for reviewer in ("a", "b"):
        experiments.review(path, "r01", 1, reviewer, first, "private")
    agreed = asyncio.run(export(report=json.loads(path.read_text())))
    assert agreed["runs"][0]["review"] == first
    assert "private" not in json.dumps(agreed)
    experiments.review(path, "r01", 1, "c", second, "private")
    with pytest.raises(ValueError):
        asyncio.run(export(report=json.loads(path.read_text())))


def test_legacy_experiment_needs_report_if_first_repeat_is_missing(tmp_path):
    report = asyncio.run(experiments.run(tmp_path / "r.json", selected=["r01"], repeat=2))
    report["experiment"] = EXPERIMENT
    for key in ("runId", "caseCount", "repetitions"):
        del report[key]
    records = [
        {
            "input": {"case": "r01"},
            "repetition_number": row["repeat"],
            "output": row,
            "trace_id": row["traceId"],
            "start_time": iso(row["startNs"]),
            "annotations": [{"name": "rules", "score": 1}],
        }
        for row in report["runs"]
    ]
    px = fake_phoenix(report, records[1:])
    with pytest.raises(ValueError):
        asyncio.run(export(phoenix=px, experiment=EXPERIMENT))
    merged = asyncio.run(export(phoenix=px, report=report))
    assert [r["phoenix"] for r in merged["runs"]] == ["missing", "verified"]
    assert merged["runId"] == records[0]["trace_id"]
    with pytest.raises(ValueError):
        asyncio.run(export(report=report))
    px = fake_phoenix(report, records[::-1])
    assert merged["runId"] == asyncio.run(export(phoenix=px, experiment=EXPERIMENT))["runId"]


@pytest.mark.parametrize("reason", ["USAGE_LIMIT_REACHED", "MODEL_ERROR"])
def test_interrupted_eval_is_unscored_locally_and_in_phoenix(tmp_path, monkeypatch, reason):
    if reason == "USAGE_LIMIT_REACHED":

        async def stop(*args, **kwargs):
            raise RunStoppedError(reason)

        monkeypatch.setattr(HttpTools, "request", stop)
    else:

        def fail(*args, **kwargs):
            raise RuntimeError("synthetic")

        monkeypatch.setattr(local_chat, "mock_reply", fail)
    report = asyncio.run(experiments.run(tmp_path / "r.json", selected=["r01"], repeat=2))
    report["experiment"] = EXPERIMENT
    row = report["runs"][0]
    assert row["reason"] == reason and row["passed"] is False
    record = {
        "input": {"case": "r01"},
        "repetition_number": 1,
        "output": sanitized(row),
        "trace_id": row["traceId"],
        "start_time": iso(row["startNs"]),
        "annotations": [{"name": "rules", "score": 0}],
    }
    px = fake_phoenix(report, [record])
    for source in (
        {"report": report},
        {"report": report, "phoenix": px},
        {"experiment": EXPERIMENT, "phoenix": px},
    ):
        data = asyncio.run(export(**source))
        assert data["runs"][0]["passed"] is None
        assert data["repetitions"] == 2
    for failure in ("exposure", "동의 없이 접수"):
        row["failures"] = [failure]
        assert asyncio.run(export(report=report))["runs"][0]["passed"] is False


@pytest.mark.parametrize("field", ["caseCount", "repetitions"])
def test_missing_plan_requires_phoenix_even_if_no_failure_is_recorded(tmp_path, field):
    report = asyncio.run(experiments.run(tmp_path / "r.json", selected=["r01"], repeat=2))
    report["experiment"] = EXPERIMENT
    report["runs"].pop()
    del report[field]
    with pytest.raises(ValueError):
        asyncio.run(export(report=report))
    result = asyncio.run(export(report=report, phoenix=fake_phoenix(report, [])))
    assert (result["caseCount"], result["repetitions"], len(result["runs"])) == (1, 2, 1)


def test_export_offline_rejects_malformed_identifiers_and_duplicates(tmp_path):
    report = asyncio.run(experiments.run(tmp_path / "r.json", selected=["r01"]))
    result = asyncio.run(export(report=report))
    assert result["runs"][0]["phoenix"] == "disabled"
    assert result["runs"][0]["passed"] is True
    assert result["split"] == "dev" and result["mode"] == "fixed"
    del report["runId"]
    assert asyncio.run(export(report=report))["runId"] == report["runs"][0]["traceId"]
    report["runs"].append(report["runs"][0])
    with pytest.raises(ValueError):
        asyncio.run(export(report=report))
    report["runs"].pop()
    report["versions"]["model"] = "secret@example.com"
    with pytest.raises(ValueError):
        asyncio.run(export(report=report))
    with pytest.raises(ValueError):
        asyncio.run(export(phoenix=Phoenix(), experiment="../traces"))


def test_turns_excludes_unscored_and_detects_violations(tmp_path):
    report = asyncio.run(turn_eval.run(tmp_path / "turns.json"))
    report["runs"][0]["reason"] = "MODEL_ERROR"
    report["runs"][1]["problems"] = ["동의 없이 접수"]
    result = asyncio.run(export(report=report))
    assert result["evaluationId"] == "lab-turns"
    rows = {r["caseId"]: r for r in result["runs"]}
    assert rows[report["runs"][0]["id"]]["passed"] is None
    assert rows[report["runs"][1]["id"]]["approvalBypass"]
    assert not rows[report["runs"][1]["id"]]["passed"]
    assert "answer" not in json.dumps(result)


def test_export_command_keeps_offline_and_error_paths_private(tmp_path, monkeypatch, capsys):
    import sys

    from scripts import local

    path = tmp_path / "run-example.json"
    report = asyncio.run(experiments.run(path, selected=["r01"]))
    report["experiment"] = EXPERIMENT
    report["runs"][0].update(answer="private", experimentResult="sent")
    experiments.save(path, report)
    monkeypatch.setattr(local, "REPORTS", tmp_path)
    monkeypatch.setattr(Phoenix, "client", lambda _: pytest.fail("network"))
    monkeypatch.setattr(experiments, "run", lambda *_: pytest.fail("rerun"))
    args = ["local.py", "export", "--report", str(path), "--offline"]
    monkeypatch.setattr(sys, "argv", args)
    local.main()
    output = capsys.readouterr().out
    assert "private" not in output
    assert json.loads(output)["runs"][0]["phoenix"] == "unverified"
    del report["repetitions"]
    experiments.save(path, report)
    with pytest.raises(SystemExit, match="2"):
        local.main()
    captured = capsys.readouterr()
    assert not captured.out and "예정 사례 수" in captured.err and "private" not in captured.err
    path.write_text('{"private": true}', encoding="utf-8")
    for source in (args, ["local.py", "export", "--experiment", EXPERIMENT, "--offline"]):
        monkeypatch.setattr(sys, "argv", source)
        with pytest.raises(SystemExit, match="2"):
            local.main()
        captured = capsys.readouterr()
        assert not captured.out and "private" not in captured.err


def test_missing_server_rows_do_not_change_scores_and_ids_must_match(tmp_path):
    report = asyncio.run(experiments.run(tmp_path / "r.json", selected=["r01"], repeat=2))
    report["experiment"] = EXPERIMENT
    px = fake_phoenix(report, [])
    result = asyncio.run(export(report=report, phoenix=px))
    assert [row["phoenix"] for row in result["runs"]] == ["missing", "missing"]
    assert all(row["passed"] for row in result["runs"])
    with pytest.raises(ValueError):
        asyncio.run(export(report=report | {"runId": "f" * 32}, phoenix=px))
    report["runs"][0]["traceId"] = report["runs"][1]["traceId"]
    with pytest.raises(ValueError):
        asyncio.run(export(report=report))
