"""Shared by R-01~R-03: error envelope and backend caller verification."""

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from venfit_agent.service import install_errors


class Sample(BaseModel, extra="forbid"):
    text: str


def test_run_apis_share_the_error_envelope():
    app = FastAPI()
    install_errors(app)

    @app.post("/agent/v1/sample")
    @app.post("/other")
    def sample(body: Sample): ...

    with TestClient(app) as client:
        response = client.post("/agent/v1/sample", json={"private": "원문"})
        other = client.post("/other", json={})
    error = response.json()["error"]
    assert response.status_code == 422 and error["code"] == "VALIDATION_FAILED"
    assert error["traceId"] == response.headers["x-trace-id"]
    assert "private" not in response.text and "원문" not in response.text
    assert other.status_code == 422 and "detail" in other.json()
