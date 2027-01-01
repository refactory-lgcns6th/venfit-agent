"""Which embeddings each environment gets. Nothing here calls AWS."""

import asyncio
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from venfit_agent.harness import model
from venfit_agent.tools import embedding
from venfit_agent.tools.embedding import embedder

from .fakes.titan import Titan

MODEL = "amazon.titan-embed-text-v2:0"


def embed(texts):
    return asyncio.run(embedder(MODEL)(texts))


def near(a, b):
    first, second = embed([a, b])
    return math.sumprod(first, second)


@pytest.fixture
def laptop(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setitem(sys.modules, "boto3", None)  # Importing it fails.


@pytest.fixture
def titan(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-only")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-only")
    monkeypatch.setenv("AWS_REGION", "us-east-1")  # Never used: the region is fixed.
    client = model.bedrock_client()
    monkeypatch.setattr(embedding, "bedrock_client", lambda: client)
    return lambda *statuses: Titan(client, statuses or (200,))


def test_laptop_vectors_have_the_size_t07_takes_and_never_change(laptop):
    first, again, empty = embed(["볼 밸브 50A", "볼 밸브 50A", ""])
    assert first == again != empty
    assert [len(v) for v in (first, empty)] == [1024, 1024]
    # A vector of zeros has no direction to compare.
    assert all(math.isclose(math.hypot(*v), 1) for v in (first, empty))
    # The same in every process, so runs can be compared.
    assert [n for n, value in enumerate(embed(["a"])[0]) if value] == [209, 915]


def test_server_starts_without_boto3():
    code = "import sys; sys.modules['boto3'] = None; import venfit_agent.main"
    src = str(Path(model.__file__).parents[2])
    subprocess.run([sys.executable, "-c", code], env=os.environ | {"PYTHONPATH": src}, check=True)


def test_laptop_vectors_follow_the_letters(laptop):
    assert math.isclose(near("Ball Valve", "ballvalve"), 1)
    assert near("최고사용압력", "사용압력") > near("최고사용압력", "재질")
    assert embed([]) == []


def test_aws_asks_titan_in_seoul_for_each_text(titan):
    fake = titan()
    texts = ["가" * n for n in range(1, 31)]
    vectors = embed(texts)
    assert [vector[0] for vector in vectors] == [float(n) for n in range(1, 31)]
    assert {len(vector) for vector in vectors} == {1024}
    url = "https://bedrock-runtime.ap-northeast-2.amazonaws.com/model/"
    assert {request.url for request in fake.sent} == {url + MODEL.replace(":", "%3A") + "/invoke"}
    bodies = sorted((json.loads(r.body) for r in fake.sent), key=lambda b: len(b["inputText"]))
    assert bodies == [{"inputText": t, "dimensions": 1024, "normalize": True} for t in texts]


def test_busy_titan_is_asked_again(titan):
    fake = titan(429, 429, 200)
    assert embed(["볼 밸브"])[0][0] == 4.0
    assert len(fake.sent) == 3


def test_failing_titan_stops_the_other_calls(titan):
    fake = titan(403)

    async def run():
        with pytest.raises(Exception) as failed:
            await embedder(MODEL)(["볼 밸브"] * 200)
        # The server keeps running after a failure, so a call left behind would still go out.
        await asyncio.sleep(0.5)
        return type(failed.value).__name__

    assert asyncio.run(run()) == "AccessDeniedException"
    assert len(fake.sent) < 100


@pytest.mark.parametrize("provider", [None, "", "openai", "Anthropic"])
def test_unknown_provider_never_gets_the_laptop_vectors(monkeypatch, provider):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    if provider is not None:
        monkeypatch.setenv("LLM_PROVIDER", provider)
    with pytest.raises(model.LocalModelConfigError, match="LLM_PROVIDER"):
        embedder(MODEL)
