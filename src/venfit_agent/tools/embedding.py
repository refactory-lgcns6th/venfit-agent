"""Embeddings for the vendor recommendation: Titan on AWS, made-up vectors on a laptop."""

import asyncio
import json
import math
import os
from itertools import pairwise
from zlib import crc32

from ..harness.model import LocalModelConfigError, bedrock_client
from .item_search import Embed, run_all

DIMENSIONS = 1024  # T-07 refuses any other size.
CALLS = 10  # Titan takes one text per call. This many connections are open at once.


def _letters(text: str) -> list[float]:
    """Texts that share letter pairs are near each other. This says nothing about meaning."""
    vector = [0.0] * DIMENSIONS
    for pair in pairwise(f" {''.join(text.split()).casefold()} "):
        vector[crc32("".join(pair).encode()) % DIMENSIONS] += 1
    length = math.hypot(*vector)
    return [value / length for value in vector]


async def fake(texts: list[str]) -> list[list[float]]:
    return [_letters(text) for text in texts]


def titan(model_id: str) -> Embed:
    client = bedrock_client()

    def call(text: str) -> list[float]:
        # The stored vectors were made with these options.
        body = {"inputText": text, "dimensions": DIMENSIONS, "normalize": True}
        answer = client.invoke_model(
            modelId=model_id,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(body),
        )
        return json.loads(answer["body"].read())["embedding"]

    async def embed(texts: list[str]) -> list[list[float]]:
        slots = asyncio.Semaphore(CALLS)

        async def one(text: str) -> list[float]:
            async with slots:
                return await asyncio.to_thread(call, text)

        return await run_all(map(one, texts))

    return embed


def embedder(model_id: str) -> Embed:
    """Only a laptop gets the made-up vectors. A missing or unknown provider is an error."""
    match os.getenv("LLM_PROVIDER"):
        case "anthropic":
            return fake
        case "bedrock":
            return titan(model_id)
    raise LocalModelConfigError("LLM_PROVIDER")
