"""Recommend vendors for one line: criteria (T-28), candidates (T-07), then evaluation."""

import os
from uuid import UUID

from ..clients.backend import ToolClient
from .rfq_mail import Input


class RecommendationFailed(Exception):
    """The evaluation did not finish. The message is the reason and never holds business data."""


class Criterion(Input):
    criterion_key: str
    meta_code: str | None = None
    value: object = None


class Evaluation(Input):
    """The part of a T-28 run the recommendation needs."""

    eval_run_id: UUID
    criteria: list[Criterion]


class Saved(Input):
    runs: list[Evaluation]


class Found(Input):
    """T-07. A missing list is an error, not zero candidates."""

    candidates: list[dict[str, object]]


async def read_criteria(
    tools: ToolClient, caller: dict[str, str], eval_run_id: UUID
) -> list[Criterion]:
    path = f"/purchase-request-lines/{caller['line_id']}/recommendation"
    found = await tools.call("GET", path, **caller, params={"evalRunId": str(eval_run_id)})
    saved = Saved.model_validate(found["data"])
    if [run.eval_run_id for run in saved.runs] != [eval_run_id]:
        raise RecommendationFailed("EVALUATION_MISMATCH")
    return saved.runs[0].criteria


async def find_candidates(
    tools: ToolClient,
    caller: dict[str, str],
    item_name: str,
    criteria: list[Criterion],
    embedding_model: str,
) -> list[dict[str, object]]:
    specs = [c.value for c in criteria if c.meta_code == "product_spec"]
    # shortcut: only the local mock T-07 finds vendors by category; send terms with embeddings
    # before calling the real one.
    payload = {
        "purchaseRequestLineId": caller["line_id"],
        "specs": {"category": [item_name], "specList": specs},
        "terms": [],
        "embeddingModelId": embedding_model,
    }
    found = await tools.call("POST", "/vendors/candidates", **caller, payload=payload)
    return Found.model_validate(found["data"]).candidates


async def recommend(
    tools: ToolClient, caller: dict[str, str], eval_run_id: UUID, item_name: str
) -> None:
    embedding_model = os.getenv("TERM_EMBEDDING_MODEL_ID")
    if not embedding_model:
        raise RecommendationFailed("EMBEDDING_MODEL_MISSING")
    criteria = await read_criteria(tools, caller, eval_run_id)
    found = await find_candidates(tools, caller, item_name, criteria, embedding_model)
    # The backend closes a DONE run without saved vendors as "no vendor fits". Zero candidates
    # may end as DONE once find_candidates sends embeddings; until then the search proves nothing.
    raise RecommendationFailed(
        "EVALUATION_NOT_IMPLEMENTED" if found else "CANDIDATE_SEARCH_NOT_READY"
    )
