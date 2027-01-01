"""Recommend vendors for one line: criteria (T-28), listings of the item, then evaluation."""

import os
from uuid import UUID

from ..clients.backend import ToolClient
from ..harness import RunContext
from .item_search import ItemSearch, SearchFailed, find_items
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


async def read_criteria(tools: ToolClient, scope: RunContext, eval_run_id: UUID) -> list[Criterion]:
    path = f"/purchase-request-lines/{scope.purchase_request_line_id}/recommendation"
    found = await tools.request(scope, "GET", path, params={"evalRunId": str(eval_run_id)})
    saved = Saved.model_validate(found["data"])
    if [run.eval_run_id for run in saved.runs] != [eval_run_id]:
        raise RecommendationFailed("EVALUATION_MISMATCH")
    return saved.runs[0].criteria


async def recommend(
    search: ItemSearch | None,
    tools: ToolClient,
    scope: RunContext,
    eval_run_id: UUID,
    item_name: str,
) -> None:
    """search is None until the service has an embedding model to call."""
    embedding_model = os.getenv("TERM_EMBEDDING_MODEL_ID")
    if not embedding_model or not search:
        raise RecommendationFailed("EMBEDDING_MODEL_MISSING")
    criteria = await read_criteria(tools, scope, eval_run_id)
    specs = [c.value for c in criteria if c.meta_code == "product_spec"]
    try:
        found, _ = await find_items(search, tools, scope, item_name, specs, embedding_model)
    except SearchFailed as exc:
        raise RecommendationFailed(str(exc)) from None
    # The backend closes a DONE run without saved vendors as "no vendor fits". That is true only
    # when the search found nothing. Listings the model turned down still need the evaluation.
    if any(vendor.matched_items for vendor in found):
        raise RecommendationFailed("EVALUATION_NOT_IMPLEMENTED")
