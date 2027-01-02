"""Judge the criteria other than specs, such as capability and stability, for every vendor."""

from collections.abc import Iterable

from .rfq_mail import Input
from .spec_match import SpecResult


class Criterion(Input):
    criterion_key: str
    is_required: bool
    meta_code: str | None = None
    value: object = None


def judge_vendors(
    criteria: list[Criterion], vendor_ids: Iterable[int]
) -> dict[int, list[SpecResult]]:
    """One judgment per criterion for each vendor, in order."""
    # shortcut: nothing is evaluated yet, so every criterion is saved as not tried.
    # The model judges them here from the evidence of the vendor (SUP-02).
    not_tried = SpecResult("UNKNOWN", "아직 확인하지 않음", unknown_reason="NOT_TRIED")
    return {v: [not_tried for _ in criteria] for v in vendor_ids}
