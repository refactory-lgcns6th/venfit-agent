"""Compare one requested spec with catalog values in the spec graph (T-25).

The queries are fixed and request values travel only as parameters. Each value is met, not met or
unknown (None). The graph shape is shared with venfit-central, which loads it:
(ListingItem)-[:HAS_SPEC]->(Spec)-[:HAS_VALUE]->(SpecValue)-[:HAS_NUMBER]->(SpecNumber)
"""

from collections.abc import Collection
from itertools import batched
from typing import Literal

from pydantic import Field

from ..clients.backend import ToolClient
from .rfq_mail import Input, Spec
from .spec_values import Numbers, Requested, is_doubtful, read_request, same_writing

ROWS = 100  # T-25 returns no more; every query returns one row per listing item.
SpecType = Literal["수치", "범주"]


class SpecCheckPending(Exception):
    """The graph did not answer. Not the same as a value that cannot be judged."""


class ItemSpec(Input):
    spec_name: str
    spec_type: SpecType
    definition: str | None = None
    raw_values: list[str]


class ItemSpecs(Input):
    listing_item_id: int
    specs: list[ItemSpec]


class SpecVerdict(Input):
    product_spec_id: int
    evidence_id: int
    raw_value: str
    status: str
    met: bool | None


class ItemVerdicts(Input):
    listing_item_id: int
    # A row without values is a broken reply, not an unknown.
    values: list[SpecVerdict] = Field(min_length=1)


READ_SPECS = f"""MATCH (s:Spec)-[:HAS_VALUE]->(v:SpecValue) WHERE v.listingItemId IN $listingItemIds
WITH v.listingItemId AS listingItemId, s, v.specType AS specType, collect(DISTINCT v.rawValue) AS raw
WITH listingItemId, s, specType, raw ORDER BY s.specName
RETURN listingItemId, collect({{specName: s.specName, specType: specType,
  definition: s.definition, rawValues: raw}}) AS specs LIMIT {ROWS}"""


def _at_least(a: str, b: str) -> str:
    """a >= b, allowing only for unit conversion error."""
    return f"({a} >= {b} - 0.000001 * abs({b}))"


# A temperature or pressure limit ("max. 220 °C") is a usable range, not a single value.
_LIMIT = "n.minValue = n.maxValue AND n.quantity IN ['temperature', 'pressure']"
_NUMBERS = f"""MATCH (s:Spec {{specName: $specName}})-[:HAS_VALUE]->(v:SpecValue)
WHERE v.listingItemId IN $listingItemIds AND v.specType = '수치'
OPTIONAL MATCH (v)-[:HAS_NUMBER]->(n:SpecNumber)
WHERE n.role = '기본값' AND n.quantity = $quantity
WITH v, n,
  CASE WHEN n.bound = 'max' AND {_LIMIT} THEN -1e300 ELSE n.minValue END AS low,
  CASE WHEN n.bound = 'min' AND {_LIMIT} THEN 1e300 ELSE n.maxValue END AS high
ORDER BY n.order
"""
_VALUES = f"""
WITH v, met ORDER BY v.productSpecId
RETURN v.listingItemId AS listingItemId, collect({{productSpecId: v.productSpecId,
  evidenceId: v.evidenceId, rawValue: v.rawValue, status: v.status, met: met}}) AS values LIMIT {ROWS}"""


def _one_number(condition: str) -> str:
    # Options (220/380 V) need one match. Other values with several numbers must agree. collect()
    # drops the unknown ones, so they are counted.
    return (
        _NUMBERS
        + f"WITH v, collect(CASE WHEN n IS NULL THEN null ELSE {condition} END) AS found,"
        + """ count(n) AS numbers
WITH v, CASE WHEN size(found) = 0 OR (v.layout = '치수' AND size(found) > 1) THEN null
  WHEN v.layout = '선택지' AND any(x IN found WHERE x) THEN true
  WHEN size(found) < numbers THEN null
  WHEN all(x IN found WHERE x = found[0]) THEN found[0] ELSE null END AS met"""
        + _VALUES
    )


def _sizes(condition: str) -> str:
    """condition compares one side x of the product with one requested side."""
    in_order = condition.format(x="sides[i]", asked="$lows[i]")
    # 50x40 does not say which side is the width, so another order that fits stays unknown.
    any_order = (
        f"all(asked IN $lows WHERE size([x IN sides WHERE {condition.format(x='x', asked='asked')}])"
        f" >= size([x IN $lows WHERE {condition.format(x='x', asked='asked')}]))"
    )
    return (
        _NUMBERS
        + f"""WITH v, collect(low) AS sides,
  any(n IN collect(n) WHERE n.bound <> '' OR n.minValue <> n.maxValue) AS vague
WITH v, CASE WHEN vague OR v.layout <> '치수' OR size(sides) <> size($lows) THEN null
  WHEN all(i IN range(0, size(sides) - 1) WHERE {in_order}) THEN true
  WHEN {any_order} THEN null ELSE false END AS met"""
        + _VALUES
    )


# A product range (4~20) or limit (45 or less) that only partly fits is unknown.
# shortcut: a maximum counts as what the product can do, so "200 kg or more" is met by "max. 220 kg"
# and "5 ms or more" by "10 ms or less". Tell the two apart once the catalog marks the direction.
ONE_NUMBER = {
    "이상": _one_number(
        f"CASE WHEN {_at_least('low', '$low')} THEN true WHEN {_at_least('high', '$low')} "
        "THEN (CASE WHEN n.bound = 'max' THEN true ELSE null END) "
        "WHEN n.bound = 'min' THEN null ELSE false END"
    ),
    "이하": _one_number(
        f"CASE WHEN {_at_least('$low', 'high')} "
        "THEN (CASE WHEN n.bound = 'min' THEN null ELSE true END) "
        f"WHEN {_at_least('$low', 'low')} THEN null ELSE false END"
    ),
    "같음": _one_number(
        f"CASE WHEN {_at_least('$low', 'low')} AND {_at_least('high', '$low')} THEN true "
        "WHEN n.bound = 'max' AND $low < low OR n.bound = 'min' AND $low > high THEN null "
        "ELSE false END"
    ),
}
# The product must cover the whole requested range. A single value cannot tell, nor can a limit
# whose other end is not written.
RANGE = _one_number(
    f"CASE WHEN low = high THEN null WHEN NOT {_at_least('high', '$low')} "
    f"OR NOT {_at_least('$high', 'low')} THEN false "
    f"WHEN {_at_least('$low', 'low')} AND {_at_least('high', '$high')} "
    "AND n.minValue = low AND n.maxValue = high THEN true ELSE null END"
)
WITHIN = _one_number(
    f"CASE WHEN {_at_least('$high', 'high')} AND {_at_least('low', '$low')} "
    "THEN (CASE WHEN n.bound = 'min' THEN null ELSE true END) ELSE false END"
)
SIZES = {
    "이상": _sizes(_at_least("{x}", "{asked}")),
    "이하": _sizes(_at_least("{asked}", "{x}")),
    "같음": _sizes(f"({_at_least('{asked}', '{x}')} AND {_at_least('{x}', '{asked}')})"),
}


# Text values are only read here. Python compares the writing, and the rest stays unknown.
TEXT = (
    """MATCH (s:Spec {specName: $specName})-[:HAS_VALUE]->(v:SpecValue)
WHERE v.listingItemId IN $listingItemIds AND v.specType = '범주'
WITH v, null AS met"""
    + _VALUES
)


def number_query(requested: Requested, numbers: Numbers | None) -> tuple[str, dict]:
    spans = numbers.spans if numbers else ((0.0, 0.0),)
    low, high = spans[0]
    if len(spans) > 1:
        query = SIZES[requested.op]
    elif low == high:
        query = ONE_NUMBER[requested.op]
    elif requested.op == "이하":
        query = WITHIN
    else:
        query = RANGE
    return query, {
        # Null matches no number, so an unreadable request leaves every value unknown.
        "quantity": numbers.quantity if numbers else None,
        "low": low,
        "high": high,
        "lows": [low for low, _ in spans],
    }


async def _ask[Row: Input](
    tools: ToolClient,
    caller: dict[str, str],
    row: type[Row],
    query: str,
    parameters: dict,
    item_ids: Collection[int],
) -> list[Row]:
    rows = []
    for ids in batched(sorted(set(item_ids)), ROWS, strict=False):
        payload = {"query": query, "parameters": parameters | {"listingItemIds": list(ids)}}
        data = (await tools.call("POST", "/graph/query", **caller, payload=payload))["data"]
        if data["verification"] == "PENDING":
            raise SpecCheckPending
        if data["verification"] != "DONE":
            raise ValueError("그래프 응답을 확인하세요.")
        rows += [row.model_validate(found) for found in data["rows"]]
    return rows


async def read_item_specs(
    tools: ToolClient, caller: dict[str, str], item_ids: Collection[int]
) -> dict[int, list[ItemSpec]]:
    """The specs written on each listing item. An item without specs is left out."""
    rows = await _ask(tools, caller, ItemSpecs, READ_SPECS, {}, item_ids)
    return {row.listing_item_id: row.specs for row in rows}


async def compare_spec(
    tools: ToolClient,
    caller: dict[str, str],
    asked: Spec,
    spec_name: str,
    spec_type: SpecType,
    item_ids: Collection[int],
) -> dict[int, list[SpecVerdict]]:
    """Judge the values of one catalog spec. An item without that spec is left out."""
    requested = read_request(asked)

    async def judge(query: str, parameters: dict, ids: Collection[int]):
        parameters = parameters | {"specName": spec_name}
        rows = await _ask(tools, caller, ItemVerdicts, query, parameters, ids)
        return {row.listing_item_id: row.values for row in rows}

    if spec_type == "범주":
        found = await judge(TEXT, {}, item_ids)
        return {item: [_check_text(v, requested) for v in vs] for item, vs in found.items()}
    first = requested.numbers or requested.nominal
    found = await judge(*number_query(requested, first), item_ids)
    unknown = [i for i, values in found.items() if all(v.met is None for v in values)]
    if requested.nominal and requested.nominal != first and unknown:
        found |= await judge(*number_query(requested, requested.nominal), unknown)
    return {
        item: [_check_number(v, requested, spec_name) for v in vs] for item, vs in found.items()
    }


def _check_number(value: SpecVerdict, requested: Requested, name: str) -> SpecVerdict:
    if value.met is None or not is_doubtful(requested, name, value.raw_value, value.met):
        return value
    return value.model_copy(update={"met": None})


def _check_text(value: SpecVerdict, requested: Requested) -> SpecVerdict:
    """Only the same writing is met. Anything else needs a reader, so code never says not met."""
    text, op = requested.text, requested.op
    writings = [text] if op == "같음" else [text, f"{text} {op}"]
    same = bool(text) and any(same_writing(writing, value.raw_value) for writing in writings)
    return value.model_copy(update={"met": same or None})
