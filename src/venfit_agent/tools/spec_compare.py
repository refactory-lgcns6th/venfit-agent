"""Compare one requested spec with catalog values in the spec graph (T-25).

The queries are fixed and request values travel only as parameters. Each value is met, not met or
unknown (None). The graph shape is shared with venfit-central, which loads it:
(ListingItem)-[:HAS_SPEC]->(Spec)-[:HAS_VALUE]->(SpecValue)-[:HAS_NUMBER]->(SpecNumber)
"""

import re
from collections.abc import Collection
from itertools import batched
from typing import Literal

from pydantic import Field

from ..clients.backend import ToolClient
from .rfq_mail import Input, Spec
from .spec_values import (
    Numbers,
    Requested,
    current_kinds,
    has_other_comparison,
    normalize_text,
    read_request,
    read_text,
)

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
    """a >= b, treating a difference within 0.1% as equal."""
    return f"({a} >= {b} - 0.001 * abs({b}))"


# A temperature or pressure limit ("max. 220 °C") is a usable range, not a single value.
_LIMIT = "n.quantity IN ['temperature', 'pressure']"
_NUMBERS = f"""MATCH (s:Spec {{specName: $specName}})-[:HAS_VALUE]->(v:SpecValue)
WHERE v.listingItemId IN $listingItemIds AND v.specType = '수치'
OPTIONAL MATCH (v)-[:HAS_NUMBER]->(n:SpecNumber)
WHERE n.role = '기본값' AND n.quantity = $quantity AND v.status <> '단위 모름' AND ($quantity <> ''
  OR ($unitText <> '' AND replace(replace(replace(toLower(s.specName), ' ', ''), '[', '('), ']', ')')
    CONTAINS '(' + $unitText + ')')
  OR ($unitText = '' AND NOT s.specName CONTAINS '(' AND NOT s.specName CONTAINS '['))
WITH v, n,
  CASE WHEN n.bound = 'max' AND {_LIMIT} THEN -1e300 ELSE n.minValue END AS low,
  CASE WHEN n.bound = 'min' AND {_LIMIT} THEN 1e300 ELSE n.maxValue END AS high
ORDER BY n.order
"""
_VALUES = f"""
WITH v, met ORDER BY v.productSpecId
RETURN v.listingItemId AS listingItemId, collect({{productSpecId: v.productSpecId,
  evidenceId: v.evidenceId, rawValue: v.rawValue, status: v.status, met: met}}) AS values LIMIT {ROWS}"""


# ±1 % says how far a value may be off, so it is not a range that holds 0.5 %.
_TOLERANCE = "(NOT $tolerance AND v.rawValue CONTAINS '±' AND low = -high AND high > 0)"


def _one_number(condition: str) -> str:
    # collect() leaves out null, so each result is wrapped to keep the unknown ones.
    # Options (220/380 V) need one match. Other values with several numbers must agree.
    return (
        _NUMBERS
        + "WITH v, collect(CASE WHEN n IS NULL THEN null "
        + f"WHEN {_TOLERANCE} THEN {{met: null}} ELSE {{met: {condition}}} END) AS all"
        + "\nWITH v, [one IN all | one.met] AS found"
        + """
WITH v, CASE WHEN size(found) = 0 THEN null
  WHEN v.layout = '선택지' AND any(x IN found WHERE x) THEN true
  WHEN all(x IN found WHERE x = found[0]) THEN found[0] ELSE null END AS met"""
        + _VALUES
    )


def _sizes(condition: str) -> str:
    return (
        _NUMBERS
        + f"""WITH v, collect(low) AS lows, collect(high) AS highs
WITH v, CASE WHEN size(lows) = 0 OR v.layout <> '치수' THEN null
  WHEN any(i IN range(0, size(lows) - 1) WHERE i < size($lows) AND NOT {condition}) THEN false
  WHEN size(lows) <> size($lows) THEN null ELSE true END AS met"""
        + _VALUES
    )


ONE_NUMBER = {
    "이상": _one_number(_at_least("high", "$low")),
    "이하": _one_number(_at_least("$low", "low")),
    "같음": _one_number(f"({_at_least('$low', 'low')} AND {_at_least('high', '$low')})"),
}
# The product must cover the whole requested range; a single value cannot tell.
RANGE = _one_number(
    f"CASE WHEN low = high THEN null "
    f"ELSE ({_at_least('$low', 'low')} AND {_at_least('high', '$high')}) END"
)
WITHIN = _one_number(f"({_at_least('$high', 'high')} AND {_at_least('low', '$low')})")
SAME_TOLERANCE = _one_number(
    f"CASE WHEN {_at_least('$high', 'high')} AND {_at_least('high', '$high')} "
    f"AND low = -high THEN true ELSE null END"
)
SIZES = {
    "이상": _sizes(_at_least("highs[i]", "$lows[i]")),
    "이하": _sizes(_at_least("$lows[i]", "lows[i]")),
    "같음": _sizes(f"({_at_least('$lows[i]', 'lows[i]')} AND {_at_least('highs[i]', '$lows[i]')})"),
}


def _ip(op: str) -> str:
    """Both digits of an IP rating must hold: IP65 is not at least IP56."""
    n, x = "toInteger(n.minValue)", "toInteger(x.minValue)"
    return f"(x.quantity <> 'ip' OR ({n} / 10 {op} {x} / 10 AND {n} % 10 {op} {x} % 10))"


# Sides of a size are compared in order, and a single length never with a size.
_SAME = """n.quantity = x.quantity AND (x.quantity <> 'length'
    OR (x.position IS NULL AND v.layout <> '치수')
    OR (x.position IS NOT NULL AND v.layout = '치수' AND n.order = x.position))"""


# "최대 1500 rpm" answers "1000 rpm 이상", and 최소 answers 이하. Any other word that only one side
# has leaves the value unknown: it may limit, deny or narrow it, or be in another language.
_ANSWERED = {"이상": ["최대", "max"], "이하": ["최소", "min"], "같음": []}
# In "AC220V / DC24V" nothing tells which voltage belongs to which current.
_MIXED_CURRENT = "v.rawValue =~ '(?is).*(ac|dc).*[0-9].*(ac|dc).*'"


def _text(op: str, condition: str) -> str:
    # "mixed" is a value such as 입력 10 W 출력 5 W: which number belongs to which word is lost.
    within = f"{_at_least('x.maxValue', 'n.maxValue')} AND {_at_least('n.minValue', 'x.minValue')}"
    same = f"{within} AND {_at_least('n.maxValue', 'x.maxValue')}"
    tolerance = within if op == "이하" else same
    return (
        f"""MATCH (s:Spec {{specName: $specName}})-[:HAS_VALUE]->(v:SpecValue)
WHERE v.listingItemId IN $listingItemIds AND v.specType = '범주'
WITH v, [(v)-[:HAS_NUMBER]->(n:SpecNumber) |
  n {{.quantity, .minValue, .maxValue, .order}}] AS numbers
WITH v, [x IN $numbers | CASE
    WHEN x.tolerance THEN
      CASE WHEN any(n IN numbers WHERE {_SAME} AND n.minValue < n.maxValue AND {tolerance})
      THEN true ELSE null END
    WHEN none(n IN numbers WHERE {_SAME}) THEN null
    WHEN any(n IN numbers WHERE {_SAME} AND n.minValue = -n.maxValue AND n.maxValue > 0
      AND v.rawValue CONTAINS '±') THEN null
    WHEN any(n IN numbers WHERE {_SAME} AND {condition}) THEN true
    WHEN x.minValue < x.maxValue AND any(n IN numbers WHERE {_SAME} AND n.minValue = n.maxValue)
    THEN null ELSE false END]
  + CASE WHEN $sides > 0 AND v.layout = '치수' AND size(numbers) <> $sides THEN [null] ELSE [] END
  AS found, numbers,
  [w IN v.words WHERE NOT any(a IN $answered WHERE w STARTS WITH a)
    AND (w IN $words OR NOT w IN ['ac', 'dc'])] AS said
WITH v, found, size(said) = size($words) AND all(w IN $words WHERE w IN said)
    AND (none(w IN $words WHERE w =~ '.*[0-9].*') OR said = $words) AS agreed,
  size([w IN said WHERE NOT w IN ['ac', 'dc']]) > 1 AND v.layout <> '치수'
    AND any(n IN numbers WHERE size([m IN numbers WHERE m.quantity = n.quantity]) > 1) AS mixed
WITH v, CASE WHEN v.norm IN $norms THEN true
  WHEN NOT agreed OR mixed THEN null
  WHEN any(w IN $words WHERE w IN ['ac', 'dc']) AND {_MIXED_CURRENT} THEN null
  WHEN any(x IN found WHERE NOT x) THEN false
  WHEN any(x IN found WHERE x IS NULL) OR size(found) + size($words) = 0 THEN null
  ELSE true END AS met"""
        + _VALUES
    )


TEXT = {
    "같음": _text(
        "같음",
        f"{_at_least('x.minValue', 'n.minValue')} AND {_at_least('n.maxValue', 'x.maxValue')}",
    ),
    "이상": _text("이상", f"{_at_least('n.maxValue', 'x.minValue')} AND {_ip('>=')}"),
    "이하": _text("이하", f"{_at_least('x.maxValue', 'n.minValue')} AND {_ip('<=')}"),
}


def number_query(requested: Requested, numbers: Numbers | None) -> tuple[str, dict]:
    spans = numbers.spans if numbers else ((0.0, 0.0),)
    low, high = spans[0]
    if len(spans) > 1:
        query = SIZES[requested.op]
    elif low == high:
        query = ONE_NUMBER[requested.op]
    elif requested.op == "이하" and abs(low + high) <= 1e-9 * abs(high):
        query = WITHIN
    elif "±" in requested.text:
        query = SAME_TOLERANCE
    else:
        query = RANGE
    return query, {
        # Null matches no number, so an unreadable request leaves every value unknown.
        "quantity": numbers.quantity if numbers else None,
        "unitText": numbers.unit_text if numbers else "",
        "low": low,
        "high": high,
        "lows": [low for low, _ in spans],
        "tolerance": "±" in requested.text,
    }


def text_query(requested: Requested, spec_name: str) -> tuple[str, dict]:
    numbers, words = read_text(spec_name, requested.text)
    if has_other_comparison(requested.text):
        numbers, words = [], [requested.text]  # Only the same writing can be judged.
    same = {normalize_text(requested.text), normalize_text(requested.text + requested.op)}
    return TEXT[requested.op], {
        "norms": sorted(same - {"", "같음"}),
        "words": words,
        "answered": _ANSWERED[requested.op],
        "sides": sum(n.position is not None for n in numbers),
        "numbers": [
            {
                "quantity": n.quantity,
                "minValue": n.low,
                "maxValue": n.high,
                "position": n.position,
                "tolerance": "±" in requested.text and n.low == -n.high,
            }
            for n in numbers
        ],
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
        return await judge(*text_query(requested, spec_name), item_ids)
    first = requested.numbers or requested.nominal
    found = await judge(*number_query(requested, first), item_ids)
    unproven = (None, False) if requested.pipe else (None,)
    unknown = [i for i, values in found.items() if all(v.met in unproven for v in values)]
    if requested.nominal and requested.nominal != first:
        if unknown:
            found |= await judge(*number_query(requested, requested.nominal), unknown)
    elif requested.pipe and first and first.quantity == "length":
        # 30 in has no entry in our nominal table, yet it may be the same pipe as 750 mm.
        for item, values in found.items():
            found[item] = [v.model_copy(update={"met": v.met or None}) for v in values]
    if first and first.quantity == "voltage":
        asked_kinds = current_kinds(f"{asked.spec_name} {requested.text} {asked.unit or ''}")
        for item, values in found.items():
            found[item] = [_check_current(v, asked_kinds, spec_name) for v in values]
    return found


def _check_current(value: SpecVerdict, asked: set[str], spec_name: str) -> SpecVerdict:
    """24 V DC does not meet a request for 24 V AC, though the number is the same."""
    written = current_kinds(f"{spec_name} {value.raw_value}")
    # In "AC220V / DC24V" nothing tells which voltage belongs to which current.
    mixed = len(asked) == 1 and re.search(r"(?:ac|dc).*\d.*(?:ac|dc)", value.raw_value, re.I | re.S)
    if value.met and asked and (mixed or (written and not asked & written)):
        return value.model_copy(update={"met": None})
    return value
