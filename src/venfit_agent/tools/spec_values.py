"""Read a requested spec value into numbers. Code only; what it cannot read stays None.

venfit-central reads the numbers of catalog values with the same units. Change both together.
"""

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from .rfq_mail import Spec

Op = Literal["같음", "이상", "이하"]

# names, quantity, factor to the canonical unit, offset, allowed SI prefixes
_BASE = [
    ("m", "length", 1, 0, "nμmck"),
    ('in|inch|inches|"|인치', "length", 0.0254, 0, ""),
    ("ft|'", "length", 0.3048, 0, ""),
    ("mils", "length", 2.54e-5, 0, ""),
    ("g", "mass", 1e-3, 0, "mk"),
    ("lb|lbs", "mass", 0.45359237, 0, ""),
    ("t|톤", "mass", 1000, 0, ""),
    ("s|sec|초", "time", 1, 0, "nμm"),
    ("min|분", "time", 60, 0, ""),
    ("h|hr|hrs|hours|시간", "time", 3600, 0, ""),
    ("V|Vdc|Vac|VDC|VAC|V DC|V AC|DC-V|볼트", "voltage", 1, 0, "μmk"),
    ("A|Arms", "current", 1, 0, "pnμmk"),
    ("W|와트", "power", 1, 0, "μmkM"),
    ("kw", "power", 1000, 0, ""),
    ("hp|마력", "horsepower", 1, 0, ""),
    ("VA", "apparent_power", 1, 0, "kM"),
    ("Hz|hz", "frequency", 1, 0, "kMG"),
    ("Ω|ohm|ohms|Ohm|옴", "resistance", 1, 0, "mkMG"),
    ("F", "capacitance", 1, 0, "pnμm"),
    ("H", "inductance", 1, 0, "nμm"),
    ("J", "energy", 1, 0, "mk"),
    ("Wh", "energy", 3600, 0, "k"),
    ("Ah", "charge", 3600, 0, "m"),
    ("T", "flux_density", 1, 0, "m"),
    ("dB|db|dBA|dB(A)", "level", 1, 0, ""),
    ("°C|degC", "temperature", 1, 0, ""),
    ("°F", "temperature", 5 / 9, -160 / 9, ""),
    ("°|deg|도", "angle", 1, 0, ""),
    ("%|퍼센트|%FS|%F.S.|% FS", "ratio", 1, 0, ""),
    ("ppm", "ratio", 1e-4, 0, ""),
    ("N", "force", 1, 0, "mkM"),
    ("kgf", "force", 9.80665, 0, ""),
    ("lbf", "force", 4.4482216152605, 0, ""),
    ("Pa", "pressure", 1, 0, "mhkMG"),
    ("Mpa|MPA|N/mm2", "pressure", 1e6, 0, ""),
    ("bar|bars|barg", "pressure", 1e5, 0, "m"),
    ("psi|psig|psia", "pressure", 6894.757293168361, 0, ""),
    ("kgf/cm2|kg/cm2", "pressure", 98066.5, 0, ""),
    ("atm", "pressure", 101325, 0, ""),
    ("mmHg", "pressure", 133.322387415, 0, ""),
    ("Torr", "pressure", 133.32236842105263, 0, ""),
    ("mmH2O|mmAq", "pressure", 9.80665, 0, ""),
    ("inHg", "pressure", 3386.389, 0, ""),
    ("Nm|N·m|N.m|N-m", "torque", 1, 0, "mk"),
    ("Ncm|N·cm|N.cm", "torque", 0.01, 0, ""),
    ("kgf·m|kgf.m|kgf-m|kgf m", "torque", 9.80665, 0, ""),
    ("kgf·cm|kgf.cm|kgf-cm", "torque", 0.0980665, 0, ""),
    ("ft·lbf|ft-lb|ft-lbs|lbf·ft|lb-ft", "torque", 1.3558179483314, 0, ""),
    ("kgf·m²|kgf.m²", "gd2", 1, 0, ""),
    ("in-lb|in-lbs|in·lbf|lbf·in", "torque", 0.1129848290276167, 0, ""),
    ("rpm|r/min|min-1|rev/min|1/min|r.p.m|r.p.m.", "rotation", 1, 0, ""),
    ("r/s|rps", "rotation", 60, 0, ""),
    ("°/s|deg/s", "rotation", 1 / 6, 0, ""),
    ("L|l|리터", "volume", 1e-3, 0, "mμ"),
    ("cc|cm3", "volume", 1e-6, 0, ""),
    ("m3", "volume", 1, 0, ""),
    ("mm3", "volume", 1e-9, 0, ""),
    ("L/min|l/min|lpm", "flow", 1e-3 / 60, 0, "m"),
    ("L/h|l/h", "flow", 1e-3 / 3600, 0, ""),
    ("L/s|l/s", "flow", 1e-3, 0, ""),
    ("m3/h|m3/hr|CMH", "flow", 1 / 3600, 0, ""),
    ("m3/min|CMM", "flow", 1 / 60, 0, ""),
    ("cfm|ft3/min", "flow", 4.719474432e-4, 0, ""),
    ("m2", "area", 1, 0, ""),
    ("cm2", "area", 1e-4, 0, ""),
    ("mm2|sq", "area", 1e-6, 0, ""),
    ("m/s", "speed", 1, 0, "cmk"),
    ("m/min", "speed", 1 / 60, 0, ""),
    ("mm/min", "speed", 1e-3 / 60, 0, ""),
    ("km/h", "speed", 1 / 3.6, 0, ""),
    ("m/s2", "acceleration", 1, 0, ""),
    ("g/cm3|g/cc", "density", 1000, 0, ""),
    ("kg/m3", "density", 1, 0, ""),
    ("cSt|mm2/s", "viscosity_kin", 1e-6, 0, ""),
    ("cP|mPa·s", "viscosity_dyn", 1e-3, 0, ""),
    ("Pa·s", "viscosity_dyn", 1, 0, ""),
    ("lm", "luminous_flux", 1, 0, "k"),
    ("lx|lux", "illuminance", 1, 0, "k"),
    ("cd", "luminous_intensity", 1, 0, "m"),
    ("sps|S/s", "sample_rate", 1, 0, "kMG"),
    ("bps|b/s|bit/s", "data_rate", 1, 0, "kMG"),
    ("Bps|B/s", "data_rate", 8, 0, "kMG"),
    ("Kbps|Kb/s", "data_rate", 1e3, 0, ""),
    ("KBps|KB/s", "data_rate", 8e3, 0, ""),
    ("pcs|pcs.|pc|ea|개|매|본|core|심|pole|poles|극|phase|상|pin|pins|핀", "number", 1, 0, ""),
    ("개수|채널|channel|channels|ch|회|rows|cores|teeth|steps|bands|way", "number", 1, 0, ""),
    ("V/μs|V/us", "slew", 1e6, 0, ""),
    ("V/ms", "slew", 1e3, 0, ""),
    ("V/s", "slew", 1, 0, ""),
    ("bit|bits|비트|b", "data", 1, 0, ""),
    ("kbit|Kbit|kb|Kb", "data", 1024, 0, ""),
    ("Mbit|Mb", "data", 1024**2, 0, ""),
    ("byte|bytes|바이트", "data", 8, 0, ""),
    ("KB|kB", "data", 8 * 1024, 0, ""),
    ("MB", "data", 8 * 1024**2, 0, ""),
    ("g/m2", "areal_density", 1e-3, 0, ""),
    ("kg/m", "linear_density", 1, 0, ""),
    ("g/m", "linear_density", 1e-3, 0, ""),
    ("W/mK|W/m·K|W/(m·K)|W/m.K", "thermal_cond", 1, 0, ""),
    ("K/W|°C/W", "thermal_res", 1, 0, ""),
    ("lm/W", "efficacy", 1, 0, ""),
    ("N/mm", "stiffness", 1000, 0, ""),
    ("ksi", "pressure", 6894757.293168361, 0, ""),
    ("in3", "volume", 1.6387064e-5, 0, ""),
    ("in2", "area", 6.4516e-4, 0, ""),
    ("cm3/rev|cc/rev|ml/r|cm3/r", "displacement", 1e-6, 0, ""),
    ("Bd|baud", "baud", 1, 0, "kM"),
]
_PREFIX = {"p": 1e-12, "n": 1e-9, "μ": 1e-6, "m": 1e-3, "c": 1e-2, "h": 1e2}
_PREFIX |= {"k": 1e3, "M": 1e6, "G": 1e9}
# One spelling, several meanings (US or UK gallon, kelvin or kilo): never converted.
_AMBIGUOUS = {"gal", "gpm", "GPM", "PS", "oz", "mil", "B", "K", "C", "R"}
_AMBIGUOUS |= {"ton", "pt", "Min", "MIN", "min.", "Mg"}
# Spellings where a capital M can only be milli. Elsewhere MV or MJ may well mean mega.
_CAPITAL_MILLI = ("mm", "ml", "mah", "mbar")


def _unit_key(text: str) -> str:
    text = re.sub("[″”“]|''", '"', text.strip())
    return unicodedata.normalize("NFKC", text).replace("⋅", "·")


def _unit_table() -> dict[str, tuple[str, float, float]]:
    table = {}
    prefixed = {}
    for names, quantity, factor, offset, prefixes in _BASE:
        for name in map(_unit_key, names.split("|")):
            table[name] = (quantity, factor, offset)
            for prefix in prefixes:
                prefixed[prefix + name] = (quantity, factor * _PREFIX[prefix], offset)
    return prefixed | table


UNITS = _unit_table()
_FOLDED: dict[str, set[tuple[str, float, float]]] = {}
for _name, _unit in UNITS.items():
    _FOLDED.setdefault(_name.lower(), set()).add(_unit)

_MILLI = {
    ("m" + _unit_key(name)).lower()
    for names, _, _, _, prefixes in _BASE
    if "m" in prefixes
    for name in names.split("|")
}
_INCH_UNIT = UNITS['"']

# Inch to nominal size (A). 1/8 to 24 in: en.wikipedia.org/wiki/Nominal_Pipe_Size, larger:
# engineeringtoolbox.com/nps-nominal-pipe-sizes-d_45.html
INCH_TO_NOMINAL = {0.125: 6, 0.25: 8, 0.375: 10, 0.5: 15, 0.75: 20, 1: 25, 1.25: 32, 1.5: 40}
INCH_TO_NOMINAL |= {2: 50, 2.5: 65, 3: 80, 3.5: 90, 4: 100, 5: 125, 6: 150, 8: 200, 10: 250}
INCH_TO_NOMINAL |= {12: 300, 14: 350, 16: 400, 18: 450, 20: 500, 22: 550, 24: 600, 28: 700}
INCH_TO_NOMINAL |= {32: 800, 36: 900, 40: 1000, 48: 1200}
NOMINAL = {175, 225, *INCH_TO_NOMINAL.values()}


_FRACTION = r"\d+/[1-9]\d*"
# 1,500 is one number, but 220,380 V may be two.
_THOUSANDS = r"\d{1,2},\d{3}(?:\.\d+)?|\d{1,3},\d{3},000|\d{3},000"
_NUMBER = rf"{_THOUSANDS}|\d+(?:\s+|\s*-\s*){_FRACTION}|{_FRACTION}|\d+(?:\.\d+)?|\.\d+"
_SINGLE = re.compile(rf"([-+±]?)\s*({_NUMBER})\s*(\D.*)?")
_RANGE = re.compile(
    rf"([-+]?(?:{_NUMBER}))\s*(\D*?)\s*(?:~|–|\.{{2,3}}|to)\s*([-+]?(?:{_NUMBER}))\s*(\D.*)?"
)
_SIZES = re.compile(rf"((?:{_NUMBER})(?:\s*[xX×*]\s*(?:{_NUMBER}))+)\s*(\D.*)?")
_SUFFIX = re.compile(r"(.*\S)\s*(이상|이하)")
# A unit already written in the value, as in "5 m". The x of 40x40 and "to" are not units.
_OWN_UNIT = re.compile(r"\d\s*((?![xX×*~–]|to\b)[^\d\s.,/+±-].*)$")
_COUNT = re.compile(
    r"number|개수|수량|phase|\bcount\b|teeth|poles|극수|상수|채널|channels|비트|배율", re.I
)

# Names that hold a pipe size, and names where the same number is a real length.
_REAL_LENGTH = re.compile(
    r"\bo\.?\s?d\b|외경|내경|\bi\.?d\b|tube|튜브|hose|호스|sensor|센서|head|헤드|lcd|화면|cell|pad"
    r"|wire|전선|두께|thick|축|shaft|lift|양정|bolt|볼트|나사|길이|높이|폭|면간|length|height|width"
    r"|h\s*w\s*d|h\s*x\s*v|min\.?\s*/|max",
    re.I,
)
_PORT = re.compile(
    r"connection|inlet|outlet|suction|discharge|흡입|토출|입구|출구|접속|연결|유입|배출|pipe|배관|파이프",
    re.I,
)
_DIAMETER = re.compile(
    r"connection|inlet|outlet|size|bore|dia|port|구경|관경|호칭|직경|지름|사이즈|크기|규격", re.I
)
_PIPE_NAME = re.compile(
    r"호칭\s*(?:구경|경|지름|직경|크기|사이즈|치수)?|관경|구경|배관\s*(?:크기|사이즈|규격|지름|직경)"
    r"|nominal\s*(?:pipe|size|dia|bore)|\bnps\b|\bdn\b",
    re.I,
)
_BARE_SIZE = re.compile(
    r"(?:unit\s*:\s*mm\s*/\s*)?(?:size|사이즈|크기|규격)(?:\s*/\s*(?:inch|mm))?", re.I
)
_INCH = re.compile(r'["″”]|인치|(?<![a-z])in(?:ch(?:es)?)?(?![a-z])', re.I)
_CURRENT = re.compile(r"current|전류|ampere|\bamps?\b|fuse|퓨즈", re.I)
_NOMINAL_TEXT = re.compile(
    r"(?:(\d+)\s?A|DN\s?(\d+))(?:\s*[~–-]\s*(?:(\d+)\s?A|DN\s?(\d+)))?", re.I
)


@dataclass(frozen=True)
class Numbers:
    """Same quantity throughout. One span, or one per side when a size such as 40x40x50 is asked.

    An empty quantity means the unit is unknown; unit_text then limits which specs may match.
    """

    quantity: str
    spans: tuple[tuple[float, float], ...]
    unit_text: str = ""


@dataclass(frozen=True)
class Requested:
    name: str
    text: str  # Empty when the value and the unit field name different units.
    op: Op
    numbers: Numbers | None
    nominal: Numbers | None  # The same pipe size as a nominal diameter, tried second.


def find_unit(text: str) -> tuple[str, float, float] | None:
    key = _unit_key(text)
    if text.strip() in _AMBIGUOUS:
        return None
    if key in UNITS:
        return UNITS[key]
    folded = key.lower()
    if key[:1] == "M" and folded in _MILLI and not folded.startswith(_CAPITAL_MILLI):
        return None
    if key[:1] == "m" and "M" + key[1:] in UNITS:
        return None  # mHz may be a misspelled MHz.
    meanings = _FOLDED.get(folded, set()) if len(key) > 1 else set()
    return next(iter(meanings)) if len(meanings) == 1 else None


def _number(text: str) -> float:
    text = text.replace(",", "").strip()
    if mixed := re.fullmatch(r"(\d+)(?:\s+|\s*-\s*)(\d+)/(\d+)", text):
        return int(mixed[1]) + _number(f"{mixed[2]}/{mixed[3]}")
    top, _, bottom = text.partition("/")
    return float(top) / float(bottom) if bottom else float(top)


def _signed(text: str) -> float:
    return -_number(text[1:]) if text[0] == "-" else _number(text.lstrip("+"))


def _name_unit(name: str) -> str:
    """The unit written in the spec name, as in "사용 압력(MPa)". Unknown text is kept too."""
    found = [u.strip() for u in re.findall(r"[(\[]([^()\[\]]{1,12})[)\]]", name)]
    return next((u for u in reversed(found) if find_unit(u)), found[-1] if found else "")


def _read_numbers(name: str, text: str) -> Numbers | None:
    text = re.sub(r"^(?:(?:AC/DC|AC|DC)(?=\s*[\d±+-])|[ØøΦφ])\s*", "", text.strip(), flags=re.I)
    if match := _SIZES.fullmatch(text):
        parts = [(v, v) for v in map(_number, re.split(r"\s*[xX×*]\s*", match[1]))]
        written, unit = match[1], match[2]
    elif match := _RANGE.fullmatch(text):
        written, unit = match[1] + match[3], (match[4] or "").strip()
        low, high = _signed(match[1]), _signed(match[3])
        if match[2] and match[2] != unit:  # 100 MHz ~ 6 GHz
            first, last = find_unit(match[2]), find_unit(unit)
            if not first or not last or first[0] != last[0]:
                return None
            low = (low * first[1] + first[2] - last[2]) / last[1]
        parts = [(low, high)]
    elif match := _SINGLE.fullmatch(text):
        written, value, unit = match[2], _number(match[2]), match[3]
        low = -value if match[1] in ("-", "±") else value
        parts = [(low, value if match[1] == "±" else low)]
    else:
        return None
    unit = (unit or "").strip()
    known = find_unit(unit or _name_unit(name))
    if "/" in written and known != _INCH_UNIT:
        return None  # 1/2 is a fraction only for inches; elsewhere it may be two values.
    if any(low > high for low, high in parts):
        return None
    if known:
        quantity, factor, offset = known
        if "±" in text:
            offset = 0  # ±5 °F is a difference, not a temperature.
        if len(parts) > 1 and quantity != "length":
            return None  # The T in 71x8T is a thickness, not tesla.
        spans = [(low * factor + offset, high * factor + offset) for low, high in parts]
        return Numbers(quantity, tuple(spans))
    if re.search(r"[\s,~]", unit):
        return None  # More than a unit follows, as in "32 kHz, 8 MHz".
    if not unit and _COUNT.search(name):
        return Numbers("number", tuple(parts))
    unit = unit or _name_unit(name)
    return Numbers("", tuple(parts), unit.lower().replace(" ", ""))


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-6 * max(abs(a), abs(b), 1e-12)


def _is_pipe(name: str) -> bool:
    if _REAL_LENGTH.search(name):
        return False
    return bool(_PIPE_NAME.search(name) or (_PORT.search(name) and _DIAMETER.search(name)))


def _read_nominal(name: str, text: str, numbers: Numbers | None) -> Numbers | None:
    """A pipe size as a nominal diameter: 2 in, 50A, DN50 and 50 mm all become 50."""
    if (match := _NOMINAL_TEXT.fullmatch(text.strip())) and not _CURRENT.search(name):
        sizes = [int(size) for size in match.groups() if size]
        if set(sizes) <= NOMINAL and sizes == sorted(sizes):
            return Numbers("nominal_pipe", ((float(sizes[0]), float(sizes[-1])),))
    if not numbers or numbers.quantity != "length" or len(numbers.spans) != 1:
        return None
    low, high = numbers.spans[0]
    bare = bool(_BARE_SIZE.fullmatch(name.strip()))
    if _INCH.search(text) or (
        not re.search(r"[^\W\d_]", text) and find_unit(_name_unit(name)) == _INCH_UNIT
    ):
        if not (_is_pipe(name) or bare) or _REAL_LENGTH.search(name + " " + text):
            return None
        found = [
            next((a for inch, a in INCH_TO_NOMINAL.items() if _close(v / 0.0254, inch)), None)
            for v in (low, high)
        ]
        if None in found:
            return None
        return Numbers("nominal_pipe", ((float(found[0]), float(found[1])),))
    if not _is_pipe(name):
        return None
    return Numbers("nominal_pipe", ((round(low * 1000, 9), round(high * 1000, 9)),))


def _plain(value: Decimal | str) -> str:
    return f"{value:f}" if isinstance(value, Decimal) else value


def read_request(spec: Spec) -> Requested:
    """value means equal, min_value alone at least, max_value alone at most, both a range."""
    unit = spec.unit or ""
    op: Op = "같음"
    conflict = False
    if spec.min_value is not None and spec.max_value is not None:
        text = f"{_plain(spec.min_value)}~{_plain(spec.max_value)}{unit}"
    elif spec.min_value is not None:
        op, text = "이상", _plain(spec.min_value) + unit
    elif spec.max_value is not None:
        op, text = "이하", _plain(spec.max_value) + unit
    else:
        text = _plain(spec.categorical or spec.value).strip()
        if match := _SUFFIX.fullmatch(text):
            text, op = match[1], match[2]
        if written := _OWN_UNIT.search(text):
            own, given = find_unit(written[1]), find_unit(unit)
            conflict = bool(own and given and own != given)
        else:
            text += unit
    numbers = None if conflict else _read_numbers(spec.spec_name, text)
    nominal = _read_nominal(spec.spec_name, text, numbers)
    if nominal and numbers and numbers.quantity == "current" and _is_pipe(spec.spec_name):
        numbers = None  # 100A in a pipe size is a diameter, not amperes.
    return Requested(spec.spec_name, "" if conflict else text, op, numbers, nominal)


_NOT_A_UNIT = {"x", "to", "이상", "이하", "미만", "초과", "max", "min"}


def has_other_unit(raw: str, unit_text: str) -> bool:
    """True when a number of the product is written with a unit that was not asked for."""
    written = re.findall(r"\d\s*([^\W\d_][^\s,;~()]*)", raw.lower())
    return any(unit not in _NOT_A_UNIT | {unit_text} for unit in written)


def unit_in_name(name: str, unit_text: str) -> bool:
    """True when the catalog name puts exactly this unit in brackets, or no unit for an empty one."""
    found = re.findall(r"[(\[]([^()\[\]]*)[)\]]", name.lower())
    return unit_text in [unit.replace(" ", "") for unit in found] if unit_text else not found


def _writing(text: str) -> str:
    # 1 1/2 is not 11/2, and 100 MΩ is not 100 mΩ.
    text = re.sub(r"(?<!\d)\s+|\s+(?!\d)", "", re.sub(r"\s+", " ", text.strip()))
    return re.sub(r"(\d[^\W\d_]+)|[^\W\d_]+", lambda m: m[1] or m[0].lower(), text)


def same_writing(asked: str, raw: str) -> bool:
    """Equal except for spaces and letter case. Case still counts in a unit, right after a digit."""
    return bool(asked.strip()) and _writing(asked) == _writing(raw)
