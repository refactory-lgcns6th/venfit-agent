"""Read a requested spec value into numbers. Code only; what it cannot read stays None.

A value is read only when its unit is written and has one meaning. Nothing is guessed from the
spec name, from another spelling of a unit or from a missing unit.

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
# Units of one quantity are converted and compared, so all of them must mean the same thing.
# Left out on purpose: counts (3상 is not 3극), %FS, dBA, gauge pressure (barg), Arms,
# 도 (angle or temperature), t (tonne or thickness).
_BASE = [
    ("m", "length", 1, 0, "nμmck"),
    ('in|inch|inches|"|인치', "length", 0.0254, 0, ""),
    ("ft", "length", 0.3048, 0, ""),
    ("mils", "length", 2.54e-5, 0, ""),
    ("g", "mass", 1e-3, 0, "mk"),
    ("KG|Kg", "mass", 1, 0, ""),
    ("lb|lbs", "mass", 0.45359237, 0, ""),
    ("톤", "mass", 1000, 0, ""),
    ("s|sec|초", "time", 1, 0, "nμm"),
    ("min|분", "time", 60, 0, ""),
    ("h|hr|hrs|hours|시간", "time", 3600, 0, ""),
    ("V|Vdc|Vac|VDC|VAC|V DC|V AC|DC-V|볼트", "voltage", 1, 0, "μmk"),
    ("A", "current", 1, 0, "pnμmk"),
    ("W|와트", "power", 1, 0, "μmkM"),
    ("kw|KW", "power", 1000, 0, ""),
    ("hp", "horsepower", 1, 0, ""),
    ("마력", "마력", 1, 0, ""),  # hp or PS, so only 마력 is compared with 마력.
    ("VA", "apparent_power", 1, 0, "kM"),
    ("Hz|hz", "frequency", 1, 0, "kMG"),
    ("Ω|ohm|ohms|Ohm|옴", "resistance", 1, 0, "mkMG"),
    ("F", "capacitance", 1, 0, "pnμm"),
    ("H", "inductance", 1, 0, "nμm"),
    ("J", "energy", 1, 0, "mk"),
    ("Wh", "energy", 3600, 0, "k"),
    ("Ah", "charge", 3600, 0, "m"),
    ("T", "flux_density", 1, 0, "m"),
    ("dB|db", "level", 1, 0, ""),
    ("°C|degC", "temperature", 1, 0, ""),
    ("°F", "temperature", 5 / 9, -160 / 9, ""),
    ("°|deg", "angle", 1, 0, ""),
    ("%|퍼센트", "ratio", 1, 0, ""),
    ("ppm", "ratio", 1e-4, 0, ""),
    ("N", "force", 1, 0, "mkM"),
    ("kgf", "force", 9.80665, 0, ""),
    ("lbf", "force", 4.4482216152605, 0, ""),
    ("Pa", "pressure", 1, 0, "mhkMG"),
    ("Mpa|MPA|N/mm2", "pressure", 1e6, 0, ""),
    ("bar|bars", "pressure", 1e5, 0, "m"),
    ("psi|PSI", "pressure", 6894.757293168361, 0, ""),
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
    ("rpm|RPM|r/min|min-1|rev/min|r.p.m|r.p.m.", "rotation", 1, 0, ""),
    ("rps", "rotation", 60, 0, ""),
    ("°/s|deg/s", "rotation", 1 / 6, 0, ""),
    ("L|l|리터", "volume", 1e-3, 0, "mμ"),
    ("cc|cm3", "volume", 1e-6, 0, ""),
    ("m3", "volume", 1, 0, ""),
    ("mm3", "volume", 1e-9, 0, ""),
    ("L/min|l/min|lpm|LPM", "flow", 1e-3 / 60, 0, "m"),
    ("L/h|l/h", "flow", 1e-3 / 3600, 0, ""),
    ("L/s|l/s", "flow", 1e-3, 0, ""),
    ("m3/h|m3/hr|CMH", "flow", 1 / 3600, 0, ""),
    ("m3/min|CMM", "flow", 1 / 60, 0, ""),
    ("cfm|CFM|ft3/min", "flow", 4.719474432e-4, 0, ""),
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
    ("sps|SPS|S/s", "sample_rate", 1, 0, "kMG"),
    ("bps|b/s|bit/s", "data_rate", 1, 0, "kMG"),
    ("Bps|B/s", "data_rate", 8, 0, "kMG"),
    ("Kbps|Kb/s", "data_rate", 1e3, 0, ""),
    ("KBps|KB/s", "data_rate", 8e3, 0, ""),
    ("V/μs|V/us", "slew", 1e6, 0, ""),
    ("V/ms", "slew", 1e3, 0, ""),
    ("V/s", "slew", 1, 0, ""),
    ("bit|bits|비트|b", "data", 1, 0, ""),
    ("byte|bytes|바이트", "data", 8, 0, ""),
    # A kilo may be 1000 or 1024 here, so each unit is only compared with itself.
    ("kbit|Kbit|kb|Kb", "kilobit", 1, 0, ""),
    ("Mbit|Mb", "megabit", 1, 0, ""),
    ("KB|kB", "kilobyte", 1, 0, ""),
    ("MB", "megabyte", 1, 0, ""),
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
_INCH_UNIT = UNITS['"']
# Nominal pipe sizes (A). en.wikipedia.org/wiki/Nominal_Pipe_Size, larger:
# engineeringtoolbox.com/nps-nominal-pipe-sizes-d_45.html
NOMINAL = {6, 8, 10, 15, 20, 25, 32, 40, 50, 65, 80, 90, 100, 125, 150, 175, 200, 225, 250, 300}
NOMINAL |= {350, 400, 450, 500, 550, 600, 700, 800, 900, 1000, 1200}


_FRACTION = r"\d+/[1-9]\d*"
# 1,500 is one number, but 220,380 V may be two and 0,500 may be 0.5.
_THOUSANDS = r"[1-9]\d?,\d{3}(?:\.\d+)?|[1-9]\d{0,2},\d{3},000|[1-9]\d\d,000"
_NUMBER = rf"{_THOUSANDS}|\d+(?:\s+|\s*-\s*){_FRACTION}|{_FRACTION}|\d+(?:\.\d+)?|\.\d+"
_SINGLE = re.compile(rf"([-+]?|±\s*)({_NUMBER})\s*(\D.*)?")
_RANGE = re.compile(
    rf"([-+]?(?:{_NUMBER}))\s*(\D*?)\s*(?:~|–|\.{{2,3}}|to)\s*([-+]?(?:{_NUMBER}))\s*(\D.*)?"
)
_SIZES = re.compile(rf"((?:{_NUMBER})(?:\s*[xX×*]\s*(?:{_NUMBER}))+)\s*(\D.*)?")
_SUFFIX = re.compile(r"(.*\S)\s*(이상|이하)")
# A unit already written in the value, as in "5 m". The x of 40x40 and "to" are not units.
_OWN_UNIT = re.compile(r"\d\s*((?![xX×*~–]|to\b)[^\d\s.,/+±-].*)$")

_NOMINAL_TEXT = re.compile(
    r"(?:(\d+)\s?A|DN\s?(\d+))(?:\s*[~–-]\s*(?:(\d+)\s?A|DN\s?(\d+)))?", re.I
)


@dataclass(frozen=True)
class Numbers:
    """Same quantity throughout. One span, or one per side when a size such as 40x40x50 is asked.

    A value without a known unit is not read. Its unit would be a guess.
    """

    quantity: str
    spans: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class Requested:
    text: str  # Empty when the value and the unit field name different units.
    op: Op
    kinds: set[str]  # AC or DC, from the value or else from the spec name.
    numbers: Numbers | None
    nominal: Numbers | None  # 65A may be amperes or a pipe size, so it is tried second.


_LISTED = {"voltage", "current", "frequency", "power"}


def find_unit(text: str) -> tuple[str, float, float] | None:
    """Only a spelling in the table. GPM (US or UK), MV or mb may mean several units."""
    return UNITS.get(_unit_key(text))


def _number(text: str) -> float:
    text = text.replace(",", "").strip()
    if mixed := re.fullmatch(r"(\d+)(?:\s+|\s*-\s*)(\d+)/(\d+)", text):
        return int(mixed[1]) + _number(f"{mixed[2]}/{mixed[3]}")
    top, _, bottom = text.partition("/")
    return float(top) / float(bottom) if bottom else float(top)


def _signed(text: str) -> float:
    return -_number(text[1:]) if text[0] == "-" else _number(text.lstrip("+"))


def _read_numbers(text: str) -> Numbers | None:
    text = re.sub(r"^(?:(?:AC/DC|AC|DC)(?=\s*[\d±+])|[ØøΦφ])\s*", "", text.strip(), flags=re.I)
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
        low = -value if match[1][:1] in ("-", "±") else value
        parts = [(low, value if match[1][:1] == "±" else low)]
    else:
        return None
    known = find_unit(unit or "")
    if "/" in written and known != _INCH_UNIT:
        return None  # 1/2 is a fraction only for inches; elsewhere it may be two values.
    if any(low > high for low, high in parts):
        return None
    if not known:
        return None
    quantity, factor, offset = known
    if quantity in _LISTED and re.search(r",(?!000)", written):
        # shortcut: 10,150 mm is read as one number, stop if requests list lengths this way.
        return None  # 24,220 V may be 24 V and 220 V.
    if "±" in text:
        offset = 0  # ±5 °F is a difference, not a temperature.
    if len(parts) > 1 and quantity != "length":
        return None  # The T in 71x8T is a thickness, not tesla.
    return Numbers(quantity, tuple((a * factor + offset, b * factor + offset) for a, b in parts))


def _read_nominal(text: str) -> Numbers | None:
    """A pipe size written as 65A, DN65 or 20A~100A."""
    if not (match := _NOMINAL_TEXT.fullmatch(text.strip())):
        return None
    sizes = [int(size) for size in match.groups() if size]
    if not set(sizes) <= NOMINAL or sizes != sorted(sizes):
        return None
    return Numbers("nominal_pipe", ((float(sizes[0]), float(sizes[-1])),))


def _plain(value: Decimal | str) -> str:
    return f"{value:f}" if isinstance(value, Decimal) else value


def read_request(spec: Spec) -> Requested:
    """value means equal, min_value alone at least, max_value alone at most, both a range."""
    unit = (spec.unit or "").strip()
    op: Op = "같음"
    conflict = False
    if spec.min_value is not None and spec.max_value is not None:
        text = f"{_plain(spec.min_value)}~{_plain(spec.max_value)} {unit}".strip()
        conflict = unit[:1].isdigit()  # The 1/2 of 1~2 with 1/2in may belong to either end.
    elif spec.min_value is not None:
        op, text = "이상", f"{_plain(spec.min_value)} {unit}".strip()
    elif spec.max_value is not None:
        op, text = "이하", f"{_plain(spec.max_value)} {unit}".strip()
    else:
        text = _plain(spec.categorical or spec.value).strip()
        if match := _SUFFIX.fullmatch(text):
            text, op = match[1], match[2]
        if written := _OWN_UNIT.search(text):
            own, given = find_unit(written[1]), find_unit(unit)
            if own and given:
                conflict = own != given
                if _kinds(unit) and not _kinds(text):
                    text = text[: written.start(1)] + unit  # 24V with VDC is 24 VDC.
            else:
                conflict = bool(unit) and "".join(written[1].split()) != "".join(unit.split())
        else:
            conflict = unit[:1].isdigit() and not re.fullmatch(r"\d+", text)
            text = f"{text} {unit}".strip()
        if _kinds(unit) and _kinds(text) != _kinds(unit):
            conflict = True
    kinds = _kinds(text) or _kinds(spec.spec_name)
    if conflict:
        return Requested("", op, kinds, None, None)
    if op != "같음" and _RANGE.fullmatch(text):
        return Requested(
            text, op, kinds, None, None
        )  # "10~20 mm 이상" does not say which end counts.
    if op != "이하" and "±" in text:
        return Requested(text, op, kinds, None, None)  # An error of ±10 V, or a setting range?
    return Requested(text, op, kinds, _read_numbers(text), _read_nominal(text))


def _writing(text: str) -> str:
    # 1 1/2 is not 11/2, and 100 MΩ is not 100 mΩ. A word of one or two letters may be a unit.
    text = re.sub(r"(?<!\d)\s+|\s+(?!\d)", "", re.sub(r"\s+", " ", text.strip()))
    return re.sub(
        r"(\d[^\W\d_]+)|[^\W\d_]+",
        lambda m: m[0] if m[1] or len(m[0]) < 3 or find_unit(m[0]) else m[0].lower(),
        text,
    )


def same_writing(asked: str, raw: str) -> bool:
    """Equal except for spaces and letter case. Case still counts in a unit, right after a digit."""
    return bool(asked.strip()) and _writing(asked) == _writing(raw)


_KIND = re.compile(r"(?<![a-z])(?:[mkμ]?[va]\s?)?(a\.?c|d\.?c)[va]?(?![a-z])|(교류|직류)", re.I)
_BOTH_SIDES = re.compile(r"±|\+\s*/?\s*-")
_INCH = re.compile(r'"|인치|(?<![a-z])in(?:ch(?:es)?)?(?![a-z])', re.I)


def _kinds(text: str) -> set[str]:
    korean = {"교류": "ac", "직류": "dc"}
    return {
        korean.get(kind, kind.lower().replace(".", ""))
        for pair in _KIND.findall(text)
        for kind in pair
        if kind
    }


def is_doubtful(requested: Requested, spec_name: str, raw: str, met: bool) -> bool:
    """True when the numbers agree or differ, but the writing says they may not be comparable."""
    asked, written = _unit_key(requested.text), _unit_key(raw)
    # shortcut: DC24V and a bare 24V still match, compare kinds once the catalog keeps them.
    raw_kinds = _kinds(raw) or _kinds(spec_name)
    if met and requested.kinds and raw_kinds and requested.kinds != raw_kinds:
        return True
    # 4 inch and 100 mm may be the same pipe.
    if not met and bool(_INCH.search(asked)) != bool(_INCH.search(written)):
        return True
    # 0.5 % at most and ±1 %: is ±1 % an error of 1 or 2?
    if bool(_BOTH_SIDES.search(asked)) == bool(_BOTH_SIDES.search(raw)):
        return False
    return requested.op != "같음" or bool(re.match(rf"\D*?(?:{_BOTH_SIDES.pattern})", raw))
