"""Reading requested spec values. All names and values are made up."""

import pytest

from venfit_agent.tools.rfq_mail import Spec
from venfit_agent.tools.spec_values import (
    find_unit,
    is_risky,
    normalize_text,
    read_request,
    read_text,
)


def request(name, value=None, unit=None, **rest):
    return read_request(Spec(specName=name, value=value, unit=unit, **rest))


@pytest.mark.parametrize(
    ("spec", "op", "quantity", "spans"),
    [
        ({"value": 1.6, "unit": "MPa"}, "같음", "pressure", [(1.6e6, 1.6e6)]),
        ({"minValue": 10, "unit": "kgf/㎠"}, "이상", "pressure", [(980665, 980665)]),
        ({"maxValue": 45, "unit": "mA"}, "이하", "current", [(0.045, 0.045)]),
        ({"minValue": -10, "maxValue": 50, "unit": "℃"}, "같음", "temperature", [(-10, 50)]),
        ({"value": "-10~50", "unit": "°C"}, "같음", "temperature", [(-10, 50)]),
        ({"value": "-10...50℃"}, "같음", "temperature", [(-10, 50)]),
        ({"value": "4mA ~ 20mA"}, "같음", "current", [(0.004, 0.02)]),
        ({"value": "1,200 rpm 이상"}, "이상", "rotation", [(1200, 1200)]),
        ({"value": "±0.5", "unit": "%"}, "같음", "ratio", [(-0.5, 0.5)]),
        ({"value": "DC24V"}, "같음", "voltage", [(24, 24)]),
        ({"value": '1-1/2"'}, "같음", "length", [(0.0381, 0.0381)]),
        ({"value": "40x40x50", "unit": "mm"}, "같음", "length", [(0.04,) * 2] * 2 + [(0.05,) * 2]),
        ({"value": "300MHz~2GHz"}, "같음", "frequency", [(3e8, 2e9)]),
        ({"value": "AC/DC 12~48V"}, "같음", "voltage", [(12, 48)]),
        ({"value": "2채널", "unit": None}, "같음", "number", [(2, 2)]),
        ({"minValue": 4, "unit": "KB"}, "이상", "data", [(32768, 32768)]),
        ({"maxValue": 3, "unit": "kgf·m²"}, "이하", "gd2", [(3, 3)]),
        ({"value": 10, "unit": "kgf/cm2"}, "같음", "pressure", [(980665, 980665)]),
        ({"value": "5m", "unit": "m"}, "같음", "length", [(5, 5)]),
        ({"value": "10 이상", "unit": "mm"}, "이상", "length", [(0.01, 0.01)]),
        ({"value": 212, "unit": "°F"}, "같음", "temperature", [(100, 100)]),
    ],
)
def test_reads_numbers_in_canonical_units(spec, op, quantity, spans):
    asked = read_request(Spec(specName="항목", **spec))
    assert (asked.op, asked.numbers.quantity) == (op, quantity)
    assert [v for span in asked.numbers.spans for v in span] == pytest.approx(
        [v for span in spans for v in span]
    )


@pytest.mark.parametrize(
    "value",
    ["SUS304", "1/2", "4~20mA/V~3", "50~10", "1/0 inch", "Ø50×6T", "10kHz, 2MHz", "3상 220V"],
)
def test_unreadable_value_has_no_numbers(value):
    assert request("항목", value).numbers is None


def test_pipe_size_in_a_is_not_amperes():
    asked = request("토출 구경", "100A")
    assert asked.numbers is None and asked.nominal.spans == ((100, 100),)
    assert request("정격 전류", "100A").numbers.quantity == "current"


@pytest.mark.parametrize(
    ("name", "value", "unit"),
    [("관경", 2, "in"), ("관경", "2 inches", None), ("관경(inch)", 2, None)],
)
def test_every_inch_spelling_gives_the_nominal_size(name, value, unit):
    assert request(name, value, unit).nominal.spans == ((50, 50),)


def test_conflicting_units_and_other_fractions_are_unreadable():
    assert request("길이", "5m", "mm").numbers is None
    assert request("관경", "50/65mm").numbers is None


def test_unit_can_come_from_the_name():
    assert request("사용 압력(MPa)", 1.6).numbers.quantity == "pressure"


def test_unknown_unit_in_the_name_is_kept():
    numbers = request("유량(GPM)", 5).numbers
    assert (numbers.quantity, numbers.unit_text) == ("", "gpm")


def test_unknown_unit_keeps_its_spelling():
    numbers = request("관성", 5, "kg/㎡").numbers
    assert (numbers.quantity, numbers.unit_text) == ("", "kg/㎡")


@pytest.mark.parametrize(
    "unit", ["GPM", "NM", "MW ", "mpa", "K", "Min", "M", "C", "MJ", "MV", "MA", "bara"]
)
def test_ambiguous_unit_is_not_guessed(unit):
    # MW is exact and mW is exact; only other spellings of them are ambiguous.
    assert (find_unit(unit) is None) == (unit != "MW ")


@pytest.mark.parametrize(
    ("name", "value", "size"),
    [
        ("배관 구경", "4인치", (100, 100)),
        ("호칭 구경", "3~10인치", (80, 250)),
        ("토출 구경", "80mm", (80, 80)),
        ("흡입 구경", "72mm", (72, 72)),
        ("튜브 외경", "3/8인치", None),
        ("축 구멍 지름", "80mm", None),
        ("호스 구경", "3인치", None),
        ("밸브 사이즈", "65A", (65, 65)),
        ("정격 전류", "65A", None),
        ("사이즈", "3인치", (80, 80)),
        ("이미지센서 크기", "1/4인치", None),
        ("작업 가능 관경", "3인치", (80, 80)),
        ("적용 관경", "20A~100A", (20, 100)),
    ],
)
def test_pipe_size_is_also_read_as_nominal_diameter(name, value, size):
    nominal = request(name, value).nominal
    assert (nominal and nominal.spans[0]) == size


@pytest.mark.parametrize(
    ("name", "raw", "numbers", "words"),
    [
        ("보호구조", "IP54(IEC 규격)", {"ip": [54]}, []),
        ("보호구조", "1P54", {"ip": [54]}, []),
        ("Size", "FE50 (2”)", {"nominal_pipe": [50]}, ["fe50"]),
        (
            "Power Supply",
            "AC 110V 50/60Hz 3Phase",
            {"voltage": [110], "frequency": [50, 60]},
            ["ac", "3phase"],
        ),
        ("Power Supply", "DC12V", {"voltage": [12]}, ["dc"]),
        ("THREAD SIZE", '1/4"NPTF', {"nominal_pipe": [8]}, ["nptf"]),
        ("(B) Out", "PT3/4", {"nominal_pipe": [20]}, ["pt"]),
        ("DISCHARGE SIZE", '2-1/2"(65A)', {"nominal_pipe": [65]}, []),
        ("Size", "72(W) × 36(H) × 90(D)", {"length": [0.072, 0.036, 0.09]}, []),
        ("Size", "600(W)x400(D)x800(H)mm", {"length": [0.6, 0.4, 0.8]}, []),
        ("극수", "2극 (2P)", {"number": [2]}, []),
        ("Standard", "ASTM A105, ASME SA105", {}, ["astma105", "asmesa105"]),
        ("Grade", "GR.3", {}, ["gr3"]),
        ("Material grades", "Ti Gr. 7", {}, ["gr7", "ti"]),
        ("Outlet Size", "3”ANSI#300 FLG", {"nominal_pipe": [80]}, ["ansi300", "flange"]),
        ("색상", "파랑", {}, ["파랑"]),
        ("회전수", "1,500rpm", {"rotation": [1500]}, []),
        ("전압", "0 ~ 5,000 VDC", {"voltage": [0]}, ["dc"]),
        ("전압", "220,380V", {"voltage": [380]}, ["220"]),
        ("형식", "A형", {}, ["a", "형"]),
        ("소비전력", "10W/m", {}, ["10w", "m"]),
        ("면적", "10mm²", {}, ["10mm2"]),
        ("용량", "100μA", {}, ["100μa"]),
        ("출력 접점", "5A / 250V AC", {"current": [5], "voltage": [250]}, ["ac"]),
        ("크기", "10x20x30 inch", {}, None),
        ("Output Signal", "0-10mA", {"current": [0]}, []),
        ("Outlet Size", "NH40(F)", {}, ["nh40", "f"]),
        ("제어출력", "PNP오픈콜렉터", {}, ["pnp", "오픈콜렉터"]),
        ("재질", "STS 316", {}, ["sts", "316"]),
        ("보호구조", "IP44 이상", {"ip": [44]}, []),
        ("출력", "-10 bar", {}, ["10", "bar"]),
        ("비율", "1 : 10", {}, ["1", "10"]),
        ("정밀도", "±.5 %", {}, ["5", "%"]),
        ("크기", "40 x 50", {}, ["40", "50"]),
        ("Outlet Size", "3″FLANGE", {"nominal_pipe": [80]}, ["flange"]),
        ("Outlet Size", "NH3”(F)", {"nominal_pipe": [80]}, ["nh", "f"]),
        ("Size(Male X Male)", "NH3-1/2” x NH2-1/2”", {"nominal_pipe": [90, 65]}, ["nh"]),
        ("Outlet Size", "NH1-1/4″", {"nominal_pipe": [32]}, ["nh"]),
        ("나사선치수", "1/4″NPTF", {"nominal_pipe": [8]}, ["nptf"]),
        ("나사선치수", "1/4''BSP", {"nominal_pipe": [8]}, ["bsp"]),
        ("Size", "150x90x210", {"length": [0.15, 0.09, 0.21]}, []),
        (
            "Dimension",
            "Diameter 30mm, Length 900mm",
            {"length": [0.03, 0.9]},
            ["diameter", "length"],
        ),
        ("검출물체", "Ø45mm이상의 물체", {"length": [0.045]}, None),
        ("Power", "50Hz", {"frequency": [50]}, []),
        (
            "Pipe connection",
            "1¼” or 3” BSP or NPT female",
            {"nominal_pipe": [32, 80]},
            ["bsp", "npt", "female"],
        ),
        ("광원", "적색 LED(650nm)", {"length": [6.5e-7]}, ["적색", "led"]),
    ],
)
def test_reads_text_as_numbers_and_words(name, raw, numbers, words):
    found, left = read_text(name, raw)
    lows = {}
    for number in found:
        lows.setdefault(number.quantity, []).append(number.low)
    assert lows == {quantity: pytest.approx(values) for quantity, values in numbers.items()}
    if words is not None:
        assert sorted(left) == sorted(words)


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("4-20mA", "4 ~ 20 mA", True),
        ("1,500 rpm", "1500RPM", True),
        ("4-20mA", "4-24mA", False),
        ("10㎛", "10m", False),
        ("100 Ω", "100", False),
        ("50%", "50", False),
        ("1:10", "10:1", False),
        # Known limit: marks are dropped, so these look the same. is_risky covers the last three.
        ("4-20mA", "420mA", True),
        ("1½", "11/2", True),
        ("1(10)", "110", True),
        ("-10℃", "10℃", True),
        ("<10mm", ">10mm", True),
        ("1:10", "110", True),
        ("SUS-304", "sus 304", True),
    ],
)
def test_normalized_text_ignores_marks_and_spaces(a, b, same):
    assert (normalize_text(a) == normalize_text(b)) is same


@pytest.mark.parametrize(
    ("asked", "raw", "risky"),
    [
        ("브레이크", "브레이크 없음", True),
        ("브레이크 없음", "브레이크없음", False),
        ("brake", "No brake", True),
        ("10mm", "10mm 이상", True),
        ("-10℃", "10℃", True),
        ("<10mm", ">10mm", True),
        ("1:10", "110", True),
        ("브레이크", "브레이크(-)", True),
        ("4-20mA", "4~20mA", False),
        ("SUS304", "STS 304", False),
    ],
)
def test_text_that_may_turn_the_meaning_around(asked, raw, risky):
    assert is_risky(asked, raw) is risky
