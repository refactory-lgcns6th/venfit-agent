"""Reading requested spec values. All names and values are made up."""

import pytest

from venfit_agent.tools.rfq_mail import Spec
from venfit_agent.tools.spec_values import (
    find_unit,
    has_only_numbers,
    read_request,
    same_writing,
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
        ({"value": "±9°F"}, "같음", "temperature", [(-5, 5)]),
        ({"value": "100,000 rpm"}, "같음", "rotation", [(100000, 100000)]),
        ({"minValue": 2, "unit": "MB/s"}, "이상", "data_rate", [(16e6, 16e6)]),
        ({"value": "2MBps"}, "같음", "data_rate", [(16e6, 16e6)]),
        ({"value": "2 Kbps"}, "같음", "data_rate", [(2000, 2000)]),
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
    ["SUS304", "1/2", "4~20mA/V~3", "50~10", "1/0 inch", "Ø50×6T", "10kHz, 2MHz", "3상 220V"]
    + ["220,380V", "110,220,380V", "220,380V 이하", "220,380~440V"]
    + ["16 GB", "5 GPM", "10 미만", "10 max", "4mA~20V", "10~20mm 이하"],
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
    assert request("길이", "5m", "GPM").numbers is None
    assert request("길이", "5 mm", "mm").numbers.quantity == "length"
    assert request("관경", "50/65mm").numbers is None


def test_unit_can_come_from_the_name():
    assert request("사용 압력(MPa)", 1.6).numbers.quantity == "pressure"


def test_value_without_any_unit_is_read_as_a_bare_number():
    assert request("행정", 15).numbers.quantity == ""
    assert request("유량(GPM)", 5).numbers is None
    assert request("채널 개수", 4).numbers.quantity == "number"


@pytest.mark.parametrize(
    "unit",
    [
        "GPM",
        "NM",
        "MW ",
        "mpa",
        "K",
        "Min",
        "M",
        "C",
        "MJ",
        "MV",
        "MA",
        "bara",
        "mHz",
        "mhz",
        "mb/s",
    ],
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
        ("적용 관경", "100A~20A", None),
    ],
)
def test_pipe_size_is_also_read_as_nominal_diameter(name, value, size):
    nominal = request(name, value).nominal
    assert (nominal and nominal.spans[0]) == size


@pytest.mark.parametrize(
    ("raw", "bare"),
    [
        ("15", True),
        ("1,500", True),
        ("40x40", True),
        ("-10 ~ 50", True),
        ("85%RH", False),
        ("3 (GPM)", False),
        ("3℃/min", False),
        ("5 미만", False),
        ("15, 20", False),
    ],
)
def test_value_without_a_unit_holds_only_numbers(raw, bare):
    assert has_only_numbers(raw) is bare


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("sus 304", "SUS304", True),
        ("A형", "A 형", True),
        ("5 ~ 10 mm", "5~10mm", True),
        ("1 1/2 inch", "1  1/2inch", True),
        ("1 1/2 inch", "11/2 inch", False),
        ("SUS-304", "SUS304", False),
        ("4-20mA", "420mA", False),
        ("10'", '10"', False),
        ("100MΩ", "100 mΩ", False),
        ("16MB", "16Mb", False),
        ("-10℃", "10℃", False),
        ("10⁶Ω", "106Ω", False),
        ("C", "C++", False),
        ("", "", False),
    ],
)
def test_same_writing_ignores_only_spaces_and_letter_case(a, b, same):
    assert same_writing(a, b) is same


def test_text_of_a_request_with_two_units_is_dropped():
    assert request("길이", "5m", "mm").text == ""
    assert request("유량", "5 GPM", "CFH").text == ""
    assert request("유량", "5 GPM", "GPM").text == "5 GPM"
