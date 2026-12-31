"""Reading requested spec values. All names and values are made up."""

import pytest

from venfit_agent.tools.rfq_mail import Spec
from venfit_agent.tools.spec_values import find_unit, is_doubtful, read_request, same_writing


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
        ({"value": "±0.5% 이하"}, "이하", "ratio", [(-0.5, 0.5)]),
        ({"value": "DC24V"}, "같음", "voltage", [(24, 24)]),
        ({"value": '1-1/2"'}, "같음", "length", [(0.0381, 0.0381)]),
        ({"value": "40x40x50", "unit": "mm"}, "같음", "length", [(0.04,) * 2] * 2 + [(0.05,) * 2]),
        ({"value": "300MHz~2GHz"}, "같음", "frequency", [(3e8, 2e9)]),
        ({"value": "AC/DC 12~48V"}, "같음", "voltage", [(12, 48)]),
        ({"minValue": 4, "unit": "KB"}, "이상", "kilobyte", [(4, 4)]),
        ({"value": "3마력"}, "같음", "마력", [(3, 3)]),
        ({"value": "3,000V"}, "같음", "voltage", [(3000, 3000)]),
        ({"value": 1, "unit": "3/4in"}, "같음", "length", [(0.04445, 0.04445)]),
        ({"minValue": 1, "unit": "3/4in"}, "이상", "length", [(0.04445, 0.04445)]),
        ({"maxValue": 1, "unit": '1/2"'}, "이하", "length", [(0.0381, 0.0381)]),
        ({"maxValue": 3, "unit": "kgf·m²"}, "이하", "gd2", [(3, 3)]),
        ({"value": 10, "unit": "kgf/cm2"}, "같음", "pressure", [(980665, 980665)]),
        ({"value": "5m", "unit": "m"}, "같음", "length", [(5, 5)]),
        ({"value": "10 이상", "unit": "mm"}, "이상", "length", [(0.01, 0.01)]),
        ({"value": 212, "unit": "°F"}, "같음", "temperature", [(100, 100)]),
        ({"value": "-10℃~50°F"}, "같음", "temperature", [(-10, 10)]),
        ({"value": 32, "unit": "°F"}, "같음", "temperature", [(0, 0)]),
        ({"value": "±9°F 이하"}, "이하", "temperature", [(-5, 5)]),
        ({"value": "100,000 rpm"}, "같음", "rotation", [(100000, 100000)]),
        ({"minValue": 2, "unit": "MB/s"}, "이상", "data_rate", [(16e6, 16e6)]),
        ({"value": "2MBps"}, "같음", "data_rate", [(16e6, 16e6)]),
        ({"maxValue": 5, "unit": "CFM"}, "이하", "flow", [(5 * 4.719474432e-4,) * 2]),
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
    ["SUS304", "1/2", "4~20mA/V~3", "50~10mm", "1/0 inch", "Ø50×6T", "10kHz, 2MHz", "3상 220V"]
    + ["220,380V", "110,220,380V", "220,380V 이하", "220,380~440V"]
    + ["16 GB", "5 GPM", "10 미만", "10 max", "4mA~20V", "10~20mm 이하"]
    + ["10", "40x40", "±0.5%", "±0.5% 이상", "5 KN"]
    + ["DC-24V", "AC-220V", "DC-24V 이상", "- 24V", "24,220V", "50,110 Hz", "1,500W"]
    + [
        "3상",
        "2채널",
        "4극",
        "5 ea",
        "0.5%FS",
        "60dB(A)",
        "20도",
        "5 barg",
        "5Arms",
        "5 r/s",
        "6t",
    ],
)
def test_unreadable_value_has_no_numbers(value):
    assert request("항목", value).numbers is None


@pytest.mark.parametrize(
    "value", ["0,500 mm", "0,125 kg", "0,100~0,200 mm", "0,500,000 mm", "050,000 mm"]
)
def test_comma_after_a_zero_is_not_a_thousand(value):
    assert request("항목", value).numbers is None


@pytest.mark.parametrize(
    "spec", [{"minValue": 1, "maxValue": 2}, {"value": "1~2"}, {"value": "40x50"}, {"value": 1.5}]
)
def test_fraction_in_the_unit_field_needs_one_whole_number(spec):
    assert read_request(Spec(specName="길이", unit="1/2in", **spec)).numbers is None


def test_electric_kind_of_the_unit_field_is_kept():
    assert request("전압", "24V", "VDC").text == "24VDC"
    assert request("전압", "24V", "VDC").numbers.quantity == "voltage"
    assert request("전압", "24V", "VDC").kinds == {"dc"}
    assert request("전압", "24VDC", "VAC").numbers is None
    assert request("전압", "DC24", "VAC").numbers is None
    assert request("DC 전압", "24V").kinds == {"dc"}
    assert request("AC/DC 전원", "DC24V").kinds == {"dc"}


def test_conflicting_units_and_other_fractions_are_unreadable():
    assert request("길이", "5m", "mm").numbers is None
    assert request("길이", "5m", "GPM").numbers is None
    assert request("저항", "100mΩ", "MΩ").numbers is None
    assert request("용량", "16Mb", "MB").numbers is None
    assert request("전압", "5 V", "VDC").numbers.quantity == "voltage"
    assert request("길이", "5 mm", "mm").numbers.quantity == "length"
    assert request("관경", "50/65mm").numbers is None
    assert request("관경", "65A", "mm").nominal is None


@pytest.mark.parametrize(
    "name", ["사용 압력(MPa)", "길이(L)", "Size/inch", "수량", "포장 수량(박스)", "극수"]
)
def test_unit_is_not_guessed_from_the_name(name):
    assert request(name, 10).numbers is None


@pytest.mark.parametrize(
    "unit",
    ["GPM", "NM", "mpa", "K", "Min", "M", "C", "MJ", "MV", "MA", "MM", "GB", "mb/s"]
    + ["bara", "psia", "mHz", "mhz", "ton", ""],
)
def test_other_spelling_of_a_unit_is_not_guessed(unit):
    assert find_unit(unit) is None
    assert find_unit(" MW ") != find_unit("mW")


@pytest.mark.parametrize(
    ("value", "size"),
    [
        ("65A", (65, 65)),
        ("DN 65", (65, 65)),
        ("20A~100A", (20, 100)),
        ("100A~20A", None),
        ("60A", None),
        ("4인치", None),
        ("100mm", None),
    ],
)
def test_only_a_written_pipe_size_is_a_nominal_diameter(value, size):
    nominal = request("배관 구경", value).nominal
    assert (nominal and nominal.spans[0]) == size


@pytest.mark.parametrize(
    ("value", "raw", "met", "doubtful"),
    [
        ("DC24V", "24 VAC", True, True),
        ("AC 24V", "AC220V / DC24V", True, True),
        ("DC 5A", "5A 교류", True, True),
        ("DC24V", "24VDC", True, False),
        ("DC24V", "24V", True, False),  # Known limit: the kind of the product is not written.
        ("24V", "24 VAC", True, False),
        ("DC24V", "AC220V", False, False),
        ("DC24V", "24V, accuracy 1%", True, False),
        ("DC24V", "24 V A.C.", True, True),
        ("DC24V", "24 V D.C.", True, False),
        ("DC24V", "24 ACV", True, True),
        ("DC24V", "24 DCV", True, False),
        ("4인치", "100 mm", False, True),
        ("100mm", '4"', False, True),
        ("4''", "100 mm", False, True),
        ("4“", "100 mm", False, True),
        ("4＂", "100 mm", False, True),
        ("100mm", "4''", False, True),
        ("4''", '3"', False, False),
        ("25V 이하", "24V ±10%", True, True),
        ("4인치", "3 inch", False, False),
        ("100mm", "80 mm", False, False),
        ("4인치", "101.6 mm", True, False),
        ("0.5% 이하", "±1%", True, True),
        ("0.5% 이하", "+/-0.3%", False, True),
        ("0.5% 이하", "정확도 ±1%", True, True),
        ("±0.5% 이하", "±0.3%", True, False),
        ("0.5%", "±1%", True, True),
        ("24V", "24V ±10%", True, False),
    ],
)
def test_numbers_that_may_not_be_comparable(value, raw, met, doubtful):
    assert is_doubtful(request("규격", value), "규격", raw, met) is doubtful


def test_electric_kind_may_be_in_the_product_spec_name():
    asked = request("전압", "DC24V")
    assert is_doubtful(asked, "AC 전압", "24V", True)
    assert not is_doubtful(asked, "AC/DC 전원", "24VDC", True)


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
        ("100[MΩ]", "100[mΩ]", False),
        ("[Mbps] 100", "[MBps] 100", False),
        ("16 [GB]", "16 [Gb]", False),
        ("메모리(GB) 16", "메모리(Gb) 16", False),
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
