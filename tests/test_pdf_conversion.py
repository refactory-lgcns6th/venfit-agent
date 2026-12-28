from io import BytesIO

import pytest

pytest.importorskip("docling", reason="requirements-pdf.txt 미설치")

from docling.datamodel.base_models import ConversionStatus  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from pypdfium2 import PdfDocument  # noqa: E402

from venfit_agent.tools import pdf  # noqa: E402


def scan(*pages: str) -> bytes:
    """Pages without a text layer, so only OCR can read them."""
    images = []
    for text in pages:
        image = Image.new("RGB", (1240, 1754), "white")
        ImageDraw.Draw(image).text((120, 200), text, "black", ImageFont.load_default(48))
        images.append(image)
    buffer = BytesIO()
    images[0].save(buffer, "PDF", resolution=150, save_all=True, append_images=images[1:])
    return buffer.getvalue()


def typed(**lines: int) -> bytes:
    """A one-page PDF with a text layer. Keys are the words, values the heights on the page."""
    text = " ".join(
        f"BT /F1 11 Tf 60 {height} Td ({words.replace('_', ' ')}) Tj ET"
        for words, height in lines.items()
    )
    font = "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"
    objects = [
        "<</Type/Catalog/Pages 2 0 R>>",
        "<</Type/Pages/Kids[3 0 R]/Count 1>>",
        "<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 842]/Contents 4 0 R"
        f"/Resources<</Font<</F1 {font}>>>>>>",
        f"<</Length {len(text)}>>stream\n{text}\nendstream",
    ]
    body, offsets = "%PDF-1.4\n", []
    for number, item in enumerate(objects, 1):
        offsets.append(len(body))
        body += f"{number} 0 obj{item}endobj\n"
    xref = "".join(f"{offset:010} 00000 n \n" for offset in offsets)
    trailer = f"trailer<</Size 5/Root 1 0 R>>\nstartxref\n{len(body)}\n%%EOF"
    return f"{body}xref\n0 5\n0000000000 65535 f \n{xref}{trailer}".encode()


def edited(content: bytes, edit) -> bytes:
    buffer = BytesIO()
    with PdfDocument(content) as document:
        edit(document)
        document.save(buffer)
    return buffer.getvalue()


def test_header_and_footer_are_kept():
    markdown = pdf.to_markdown(
        typed(Quotation_No_Q99=815, Bolt_M10_100_EA=500, Total_346879_KRW=480, Valid_until_2027=25)
    )
    assert all(word in markdown for word in ("Q99", "Bolt", "346879", "2027"))


def test_file_with_an_unread_page_returns_none():
    # The second page is an image without readable text, so it is not blank.
    assert pdf.to_markdown(scan("TOTAL 346,879", "")) is None


def test_blank_page_is_ignored():
    with_blank = edited(scan("TOTAL 346,879"), lambda d: d.new_page(595, 842))
    assert "346,879" in pdf.to_markdown(with_blank)


def test_huge_page_is_rejected_before_conversion(monkeypatch):
    monkeypatch.setattr(pdf, "converter", None)
    huge = edited(typed(Total=500), lambda d: d.new_page(14000, 100))
    assert pdf.to_markdown(huge) is None


def test_scanned_pages_are_all_read():
    markdown = pdf.to_markdown(scan("TOTAL 346,879", "VALID UNTIL 2027"))
    assert "346,879" in markdown
    assert "2027" in markdown


@pytest.mark.parametrize(
    "content",
    [b"", b"not a pdf", scan("x")[:500], scan(""), scan(*[""] * (pdf.MAX_PAGES + 1))],
    ids=["empty", "not_pdf", "truncated", "no_text", "too_many_pages"],
)
def test_unreadable_file_returns_none(content):
    assert pdf.to_markdown(content) is None


def test_oversized_file_returns_none(monkeypatch):
    monkeypatch.setattr(pdf, "MAX_BYTES", 100)
    assert pdf.to_markdown(scan("TOTAL 346,879")) is None


def test_partly_read_file_returns_none(monkeypatch):
    class Partial:
        status = ConversionStatus.PARTIAL_SUCCESS

        def convert(self, *args, **kwargs):
            return self

    monkeypatch.setattr(pdf, "converter", Partial)
    assert pdf.to_markdown(typed(Total=500)) is None
