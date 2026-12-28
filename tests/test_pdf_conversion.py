from io import BytesIO

import pytest

pytest.importorskip("docling", reason="requirements-pdf.txt 미설치")

from docling.datamodel.base_models import ConversionStatus  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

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
    assert pdf.to_markdown(b"") is None
