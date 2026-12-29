from io import BytesIO

import pytest

pytest.importorskip("docling", reason="requirements-pdf.txt 미설치")

from docling.datamodel.base_models import ConversionStatus  # noqa: E402
from docling_core.types.doc import (  # noqa: E402
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
)
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from pypdfium2 import PdfBitmap, PdfDocument, PdfImage, PdfMatrix  # noqa: E402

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
    ).markdown
    assert all(word in markdown for word in ("Q99", "Bolt", "346879", "2027"))


def test_unread_page_is_named():
    # The second page is an image without readable text, so it is not blank.
    with pytest.raises(pdf.UnreadableError, match=": 2쪽$"):
        pdf.to_markdown(scan("TOTAL 346,879", ""))


def test_paragraph_continued_on_the_next_page_is_read():
    line = "The_price_covers_delivery_to_the_plant_and_unloading_by_the_supplier_at_step"
    first = typed(**{f"{height}_{line}": height for height in range(790, 40, -15)})
    last = typed(and_the_total_is_346879_KRW=790)
    with PdfDocument(last) as document:
        content = edited(first, lambda d: d.import_pages(document))
    assert "346879" in pdf.to_markdown(content).markdown


def test_text_inside_a_picture_or_an_annotation_is_kept(monkeypatch):
    # The file has one page, so page 2 stands for a page that looked blank.
    place, stamp = (
        ProvenanceItem(page_no=number, bbox=BoundingBox(l=0, t=0, r=9, b=9), charspan=(0, 1))
        for number in (1, 2)
    )
    document = DoclingDocument(name="quote")
    picture = document.add_picture(prov=place)
    document.add_text(DocItemLabel.TEXT, "Total 346879", parent=picture, prov=place)
    document.add_text(DocItemLabel.TEXT, "Valid until 2027", prov=stamp)

    class Converter:
        status = ConversionStatus.SUCCESS

        def __init__(self, ocr):
            pass

        def convert(self, *args, **kwargs):
            self.document = document
            return self

    monkeypatch.setattr(pdf, "converter", Converter)
    assert pdf.to_markdown(typed(Total=500)).markdown == (
        "<!-- page 1 -->\n\nTotal 346879\n\n<!-- page 2 -->\n\nValid until 2027"
    )


def nested(content: bytes) -> bytes:
    """Put the page inside one form, drawn at half its size on an equally smaller page."""
    buffer = BytesIO()
    with PdfDocument(content) as source, PdfDocument.new() as document:
        form = source.page_as_xobject(0, document).as_pageobject()
        form.set_matrix(PdfMatrix().scale(0.5, 0.5))
        page = document.new_page(297, 421)
        page.insert_obj(form)
        page.gen_content()
        document.save(buffer)
    return buffer.getvalue()


def test_only_a_scan_is_marked_for_checking(monkeypatch):
    wide = "Total_346879_KRW_including_delivery_to_the_plant_and_unloading_by_the_supplier"

    def with_images(width, height, count=1):
        def edit(document):
            page = document[0]
            for number in range(count):
                image = PdfImage.new(document)
                image.set_bitmap(PdfBitmap.from_pil(Image.new("RGB", (60, 60), "gray")))
                image.set_matrix(PdfMatrix().scale(width, height).translate(0, number * height))
                page.insert_obj(image)
            page.gen_content()

        return edited(typed(**{wide: 800}), edit)

    used_ocr = []
    original = pdf.converter
    monkeypatch.setattr(pdf, "converter", lambda ocr: used_ocr.append(ocr) or original(ocr))
    logo, full_page, strips = with_images(120, 60), with_images(595, 842), with_images(595, 105, 8)
    not_scans = [typed(Total=500), logo, nested(logo)]
    scans = [full_page, strips, nested(full_page), scan("TOTAL 346,879")]
    scanned = [pdf.to_markdown(content).scanned for content in not_scans + scans]
    assert scanned == used_ocr == [False] * 3 + [True] * 4


@pytest.mark.parametrize("blank", [None, typed(_=500)], ids=["empty", "space"])
def test_blank_page_is_ignored(blank):
    def add_blank(document):
        if blank is None:
            document.new_page(595, 842)
        else:
            with PdfDocument(blank) as other:
                document.import_pages(other)

    result = pdf.to_markdown(edited(typed(Total_346879=500), add_blank))
    assert "346879" in result.markdown
    assert not result.scanned


def test_special_characters_are_not_escaped():
    content = typed(PLACE=500).replace(b"PLACE", b"Q_1&<")
    assert "Q_1&<" in pdf.to_markdown(content).markdown


def test_text_cannot_imitate_a_page_number():
    content = typed(PLACEHOLDER_PAGES=500).replace(b"PLACEHOLDER PAGES", b"<!-- page 7 --> 1")
    assert pdf.to_markdown(content).markdown.count("<!--") == 1


@pytest.mark.parametrize("sizes", [[(14000, 100)], [(1684, 1191)] * 6])
def test_oversized_pages_are_rejected_before_conversion(monkeypatch, sizes):
    monkeypatch.setattr(pdf, "converter", None)
    large = edited(typed(Total=500), lambda d: [d.new_page(*size) for size in sizes])
    with pytest.raises(pdf.UnreadableError, match="쪽 크기"):
        pdf.to_markdown(large)


def test_scanned_pages_are_all_read():
    markdown = pdf.to_markdown(scan("TOTAL 346,879", "VALID UNTIL 2027")).markdown
    first, second = markdown.removeprefix("<!-- page 1 -->").split("<!-- page 2 -->")
    assert "346,879" in first
    assert "2027" in second


def test_page_numbers_count_blank_pages():
    content = typed(Total_346879=500)
    with PdfDocument(typed(Valid_until_2027=500)) as last:
        content = edited(content, lambda d: (d.new_page(595, 842), d.import_pages(last)))
    markdown = pdf.to_markdown(content).markdown
    assert "2027" in markdown.split("<!-- page 3 -->")[1]


def locked(handler="Standard") -> bytes:
    encrypt = (
        f"/Encrypt<</Filter/{handler}/V 1/R 2/P -4/O<{'00' * 32}>/U<{'00' * 32}>>>/ID[<00><00>]"
    )
    return typed(Total=500).replace(b"/Root 1 0 R", b"/Root 1 0 R" + encrypt.encode())


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (b"", "손상된 파일"),
        (b"not a pdf", "손상된 파일"),
        (scan("x")[:500], "손상된 파일"),
        (locked(), "보안 설정"),
        (locked("Other"), "보안 설정"),
        (typed(_=500), "내용이 없는"),
        (scan(""), ": 1쪽$"),
        (scan(*[""] * (pdf.MAX_PAGES + 1)), "20쪽을 넘는"),
    ],
    ids=[
        "empty",
        "not_pdf",
        "truncated",
        "locked",
        "other_lock",
        "blank",
        "no_text",
        "too_many_pages",
    ],
)
def test_unreadable_file_gives_its_reason(content, reason):
    with pytest.raises(pdf.UnreadableError, match=reason):
        pdf.to_markdown(content)


def test_oversized_file_is_rejected(monkeypatch):
    monkeypatch.setattr(pdf, "MAX_BYTES", 100)
    monkeypatch.setattr(pdf, "converter", None)
    with pytest.raises(pdf.UnreadableError, match="20MB"):
        pdf.to_markdown(scan("TOTAL 346,879"))


def test_partly_read_file_is_rejected(monkeypatch):
    class Partial:
        status = ConversionStatus.PARTIAL_SUCCESS
        errors = []

        def __init__(self, ocr):
            pass

        def convert(self, *args, **kwargs):
            return self

    monkeypatch.setattr(pdf, "converter", Partial)
    with pytest.raises(pdf.UnreadableError, match="내용을 읽지"):
        pdf.to_markdown(typed(Total=500))


def test_failure_that_is_not_the_files_fault_is_raised(monkeypatch):
    from easyocr import Reader

    content = scan("Total 346879")

    def fail(*args, **kwargs):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(Reader, "readtext", fail)
        with pytest.raises(RuntimeError):
            pdf.to_markdown(content)
    # Docling checks the limit between pages, so an exhausted limit stops the first page.
    options = pdf.converter(ocr=True).format_to_options["pdf"].pipeline_options
    with monkeypatch.context() as patch:
        patch.setattr(options, "document_timeout", 0.001)
        with pytest.raises(RuntimeError):
            pdf.to_markdown(content)
    assert "346879" in pdf.to_markdown(content).markdown
