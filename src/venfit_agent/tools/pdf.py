"""Convert a quotation PDF to Markdown. Needs requirements-pdf.txt."""

import logging
from dataclasses import dataclass
from functools import cache
from io import BytesIO
from threading import Lock

MAX_BYTES = 20 * 1024 * 1024
MAX_PAGES = 20
# Points: a page up to A2 and 20 A4 pages in total. OCR enlarges a page threefold, so larger
# files would not fit the pod's memory.
MAX_PAGE_POINTS = 1700
MAX_TOTAL_AREA = 10_500_000
TIMEOUT_SECONDS = 300

logger = logging.getLogger(__name__)
# A conversion was measured at up to 3.8 GB of memory, so run one at a time.
_lock = Lock()


class BusyError(Exception):
    """Another conversion is running."""


@dataclass(frozen=True)
class Converted:
    # Each page starts with "<!-- page N -->", so a value can be traced back to its PDF page.
    markdown: str
    # OCR can misread digits, such as 7 for 1, with high confidence. A person must check the values.
    scanned: bool


@cache
def converter(ocr: bool):
    # Imported on first use so the server and default checks run without these large libraries.
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import EasyOcrOptions, PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(
        do_ocr=ocr,
        ocr_options=EasyOcrOptions(lang=["ko", "en"], use_gpu=False),
        document_timeout=TIMEOUT_SECONDS,
        # Keep one page image in memory at a time.
        ocr_batch_size=1,
        layout_batch_size=1,
        table_batch_size=1,
        queue_max_size=1,
    )
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)},
    )


def to_markdown(content: bytes) -> Converted | None:
    """Return None if the file could not be read or any page that is not blank gave no text.

    Blocking: call it from a worker thread. Raises BusyError instead of waiting for another file,
    because the wait would add up to more than the caller's time limit. Raises RuntimeError if the
    conversion ran out of time or failed for a reason other than the file, so a retry can succeed.
    """
    from docling.datamodel.base_models import ConversionStatus, DocumentStream, FailureCategory
    from docling_core.types.doc import ContentLayer

    if not _lock.acquire(blocking=False):
        raise BusyError
    try:
        pages, scanned = _inspect(content)
        if not pages:
            logger.warning("PDF 변환 실패: 읽을 수 없는 파일이거나 크기 초과")
            return None
        result = converter(ocr=scanned).convert(
            DocumentStream(name="quote.pdf", stream=BytesIO(content)),
            raises_on_error=False,
            max_num_pages=MAX_PAGES,
        )
    finally:
        _lock.release()
    if result.status != ConversionStatus.SUCCESS:
        causes = {error.category for error in result.errors}
        # The messages can quote the file, so keep only the categories.
        names = ", ".join(sorted(causes))
        logger.warning("PDF 변환 실패: %s (%s)", result.status.value, names)
        if causes - {FailureCategory.BACKEND_FAILURE, FailureCategory.POLICY}:
            raise RuntimeError("PDF conversion did not finish")
        return None
    # Quotation numbers and terms are often in the header or footer, which Docling omits by default.
    layers = {ContentLayer.BODY, ContentLayer.FURNITURE}
    # Docling reports success even when a page, such as a blurred scan, gave no text.
    read = _pages_with_text(result.document, layers)
    if not pages <= read:
        logger.warning("PDF 변환 실패: 글자를 읽지 못한 쪽 있음")
        return None
    # An item that spans pages is exported once, on the page where it starts.
    parts = []
    # A page that looked blank can still give text, such as a stamp or a form field.
    for number in sorted(read):
        text = result.document.export_to_markdown(
            page_no=number,
            image_placeholder="",
            included_content_layers=layers,
            traverse_pictures=True,
            # Escaped values, such as "R&amp;D", would not match the same value in the mail body.
            escape_html=False,
            escape_underscores=False,
        )
        # Text in the file must not look like a page number.
        text = text.replace("<!--", "<! --").strip()
        parts.append(f"<!-- page {number} -->\n\n{text}")
    return Converted("\n\n".join(parts), scanned)


def _pages_with_text(document, layers) -> set[int]:
    from docling_core.types.doc import TableItem

    # One item can span pages, so exporting page by page would miss its later pages.
    pages = set()
    for item, _ in document.iterate_items(included_content_layers=layers, traverse_pictures=True):
        cells = item.data.table_cells if isinstance(item, TableItem) else [item]
        if any(getattr(cell, "text", "").strip() for cell in cells):
            pages.update(place.page_no for place in item.prov)
    return pages


def _inspect(content: bytes) -> tuple[set[int], bool]:
    """Pages that are not blank, and whether any is a scan. No pages means do not convert."""
    from pypdfium2 import PdfDocument, PdfiumError
    from pypdfium2.raw import FPDF_PAGEOBJ_IMAGE

    if len(content) > MAX_BYTES:
        return set(), False
    try:
        with PdfDocument(content) as document:
            if len(document) > MAX_PAGES:
                return set(), False
            document.init_forms()  # Draws the values of form fields.
            pages, scanned, total = set(), False, 0
            for number, page in enumerate(document, 1):
                width, height = page.get_size()
                area = width * height
                total += area
                if max(width, height) > MAX_PAGE_POINTS or total > MAX_TOTAL_AREA:
                    return set(), False
                # A page can hold only spaces, or glyphs that give no text, so look at the picture.
                # A broken image is drawn as white, so a page with an image is never blank.
                if (
                    page.get_textpage().get_text_range().strip()
                    or next(page.get_objects(filter=[FPDF_PAGEOBJ_IMAGE]), None)
                    or any(low != high for low, high in page.render().to_pil().getextrema())
                ):
                    pages.add(number)
                    scanned = scanned or _is_scan(page, area)
            return pages, scanned
    except PdfiumError:
        return set(), False


def _is_scan(page, area: float) -> bool:
    from pypdfium2.raw import FPDF_PAGEOBJ_IMAGE

    if not page.get_textpage().get_text_range().strip():
        return True
    # Scanners can add their own OCR text or a fax header, so a text layer is not enough.
    # They can also split the page into strips or nest them in forms, so add up every image.
    covered = 0
    for image in page.get_objects(filter=[FPDF_PAGEOBJ_IMAGE]):
        bounds, form = image.get_bounds(), image.container
        while form:
            bounds, form = form.get_matrix().on_rect(*bounds), form.container
        left, bottom, right, top = bounds
        covered += (right - left) * (top - bottom)
    return covered > area / 2
