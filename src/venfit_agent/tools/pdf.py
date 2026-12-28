"""Convert a quotation PDF to Markdown. Needs requirements-pdf.txt."""

import logging
from functools import cache
from io import BytesIO
from threading import Lock

MAX_BYTES = 20 * 1024 * 1024
MAX_PAGES = 20
# Phone photos saved as PDF reach about 4,000 x 3,000 points, so four of them fit.
MAX_PAGE_POINTS = 4500
MAX_TOTAL_AREA = 50_000_000
TIMEOUT_SECONDS = 300

logger = logging.getLogger(__name__)
# A conversion was measured at up to 4.4 GB of memory, so run one at a time.
_lock = Lock()


@cache
def converter():
    # Imported on first use so the server and default checks run without these large libraries.
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import EasyOcrOptions, PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(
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


def to_markdown(content: bytes) -> str | None:
    """Return None if the file could not be read or any page that is not blank gave no text.

    Blocking: call it from a worker thread. OCR can still misread or miss characters on a scan,
    such as 7 for 1, so its values need a person to check them.
    """
    from docling.datamodel.base_models import ConversionStatus, DocumentStream
    from docling_core.types.doc import ContentLayer

    with _lock:
        pages = _pages_with_content(content)
        if not pages:
            logger.warning("PDF 변환 실패: 읽을 수 없는 파일이거나 쪽 크기 초과")
            return None
        result = converter().convert(
            DocumentStream(name="quote.pdf", stream=BytesIO(content)),
            raises_on_error=False,
            max_num_pages=MAX_PAGES,
            max_file_size=MAX_BYTES,
        )
    if result.status != ConversionStatus.SUCCESS:
        logger.warning("PDF 변환 실패: %s", result.status.value)
        return None
    # Quotation numbers and terms are often in the header or footer, which Docling omits by default.
    layers = {ContentLayer.BODY, ContentLayer.FURNITURE}
    # Docling reports success even when a page, such as a blurred scan, gave no text.
    if not pages <= _pages_with_text(result.document, layers):
        logger.warning("PDF 변환 실패: 글자를 읽지 못한 쪽 있음")
        return None
    return result.document.export_to_markdown(
        image_placeholder="", included_content_layers=layers, traverse_pictures=True
    ).strip()


def _pages_with_text(document, layers) -> set[int]:
    from docling_core.types.doc import TableItem

    # One item can span pages, so exporting page by page would miss its later pages.
    pages = set()
    for item, _ in document.iterate_items(included_content_layers=layers, traverse_pictures=True):
        cells = item.data.table_cells if isinstance(item, TableItem) else [item]
        if any(getattr(cell, "text", "").strip() for cell in cells):
            pages.update(place.page_no for place in item.prov)
    return pages


def _pages_with_content(content: bytes) -> set[int]:
    """Numbers of the pages that are not blank. Empty when the file must not be converted."""
    from pypdfium2 import PdfDocument, PdfiumError

    try:
        with PdfDocument(content) as document:
            if len(document) > MAX_PAGES:
                return set()
            numbers, area = set(), 0
            for number, page in enumerate(document, 1):
                width, height = page.get_size()
                area += width * height
                if max(width, height) > MAX_PAGE_POINTS or area > MAX_TOTAL_AREA:
                    return set()
                if next(page.get_objects(max_depth=1), None):
                    numbers.add(number)
            return numbers
    except PdfiumError:
        return set()
