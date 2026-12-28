"""Convert a quotation PDF to Markdown. Needs requirements-pdf.txt."""

import logging
from functools import cache, partial
from io import BytesIO
from threading import Lock

MAX_BYTES = 20 * 1024 * 1024
MAX_PAGES = 20
# Phone photos saved as PDF reach about 4,000 points. Far larger pages used over 7 GB of memory.
MAX_PAGE_POINTS = 4500
TIMEOUT_SECONDS = 300

logger = logging.getLogger(__name__)
# A conversion was measured at about 3 GB of memory, so run one at a time.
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
    export = partial(
        result.document.export_to_markdown,
        image_placeholder="",
        included_content_layers={ContentLayer.BODY, ContentLayer.FURNITURE},
    )
    # Docling reports success even when a page, such as a blurred scan, gave no text.
    if not all(export(page_no=page).strip() for page in pages):
        logger.warning("PDF 변환 실패: 글자를 읽지 못한 쪽 있음")
        return None
    return export().strip()


def _pages_with_content(content: bytes) -> list[int]:
    """Numbers of the pages that are not blank. Empty when the file must not be converted."""
    from pypdfium2 import PdfDocument, PdfiumError

    try:
        with PdfDocument(content) as document:
            if len(document) > MAX_PAGES:
                return []
            numbers = []
            for number, page in enumerate(document, 1):
                if max(page.get_size()) > MAX_PAGE_POINTS:
                    return []
                if next(page.get_objects(max_depth=1), None):
                    numbers.append(number)
            return numbers
    except PdfiumError:
        return []
