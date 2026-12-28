"""Convert a quotation PDF to Markdown. Needs requirements-pdf.txt."""

import logging
from functools import cache
from io import BytesIO
from threading import Lock

MAX_BYTES = 20 * 1024 * 1024
MAX_PAGES = 20
TIMEOUT_SECONDS = 300

logger = logging.getLogger(__name__)
# A conversion was measured at about 2.7 GB of memory, so run one at a time.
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
    """Return None when any part could not be read. Blocking: call it from a worker thread."""
    from docling.datamodel.base_models import ConversionStatus, DocumentStream

    with _lock:
        result = converter().convert(
            DocumentStream(name="quote.pdf", stream=BytesIO(content)),
            raises_on_error=False,
            max_num_pages=MAX_PAGES,
            max_file_size=MAX_BYTES,
        )
    if result.status != ConversionStatus.SUCCESS:
        logger.warning("PDF 변환 실패: %s", result.status.value)
        return None
    markdown = result.document.export_to_markdown(image_placeholder="").strip()
    if not markdown:
        logger.warning("PDF 변환 실패: 읽은 글자 없음")
        return None
    return markdown
