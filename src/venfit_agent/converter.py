"""R-05. A server of its own, apart from the agent, because it opens files from outside."""

import logging
from typing import Annotated

from fastapi import Depends, FastAPI, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from .log import current_trace, setup_logging
from .service import ApiError, ErrorResponse, install_errors, verify_caller
from .tools import pdf

logger = logging.getLogger(__name__)


class Conversion(BaseModel):
    markdown: str
    scanned: bool


# uvicorn imports this module after its own log setup and before its first line.
setup_logging("pdf-converter")
app = FastAPI(title="Ven:Fit PDF Converter")
install_errors(app)


@app.get("/healthz")
@app.get("/readyz")
async def health() -> dict[str, str]:
    # A running conversion does not change the answer: Kubernetes would restart the pod.
    return {"status": "ok"}


@app.post(
    "/convert",
    responses={
        401: {"model": ErrorResponse, "description": "AUTH_REQUIRED"},
        422: {"model": ErrorResponse, "description": "VALIDATION_FAILED"},
        503: {"model": ErrorResponse, "description": "POLICY_UNAVAILABLE"},
    },
)
async def convert(
    request: Request, response: Response, caller: Annotated[None, Depends(verify_caller)]
) -> Conversion:
    content = bytearray()
    try:
        async for chunk in request.stream():
            content += chunk
            # Stop reading here, so a huge file cannot fill the memory.
            if len(content) > pdf.MAX_BYTES:
                raise pdf.UnreadableError(pdf.TOO_LARGE)
        converted = await run_in_threadpool(pdf.to_markdown, bytes(content))
    except pdf.BusyError:
        raise ApiError(503, "POLICY_UNAVAILABLE", "다른 파일을 변환하고 있습니다.") from None
    except pdf.UnreadableError as exc:
        # The reason goes back in the answer only; the contract keeps it out of the logs.
        logger.warning("PDF 판독 실패")
        raise ApiError(422, "VALIDATION_FAILED", str(exc)) from None
    except Exception as exc:
        # The message can quote the file, so keep only the type.
        logger.error("PDF 변환 오류: %s", type(exc).__name__)
        raise ApiError(503, "POLICY_UNAVAILABLE", "PDF를 변환하지 못했습니다.") from None
    response.headers["X-Trace-Id"] = current_trace.get()
    return Conversion(markdown=converted.markdown, scanned=converted.scanned)
