"""Service logs: one JSON object per line on stdout, fields from docs/venfit-common-rules.md."""

import json
import logging
import sys
import traceback
from contextvars import ContextVar
from datetime import UTC, datetime

# 지금 처리하는 요청의 추적 번호. 요청 밖에서는 None이다.
current_trace: ContextVar[str | None] = ContextVar("current_trace", default=None)


class JsonFormatter(logging.Formatter):
    def __init__(self, service: str):
        super().__init__()
        self.service = service

    def format(self, record: logging.LogRecord) -> str:
        # shortcut: uvicorn logs a failed startup as traceback text in the message, which is not
        # masked here; mask it when lifespan starts to open connections.
        msg = record.getMessage().strip()
        if record.exc_info and record.exc_info[0]:
            # Exception text and tracebacks may contain prompts or credentials.
            kind, _, tb = record.exc_info
            frames = " > ".join(f"{f.filename}:{f.lineno}" for f in traceback.extract_tb(tb))
            msg += f": {kind.__name__} ({frames})"
        line = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "service": self.service,
            "trace_id": getattr(record, "trace_id", None) or current_trace.get(),
            "pr_id": getattr(record, "pr_id", None),
            "agent_id": getattr(record, "agent_id", None),
            "msg": msg,
        }
        if record.name == "uvicorn.access":
            # Required for HTTP request logs by the infra development guideline.
            line["status"] = record.args[-1]
        return json.dumps(line, ensure_ascii=False)


def setup_logging(service: str = "agent") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter(service))
    logging.getLogger().handlers = [handler]
    for name in ("uvicorn", "uvicorn.access"):
        logger = logging.getLogger(name)
        # --no-access-log leaves no handler; keep that logger silent.
        if logger.handlers:
            logger.handlers.clear()
            logger.propagate = True
