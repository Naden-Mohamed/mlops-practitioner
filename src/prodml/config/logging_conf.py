import json
import logging
from contextvars import ContextVar
from datetime import UTC, datetime

from prodml.config.config import get_settings

settings = get_settings()

correlation_id: ContextVar[str | None] = ContextVar(
    "correlation_id", default=None
)  # Should be above the formatter using it


class JSONLoggingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "name": record.name,
            "level": record.levelname,
            "message": record.getMessage(),
            "correlation_id": get_correlation_id(),
            "extra_fields": getattr(record, "extra_fields", {}),
        }

        if record.exc_info:
            log_record["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_record)


def setup_logging():
    handler = logging.StreamHandler()
    handler.setFormatter(JSONLoggingFormatter())

    root_logger = logging.getLogger()
    root_logger.setLevel(settings.root_logger)
    root_logger.addHandler(handler)


def get_correlation_id() -> str | None:
    return correlation_id.get()
