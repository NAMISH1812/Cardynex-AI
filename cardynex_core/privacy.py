"""Data privacy controls, PII/PHI/secret log redaction, and safe logger configuration."""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, FrozenSet, Pattern, Tuple

REDACTED = "[REDACTED]"

# Field names considered sensitive (credentials, PII, and clinical PHI)
SENSITIVE_FIELD_NAMES: FrozenSet[str] = frozenset(
    {
        "password",
        "password_hash",
        "passwd",
        "secret",
        "token",
        "api_key",
        "groq_api_key",
        "authorization",
        "auth",
        "email",
        "name",
        "full_name",
        "username",
        "patient_id",
        "user_data",
        "heart_rate",
        "blood_pressure",
        "cholesterol",
        "trestbps",
        "chol",
        "thalach",
        "oldpeak",
        "age",
        "sex",
        "exang",
        "risk_probability",
        "metrics",
    }
)

_REDACTION_PATTERNS: Tuple[Tuple[Pattern[str], str], ...] = (
    # Bearer tokens & API keys
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"\b(?:gsk_|sk-|ghp_|gho_)[A-Za-z0-9_\-]{8,}\b"), REDACTED),
    # Email addresses
    (
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    # Inline key=value or key: value for sensitive fields
    (
        re.compile(
            r"(\b(?:password|passwd|secret|token|api_key|groq_api_key|authorization|"
            r"username|patient_id|email|heart_rate|blood_pressure|cholesterol|"
            r"trestbps|chol|thalach|oldpeak|risk_probability)\b\s*[:=]\s*)"
            r"(?:'[^']*'|\"[^\"]*\"|[^\s,;}\]]+)",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
)


@dataclass(frozen=True)
class PrivacyConfig:
    """Active data privacy configuration for Cardynex Core."""

    in_memory_only: bool = True
    allow_external_api: bool = False
    redact_logs: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def redact_text(text: str) -> str:
    """Scrub credentials, PII, and clinical PHI patterns from arbitrary log/error text."""
    sanitized = str(text)
    for pattern, replacement in _REDACTION_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


def sanitize_payload(payload: Any) -> Any:
    """Recursively redact sensitive fields in dicts, lists, and tuples before logging."""
    if isinstance(payload, dict):
        return {
            k: (
                REDACTED
                if str(k).strip().lower() in SENSITIVE_FIELD_NAMES
                else sanitize_payload(v)
            )
            for k, v in payload.items()
        }
    if isinstance(payload, list):
        return [sanitize_payload(item) for item in payload]
    if isinstance(payload, tuple):
        return tuple(sanitize_payload(item) for item in payload)
    if isinstance(payload, str):
        return redact_text(payload)
    return payload


class SensitiveDataFilter(logging.Filter):
    """Logging filter that strips PII, PHI, and secrets from log messages and args."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_text(record.msg)
        else:
            record.msg = sanitize_payload(record.msg)

        if record.args:
            if isinstance(record.args, dict):
                record.args = sanitize_payload(record.args)
            elif isinstance(record.args, tuple):
                record.args = tuple(sanitize_payload(arg) for arg in record.args)
            else:
                record.args = sanitize_payload(record.args)
        return True


def configure_privacy_logging(logger_name: str = "cardynex_core") -> logging.Logger:
    """Attach SensitiveDataFilter to the package logger (idempotent)."""
    logger = logging.getLogger(logger_name)
    if not any(isinstance(f, SensitiveDataFilter) for f in logger.filters):
        logger.addFilter(SensitiveDataFilter())
    return logger


def get_safe_logger(name: str) -> logging.Logger:
    """Return a child logger guaranteed to have SensitiveDataFilter active."""
    configure_privacy_logging("cardynex_core")
    logger = logging.getLogger(name)
    if not any(isinstance(f, SensitiveDataFilter) for f in logger.filters):
        logger.addFilter(SensitiveDataFilter())
    return logger
