"""Frontend-independent AI healthcare assistant engine (Groq / OpenAI-compatible)."""

from __future__ import annotations

import os
import re
from typing import Dict, Optional

import requests

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv() -> bool:
        return False

from cardynex_core.analytics.risk import classify_risk_level
from cardynex_core.config import (
    DEFAULT_ALLOW_EXTERNAL_API,
    DEFAULT_LLM_MAX_TOKENS,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_TEMPERATURE,
    DEFAULT_LLM_TIMEOUT_SECONDS,
)
from cardynex_core.privacy import get_safe_logger, redact_text
from cardynex_core.schemas import AssistantResponse, HealthRecord, RiskAssessment

logger = get_safe_logger(__name__)

QUICK_QUESTIONS: Dict[str, str] = {
    "diet": "How can I improve my diet?",
    "exercise": "What exercises are safe for me?",
    "heart_health": "How can I improve my heart health?",
    "lifestyle": "What lifestyle improvements do you recommend?",
}


def strip_think_tags(text: str) -> str:
    """Strip <think>...</think> reasoning blocks and orphaned think tags."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"</?think>", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def build_patient_context(
    heart_rate: float,
    blood_pressure: float,
    cholesterol: float,
    risk_probability: float,
    recommendation: str,
    risk_level: Optional[str] = None,
) -> str:
    """Format cardiovascular health metrics into a structured LLM context block."""
    level = risk_level or classify_risk_level(risk_probability)
    return (
        "User Health Metrics:\n"
        f"- Heart Rate: {heart_rate} bpm\n"
        f"- Blood Pressure: {blood_pressure} mmHg\n"
        f"- Cholesterol: {cholesterol} mg/dL\n"
        f"- Risk Probability: {risk_probability:.2f}\n"
        f"- Risk Level: {level}\n"
        f"- Recommendation: {recommendation}"
    )


def context_from_health_record(record: HealthRecord) -> str:
    """Build patient context string from a persisted HealthRecord."""
    return build_patient_context(
        heart_rate=record.heart_rate,
        blood_pressure=record.blood_pressure,
        cholesterol=record.cholesterol,
        risk_probability=record.risk_probability,
        recommendation=record.recommendation,
    )


def context_from_assessment(assessment: RiskAssessment) -> str:
    """Build patient context string from a RiskAssessment."""
    return build_patient_context(
        heart_rate=assessment.metrics.heart_rate,
        blood_pressure=assessment.metrics.blood_pressure,
        cholesterol=assessment.metrics.cholesterol,
        risk_probability=assessment.risk_probability,
        recommendation=assessment.recommendation,
        risk_level=assessment.risk_level,
    )


class HealthAssistantEngine:
    """Stateless AI cardiovascular wellness assistant with external API calls disabled by default."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_url: Optional[str] = None,
        model: str = DEFAULT_LLM_MODEL,
        temperature: float = DEFAULT_LLM_TEMPERATURE,
        max_tokens: int = DEFAULT_LLM_MAX_TOKENS,
        timeout: int = DEFAULT_LLM_TIMEOUT_SECONDS,
        allow_external_api: bool = DEFAULT_ALLOW_EXTERNAL_API,
    ) -> None:
        self.allow_external_api = bool(allow_external_api)
        if self.allow_external_api:
            load_dotenv()
            self.api_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY")
            self.api_url = api_url if api_url is not None else os.getenv("GROQ_API_URL")
        else:
            self.api_key = api_key
            self.api_url = api_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def build_system_prompt(self, user_data: str) -> str:
        return (
            "You are Cardynex AI, an advanced cardiovascular healthcare wellness assistant.\n\n"
            "Your responsibilities:\n"
            "- cardiovascular wellness guidance\n"
            "- personalized diet suggestions\n"
            "- exercise recommendations\n"
            "- stress management advice\n"
            "- healthy lifestyle improvements\n\n"
            f"USER HEALTH DATA:\n{user_data}\n\n"
            "IMPORTANT RULES:\n"
            "- NEVER reveal internal reasoning\n"
            "- NEVER output chain-of-thought\n"
            "- NEVER use <think> tags\n"
            "- ONLY provide final answers\n"
            "- Keep responses professional\n"
            "- Do NOT diagnose diseases\n"
            "- Encourage medical consultation for serious conditions\n\n"
            "RESPONSE FORMAT:\n"
            "## Health Assessment\n"
            "## Diet Recommendations\n"
            "## Exercise Suggestions\n"
            "## Lifestyle Improvements\n"
            "## Medical Advice"
        )

    def generate_response(self, user_data: str, user_question: str) -> AssistantResponse:
        """Query the configured chat completion endpoint if external APIs are explicitly enabled."""
        if not self.allow_external_api:
            logger.info("Blocked external LLM API call because allow_external_api=False.")
            return AssistantResponse(
                success=False,
                reply="",
                model=self.model,
                error=(
                    "External API calls are disabled by default for data privacy. "
                    "Initialize with allow_external_api=True to opt in."
                ),
            )

        if not self.api_key or not self.api_url:
            return AssistantResponse(
                success=False,
                reply="",
                model=self.model,
                error="Missing GROQ_API_KEY or GROQ_API_URL configuration.",
            )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.build_system_prompt(user_data)},
                {"role": "user", "content": user_question},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        try:
            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
        except Exception as exc:
            safe_err = redact_text(str(exc))
            logger.warning("External assistant connection failed: %s", safe_err)
            return AssistantResponse(
                success=False,
                reply="",
                model=self.model,
                error=f"Connection error: {safe_err}",
            )

        if response.status_code != 200:
            logger.warning("External assistant returned HTTP %s", response.status_code)
            return AssistantResponse(
                success=False,
                reply="",
                model=self.model,
                error=f"API request failed with status code {response.status_code}.",
            )

        try:
            result = response.json()
            raw_reply = str(result["choices"][0]["message"]["content"])
        except Exception as exc:
            safe_err = redact_text(str(exc))
            logger.warning("External assistant response parsing failed: %s", safe_err)
            return AssistantResponse(
                success=False,
                reply="",
                model=self.model,
                error=f"Response parsing error: {safe_err}",
            )

        cleaned = strip_think_tags(raw_reply)
        if not cleaned:
            return AssistantResponse(
                success=False,
                reply="",
                model=self.model,
                error="Assistant returned an empty response.",
            )

        return AssistantResponse(
            success=True,
            reply=cleaned,
            model=self.model,
            error=None,
        )
