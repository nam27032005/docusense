"""Vision encoder: describes images/tables/charts using a Vision LLM.

Generates a dense natural-language description of each extracted visual so it
can be embedded and retrieved alongside text. Honours ``MOCK_LLM`` to run
without API access.
"""
from __future__ import annotations

import logging
from typing import Optional

from app.config import settings

logger = logging.getLogger(__name__)

_VISION_PROMPT = (
    "You are analyzing a figure, chart, or table extracted from a document "
    "(invoice, contract, or report). Describe it precisely and completely so "
    "the description can answer questions on its own. Include: the type of "
    "visual, all visible labels, axes, legends, and—critically—every numeric "
    "value, date, name, and total you can read. Be factual; do not speculate."
)


def describe_image(image_b64: str, context: str = "") -> str:
    """Return a textual description of a base64-encoded PNG image."""
    if settings.mock_llm:
        return _mock_description(image_b64, context)

    if settings.llm_provider == "gemini":
        return _describe_with_gemini(image_b64, context)
    return _describe_with_openai(image_b64, context)


def _mock_description(image_b64: str, context: str) -> str:
    digest = abs(hash(image_b64)) % 10_000
    ctx = f" Nearby text: {context[:120]}" if context else ""
    return (
        f"[mock-vision] Figure #{digest}: a chart/table extracted from the "
        f"document. It appears to contain tabular financial data with several "
        f"rows and numeric totals.{ctx}"
    )


def _describe_with_openai(image_b64: str, context: str) -> str:
    try:
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key)
        user_content = [
            {"type": "text", "text": _VISION_PROMPT + (f"\n\nContext: {context}" if context else "")},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{image_b64}"},
            },
        ]
        resp = client.chat.completions.create(
            model=settings.openai_vision_model,
            messages=[{"role": "user", "content": user_content}],
            max_tokens=600,
            temperature=0.0,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as exc:  # noqa: BLE001
        logger.error("OpenAI vision call failed: %s", exc)
        return _mock_description(image_b64, context)


def _describe_with_gemini(image_b64: str, context: str) -> str:
    try:
        import base64

        import google.generativeai as genai

        genai.configure(api_key=settings.google_api_key)
        model = genai.GenerativeModel(settings.gemini_model)
        prompt = _VISION_PROMPT + (f"\n\nContext: {context}" if context else "")
        resp = model.generate_content(
            [
                prompt,
                {"mime_type": "image/png", "data": base64.b64decode(image_b64)},
            ]
        )
        return (resp.text or "").strip()
    except Exception as exc:  # noqa: BLE001
        logger.error("Gemini vision call failed: %s", exc)
        return _mock_description(image_b64, context)
