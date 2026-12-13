"""Diagrams for the blog writer (AD-13): OpenAI image generation with a daily cap.

Ported from blog-writing-agent-main (`_openai_generate_image_bytes`). Images are kept as bytes for
the visitor's session and never written to disk; any failure just leaves that image out.
"""
from __future__ import annotations

import base64
import logging

from openai import OpenAI

from core.config import Settings
from core.guard import Quota

logger = logging.getLogger("hub.blog")

_QUOTA: Quota | None = None


def _quota(settings: Settings) -> Quota:
    global _QUOTA
    if _QUOTA is None:
        _QUOTA = Quota(settings.blog_image_daily_cap)
    return _QUOTA


def generate(prompt: str, settings: Settings, *, client=None, quota: Quota | None = None) -> bytes | None:
    """PNG bytes for one diagram, or None (cap spent, refused prompt, account not verified, ...)."""
    if not (quota or _quota(settings)).try_take():
        return None
    try:
        client = client or OpenAI(api_key=settings.openai_api_key, timeout=90, max_retries=1)
        response = client.images.generate(
            model=settings.image_model, prompt=prompt[:1500], size="1024x1024", quality="low", n=1
        )
        return base64.b64decode(response.data[0].b64_json)
    except Exception as exc:  # log the type only: no key, no visitor text
        logger.warning("image failed: %s", type(exc).__name__)
        return None
